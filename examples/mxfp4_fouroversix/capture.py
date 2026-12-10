# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""Model-scoped observers for streaming E2; no production global collector."""

from __future__ import annotations

import json
import re
from contextlib import AbstractContextManager

import torch

from examples.mxfp4_fouroversix.common import ARMS, ErrorTotals, compare_blocks
from verl.utils.qat.mxfp_quant import fake_quantize


@torch.no_grad()
def live_metrics(inputs, weight, output_tile, runtime_bf16):
    """One canonical [rows,K] / [N,K] operator, bounded by output_tile."""
    if weight.ndim != 2 or inputs.ndim != 2 or weight.shape[1] != inputs.shape[1] or weight.shape[1] % 32:
        raise ValueError("E2 requires matching [rows,K]/[N,K] and complete K blocks")
    effective = fake_quantize(inputs.detach(), "mxfp8", quant_backend="torch").float()
    primary = {arm: ErrorTotals() for arm in ARMS}
    runtime = {arm: ErrorTotals() for arm in ARMS}
    for start in range(0, weight.shape[0], output_tile):
        master = weight[start : start + output_tile].detach().float()
        _, _, restored, _ = compare_blocks(master.reshape(-1, 32))
        reference = effective @ master.T
        bf16_reference = effective.bfloat16() @ master.bfloat16().T if runtime_bf16 else None
        for arm in ARMS:
            quantized = restored[arm].reshape_as(master)
            primary[arm].update_error(reference, effective @ (quantized - master).T)
            if runtime_bf16:
                runtime[arm].update(bf16_reference, effective.bfloat16() @ quantized.bfloat16().T)
    return primary, runtime


class LayerErrorCapture(AbstractContextManager):
    """Attach temporary dense hooks and optional packed-MoE observers.

    Runs only on an unchanged BF16 reference model in eager inference. Each
    operator is consumed immediately; only scalar statistics persist to disk.
    """

    def __init__(self, model, stream, *, output_tile=32, runtime_bf16=True, include=".*"):
        if output_tile <= 0:
            raise ValueError("output_tile must be positive")
        self.model, self.stream = model, stream
        self.output_tile, self.runtime_bf16 = output_tile, runtime_bf16
        self.include = re.compile(include)
        self.sample_id = None
        self.handles = []
        self.moe_modules = []
        self.seen = set()
        self.records = 0
        self.observed_moe = set()

    def begin_sample(self, sample_id):
        self.sample_id = sample_id
        self.seen.clear()
        self.observed_moe.clear()

    def finish_sample(self):
        expected = {
            (name, projection) for name, _ in self.moe_modules for projection in ("up_proj", "gate_proj", "down_proj")
        }
        if expected - self.observed_moe:
            raise RuntimeError(
                f"Missing packed-MoE capture; verify the NPU patch: {sorted(expected - self.observed_moe)}"
            )

    def _write(self, name, expert, inputs, weight):
        key = (self.sample_id, name, expert)
        if self.sample_id is None or key in self.seen:
            raise ValueError(f"Missing sample ID or repeated operator observation: {key}")
        self.seen.add(key)
        primary, runtime = live_metrics(inputs, weight, self.output_tile, self.runtime_bf16)
        record = {
            "sample_id": self.sample_id,
            "module": name,
            "expert": expert,
            "rows": len(inputs),
            "axis": "fprop",
            "input_policy": "common BF16 reference inputs and fixed dispatch; A8 applied once",
            "metrics": {arm: value.report() for arm, value in primary.items()},
            "runtime_bf16_metrics": {arm: value.report() for arm, value in runtime.items()}
            if self.runtime_bf16
            else None,
        }
        self.stream.write(json.dumps(record, allow_nan=False) + "\n")
        self.stream.flush()
        self.records += 1

    def _dense_hook(self, name):
        def observe(module, args):
            inputs = args[0].detach().reshape(-1, args[0].shape[-1])
            self._write(name, None, inputs, module.weight)

        return observe

    def _moe_observer(self, name):
        def observe(projection, inputs, weight, counts):
            self.observed_moe.add((name, projection))
            sizes = counts.detach().cpu().tolist()
            if len(sizes) != weight.shape[0] or any(int(size) != size or size < 0 for size in sizes):
                raise ValueError("Expected nonnegative integer expert counts for EKN weights")
            if sum(sizes) != len(inputs):
                raise ValueError("Expert counts do not cover exactly the dispatched input rows")
            offset = 0
            for expert, size in enumerate(map(int, sizes)):
                if size:
                    self._write(f"{name}.{projection}", expert, inputs[offset : offset + size], weight[expert].T)
                offset += size

        return observe

    def __enter__(self):
        try:
            for name, module in self.model.named_modules():
                if not self.include.search(name) or any(token in name for token in ("lm_head", "embed_tokens")):
                    continue
                if hasattr(module, "gate") and hasattr(module, "experts"):
                    if hasattr(module, "_mxfp4_input_observer"):
                        raise ValueError(f"Existing observer on {name}; refusing to replace it")
                    module._mxfp4_input_observer = self._moe_observer(name)
                    self.moe_modules.append((name, module))
                # Packed MoE is observed at GMM; nested legacy expert linears are
                # bypassed by the NPU patch and must not be counted twice.
                if isinstance(module, torch.nn.Linear) and ".experts." not in name and not name.endswith(".gate"):
                    self.handles.append(module.register_forward_pre_hook(self._dense_hook(name)))
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        for handle in self.handles:
            handle.remove()
        for _, module in self.moe_modules:
            delattr(module, "_mxfp4_input_observer")
        self.handles.clear()
        self.moe_modules.clear()
        return False
