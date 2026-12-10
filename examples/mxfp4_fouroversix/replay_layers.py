# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""E2: replay captured common inputs and fixed expert dispatch from a manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from examples.mxfp4_fouroversix.common import (
    ARMS,
    ErrorTotals,
    compare_blocks,
    read_jsonl,
    resolve_device,
    runtime_manifest,
    sha256_file,
    write_json,
)
from verl.utils.qat.mxfp_quant import fake_quantize


def weight_shape(handle, record):
    shape = handle.get_slice(record["weight_key"]).get_shape()
    layout = record.get("weight_layout", "NK")
    if layout == "NK" and len(shape) == 2:
        return shape
    if layout in {"ENK", "EKN"} and len(shape) == 3:
        expert = record.get("expert")
        if not isinstance(expert, int) or not 0 <= expert < shape[0]:
            raise ValueError("Packed MoE record requires an in-range integer expert index")
        return shape[1:] if layout == "ENK" else shape[:0:-1]
    raise ValueError("Expected canonical NK, ENK or EKN weight layout")


def weight_tile(handle, record, start, stop):
    view = handle.get_slice(record["weight_key"])
    layout = record.get("weight_layout", "NK")
    if layout == "NK":
        return view[start:stop, :]
    if layout == "ENK":
        return view[record["expert"], start:stop, :]
    return view[record["expert"], :, start:stop].T


@torch.no_grad()
def replay_record(record, base: Path, device: torch.device, output_tile: int, runtime_bf16: bool):
    for required in ("sample_id", "module", "bundle", "input_key", "weights", "weight_key", "input_is_a8"):
        if required not in record:
            raise ValueError(f"Replay record missing {required}")
    if not isinstance(record["input_is_a8"], bool):
        raise ValueError("input_is_a8 must explicitly be true or false")
    with safe_open(base / record["bundle"], framework="pt", device="cpu") as handle:
        inputs = handle.get_tensor(record["input_key"])
        if inputs.ndim != 2:
            raise ValueError("Captured inputs must be the actual dispatched [rows,K] tensor")
        if "mask_key" in record:
            mask = handle.get_tensor(record["mask_key"])
            if mask.dtype != torch.bool or mask.shape != inputs.shape[:1]:
                raise ValueError("Replay row mask must be boolean with shape [rows]")
            inputs = inputs[mask]
    inputs = inputs.to(device)
    effective = inputs if record["input_is_a8"] else fake_quantize(inputs, "mxfp8", quant_backend="torch")
    effective = effective.float()
    primary = {arm: ErrorTotals() for arm in ARMS}
    runtime = {arm: ErrorTotals() for arm in ARMS}
    with safe_open(base / record["weights"], framework="pt", device="cpu") as handle:
        outputs, features = weight_shape(handle, record)
        if effective.shape[-1] != features or features % 32:
            raise ValueError("Captured inputs and weight K must match and K must be divisible by 32")
        for start in range(0, outputs, output_tile):
            master = weight_tile(handle, record, start, min(start + output_tile, outputs)).to(device).float()
            _, _, restored, _ = compare_blocks(master.reshape(-1, 32))
            reference = effective @ master.T
            bf16_reference = effective.bfloat16() @ master.bfloat16().T if runtime_bf16 else None
            for arm in ARMS:
                weight = restored[arm].reshape_as(master)
                delta = effective @ (weight - master).T
                primary[arm].update_error(reference, delta)
                if runtime_bf16:
                    actual = effective.bfloat16() @ weight.bfloat16().T
                    runtime[arm].update(bf16_reference, actual)
    return {
        "sample_id": record["sample_id"],
        "module": record["module"],
        "expert": record.get("expert"),
        "rows": len(inputs),
        "axis": "fprop",
        "input_policy": "common reference inputs and fixed dispatch",
        "metrics": {arm: total.report() for arm, total in primary.items()},
        "runtime_bf16_metrics": {arm: total.report() for arm, total in runtime.items()} if runtime_bf16 else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="JSONL; paths relative to its directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-tile", type=int, default=128)
    parser.add_argument("--runtime-bf16", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.output_tile <= 0:
        parser.error("--output-tile must be positive")
    if args.output_tile <= 0:
        parser.error("--output-tile must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    device = resolve_device(args.device)
    manifest = runtime_manifest(vars(args), device)
    manifest["input_manifest_sha256"] = sha256_file(args.manifest)
    manifest["primary_arithmetic"] = "FP32 matmul; statistics accumulated on CPU in FP64"
    manifest["float32_matmul_precision"] = torch.get_float32_matmul_precision()
    write_json(args.output / "manifest.json", manifest)
    count = 0
    with (args.output / "layer_output_metrics.jsonl").open("w", encoding="utf-8") as stream:
        for record in read_jsonl(args.manifest):
            result = replay_record(record, args.manifest.resolve().parent, device, args.output_tile, args.runtime_bf16)
            stream.write(json.dumps(result, allow_nan=False) + "\n")
            stream.flush()
            count += 1
    if not count:
        raise SystemExit("No replay records; no valid E2 result")


if __name__ == "__main__":
    main()
