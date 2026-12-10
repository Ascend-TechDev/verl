# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""Actual NPU gates; CPU math tests are not a substitute for these checks."""

import json
from pathlib import Path

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")
if not torch_npu.npu.is_available():
    pytest.skip("Ascend NPU required", allow_module_level=True)

from verl.utils.qat.mxfp_linear import MXFPQATConfig, MXFPQATLinear  # noqa: E402
from verl.utils.qat.mxfp_moe import mxfp_grouped_matmul  # noqa: E402
from verl.utils.qat.mxfp_quant import dequantize_mxfp4, quantize_mxfp4  # noqa: E402


@pytest.mark.parametrize("metric", ["mse", "mae"])
def test_npu_native_assert_guard_payload_and_scale_match_cpu_goldens(metric):
    cases = json.loads((Path(__file__).parent / "fixtures/mxfp4_fouroversix_v1.json").read_text())["cases"]
    values = torch.tensor([case["values"] for case in cases], dtype=torch.float32)
    cpu = quantize_mxfp4(values, scale_alg="fouroversix", scale_metric=metric)
    npu = quantize_mxfp4(values.to("npu"), scale_alg="fouroversix", scale_metric=metric)
    torch_npu.npu.synchronize()
    for reference, actual in zip(cpu, npu, strict=True):
        torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0)
    torch.testing.assert_close(
        dequantize_mxfp4(*npu, torch.bfloat16).cpu(), dequantize_mxfp4(*cpu, torch.bfloat16), rtol=0, atol=0
    )


@pytest.mark.parametrize("metric", ["mse", "mae"])
def test_npu_dense_and_real_grouped_matmul_gradients_update_master(metric):
    config = MXFPQATConfig(
        mode="mxfp_w4a8",
        group_size=32,
        quant_backend="torch",
        rounding_mode="rint",
        mxfp4_scale_alg="fouroversix",
        mxfp4_scale_metric=metric,
        fake_quant_targets=("fprop", "dgrad", "wgrad"),
        backward_reduction_axis_fake_quant=True,
    )
    layer = MXFPQATLinear.from_linear(torch.nn.Linear(32, 64, bias=False).bfloat16().to("npu"), config)
    values = torch.randn(5, 32).bfloat16().to("npu").requires_grad_()
    layer(values).float().square().mean().backward()
    assert torch.isfinite(values.grad).all() and torch.isfinite(layer.weight.grad).all()
    expert_weight = torch.randn(3, 32, 64).bfloat16().to("npu").requires_grad_()
    tokens = torch.randn(5, 32).bfloat16().to("npu").requires_grad_()
    counts = torch.tensor([2, 0, 3], dtype=torch.int64, device="npu")
    output = mxfp_grouped_matmul(tokens, expert_weight, counts, config, name="npu-test")
    output.float().square().mean().backward()
    torch_npu.npu.synchronize()
    assert output.shape == (5, 64)
    assert torch.isfinite(tokens.grad).all() and torch.isfinite(expert_weight.grad).all()
    master = expert_weight.detach().clone()
    torch.optim.SGD([expert_weight], lr=0.1).step()
    assert not torch.equal(master, expert_weight)
