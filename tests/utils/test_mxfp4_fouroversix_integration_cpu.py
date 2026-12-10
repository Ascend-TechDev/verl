# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""FourOverSix wiring, STE and axis contract tests."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.checkpoint import checkpoint

from verl.utils.qat import QATConfig, apply_qat
from verl.utils.qat.mxfp_linear import MXFPQATConfig, MXFPQATLinear
from verl.utils.qat.mxfp_moe import _transform_weight
from verl.utils.qat.mxfp_quant import fake_quantize, quantize_mxfp4
from verl.utils.qat.vllm_ascend import mxfp_qat_config_to_vllm_ascend_env
from verl.workers.config.engine import QATEngineConfig


def _config(metric="mse", **kwargs):
    return MXFPQATConfig(
        mode="mxfp_w4a8", quant_backend="torch", mxfp4_scale_alg="fouroversix", mxfp4_scale_metric=metric, **kwargs
    )


def _weight():
    return torch.tensor([1.5] * 25 + [7.5] * 7).repeat(32, 1)


def test_new_metric_field_does_not_shift_legacy_positional_config_arguments():
    config = MXFPQATConfig("mxfp_w4a8", 32, "torch", "rint", "standard", True)
    assert config.mxfp4_mbs_enable is True and config.mxfp4_scale_metric == "mse"


@pytest.mark.parametrize("metric,expected", [("mse", 106.0), ("mae", 79.5)])
def test_dense_forward_metric_and_master_parameter_identity(metric, expected):
    original = torch.nn.Linear(32, 32, bias=False)
    original.weight.data.copy_(_weight())
    wrapped = MXFPQATLinear.from_linear(original, _config(metric))
    assert wrapped.weight is original.weight
    output = wrapped(torch.ones(2, 32))
    torch.testing.assert_close(output, torch.full((2, 32), expected))
    torch.testing.assert_close(original.weight, _weight())


@pytest.mark.parametrize("metric", ["mse", "mae"])
@pytest.mark.parametrize("cache_backward", [False, True])
def test_dense_independent_master_dgrad_raw_wgrad_and_update(metric, cache_backward):
    torch.manual_seed(46)
    source = torch.nn.Linear(32, 64, bias=False)
    config = _config(
        metric, fake_quant_targets=("fprop", "dgrad", "wgrad"), backward_reduction_axis_fake_quant=cache_backward
    )
    layer = MXFPQATLinear.from_linear(source, config)
    x = torch.randn(5, 32, requires_grad=True)
    grad = torch.randn(5, 64)
    master = layer.weight.detach().clone()
    output = layer(x)
    output.backward(grad)

    w = fake_quantize(master, "mxfp4", mxfp4_scale_alg="fouroversix", mxfp4_scale_metric=metric)
    a = fake_quantize(x.detach(), "mxfp8")
    wd = fake_quantize(master.T, "mxfp4", mxfp4_scale_alg="fouroversix", mxfp4_scale_metric=metric).T
    torch.testing.assert_close(output, a @ w.T)
    torch.testing.assert_close(x.grad, fake_quantize(grad, "mxfp8") @ wd)
    torch.testing.assert_close(
        layer.weight.grad, fake_quantize(grad.T, "mxfp8") @ fake_quantize(x.detach().T, "mxfp8").T
    )
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.01)
    optimizer.step()
    assert not torch.equal(layer.weight, master)
    new_master = layer.weight.detach().clone()
    layer(x.detach())
    torch.testing.assert_close(layer.weight, new_master)


@pytest.mark.parametrize("metric", ["mse", "mae"])
@pytest.mark.parametrize("reentrant", [None, False, True])
def test_c01_probe_captures_independent_backward_across_threads_and_checkpoint(
    tmp_path, monkeypatch, metric, reentrant
):
    from verl.utils.qat import mxfp_probe

    torch.manual_seed(84)
    path = tmp_path / "c01-probe.json"
    probe = mxfp_probe.MXFPQuantErrorProbe(path)
    monkeypatch.setattr(mxfp_probe, "_PROBE", probe)
    config = _config(
        metric,
        fake_quant_targets=("fprop", "dgrad", "wgrad"),
        layer_name="model.layers.0.self_attn.q_proj",
        probe_quant_error=True,
        probe_quant_error_use_high_precision=False,
    )
    layer = MXFPQATLinear(32, 64, False, config)
    x = torch.randn(64, 32, requires_grad=True)
    grad = torch.randn(64, 64)
    step = mxfp_probe.begin_quant_error_probe_step(path, 1)
    output = layer(x) if reentrant is None else checkpoint(layer, x, use_reentrant=reentrant)
    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(output.backward, grad).result()
        executor.submit(mxfp_probe.finish_quant_error_probe_step, step).result()
    assert not probe.active
    records = {(r["target"], r["operand"]): r for r in json.loads(path.read_text(encoding="utf-8"))["records"]}
    sources = {
        ("fprop", "activation"): x.detach(),
        ("fprop", "weight"): layer.weight.detach(),
        ("dgrad", "weight"): layer.weight.detach().T,
        ("dgrad", "grad_output"): grad,
        ("wgrad", "activation"): x.detach().T,
        ("wgrad", "grad_output"): grad.T,
    }
    assert records.keys() == sources.keys()
    for key, source in sources.items():
        fmt = "mxfp4" if key[1] == "weight" else "mxfp8"
        restored = fake_quantize(source, fmt, mxfp4_scale_alg="fouroversix", mxfp4_scale_metric=metric)
        expected = (restored - source).square().mean().item()
        assert records[key]["mse"] == pytest.approx(expected, rel=1e-5)
        assert records[key]["count"] == source.numel()
        assert records[key]["quantization"]["scale_metric"] == metric
        assert records[key]["quantization"]["scale_alg"] == "fouroversix"


@pytest.mark.parametrize("metric", ["mse", "mae"])
def test_moe_reduction_axes_start_from_master_and_keep_ste(metric):
    weight = torch.randn(3, 32, 64, requires_grad=True)
    config = _config(metric, fake_quant_targets=("fprop", "dgrad"))
    for target, axis in [("fprop", 1), ("dgrad", 2)]:
        actual = _transform_weight(weight, config, target, "mxfp4", reduction_dim=axis)
        expected = fake_quantize(
            weight.detach().movedim(axis, -1), "mxfp4", mxfp4_scale_alg="fouroversix", mxfp4_scale_metric=metric
        ).movedim(-1, axis)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), weight, retain_graph=True)[0], torch.ones_like(weight)
        )


@pytest.mark.parametrize("algorithm", ["standard", "tfs", "cx"])
def test_legacy_algorithms_ignore_valid_metric_without_changing_bits(algorithm):
    x = torch.randn(19, 96)
    a = quantize_mxfp4(x, scale_alg=algorithm, scale_metric="mse")
    b = quantize_mxfp4(x, scale_alg=algorithm, scale_metric="mae")
    for left, right in zip(a, b, strict=True):
        assert torch.equal(left, right)


@pytest.mark.parametrize(
    "overrides",
    [
        {"mode": "mxfp_w4a4"},
        {"mode": "mxfp_w8a8"},
        {"rotation_enable": True},
        {"rounding_mode": "random"},
        {"mxfp4_scale_metric": "rmse"},
        {"group_size": 16},
        {"mxfp4_mbs_enable": True},
    ],
)
def test_unsupported_configs_fail_at_boundary(overrides):
    with pytest.raises(ValueError):
        replace(_config(), **overrides)


def test_c01_rejects_padding_before_outer_wrapper_can_hide_partial_block():
    with pytest.raises(ValueError, match="padding"):
        fake_quantize(torch.ones(2, 37), "mxfp4", mxfp4_scale_alg="fouroversix")


@pytest.mark.parametrize("metric", ["mse", "mae"])
def test_typed_hydra_apply_qat_and_rollout_bridge_preserve_metric(metric):
    config = QATEngineConfig(
        enable=True,
        mode="mxfp_w4a8",
        group_size=32,
        quant_backend="torch",
        mxfp4_scale_alg="fouroversix",
        mxfp4_scale_metric=metric,
    )
    structured = OmegaConf.structured(config)
    env = mxfp_qat_config_to_vllm_ascend_env(structured)
    assert env["VLLM_ASCEND_QAT_MXFP4_SCALE_ALG"] == "fouroversix"
    assert env["VLLM_ASCEND_QAT_MXFP4_SCALE_METRIC"] == metric
    model = torch.nn.Sequential(torch.nn.Linear(32, 32))
    apply_qat(
        model,
        QATConfig(
            enable=True,
            mode="mxfp_w4a8",
            group_size=32,
            quant_backend="torch",
            mxfp4_scale_alg="fouroversix",
            mxfp4_scale_metric=metric,
        ),
    )
    assert isinstance(model[0], MXFPQATLinear)
    assert model[0].qat_config.mxfp4_scale_metric == metric
    assert json.loads(env["VLLM_ASCEND_QAT_MXFP8_FAKE_QUANT_TARGETS"]) == ["fprop"]


@pytest.mark.parametrize("metric", ["mse", "mae"])
def test_full_grouped_matmul_uses_master_backward_axes_and_handles_empty_expert(monkeypatch, metric):
    from verl.utils.qat.mxfp_moe import mxfp_grouped_matmul

    def cpu_gmm(x, weight, groups, group_list_type, *, split_item=2, group_type=0):
        sizes = groups.tolist()
        if group_list_type == 0:
            sizes = [size - (sizes[i - 1] if i else 0) for i, size in enumerate(sizes)]
        offset, outputs = 0, []
        for expert, size in enumerate(sizes):
            if split_item == 2:
                outputs.append(x[offset : offset + size] @ weight[expert])
            else:
                outputs.append(x[:, offset : offset + size] @ weight[offset : offset + size])
            offset += size
        return torch.cat(outputs) if split_item == 2 else torch.stack(outputs)

    monkeypatch.setattr("verl.utils.qat.mxfp_moe._call_grouped_matmul", cpu_gmm)
    torch.manual_seed(46)
    config = _config(metric, fake_quant_targets=("fprop", "dgrad", "wgrad"))
    x = torch.randn(5, 32, requires_grad=True)
    master = torch.randn(3, 32, 64, requires_grad=True)
    grad = torch.randn(5, 64)
    output = mxfp_grouped_matmul(x, master, torch.tensor([2, 0, 3]), config, name="c01-test")
    output.backward(grad)
    expected_output, expected_dx, expected_dw = [], [], []
    offset = 0
    for expert, size in enumerate([2, 0, 3]):
        source, derivative = x.detach()[offset : offset + size], grad[offset : offset + size]
        weight = master.detach()[expert]
        weight_f = fake_quantize(weight.T, "mxfp4", mxfp4_scale_alg="fouroversix", mxfp4_scale_metric=metric).T
        weight_d = fake_quantize(weight, "mxfp4", mxfp4_scale_alg="fouroversix", mxfp4_scale_metric=metric)
        if size:
            expected_output.append(fake_quantize(source, "mxfp8") @ weight_f)
            expected_dx.append(fake_quantize(derivative, "mxfp8") @ weight_d.T)
            source_t = torch.nn.functional.pad(source.T, (0, 32 - size))
            derivative_t = torch.nn.functional.pad(derivative.T, (0, 32 - size))
            expected_dw.append(fake_quantize(source_t, "mxfp8") @ fake_quantize(derivative_t, "mxfp8").T)
        else:
            expected_dw.append(torch.zeros_like(weight))
        offset += size
    torch.testing.assert_close(output, torch.cat(expected_output))
    torch.testing.assert_close(x.grad, torch.cat(expected_dx))
    torch.testing.assert_close(master.grad, torch.stack(expected_dw), rtol=1e-5, atol=1e-6)
