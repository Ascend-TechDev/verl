# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""Cross-repository parity, run after isolating only the rollout logger."""

import hashlib
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import vllm_ascend.quantization.mxfp8_fake_quant as rollout

import verl.utils.qat.mxfp4_fouroversix as actor_core
from verl.utils.qat.mxfp_linear import MXFPQATConfig
from verl.utils.qat.mxfp_moe import _transform_weight
from verl.utils.qat.mxfp_quant import dequantize_mxfp4, quantize_mxfp4
from verl.utils.qat.vllm_ascend import mxfp_qat_config_to_vllm_ascend_env


@pytest.fixture
def restore_runtime():
    saved = {name: value for name, value in vars(rollout).items() if name.startswith("_RUNTIME_")}
    yield
    for name, value in saved.items():
        setattr(rollout, name, value)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "algorithm,metric",
    [
        ("standard", "mse"),
        ("tfs", "mae"),
        ("cx", "mse"),
        ("fouroversix", "mse"),
        ("fouroversix", "mae"),
    ],
)
def test_payload_scale_and_qdq_are_exact_across_repositories(dtype, algorithm, metric):
    values = torch.randn(96, 32, generator=torch.Generator().manual_seed(46)).T.to(dtype)
    left = quantize_mxfp4(values, scale_alg=algorithm, scale_metric=metric)
    right = rollout.quantize_mxfp4_tensor(values, scale_alg=algorithm, scale_metric=metric)
    for a, b in zip(left, right, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(
        dequantize_mxfp4(*left, dtype, scale_alg=algorithm),
        rollout.dequantize_mxfp4_tensor(*right, dtype, scale_alg=algorithm),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("metric", ["mse", "mae"])
def test_real_bridge_env_runtime_and_canonical_moe_values_agree(metric, restore_runtime):
    config = {
        "mode": "mxfp_w4a8",
        "group_size": 32,
        "quant_backend": "torch",
        "rounding_mode": "rint",
        "mxfp4_scale_alg": "fouroversix",
        "mxfp4_scale_metric": metric,
        "fake_quant_targets": ["Fprop"],
        "experts": {"enable": True},
    }
    with patch.dict(os.environ, mxfp_qat_config_to_vllm_ascend_env(config)):
        snapshot = rollout.initialize_mxfp8_fake_quant_config()
        assert snapshot.mxfp4_scale_metric == metric
        weight = torch.randn(3, 32, 64, generator=torch.Generator().manual_seed(46)).bfloat16()
        actor_config = MXFPQATConfig(**{key: value for key, value in config.items() if key != "experts"})
        actor_result = _transform_weight(weight, actor_config, "fprop", "mxfp4", reduction_dim=1)
        rollout_result = rollout.fake_quant_mxfp8_transposed_moe_weight(weight)
        torch.testing.assert_close(actor_result, rollout_result, rtol=0, atol=0)


def test_mirrored_core_and_golden_fixture_hashes_are_identical():
    rollout_root = Path(rollout.__file__).resolve().parents[2]
    actor_root = Path(actor_core.__file__).resolve().parents[3]
    pairs = [
        (Path(actor_core.__file__), rollout_root / "vllm_ascend/quantization/mxfp4_fouroversix.py"),
        (
            actor_root / "tests/utils/fixtures/mxfp4_fouroversix_v1.json",
            rollout_root / "tests/ut/quantization/fixtures/mxfp4_fouroversix_v1.json",
        ),
    ]
    for left, right in pairs:
        assert hashlib.sha256(left.read_bytes()).digest() == hashlib.sha256(right.read_bytes()).digest()
