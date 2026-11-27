# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""Numerical contract tests independent of either training framework."""

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import torch

CORE_PATH = Path(__file__).resolve().parents[2] / "verl/utils/qat/mxfp4_fouroversix.py"
spec = importlib.util.spec_from_file_location("fouroversix_contract_" + CORE_PATH.parent.parent.name, CORE_PATH)
core = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = core
spec.loader.exec_module(core)
GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "mxfp4_fouroversix_v1.json").read_text())


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda case: case["name"])
def test_independent_golden_candidates_scores_and_selection(case):
    blocks = torch.tensor([case["values"]], dtype=torch.float32)
    candidates = core.build_fouroversix_candidates(blocks)
    for name in ("six", "four"):
        candidate = getattr(candidates, name)
        assert candidate.exponent.item() == case[name]["exponent"]
        torch.testing.assert_close(
            candidate.payload, torch.tensor([case[name]["payload"]], dtype=torch.float32), rtol=0, atol=0
        )
    for metric in ("mse", "mae"):
        scores = core.score_fouroversix_candidates(candidates, metric)
        assert scores.six.item() == case["six"][metric]
        assert scores.four.item() == case["four"][metric]
        payload, scale = core.select_fouroversix_candidate(candidates, scores)
        chosen = case["six"] if case["choose_six_" + metric] else case["four"]
        assert scale.item() == chosen["exponent"] + 127
        torch.testing.assert_close(payload, torch.tensor([chosen["payload"]], dtype=torch.float32), rtol=0, atol=0)


@pytest.mark.parametrize("exponent", [-4, -3, -2, -1, 0, 1, 2, 3])
def test_exponent_midpoint_uses_odd_exponent_not_torch_round(exponent):
    scale = torch.tensor([2 ** (exponent + 0.5)], dtype=torch.float32)
    expected = exponent + 1 if exponent % 2 == 0 else exponent
    assert core.nearest_e8m0_exponent(scale).item() == expected


@pytest.mark.parametrize("offset,expected", [(-4e-6, 0), (0, 1), (4e-6, 1)])
def test_exponent_epsilon_neighbors(offset, expected):
    scale = torch.exp2(torch.tensor([0.5 + offset]))
    assert core.nearest_e8m0_exponent(scale).item() == expected


def test_metric_names_are_strict_and_normalized():
    assert core.normalize_mxfp4_scale_metric(" MAE ") == "mae"
    with pytest.raises(ValueError, match="metric"):
        core.normalize_mxfp4_scale_metric("rmse")
    with pytest.raises(ValueError, match="rint"):
        core.validate_fouroversix_options("torch", "random")


def test_scalar_fp64_grid_oracle_for_signed_random_candidates():
    generator = torch.Generator().manual_seed(20261127)
    blocks = torch.randn(64, 32, generator=generator)
    candidates = core.build_fouroversix_candidates(blocks)
    levels = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    for row, values in enumerate(blocks.tolist()):
        amax = max(map(abs, values))
        for target, candidate in [(6, candidates.six), (4, candidates.four)]:
            z = math.log2(amax / target)
            lower = math.floor(z)
            fraction = z - lower
            exponent = lower + (fraction > 0.5)
            # This random set is away from the special exponent tie boundary.
            assert abs(fraction - 0.5) > 1e-5
            assert candidate.exponent[row].item() == exponent
            expected = []
            for value in values:
                normalized = abs(value) / 2**exponent
                index = min(range(8), key=lambda i: (abs(normalized - levels[i]), i % 2))
                expected.append(math.copysign(levels[index], value))
            torch.testing.assert_close(candidate.payload[row], torch.tensor(expected), rtol=0, atol=0)


def test_metric_objective_invariants_and_chunk_independence():
    blocks = torch.randn(129, 32, generator=torch.Generator().manual_seed(46))
    candidates = core.build_fouroversix_candidates(blocks)
    mse = core.score_fouroversix_candidates(candidates, "mse")
    mae = core.score_fouroversix_candidates(candidates, "mae")
    choose_mse = mse.six <= mse.four
    choose_mae = mae.six <= mae.four
    assert (torch.where(choose_mse, mse.six, mse.four) <= torch.where(choose_mae, mse.six, mse.four)).all()
    assert (torch.where(choose_mae, mae.six, mae.four) <= torch.where(choose_mse, mae.six, mae.four)).all()
    for metric in ("mse", "mae"):
        payload, scale = core.quantize_fouroversix(blocks, metric)
        chunks = [core.quantize_fouroversix(chunk, metric) for chunk in blocks.split(17)]
        torch.testing.assert_close(payload, torch.cat([x[0] for x in chunks]), rtol=0, atol=0)
        torch.testing.assert_close(scale, torch.cat([x[1] for x in chunks]), rtol=0, atol=0)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), 2**-149])
def test_nonfinite_or_out_of_range_input_fails(value):
    with pytest.raises(RuntimeError, match="FourOverSix"):
        core.quantize_fouroversix(torch.full((1, 32), value))


def test_score_overflow_is_rejected():
    with pytest.raises(RuntimeError, match="score"):
        core.quantize_fouroversix(torch.full((1, 32), 1e30), "mse")


def test_empty_blocks_bf16_noncontiguous_and_invalid_shapes():
    payload, scale = core.quantize_fouroversix(torch.empty(0, 2, 32))
    assert payload.shape == (0, 2, 32) and scale.shape == (0, 2)
    blocks = torch.randn(32, 64).T.to(torch.bfloat16)
    assert not blocks.is_contiguous()
    payload, scale = core.quantize_fouroversix(blocks, "mae")
    assert payload.shape == blocks.shape and scale.shape == (64,)
    assert payload.dtype == scale.dtype == torch.float32
    for bad in (torch.ones(1, 31), torch.ones(1, 32, dtype=torch.int32)):
        with pytest.raises(ValueError):
            core.quantize_fouroversix(bad)


def test_torch_compile_fullgraph_eager_preserves_values_and_guards():
    original_grad_mode = torch.is_grad_enabled()
    blocks = torch.randn(2, 32)
    compiled = torch.compile(core.quantize_fouroversix, backend="eager", fullgraph=True)
    expected = core.quantize_fouroversix(blocks, "mae")
    actual = compiled(blocks, "mae")
    for left, right in zip(actual, expected, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="FourOverSix"):
        compiled(torch.full_like(blocks, float("nan")), "mae")
    assert torch.is_grad_enabled() == original_grad_mode


def test_candidates_detach_input_without_changing_global_grad_mode():
    blocks = torch.randn(2, 32, requires_grad=True)
    original_grad_mode = torch.is_grad_enabled()
    candidates = core.build_fouroversix_candidates(blocks)
    assert not candidates.values.requires_grad and not candidates.six.payload.requires_grad
    assert torch.is_grad_enabled() == original_grad_mode
