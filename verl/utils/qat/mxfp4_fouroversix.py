# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# SPDX-License-Identifier: Apache-2.0

"""Framework-independent FP32 reference for Ascend MXFP4 FourOverSix.

Mirrored in verl and vllm-ascend; changes must preserve cross-repository golden
parity. Exponent rounding follows Ascend/msmodelslim commit
f24cdfe0695de7165a102fd5f6ecb7753cbc0ade, fouroversix.py.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

ALGORITHM_VERSION = "ascend-fouroversix-fp32-v1"
BLOCK_SIZE = 32
EXPONENT_BIAS = 127
MIN_EXPONENT = -127
MAX_EXPONENT = 127
EXPONENT_TIE_EPSILON = 1e-6
FP4_MAX = 6.0
FP4_MANTISSA_SCALE = 2.0


class ScaleCandidate(NamedTuple):
    """E2M1 values and unbiased exponents for the same FP32 input blocks."""

    payload: torch.Tensor
    exponent: torch.Tensor


class ScaleCandidates(NamedTuple):
    values: torch.Tensor
    six: ScaleCandidate
    four: ScaleCandidate


class CandidateScores(NamedTuple):
    six: torch.Tensor
    four: torch.Tensor


def normalize_mxfp4_scale_metric(metric: str) -> str:
    metric = str(metric).strip().lower()
    if metric not in {"mse", "mae"}:
        raise ValueError(f"Unsupported MXFP4 scale metric {metric!r}; expected mse or mae")
    return metric


def validate_fouroversix_options(quant_backend: str, rounding_mode: str) -> None:
    if str(quant_backend).lower() != "torch" or str(rounding_mode).lower() != "rint":
        raise ValueError("MXFP4 FourOverSix requires quant_backend='torch' and rounding_mode='rint'")


def _require_finite(condition: torch.Tensor, message: str) -> None:
    # One device reduction/assert, never per-block item() or a host boolean.
    # Accelerator deployments must validate _assert_async support before use.
    torch._assert_async(condition.all(), message)


def nearest_e8m0_exponent(scale: torch.Tensor) -> torch.Tensor:
    """Round log2(scale) to nearest, with the upstream odd-exponent tie rule.

    Caller supplies positive finite FP32 scales. The gt/lt/tie/fallback order
    intentionally matches the upstream implementation at epsilon boundaries.
    """
    log_scale = torch.log2(scale)
    lower = torch.floor(log_scale)
    fraction = log_scale - lower
    upper = lower + 1
    tie = torch.where(lower.remainder(2) == 0, upper, lower)
    return torch.where(
        fraction > 0.5 + EXPONENT_TIE_EPSILON,
        upper,
        torch.where(
            fraction < 0.5 - EXPONENT_TIE_EPSILON,
            lower,
            torch.where((fraction - 0.5).abs() <= EXPONENT_TIE_EPSILON, tie, lower),
        ),
    )


def _candidate(values: torch.Tensor, amax: torch.Tensor, target: float) -> ScaleCandidate:
    # Only actual zero blocks get scale 1. A nonzero scale that underflows on
    # division must be rejected, not silently mistaken for a zero block.
    scale = torch.where(amax == 0, torch.ones_like(amax), amax / target)
    exponent = nearest_e8m0_exponent(scale)
    normalized = values / torch.exp2(exponent).unsqueeze(-1)
    magnitude = normalized.abs()
    private_exp = torch.floor(torch.log2(magnitude + (magnitude == 0).float())).clamp(min=0)
    private_scale = torch.exp2(private_exp)
    scaled = normalized / private_scale * FP4_MANTISSA_SCALE
    payload = torch.sign(scaled) * torch.round(scaled.abs())
    payload = (payload / FP4_MANTISSA_SCALE * private_scale).clamp(-FP4_MAX, FP4_MAX)
    return ScaleCandidate(payload, exponent)


def build_fouroversix_candidates(blocks: torch.Tensor) -> ScaleCandidates:
    """Build both candidates once, without padding.

    Input is floating point with shape [..., 32]. All arithmetic and returned
    tensors are FP32 on the input device. Non-finite/out-of-range data fails.
    Empty collections of complete blocks are supported.
    """
    if blocks.ndim < 1 or blocks.shape[-1] != BLOCK_SIZE or not blocks.is_floating_point():
        raise ValueError("FourOverSix expects floating-point blocks with last dimension 32")
    values = blocks.detach().float()
    amax = values.abs().amax(dim=-1)
    six = _candidate(values, amax, 6.0)
    four = _candidate(values, amax, 4.0)
    valid = torch.isfinite(values).all(dim=-1)
    for candidate in (six, four):
        # Non-finite and underflowed nonzero scales also yield invalid exponents.
        valid = valid & (candidate.exponent >= MIN_EXPONENT) & (candidate.exponent <= MAX_EXPONENT)
    _require_finite(valid, "FourOverSix requires finite input and candidate exponents in E8M0 [-127, 127]")
    return ScaleCandidates(values, six, four)


def score_fouroversix_candidates(candidates: ScaleCandidates, metric: str) -> CandidateScores:
    """Score both actual reconstructions in the original FP32 value domain."""
    metric = normalize_mxfp4_scale_metric(metric)
    scores = []
    valid = torch.ones_like(candidates.six.exponent, dtype=torch.bool)
    for candidate in (candidates.six, candidates.four):
        restored = candidate.payload * torch.exp2(candidate.exponent).unsqueeze(-1)
        error = candidates.values - restored
        score = error.square().mean(dim=-1) if metric == "mse" else error.abs().mean(dim=-1)
        valid = valid & torch.isfinite(restored).all(dim=-1) & torch.isfinite(error).all(dim=-1) & torch.isfinite(score)
        scores.append(score)
    _require_finite(valid, "FourOverSix reconstruction or score is not finite")
    return CandidateScores(*scores)


def select_fouroversix_candidate(
    candidates: ScaleCandidates, scores: CandidateScores
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 E2M1 payload and biased E8M0 scale; exact ties select /6."""
    choose_six = scores.six <= scores.four
    payload = torch.where(choose_six.unsqueeze(-1), candidates.six.payload, candidates.four.payload)
    exponent = torch.where(choose_six, candidates.six.exponent, candidates.four.exponent)
    return payload, exponent + EXPONENT_BIAS


def quantize_fouroversix(blocks: torch.Tensor, metric: str = "mse") -> tuple[torch.Tensor, torch.Tensor]:
    """Production path: two candidates, only the requested score, no diagnostics."""
    metric = normalize_mxfp4_scale_metric(metric)
    candidates = build_fouroversix_candidates(blocks)
    return select_fouroversix_candidate(candidates, score_fouroversix_candidates(candidates, metric))
