# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""Shared experiment contracts; numerical policy stays in the QAT primitives."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

import verl.utils.qat.mxfp4_fouroversix as numerical_core
from verl.utils.qat.mxfp4_fouroversix import (
    ALGORITHM_VERSION,
    build_fouroversix_candidates,
    score_fouroversix_candidates,
    select_fouroversix_candidate,
)
from verl.utils.qat.mxfp_quant import dequantize_mxfp4, fake_quantize, quantize_mxfp4

ARMS = ("standard", "mse", "mae")


@dataclass
class ErrorTotals:
    count: int = 0
    sse: float = 0.0
    absolute_sum: float = 0.0
    reference_energy: float = 0.0
    max_absolute: float = 0.0

    def update(self, reference: torch.Tensor, actual: torch.Tensor) -> None:
        # Offline statistics use CPU FP64, outside measured QDQ/matmul intervals.
        reference = reference.detach().cpu().double()
        actual = actual.detach().cpu().double()
        if reference.shape != actual.shape or not torch.isfinite(actual).all() or not torch.isfinite(reference).all():
            raise ValueError("Error statistics require equal-shaped, finite tensors")
        self.update_error(reference, actual - reference)

    def update_error(self, reference: torch.Tensor, error: torch.Tensor) -> None:
        reference = reference.detach().cpu().double()
        error = error.detach().cpu().double()
        if reference.shape != error.shape or not torch.isfinite(error).all() or not torch.isfinite(reference).all():
            raise ValueError("Error statistics require equal-shaped, finite tensors")
        self.count += error.numel()
        self.sse += error.square().sum().item()
        self.absolute_sum += error.abs().sum().item()
        self.reference_energy += reference.square().sum().item()
        if error.numel():
            self.max_absolute = max(self.max_absolute, error.abs().max().item())

    def merge(self, other: ErrorTotals) -> None:
        self.count += other.count
        self.sse += other.sse
        self.absolute_sum += other.absolute_sum
        self.reference_energy += other.reference_energy
        self.max_absolute = max(self.max_absolute, other.max_absolute)

    def report(self) -> dict:
        return {
            **asdict(self),
            "mse": self.sse / self.count if self.count else None,
            "mae": self.absolute_sum / self.count if self.count else None,
            "nmse": self.sse / self.reference_energy if self.reference_energy else None,
            "relative_l2": math.sqrt(self.sse / self.reference_energy) if self.reference_energy else None,
        }


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=json_default) + "\n", encoding="utf-8")


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_number}: expected a JSON object")
                yield row


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(8 << 20), b""):
            digest.update(data)
    return digest.hexdigest()


def runtime_manifest(arguments: dict, device: torch.device) -> dict:
    root = Path(__file__).resolve().parents[2]

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    return {
        "schema_version": 1,
        "algorithm_version": ALGORITHM_VERSION,
        "arguments": arguments,
        "torch_version": torch.__version__,
        "device": str(device),
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "git_branch": git("branch", "--show-current"),
        "quantizer_module": str(Path(quantize_mxfp4.__code__.co_filename).resolve()),
        "statistics_dtype": "CPU FP64",
        "qdq_dtype": "FP32",
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "core_module": numerical_core.__file__,
        "core_sha256": sha256_file(Path(numerical_core.__file__)),
    }


def resolve_device(name: str) -> torch.device:
    if name.split(":")[0] == "npu":
        import torch_npu  # noqa: F401 -- registers the requested device backend
    return torch.device(name)


def synchronize(device: torch.device) -> None:
    if device.type != "cpu":
        getattr(torch, device.type).synchronize(device)


@torch.no_grad()
def compare_blocks(blocks: torch.Tensor):
    """Reuse two C01 candidates for both metrics; baseline uses its actual primitive."""
    candidates = build_fouroversix_candidates(blocks)
    payload, scale = quantize_mxfp4(blocks.reshape(-1, 32), scale_alg="standard")
    baseline = dequantize_mxfp4(payload, scale, torch.float32).reshape_as(blocks)
    outputs = {"standard": baseline}
    scores = {}
    for metric in ("mse", "mae"):
        scores[metric] = score_fouroversix_candidates(candidates, metric)
        payload, code = select_fouroversix_candidate(candidates, scores[metric])
        outputs[metric] = payload * torch.exp2(code - 127).unsqueeze(-1)
    return candidates, scores, outputs, scale.reshape(blocks.shape[:-1])


@torch.no_grad()
def quantize_matrix(matrix: torch.Tensor, arm: str, chunk_blocks: int, device: torch.device) -> torch.Tensor:
    if arm not in ARMS or matrix.ndim != 2 or matrix.shape[-1] % 32 or chunk_blocks <= 0:
        raise ValueError("Expected a supported arm, 2D matrix, complete block32 axis and positive chunk size")
    source = matrix.detach().cpu().float().reshape(-1, 32)
    output = torch.empty_like(source)
    for start in range(0, len(source), chunk_blocks):
        chunk = source[start : start + chunk_blocks].to(device)
        output[start : start + chunk_blocks] = fake_quantize(
            chunk,
            "mxfp4",
            quant_backend="torch",
            rounding_mode="rint",
            mxfp4_scale_alg="standard" if arm == "standard" else "fouroversix",
            mxfp4_scale_metric="mse" if arm == "standard" else arm,
        ).cpu()
    return output.reshape_as(matrix).to(matrix.dtype)
