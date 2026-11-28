# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""E1: stream a safetensors checkpoint and compare frozen-weight quantization."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open

from examples.mxfp4_fouroversix.common import (
    ARMS,
    ErrorTotals,
    compare_blocks,
    quantize_matrix,
    resolve_device,
    runtime_manifest,
    sha256_file,
    synchronize,
    write_json,
)


def checkpoint_files(checkpoint: Path):
    if checkpoint.is_file():
        if checkpoint.suffix != ".safetensors":
            raise ValueError("Only safetensors checkpoints are accepted")
        return [checkpoint]
    index = checkpoint / "model.safetensors.index.json"
    if index.exists():
        data = json.loads(index.read_text())
        return [checkpoint / name for name in sorted(set(data["weight_map"].values()))]
    files = sorted(checkpoint.glob("*.safetensors"))
    if not files:
        raise ValueError(f"No safetensors files in {checkpoint}")
    return files


def iter_matrices(files, include, exclude, targets, expert_layout, coverage):
    seen = set()
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as checkpoint:
            for name in sorted(checkpoint.keys()):
                if name in seen:
                    raise ValueError(f"Duplicate checkpoint tensor: {name}")
                seen.add(name)
                tensor_slice = checkpoint.get_slice(name)
                shape = tensor_slice.get_shape()
                selected = (
                    name in targets
                    if targets is not None
                    else (len(shape) >= 2 and include.search(name) and not exclude.search(name))
                )
                if not selected:
                    coverage.append({"tensor": name, "shape": shape, "status": "excluded"})
                    continue
                if len(shape) == 2:
                    coverage.append({"tensor": name, "shape": shape, "status": "selected", "layout": "NK"})
                    yield name, None, checkpoint.get_tensor(name)
                elif len(shape) == 3 and expert_layout:
                    coverage.append({"tensor": name, "shape": shape, "status": "selected", "layout": expert_layout})
                    for expert in range(shape[0]):
                        matrix = tensor_slice[expert]
                        yield name, expert, matrix if expert_layout == "ENK" else matrix.T
                else:
                    coverage.append({"tensor": name, "shape": shape, "status": "unsupported_shape_or_layout"})
    if targets is not None and targets - seen:
        raise ValueError(f"Targets missing from checkpoint: {sorted(targets - seen)}")


@torch.no_grad()
def scan_matrix(matrix, chunk_blocks, device):
    if not matrix.is_floating_point() or matrix.shape[-1] % 32:
        raise ValueError("Expected floating-point weights and a complete block32 reduction axis")
    blocks = matrix.detach().cpu().float().reshape(-1, 32)
    totals = {arm: ErrorTotals() for arm in ARMS}
    diagnostics = Counter()
    exponent_deltas = {arm: Counter() for arm in ("mse", "mae")}
    elapsed = 0.0
    for start in range(0, len(blocks), chunk_blocks):
        chunk = blocks[start : start + chunk_blocks].to(device)
        synchronize(device)
        before = time.perf_counter()
        candidates, scores, outputs, baseline_scale = compare_blocks(chunk)
        synchronize(device)
        elapsed += time.perf_counter() - before
        for arm in ARMS:
            totals[arm].update(chunk, outputs[arm])
        choose_mse = scores["mse"].six <= scores["mse"].four
        choose_mae = scores["mae"].six <= scores["mae"].four
        same = candidates.six.exponent == candidates.four.exponent
        counters = (
            torch.stack(
                [
                    same.sum(),
                    (choose_mse != choose_mae).sum(),
                    (scores["mse"].six == scores["mse"].four).sum(),
                    (scores["mae"].six == scores["mae"].four).sum(),
                    (~choose_mse).sum(),
                    (~choose_mae).sum(),
                ]
            )
            .cpu()
            .tolist()
        )
        diagnostics.update(
            dict(
                zip(
                    ("collapsed", "decision_disagreement", "mse_ties", "mae_ties", "mse_four", "mae_four"),
                    counters,
                    strict=True,
                )
            )
        )
        diagnostics["blocks"] += len(chunk)
        for arm, choose in [("mse", choose_mse), ("mae", choose_mae)]:
            exponent = torch.where(choose, candidates.six.exponent, candidates.four.exponent)
            delta = (exponent - (baseline_scale - 127)).int().cpu().tolist()
            exponent_deltas[arm].update(delta)
    return {
        "metrics": {arm: value.report() for arm, value in totals.items()},
        "diagnostics": dict(diagnostics),
        "exponent_delta_counts": {arm: dict(sorted(value.items())) for arm, value in exponent_deltas.items()},
        "joint_comparison_seconds": elapsed,
    }


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--chunk-blocks", type=int, default=32768)
    parser.add_argument("--targets", type=Path, help="JSON array of exact checkpoint tensor names")
    parser.add_argument("--include", default=".*")
    parser.add_argument("--exclude", default=r"(?:embed_tokens|lm_head|(?:^|\.)mlp\.gate(?:\.|$))")
    parser.add_argument("--expert-layout", choices=["ENK", "EKN"], help="Required for selected rank-3 expert tensors")
    parser.add_argument("--axes", nargs="+", choices=["fprop", "dgrad_master"], default=["fprop", "dgrad_master"])
    parser.add_argument(
        "--sequential-dgrad", action="store_true", help="Historical Dense double-QDQ diagnostic, not current training"
    )
    parser.add_argument("--hash-weights", action="store_true")
    parser.add_argument("--allow-unsupported", action="store_true")
    args = parser.parse_args()
    if args.chunk_blocks <= 0:
        parser.error("--chunk-blocks must be positive")
    return args


def main():
    args = parse_arguments()
    args.output.mkdir(parents=True, exist_ok=False)
    device = resolve_device(args.device)
    files = checkpoint_files(args.checkpoint)
    manifest = runtime_manifest(vars(args), device)
    manifest["target_policy"] = (
        "explicit" if args.targets else "shape/regex exploratory; verify against runtime targets"
    )
    manifest["checkpoint_files"] = [
        {
            "path": str(path.resolve()),
            "size": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
            **({"sha256": sha256_file(path)} if args.hash_weights else {}),
        }
        for path in files
    ]
    write_json(args.output / "manifest.json", manifest)
    targets = set(json.loads(args.targets.read_text())) if args.targets else None
    coverage = []
    failures = []
    completed = 0
    with (args.output / "weight_metrics.jsonl").open("w", encoding="utf-8") as stream:
        for name, expert, matrix in iter_matrices(
            files, re.compile(args.include), re.compile(args.exclude), targets, args.expert_layout, coverage
        ):
            if not matrix.is_floating_point() or not torch.isfinite(matrix).all():
                write_json(
                    args.output / "fatal.json", {"tensor": name, "expert": expert, "error": "invalid master weights"}
                )
                raise SystemExit("Invalid master weights; this checkpoint cannot be compared")
            for axis in dict.fromkeys(args.axes):
                source = matrix if axis == "fprop" else matrix.T
                identity = {"tensor": name, "expert": expert, "axis": axis, "shape": list(matrix.shape)}
                try:
                    result = scan_matrix(source, args.chunk_blocks, device)
                except (RuntimeError, ValueError) as exc:
                    failures.append(identity | {"error": str(exc)})
                    continue
                stream.write(json.dumps(identity | result, allow_nan=False) + "\n")
                stream.flush()
                completed += 1
            if args.sequential_dgrad and expert is None:
                for arm in ARMS:
                    identity = {"tensor": name, "expert": None, "axis": "dense_sequential_dgrad", "arm": arm}
                    try:
                        fprop = quantize_matrix(matrix, arm, args.chunk_blocks, device)
                        dgrad = quantize_matrix(fprop.T, arm, args.chunk_blocks, device)
                        incremental, total = ErrorTotals(), ErrorTotals()
                        incremental.update(fprop.T, dgrad)
                        total.update(matrix.T, dgrad)
                    except (RuntimeError, ValueError) as exc:
                        failures.append(identity | {"error": str(exc)})
                        continue
                    stream.write(
                        json.dumps(
                            identity
                            | {
                                "incremental_metrics": incremental.report(),
                                "master_metrics": total.report(),
                                "input_policy": "arm-specific fprop QDQ; do not apply common-input optimum invariant",
                            },
                            allow_nan=False,
                        )
                        + "\n"
                    )
    failures.extend(row for row in coverage if row["status"].startswith("unsupported"))
    write_json(
        args.output / "coverage.json", {"tensors": coverage, "completed_axis_entries": completed, "failures": failures}
    )
    if not completed or (failures and not args.allow_unsupported):
        raise SystemExit("Incomplete E1 coverage; inspect coverage.json before using results")


if __name__ == "__main__":
    main()
