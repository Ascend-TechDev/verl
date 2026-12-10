# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""Aggregate raw numerators, retain module tails and bootstrap paired prompts."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from examples.mxfp4_fouroversix.common import ARMS, ErrorTotals, read_jsonl, write_json


def totals_from_report(report):
    return ErrorTotals(
        **{field: report[field] for field in ("count", "sse", "absolute_sum", "reference_energy", "max_absolute")}
    )


def paired_bootstrap(prompts, repetitions, seed):
    pairs = []
    for arms in prompts.values():
        if set(arms) != set(ARMS):
            raise ValueError("Every prompt must contain paired results for all three arms")
        energies = [arms[arm].reference_energy for arm in ARMS]
        if max(energies) != min(energies):
            raise ValueError("Paired prompts must use identical reference energy")
        pairs.append((arms["mse"].sse, arms["mae"].sse, energies[0]))
    if not pairs or sum(row[2] for row in pairs) == 0:
        return {"status": "no_nonzero_reference_energy"}
    values = np.asarray(pairs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(repetitions):
        sample = values[rng.integers(0, len(values), size=len(values))].sum(axis=0)
        if sample[2]:
            differences.append((sample[0] - sample[1]) / sample[2])
    if not differences:
        return {"status": "no_nonzero_resamples"}
    actual = values.sum(axis=0)
    return {
        "definition": "NMSE(MSE-selected) - NMSE(MAE-selected); negative favors MSE",
        "unit": "prompt",
        "prompts": len(values),
        "repetitions": repetitions,
        "seed": seed,
        "difference": float((actual[0] - actual[1]) / actual[2]),
        "ci95": np.quantile(differences, [0.025, 0.975]).tolist(),
    }


def summarize(paths, axis, repetitions, seed):
    overall = {arm: ErrorTotals() for arm in ARMS}
    modules = defaultdict(lambda: {arm: ErrorTotals() for arm in ARMS})
    prompts = defaultdict(lambda: {arm: ErrorTotals() for arm in ARMS})
    seen = set()
    entries = 0
    for path in paths:
        for row in read_jsonl(path):
            if row.get("axis") != axis or "metrics" not in row:
                continue
            module = row.get("module", row.get("tensor"))
            key = (row.get("sample_id"), module, row.get("expert"), axis)
            if key in seen:
                raise ValueError(f"Duplicate logical record/shard: {key}")
            seen.add(key)
            entries += 1
            module_key = f"{module}:expert={row.get('expert')}"
            for arm in ARMS:
                value = totals_from_report(row["metrics"][arm])
                overall[arm].merge(value)
                modules[module_key][arm].merge(value)
                if "sample_id" in row:
                    prompts[row["sample_id"]][arm].merge(value)
    if not entries:
        raise ValueError("No matching complete records")
    return {
        "schema_version": 1,
        "axis": axis,
        "entries": entries,
        "overall": {arm: value.report() for arm, value in overall.items()},
        "modules": {name: {arm: value.report() for arm, value in arms.items()} for name, arms in modules.items()},
        "paired_output_nmse_bootstrap": paired_bootstrap(prompts, repetitions, seed) if prompts else None,
        "selection_note": "Do not select MSE solely by its own weight MSE; use E2/E3 and module tails",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--axis", default="fprop", choices=["fprop", "dgrad_master"])
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    write_json(args.output, summarize(args.inputs, args.axis, args.bootstrap, args.seed))


if __name__ == "__main__":
    main()
