# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""Measure production QDQ latency per arm; not native FP4 GEMM acceleration."""

import argparse
import statistics
import time
from pathlib import Path

import torch

from examples.mxfp4_fouroversix.common import ARMS, resolve_device, runtime_manifest, synchronize, write_json
from verl.utils.qat.mxfp_quant import fake_quantize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--columns", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.rows, args.columns, args.repeats) <= 0 or args.columns % 32 or args.warmup < 0:
        parser.error("Positive shapes/repeats, complete K blocks and nonnegative warmup required")
    device = resolve_device(args.device)
    torch.manual_seed(46)
    values = torch.randn(args.rows, args.columns).to(device=device, dtype=getattr(torch, args.dtype))
    report = runtime_manifest(vars(args), device)
    report["cpu_threads"] = torch.get_num_threads()
    report["measurements"] = {}
    for arm in ARMS:

        def qdq(arm=arm):
            return fake_quantize(
                values,
                "mxfp4",
                quant_backend="torch",
                rounding_mode="rint",
                mxfp4_scale_alg="standard" if arm == "standard" else "fouroversix",
                mxfp4_scale_metric="mse" if arm == "standard" else arm,
            )

        for _ in range(args.warmup):
            qdq()
        synchronize(device)
        module = getattr(torch, device.type, None)
        if device.type != "cpu":
            module.reset_peak_memory_stats(device)
        timings = []
        for _ in range(args.repeats):
            synchronize(device)
            start = time.perf_counter()
            result = qdq()
            synchronize(device)
            timings.append(time.perf_counter() - start)
            del result
        report["measurements"][arm] = {
            "median_seconds": statistics.median(timings),
            "samples_seconds": timings,
            "peak_allocated_bytes": module.max_memory_allocated(device) if device.type != "cpu" else None,
            "scope": "production fake QDQ including numeric guards; excludes GEMM",
        }
    write_json(args.output, report)


if __name__ == "__main__":
    main()
