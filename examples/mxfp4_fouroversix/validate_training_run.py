# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""Validate the resolved paired training config and frozen data before Ray starts."""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
from pathlib import Path

from omegaconf import OmegaConf

from examples.mxfp4_fouroversix.common import sha256_file, write_json
from verl.utils.qat.vllm_ascend import validate_fouroversix_actor_rollout


def validate_data_files(config, manifest):
    for field, artifact in (
        ("train_files", "train_excluding_held_out.parquet"),
        ("val_files", "held_out.parquet"),
    ):
        value = config.data[field]
        if not isinstance(value, str):
            if len(value) != 1:
                raise ValueError("This paired experiment requires one frozen parquet per split")
            value = value[0]
        path = Path(value)
        expected = manifest["parquet_files"][artifact]
        if sha256_file(path) != expected:
            raise ValueError(f"{field} does not match the frozen data manifest")
    if set(manifest["calibration_ids"]) & set(manifest["held_out_ids"]):
        raise ValueError("Calibration and held-out prompts overlap")


def source_state(module, root):
    source = Path(importlib.util.find_spec(module).origin).resolve()
    if not source.is_relative_to(root.resolve()):
        raise ValueError(f"Wrong checkout imported: {module}: {source}")

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    branch = git("branch", "--show-current")
    if branch != "feat/mxfp4-fouroversix":
        raise ValueError(f"Wrong feature branch for {module}: {branch}")
    return {
        "sha": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
        "branch": branch,
        "source": str(source),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--verl-root", type=Path, required=True)
    parser.add_argument("--rollout-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = OmegaConf.load(args.config)
    validate_fouroversix_actor_rollout(config.actor_rollout_ref.actor.fsdp_config.qat, config.actor_rollout_ref.rollout)
    manifest = json.loads(args.data_manifest.read_text())
    validate_data_files(config, manifest)
    if config.trainer.resume_mode != "disable":
        raise ValueError("A new paired experiment must start with resume disabled")
    write_json(
        args.output,
        {
            "verl": source_state("verl", args.verl_root),
            "vllm_ascend": source_state("vllm_ascend", args.rollout_root),
            "data_manifest_sha256": sha256_file(args.data_manifest),
            "resolved_config_sha256": sha256_file(args.config),
        },
    )


if __name__ == "__main__":
    main()
