# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""Run rollout formula/cache UTs on CPU without importing the NPU engine.

Only the framework logger and eager plugin entry point are isolated. Quantizers,
environment parsing, rotation and cache functions are the actual source modules.
This is not a worker/NPU integration test.
"""

import argparse
import importlib.util
import logging
import sys
import types
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.rollout_root.resolve()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import verl.utils.qat.mxfp_quant  # noqa: F401 -- load actor before isolating the rollout logger

    package = types.ModuleType("vllm_ascend")
    package.__path__ = [str(root / "vllm_ascend")]
    package.__spec__ = importlib.util.spec_from_loader("vllm_ascend", loader=None, is_package=True)
    sys.modules["vllm_ascend"] = package
    vllm = types.ModuleType("vllm")
    vllm.__path__ = []
    vllm.__spec__ = importlib.util.spec_from_loader("vllm", loader=None, is_package=True)
    logger_module = types.ModuleType("vllm.logger")
    logger_module.logger = logging.getLogger("vllm")
    sys.modules["vllm"] = vllm
    sys.modules["vllm.logger"] = logger_module
    import pytest

    tests = root / "tests/ut/quantization"
    return pytest.main(
        [
            "--confcutdir=" + str(tests),
            "-q",
            str(tests / "test_mxfp8_fake_quant.py"),
            str(tests / "test_mxfp4_fouroversix.py"),
            str(Path(__file__).with_name("cpu_parity_checks.py")),
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
