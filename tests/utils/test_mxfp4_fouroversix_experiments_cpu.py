# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""Meaningful offline protocol and streaming integration checks with tiny fixtures."""

import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from examples.mxfp4_fouroversix.capture import LayerErrorCapture, live_metrics
from examples.mxfp4_fouroversix.common import ARMS, ErrorTotals
from examples.mxfp4_fouroversix.eval_teacher_forcing import distribution_metrics, evaluate_prompt, validate_sample
from examples.mxfp4_fouroversix.replay_layers import replay_record
from examples.mxfp4_fouroversix.scan_weights import scan_matrix
from examples.mxfp4_fouroversix.summarize import paired_bootstrap, summarize
from verl.utils.qat.mxfp_moe import observe_mxfp_moe_input
from verl.utils.qat.vllm_ascend import validate_fouroversix_actor_rollout

ROOT = Path(__file__).resolve().parents[2]


def _weight():
    return torch.tensor([1.5] * 25 + [7.5] * 7).repeat(32, 1)


def test_weight_scan_and_output_error_can_rank_metrics_differently():
    weight = _weight()
    scanned = scan_matrix(weight, 7, torch.device("cpu"))
    assert scanned["diagnostics"]["decision_disagreement"] == 32
    assert scanned["metrics"]["mse"]["mse"] < scanned["metrics"]["mae"]["mse"]
    primary, _ = live_metrics(torch.ones(2, 32), weight, 7, False)
    assert primary["mae"].sse < primary["mse"].sse
    assert primary["mse"].sse == 2 * 32 * 16**2
    assert primary["mae"].sse == 2 * 32 * 10.5**2


def test_saved_input_replay_matches_online_streaming_and_e_kn_layout(tmp_path):
    inputs, weight = torch.ones(3, 32), _weight()
    save_file({"input": inputs, "mask": torch.tensor([True, False, True])}, tmp_path / "input.safetensors")
    save_file({"w": weight.T[None].contiguous()}, tmp_path / "weights.safetensors")
    record = {
        "sample_id": "prompt",
        "module": "model.layers.0.mlp.up_proj",
        "expert": 0,
        "bundle": "input.safetensors",
        "input_key": "input",
        "mask_key": "mask",
        "weights": "weights.safetensors",
        "weight_key": "w",
        "weight_layout": "EKN",
        "input_is_a8": False,
    }
    actual = replay_record(record, tmp_path, torch.device("cpu"), 5, True)
    expected, runtime = live_metrics(inputs[[0, 2]], weight, 17, True)
    for arm in ARMS:
        assert actual["metrics"][arm] == expected[arm].report()
        assert actual["runtime_bf16_metrics"][arm] == runtime[arm].report()


def test_scan_cli_streams_checkpoint_and_reports_partial_coverage(tmp_path):
    checkpoint = tmp_path / "model.safetensors"
    save_file(
        {"layer.weight": _weight(), "embed_tokens.weight": torch.ones(9, 32), "partial.weight": torch.ones(32, 33)},
        checkpoint,
    )
    output = tmp_path / "scan"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.mxfp4_fouroversix.scan_weights",
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(output),
            "--chunk-blocks",
            "5",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    coverage = json.loads((output / "coverage.json").read_text())
    assert coverage["completed_axis_entries"] > 0
    assert coverage["failures"]
    summary = summarize([output / "weight_metrics.jsonl"], "fprop", 10, 46)
    assert summary["overall"]["mse"]["count"] == 1024
    assert (output / "manifest.json").exists()


def test_scan_rejects_real_nonfinite_master_even_when_unsupported_allowed(tmp_path):
    checkpoint = tmp_path / "bad.safetensors"
    save_file({"layer.weight": torch.full((32, 32), float("nan"))}, checkpoint)
    output = tmp_path / "bad"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.mxfp4_fouroversix.scan_weights",
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(output),
            "--allow-unsupported",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0 and (output / "fatal.json").exists()


def test_error_aggregation_bootstrap_and_zero_energy_are_explicit():
    zero = ErrorTotals()
    zero.update(torch.zeros(2), torch.zeros(2))
    assert zero.report()["nmse"] is None
    prompts = {}
    for name, count in [("short", 1), ("long", 9)]:
        prompts[name] = {}
        for arm, error in [("standard", 3), ("mse", 1), ("mae", 2)]:
            value = ErrorTotals()
            value.update(torch.ones(count), torch.ones(count) + error)
            prompts[name][arm] = value
    actual = paired_bootstrap(prompts, 100, 46)
    assert actual["difference"] == -3
    assert actual["ci95"] == [-3, -3]


class _Moe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = torch.nn.Linear(32, 3, bias=False)
        self.experts = torch.nn.Module()
        self.weight = torch.nn.Parameter(torch.randn(3, 32, 32))

    def forward(self, values):
        for projection in ("up_proj", "gate_proj", "down_proj"):
            observe_mxfp_moe_input(self, projection, values, self.weight, torch.tensor([2, 0, 1]))
        return values @ self.weight[0]


def test_model_scoped_observer_preserves_model_and_cleans_up_on_exception():
    model = torch.nn.Sequential(_Moe(), torch.nn.Linear(32, 32, bias=False))
    values = torch.randn(3, 32)
    expected = model(values)
    stream = io.StringIO()
    capture = LayerErrorCapture(model, stream, output_tile=11)
    with pytest.raises(RuntimeError, match="intentional"), capture:
        capture.begin_sample("sample")
        torch.testing.assert_close(model(values), expected, rtol=0, atol=0)
        capture.finish_sample()
        raise RuntimeError("intentional")
    assert not hasattr(model[0], "_mxfp4_input_observer")
    assert not model[1]._forward_pre_hooks
    records = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert len(records) == 7 and all(record.get("expert") != 1 for record in records if record["module"] != "1")


def test_missing_moe_observation_fails_instead_of_reporting_false_coverage():
    with LayerErrorCapture(torch.nn.Sequential(_Moe()), io.StringIO()) as capture:
        capture.begin_sample("sample")
        with pytest.raises(RuntimeError, match="Missing packed-MoE"):
            capture.finish_sample()


class _TinyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(8, 32)
        self.head = torch.nn.Linear(32, 8, bias=False)

    @property
    def base_model(self):
        return self

    def get_input_embeddings(self):
        return self.embedding

    def get_output_embeddings(self):
        return self.head

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


def test_teacher_forcing_shift_mask_kl_and_token_chunk_match_direct_reference():
    model = _TinyLM()
    record = {
        "sample_id": "tiny",
        "input_ids": [1, 2, 3, 4, 5],
        "response_mask": [False, False, True, True, True],
        "kl_positions": [1, 3],
    }
    result, reference = evaluate_prompt(model, record, token_chunk=1)
    full = model.head(model.embedding(torch.tensor(record["input_ids"][:-1])))
    expected = torch.nn.functional.cross_entropy(full[1:], torch.tensor([3, 4, 5]), reduction="sum")
    assert result["nll_sum"] == pytest.approx(expected.item())
    repeated, _ = evaluate_prompt(model, record, reference=reference, token_chunk=2, vocab_chunk=3)
    assert repeated["kl"] == pytest.approx(0, abs=1e-12) and repeated["prediction_agreement"] == 1
    a, b = torch.randn(3, 11), torch.randn(3, 11)
    actual, _ = distribution_metrics(a, b, 4)
    p, q = a.double().log_softmax(-1), b.double().log_softmax(-1)
    assert actual == pytest.approx((p.exp() * (p - q)).sum().item())


def test_teacher_forcing_rejects_wrong_scoring_positions():
    with pytest.raises(ValueError, match="KL positions"):
        validate_sample(
            {"sample_id": "bad", "input_ids": [1, 2, 3], "response_mask": [False, False, True], "kl_positions": [0]}
        )


def test_paired_config_rejects_mismatched_metric_and_fallback():
    actor = {
        "enable": True,
        "mode": "mxfp_w4a8",
        "group_size": 32,
        "quant_backend": "torch",
        "rounding_mode": "rint",
        "mxfp4_scale_alg": "fouroversix",
        "mxfp4_scale_metric": "mse",
    }
    rollout = {"qat_fake_quant": True, "qat": dict(actor)}
    validate_fouroversix_actor_rollout(actor, rollout)
    rollout["qat"]["mxfp4_scale_metric"] = "mae"
    with pytest.raises(ValueError, match="mismatch"):
        validate_fouroversix_actor_rollout(actor, rollout)
    rollout["qat"] = dict(actor, fallback_layers="0-1")
    with pytest.raises(ValueError, match="fallback"):
        validate_fouroversix_actor_rollout(actor, rollout)


def test_central_validation_rejects_c01_mismatch_before_worker_creation():
    from omegaconf import OmegaConf

    from verl.utils.config import validate_config

    qat = {
        "enable": True,
        "mode": "mxfp_w4a8",
        "group_size": 32,
        "quant_backend": "torch",
        "mxfp4_scale_alg": "fouroversix",
        "mxfp4_scale_metric": "mse",
    }
    config = OmegaConf.create(
        {
            "trainer": {"n_gpus_per_node": 8, "nnodes": 1},
            "actor_rollout_ref": {
                "actor": {"fsdp_config": {"qat": qat}},
                "rollout": {"qat_fake_quant": True, "qat": dict(qat, mxfp4_scale_metric="mae")},
            },
        }
    )
    with pytest.raises(ValueError, match="mismatch"):
        validate_config(config, False, False)


def test_unknown_rollout_qat_field_is_not_silently_defaulted():
    from verl.utils.qat.vllm_ascend import mxfp_qat_config_to_vllm_ascend_env

    with pytest.raises(ValueError, match="Unknown"):
        mxfp_qat_config_to_vllm_ascend_env({"mode": "mxfp_w4a8", "mxfp4_scale_metirc": "mae"})


def test_data_cli_removes_all_heldout_prompt_duplicates_and_freezes_tokens(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "[EOS]": 1, "question": 2, "answer": 3}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", eos_token="[EOS]")
    fast.chat_template = "{% for message in messages %}{{ message['content'] }} {% endfor %}"
    tokenizer_root = tmp_path / "tokenizer"
    fast.save_pretrained(tokenizer_root)
    rows = [
        {"prompt": [{"role": "user", "content": f"question {i}"}], "extra_info": {"answer": "answer"}} for i in range(6)
    ]
    rows.append(rows[0])
    source = tmp_path / "train.parquet"
    pq.write_table(pa.Table.from_pylist(rows), source)
    output = tmp_path / "prepared"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.mxfp4_fouroversix.prepare_data",
            "--train",
            str(source),
            "--tokenizer",
            str(tokenizer_root),
            "--answer-field",
            "extra_info.answer",
            "--calibration",
            "2",
            "--held-out",
            "2",
            "--output",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    manifest = json.loads((output / "data_manifest.json").read_text())
    assert not set(manifest["calibration_ids"]) & set(manifest["held_out_ids"])
    for record in (json.loads(line) for line in (output / "held_out.jsonl").read_text().splitlines()):
        validate_sample(record)
    retained = pq.read_table(output / "train_excluding_held_out.parquet").to_pylist()
    excluded = pq.read_table(output / "held_out.parquet").to_pylist()
    assert not {json.dumps(row["prompt"]) for row in retained} & {json.dumps(row["prompt"]) for row in excluded}


def test_real_tiny_qwen3_teacher_forcing_cli_and_capture(tmp_path):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(46)
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=32,
        bos_token_id=0,
        eos_token_id=1,
    )
    checkpoint = tmp_path / "qwen3"
    Qwen3ForCausalLM(config).bfloat16().save_pretrained(checkpoint)
    data = tmp_path / "tokens.jsonl"
    data.write_text(
        json.dumps(
            {
                "sample_id": "qwen3",
                "input_ids": [1, 2, 3, 4, 5],
                "response_mask": [False, False, True, True, True],
                "kl_positions": [1, 3],
            }
        )
        + "\n"
    )
    reference = tmp_path / "bf16"
    for arm in ("bf16", "mse", "mae"):
        output = tmp_path / arm
        command = [
            sys.executable,
            "-m",
            "examples.mxfp4_fouroversix.eval_teacher_forcing",
            "--checkpoint",
            str(checkpoint),
            "--data",
            str(data),
            "--output",
            str(output),
            "--arm",
            arm,
            "--device-map",
            '{"":"cpu"}',
            "--token-chunk",
            "2",
        ]
        command += ["--capture-layers"] if arm == "bf16" else ["--reference", str(reference)]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        summary = json.loads((output / "summary.json").read_text())
        assert summary["response_tokens"] == 3 and summary["nll"] > 0
        if arm == "bf16":
            assert summary["capture_records"] == 7
        else:
            assert summary["kl"] >= -1e-12
