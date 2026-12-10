# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""E3: fixed-token Qwen3 teacher forcing, sampled full-vocabulary KL and optional live E2."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from examples.mxfp4_fouroversix.capture import LayerErrorCapture
from examples.mxfp4_fouroversix.common import read_jsonl, runtime_manifest, sha256_file, write_json


def validate_sample(record):
    ids, mask, positions = record["input_ids"], record["response_mask"], record["kl_positions"]
    if not record.get("sample_id") or len(ids) < 2 or len(ids) != len(mask):
        raise ValueError("Expected sample_id and aligned input_ids/response_mask")
    if any(type(value) is not int or value < 0 for value in ids) or any(type(value) is not bool for value in mask):
        raise ValueError("Token IDs must be nonnegative integers and response_mask must be boolean")
    if mask[0] or not any(mask[1:]) or positions != sorted(set(positions)) or not positions:
        raise ValueError("Expected a nonempty response and unique sorted KL positions")
    if any(type(pos) is not int or not 0 <= pos < len(ids) - 1 or not mask[pos + 1] for pos in positions):
        raise ValueError("KL positions must predict valid response tokens")
    if any(not value for value in mask[mask.index(True) :]):
        raise ValueError("Response mask must be a contiguous suffix, without padding")


def distribution_metrics(reference, candidate, vocab_chunk):
    """KL(P_ref || P_candidate) and sampled argmax agreement using CPU FP64."""
    if reference.shape != candidate.shape or reference.ndim != 2 or vocab_chunk <= 0:
        raise ValueError("Expected matching [positions,vocabulary] logits and positive chunk")
    reference, candidate = reference.cpu().double(), candidate.cpu().double()
    if not torch.isfinite(reference).all() or not torch.isfinite(candidate).all():
        raise ValueError("Non-finite logits")
    ref_z = torch.full(reference.shape[:1], -torch.inf, dtype=torch.float64)
    cand_z = ref_z.clone()
    for start in range(0, reference.shape[-1], vocab_chunk):
        ref_z = torch.logaddexp(ref_z, reference[:, start : start + vocab_chunk].logsumexp(-1))
        cand_z = torch.logaddexp(cand_z, candidate[:, start : start + vocab_chunk].logsumexp(-1))
    kl = torch.zeros_like(ref_z)
    for start in range(0, reference.shape[-1], vocab_chunk):
        log_p = reference[:, start : start + vocab_chunk] - ref_z[:, None]
        log_q = candidate[:, start : start + vocab_chunk] - cand_z[:, None]
        kl += (log_p.exp() * (log_p - log_q)).sum(-1)
    return kl.sum().item(), (reference.argmax(-1) == candidate.argmax(-1)).sum().item()


@torch.no_grad()
def evaluate_prompt(model, record, *, reference=None, token_chunk=16, vocab_chunk=4096):
    validate_sample(record)
    input_device = model.get_input_embeddings().weight.device
    ids = torch.tensor([record["input_ids"]], device=input_device)
    # Qwen3's base model applies final norm; the unchanged output head is then
    # evaluated in token chunks, avoiding an entire [sequence,vocabulary] tensor.
    hidden = model.base_model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state[0, :-1]
    mask = torch.tensor(record["response_mask"][1:], dtype=torch.bool, device=hidden.device)
    response_positions = mask.nonzero().flatten()
    head = model.get_output_embeddings()
    head_device = head.weight.device
    selected = {}
    nll_sum = 0.0
    for start in range(0, len(response_positions), token_chunk):
        positions = response_positions[start : start + token_chunk]
        logits = head(hidden[positions].to(head_device)).float()
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite teacher-forcing logits")
        labels = ids[0, positions.to(ids.device) + 1].to(logits.device)
        nll_sum += F.cross_entropy(logits, labels, reduction="none").cpu().double().sum().item()
        for row, pos in enumerate(positions.cpu().tolist()):
            if pos in record["kl_positions"]:
                selected[pos] = logits[row].detach().cpu()
    selected_logits = torch.stack([selected[pos] for pos in record["kl_positions"]])
    result = {
        "sample_id": record["sample_id"],
        "response_tokens": len(response_positions),
        "nll_sum": nll_sum,
        "nll": nll_sum / len(response_positions),
        "kl_positions": record["kl_positions"],
        "sampled_positions": len(selected),
    }
    if reference is not None:
        kl, agreement = distribution_metrics(reference, selected_logits, vocab_chunk)
        result.update(
            kl_sum=kl, kl=kl / len(selected), agreement_count=agreement, prediction_agreement=agreement / len(selected)
        )
    return result, selected_logits


def checkpoint_signature(checkpoint):
    files = sorted(path for path in checkpoint.iterdir() if path.suffix in {".json", ".safetensors"})
    identity = [{"name": path.name, "size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns} for path in files]
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def load_model(checkpoint, arm, device_map, max_memory, npu_patch):
    from accelerate import init_empty_weights, load_checkpoint_and_dispatch
    from transformers import AutoConfig, AutoModelForCausalLM

    from verl.utils.qat import QATConfig, apply_qat

    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    if getattr(config, "quantization_config", None):
        raise ValueError("Use the original BF16/master checkpoint, not a pre-quantized model")
    if config.model_type not in {"qwen3", "qwen3_moe"}:
        raise ValueError("This logits/head and packed-MoE adapter is validated only for Qwen3 model contracts")
    if arm != "bf16" and config.model_type == "qwen3_moe" and not npu_patch:
        raise ValueError("Packed Qwen3 MoE QAT requires the current verl NPU grouped-matmul patch")
    if npu_patch:
        import torch_npu  # noqa: F401

        import verl.models.transformers.npu_patch  # noqa: F401 -- install before model construction
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16, attn_implementation="eager")
        model.tie_weights()
        if arm != "bf16":
            apply_qat(
                model,
                QATConfig(
                    enable=True,
                    mode="mxfp_w4a8",
                    group_size=32,
                    quant_backend="torch",
                    rounding_mode="rint",
                    mxfp4_scale_alg="standard" if arm == "standard" else "fouroversix",
                    mxfp4_scale_metric="mse" if arm == "standard" else arm,
                    fake_quant_targets=["Fprop"],
                    experts={"enable": True},
                ),
            )
    # Apply QAT before dispatch so replacing linears does not discard device hooks.
    model = load_checkpoint_and_dispatch(
        model,
        str(checkpoint),
        device_map=device_map,
        max_memory=max_memory,
        dtype=torch.bfloat16,
        no_split_module_classes=model._no_split_modules,
        offload_state_dict=True,
    )
    model.eval()
    if any(
        module.weight.device.type == "meta" for module in (model.get_input_embeddings(), model.get_output_embeddings())
    ):
        raise ValueError(
            "Teacher forcing requires resident embedding/head weights; disk-offloaded heads are unsupported"
        )
    return model


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Frozen token JSONL from prepare_data")
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--arm", choices=["bf16", "standard", "mse", "mae"], required=True)
    parser.add_argument("--reference", type=Path, help="Required for quantized arms; BF16 run directory")
    parser.add_argument("--device-map", default="auto", help="'auto' or JSON module-to-device mapping")
    parser.add_argument("--max-memory", type=str, help="JSON memory caps accepted by accelerate")
    parser.add_argument("--npu-patch", action="store_true")
    parser.add_argument("--token-chunk", type=int, default=16)
    parser.add_argument("--vocab-chunk", type=int, default=4096)
    parser.add_argument("--capture-layers", action="store_true", help="Online E2 from unchanged BF16 reference")
    parser.add_argument("--capture-include", default=".*")
    parser.add_argument("--output-tile", type=int, default=32)
    args = parser.parse_args()
    if min(args.token_chunk, args.vocab_chunk, args.output_tile) <= 0:
        parser.error("Chunk/tile sizes must be positive")
    if (args.arm == "bf16") != (args.reference is None):
        parser.error("BF16 creates a reference; each quantized arm must specify --reference")
    if args.capture_layers and args.arm != "bf16":
        parser.error("--capture-layers requires the unchanged BF16 reference arm")
    return args


def validate_inputs(args):
    records = list(read_jsonl(args.data))
    ids = [row["sample_id"] for row in records]
    if not records or len(ids) != len(set(ids)):
        raise ValueError("Data must contain nonempty, unique prompt IDs")
    for record in records:
        validate_sample(record)
    data_hash = sha256_file(args.data)
    checkpoint_hash = checkpoint_signature(args.checkpoint)
    if args.reference:
        previous = json.loads((args.reference / "manifest.json").read_text())
        if previous["arguments"]["arm"] != "bf16" or not (args.reference / "summary.json").exists():
            raise ValueError("Reference must be a completed BF16 run")
        if previous["data_sha256"] != data_hash or previous["checkpoint_signature"] != checkpoint_hash:
            raise ValueError("Reference data/checkpoint mismatch")
    return records, data_hash, checkpoint_hash


def main():
    args = parse_arguments()
    records, data_hash, checkpoint_hash = validate_inputs(args)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(20261127)
    model = load_model(
        args.checkpoint,
        args.arm,
        json.loads(args.device_map) if args.device_map.startswith("{") else args.device_map,
        json.loads(args.max_memory) if args.max_memory else None,
        args.npu_patch,
    )
    device = next(model.parameters()).device
    manifest = runtime_manifest(vars(args), device)
    manifest.update(
        data_sha256=data_hash,
        checkpoint_signature=checkpoint_hash,
        device_map=getattr(model, "hf_device_map", None),
        kl_direction="P_bf16 || P_arm",
        prediction_agreement_scope="frozen KL positions; all vocabulary",
        attention_implementation="eager",
        seed=20261127,
    )
    write_json(args.output / "manifest.json", manifest)
    run_evaluation(model, args, records)


def run_evaluation(model, args, records):
    if args.arm == "bf16":
        (args.output / "reference_logits").mkdir()
    total_nll = total_kl = 0.0
    tokens = positions = agreement = 0
    with contextlib.ExitStack() as stack:
        metrics_stream = stack.enter_context(
            (args.output / "teacher_forcing_metrics.jsonl").open("w", encoding="utf-8")
        )
        capture = None
        if args.capture_layers:
            capture_stream = stack.enter_context(
                (args.output / "layer_output_metrics.jsonl").open("w", encoding="utf-8")
            )
            capture = stack.enter_context(
                LayerErrorCapture(model, capture_stream, output_tile=args.output_tile, include=args.capture_include)
            )
        for record in records:
            if capture:
                capture.begin_sample(record["sample_id"])
            filename = hashlib.sha256(str(record["sample_id"]).encode()).hexdigest() + ".safetensors"
            reference = load_file(args.reference / "reference_logits" / filename)["logits"] if args.reference else None
            result, sampled = evaluate_prompt(
                model, record, reference=reference, token_chunk=args.token_chunk, vocab_chunk=args.vocab_chunk
            )
            if capture:
                capture.finish_sample()
            if args.arm == "bf16":
                save_file({"logits": sampled}, args.output / "reference_logits" / filename)
            metrics_stream.write(json.dumps(result, allow_nan=False) + "\n")
            metrics_stream.flush()
            total_nll += result["nll_sum"]
            tokens += result["response_tokens"]
            total_kl += result.get("kl_sum", 0)
            agreement += result.get("agreement_count", 0)
            positions += result["sampled_positions"]
    write_json(
        args.output / "summary.json",
        {
            "arm": args.arm,
            "prompts": len(records),
            "response_tokens": tokens,
            "nll": total_nll / tokens,
            "kl": total_kl / positions if args.reference else None,
            "prediction_agreement": agreement / positions if args.reference else None,
            "sampled_positions": positions,
            "capture_records": capture.records if capture else 0,
        },
    )


if __name__ == "__main__":
    main()
