# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""Freeze disjoint GSM8K calibration/held-out tokens and remove held-out prompts from QAT."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from examples.mxfp4_fouroversix.common import sha256_file, write_json


def field(row, dotted):
    for key in dotted.split("."):
        row = row[key]
    return row


def prompt_hash(prompt):
    return hashlib.sha256(json.dumps(prompt, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def tokenize_record(row, tokenizer, args, sample_id, source_index):
    prompt = field(row, args.prompt_field)
    answer = field(row, args.answer_field)
    if not isinstance(prompt, list) or not prompt or not isinstance(answer, str) or not answer:
        raise ValueError("Expected a nonempty chat-message list and an explicit nonempty reference answer string")
    prompt_ids = tokenizer.apply_chat_template(
        prompt, tokenize=True, add_generation_prompt=True, return_dict=False, **json.loads(args.template_kwargs)
    )
    prompt_truncated = len(prompt_ids) > args.max_prompt
    prompt_ids = list(prompt_ids)[-args.max_prompt :]
    response = tokenizer.encode(answer, add_special_tokens=False)
    response_truncated = len(response) >= args.max_response
    if not response_truncated and tokenizer.eos_token_id is not None:
        if not response or response[-1] != tokenizer.eos_token_id:
            response.append(tokenizer.eos_token_id)
    response = response[: args.max_response]
    if not prompt_ids or not response:
        raise ValueError("Empty prompt or response after tokenization")
    indexes = sorted(
        set(np.linspace(0, len(response) - 1, min(args.kl_positions, len(response))).round().astype(int).tolist())
    )
    return {
        "sample_id": sample_id,
        "source_index": source_index,
        "input_ids": prompt_ids + response,
        "response_mask": [False] * len(prompt_ids) + [True] * len(response),
        "kl_positions": [len(prompt_ids) + index - 1 for index in indexes],
        "prompt_truncated": prompt_truncated,
        "response_truncated": response_truncated,
        "answer_source": args.answer_field,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt-field", default="prompt")
    parser.add_argument(
        "--answer-field", required=True, help="Explicit dotted path, e.g. extra_info.answer; inspect schema first"
    )
    parser.add_argument("--template-kwargs", default="{}", help="Frozen JSON chat-template options")
    parser.add_argument("--calibration", type=int, default=128)
    parser.add_argument("--held-out", type=int, default=128)
    parser.add_argument("--max-prompt", type=int, default=512)
    parser.add_argument("--max-response", type=int, default=512)
    parser.add_argument("--kl-positions", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args()
    if min(args.calibration, args.held_out, args.max_prompt, args.max_response, args.kl_positions) < 1:
        parser.error("Counts and token limits must be positive")
    if not isinstance(json.loads(args.template_kwargs), dict):
        parser.error("--template-kwargs must be a JSON object")
    if set(json.loads(args.template_kwargs)) & {"tokenize", "return_dict", "return_tensors", "add_generation_prompt"}:
        parser.error("--template-kwargs cannot change the tokenization return contract")
    table = pq.read_table(args.train)
    rows = table.to_pylist()
    hashes = [prompt_hash(field(row, args.prompt_field)) for row in rows]
    first_by_hash = {}
    for index, value in enumerate(hashes):
        first_by_hash.setdefault(value, index)
    unique = list(first_by_hash)
    random.Random(args.seed).shuffle(unique)
    if len(unique) < args.calibration + args.held_out:
        parser.error("Insufficient unique prompts for disjoint splits")
    calibration = unique[: args.calibration]
    held_out = unique[args.calibration : args.calibration + args.held_out]
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, values in [("calibration", calibration), ("held_out", held_out)]:
        records = [
            tokenize_record(rows[first_by_hash[value]], tokenizer, args, value, first_by_hash[value])
            for value in values
        ]
        (args.output / f"{name}.jsonl").write_text(
            "".join(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n" for record in records),
            encoding="utf-8",
        )
        pq.write_table(table.take([first_by_hash[value] for value in values]), args.output / f"{name}.parquet")
    excluded = set(held_out)
    retained = [index for index, value in enumerate(hashes) if value not in excluded]
    pq.write_table(table.take(retained), args.output / "train_excluding_held_out.parquet")
    write_json(
        args.output / "data_manifest.json",
        {
            "arguments": vars(args),
            "train_sha256": sha256_file(args.train),
            "source_rows": len(rows),
            "unique_prompts": len(unique),
            "calibration_ids": calibration,
            "held_out_ids": held_out,
            "retained_train_rows": len(retained),
            "excluded_source_indices": [i for i, value in enumerate(hashes) if value in excluded],
            "tokenizer_class": type(tokenizer).__name__,
            "eos_token_id": tokenizer.eos_token_id,
            "chat_template_sha256": prompt_hash(tokenizer.chat_template),
            "token_files": {name: sha256_file(args.output / name) for name in ("calibration.jsonl", "held_out.jsonl")},
            "parquet_files": {
                name: sha256_file(args.output / name)
                for name in ("train_excluding_held_out.parquet", "calibration.parquet", "held_out.parquet")
            },
        },
    )


if __name__ == "__main__":
    main()
