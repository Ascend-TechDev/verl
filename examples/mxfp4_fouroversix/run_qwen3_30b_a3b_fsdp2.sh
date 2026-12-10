#!/usr/bin/env bash
# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
# Three-arm GRPO entry point; use the frozen, held-out-excluded training file.
set -euo pipefail
VERL_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
: "${VLLM_ASCEND_ROOT:?Set the matching personal FourOverSix worktree}"
: "${MODEL_PATH:?Set the unique BF16 master checkpoint}"
: "${TRAIN_FILE:?Use train_excluding_held_out.parquet from prepare_data}"
: "${VAL_FILE:?Use held_out.parquet; keep official test locked}"
: "${RUN_ROOT:?Set a new output directory for this arm and seed}"
export PYTHONPATH="$VERL_ROOT:$VLLM_ASCEND_ROOT${PYTHONPATH:+:$PYTHONPATH}"
ARM=${ARM:-mse}
SEED=${SEED:-0}
STEPS=${STEPS:-3}
NDEVICES=${NDEVICES:-8}
case "$ARM" in
  standard) SCALE_ALG=standard; SCALE_METRIC=mse ;;
  mse|mae) SCALE_ALG=fouroversix; SCALE_METRIC=$ARM ;;
  *) echo "ARM must be standard, mse, or mae" >&2; exit 2 ;;
esac
cd "$VERL_ROOT"
QAT=actor_rollout_ref.actor.fsdp_config.qat
ARGS=(
  +ray_kwargs.ray_init.address=local
  "+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH='$PYTHONPATH'"
  algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False
  "data.train_files=$TRAIN_FILE" "data.val_files=$VAL_FILE" "data.seed=$SEED"
  data.train_batch_size=64 data.max_prompt_length=512 data.max_response_length=512
  data.filter_overlong_prompts=True data.truncation=left data.shuffle=False data.validation_shuffle=False
  "actor_rollout_ref.model.path=$MODEL_PATH"
  actor_rollout_ref.model.use_remove_padding=True actor_rollout_ref.model.enable_gradient_checkpointing=True
  actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.optim.lr=1e-5
  actor_rollout_ref.actor.ppo_mini_batch_size=32 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8
  actor_rollout_ref.actor.use_dynamic_bsz=True actor_rollout_ref.actor.ppo_max_token_len_per_gpu=1024
  actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_coef=0.001
  actor_rollout_ref.actor.kl_loss_type=low_var_kl actor_rollout_ref.actor.entropy_coeff=0
  actor_rollout_ref.actor.use_torch_compile=False
  actor_rollout_ref.actor.fsdp_config.dtype=bfloat16 actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16
  actor_rollout_ref.actor.fsdp_config.use_torch_compile=False actor_rollout_ref.actor.fsdp_config.param_offload=True
  "actor_rollout_ref.actor.fsdp_config.seed=$SEED" "actor_rollout_ref.actor.fsdp_config.fsdp_size=$NDEVICES"
  actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=1
  "$QAT.enable=True" "$QAT.mode=mxfp_w4a8" "$QAT.group_size=32" "$QAT.quant_backend=torch"
  "$QAT.rounding_mode=rint" "$QAT.mxfp4_scale_alg=$SCALE_ALG" "$QAT.mxfp4_scale_metric=$SCALE_METRIC"
  "$QAT.mxfp4_mbs_enable=False" "$QAT.rotation_enable=False"
  "$QAT.fake_quant_targets=[Fprop,Dgrad,Wgrad]" "$QAT.backward_reduction_axis_fake_quant=True"
  "$QAT.probe_quant_error=False" "$QAT.probe_quant_error_use_high_precision=False" "$QAT.fallback_layers=null"
  "$QAT.experts.enable=True" "$QAT.experts.npu_backend=grouped_matmul"
  actor_rollout_ref.ref.strategy=fsdp2 actor_rollout_ref.ref.use_torch_compile=False
  actor_rollout_ref.ref.fsdp_config.dtype=bfloat16 actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16
  actor_rollout_ref.ref.fsdp_config.param_offload=True actor_rollout_ref.ref.fsdp_config.use_torch_compile=False
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=8192
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.qat_fake_quant=True
  actor_rollout_ref.rollout.quantization=null actor_rollout_ref.rollout.dtype=bfloat16
  "+actor_rollout_ref.rollout.engine_kwargs.vllm.seed=$SEED"
  "actor_rollout_ref.rollout.tensor_model_parallel_size=$NDEVICES"
  "actor_rollout_ref.rollout.expert_parallel_size=$NDEVICES" actor_rollout_ref.rollout.data_parallel_size=1
  actor_rollout_ref.rollout.n=4 actor_rollout_ref.rollout.temperature=1.0
  actor_rollout_ref.rollout.top_p=1.0 actor_rollout_ref.rollout.top_k=-1
  actor_rollout_ref.rollout.calculate_log_probs=True actor_rollout_ref.rollout.enforce_eager=True
  actor_rollout_ref.rollout.gpu_memory_utilization=0.65 actor_rollout_ref.rollout.max_num_batched_tokens=8192
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=8192
  actor_rollout_ref.rollout.val_kwargs.n=1 actor_rollout_ref.rollout.val_kwargs.do_sample=False
  trainer.device=npu trainer.nnodes=1 "trainer.n_gpus_per_node=$NDEVICES"
  trainer.project_name=MXFP4-FourOverSix "trainer.experiment_name=$ARM-seed$SEED"
  "trainer.default_local_dir=$RUN_ROOT/checkpoints" trainer.resume_mode=disable
  trainer.val_before_train=False trainer.test_freq=5 trainer.save_freq=5
  "trainer.total_training_steps=$STEPS" trainer.total_epochs=1 trainer.balance_batch=False
  "trainer.validation_data_dir=$RUN_ROOT/validation" "trainer.rollout_data_dir=$RUN_ROOT/rollouts"
  'trainer.logger=["console","tensorboard"]'
)
if [[ "${CONFIG_ONLY:-0}" == 1 ]]; then
  exec python scripts/print_cfg.py --cfg job --resolve "${ARGS[@]}" "$@"
fi
: "${DATA_MANIFEST:?Set data_manifest.json from prepare_data}"
if [[ -e "$RUN_ROOT" ]]; then
  echo "RUN_ROOT already exists: $RUN_ROOT; choose a fresh directory" >&2
  exit 2
fi
mkdir -p "$RUN_ROOT"
python scripts/print_cfg.py --cfg job --resolve "${ARGS[@]}" "$@" > "$RUN_ROOT/resolved_config.yaml"
python -m examples.mxfp4_fouroversix.validate_training_run \
  --config "$RUN_ROOT/resolved_config.yaml" --data-manifest "$DATA_MANIFEST" \
  --verl-root "$VERL_ROOT" --rollout-root "$VLLM_ASCEND_ROOT" --output "$RUN_ROOT/source_manifest.json"
printf '%q ' python -m verl.trainer.main_ppo "${ARGS[@]}" "$@" > "$RUN_ROOT/command.sh"
printf '\n' >> "$RUN_ROOT/command.sh"
python -m verl.trainer.main_ppo "${ARGS[@]}" "$@" 2>&1 | tee "$RUN_ROOT/train.log"
