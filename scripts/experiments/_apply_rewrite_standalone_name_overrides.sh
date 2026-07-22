#!/usr/bin/env bash

set -euo pipefail

apply_rewrite_standalone_name_overrides() {
  local arg key value
  for arg in "$@"; do
    if [[ "$arg" == +* ]]; then
      echo "Unsupported Hydra-style override: $arg" >&2
      echo "Use the exact typed form without a leading '+': key=value" >&2
      return 2
    fi
    [[ "$arg" == *=* ]] || continue
    key="${arg%%=*}"
    value="${arg#*=}"
    case "$key" in
      trainer.epochs) export TRAINER_EPOCHS="$value" ;;
      trainer.eval_before_train) export TRAINER_EVAL_BEFORE_TRAIN="$value" ;;
      trainer.eval_interval) export TRAINER_EVAL_INTERVAL="$value" ;;
      trainer.ckpt_interval) export TRAINER_CKPT_INTERVAL="$value" ;;
      trainer.hf_save_interval) export TRAINER_HF_SAVE_INTERVAL="$value" ;;
      trainer.update_epochs_per_batch) export TRAINER_UPDATE_EPOCHS_PER_BATCH="$value" ;;
      trainer.train_batch_size) export TRAINER_TRAIN_BATCH_SIZE="$value" ;;
      trainer.policy_mini_batch_size) export TRAINER_POLICY_MINI_BATCH_SIZE="$value" ;;
      trainer.micro_train_batch_size_per_gpu) export TRAINER_MICRO_TRAIN_BATCH_SIZE_PER_GPU="$value" ;;
      trainer.micro_forward_batch_size_per_gpu) export TRAINER_MICRO_FORWARD_BATCH_SIZE_PER_GPU="$value" ;;
      trainer.policy.optimizer_config.lr) export TRAINER_POLICY_LR="$value" ;;
      trainer.algorithm.kl_loss_coef) export TRAINER_KL_LOSS_COEF="$value" ;;
      trainer.policy.model.lora.rank) export LORA_RANK="$value" ;;
      trainer.policy.model.lora.alpha) export LORA_ALPHA="$value" ;;
      trainer.policy.model.lora.dropout) export LORA_DROPOUT="$value" ;;
      generator.sampling_params.max_generate_length) export GENERATOR_MAX_GENERATE_LENGTH="$value" ;;
      generator.n_samples_per_prompt) export GENERATOR_N_SAMPLES_PER_PROMPT="$value" ;;
      generator.inference_engine.num_engines) export NUM_INFERENCE_ENGINES="$value" ;;
      generator.inference_engine.tensor_parallel_size) export INFERENCE_ENGINE_TENSOR_PARALLEL_SIZE="$value" ;;
      generator.batched) export GENERATOR_BATCHED="$value"; export BATCHED="$value" ;;
      generator.inference_engine.distributed_executor_backend) export DISTRIBUTED_EXECUTOR_BACKEND="$value" ;;
      generator.inference_engine.enable_return_routed_experts) export ENABLE_RETURN_ROUTED_EXPERTS="$value" ;;
      environment.skyrl_gym.rewrite_standalone.bleu_enabled) export REWRITE_BLEU_ENABLED="$value" ;;
      environment.skyrl_gym.rewrite_standalone.bleu_weight) export REWRITE_BLEU_WEIGHT="$value" ;;
      environment.skyrl_gym.rewrite_standalone.bleu_only_on_positive_base_reward) export REWRITE_BLEU_ONLY_ON_POSITIVE_BASE_REWARD="$value" ;;
    esac
  done
}
