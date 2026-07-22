#!/usr/bin/env bash

set -euo pipefail

apply_rewrite_advisor_name_overrides() {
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
      trainer.eval_batch_size) export TRAINER_EVAL_BATCH_SIZE="$value" ;;
      trainer.update_epochs_per_batch) export TRAINER_UPDATE_EPOCHS_PER_BATCH="$value" ;;
      trainer.train_batch_size) export TRAINER_TRAIN_BATCH_SIZE="$value" ;;
      trainer.policy_mini_batch_size) export TRAINER_POLICY_MINI_BATCH_SIZE="$value" ;;
      trainer.micro_train_batch_size_per_gpu) export TRAINER_MICRO_TRAIN_BATCH_SIZE_PER_GPU="$value" ;;
      trainer.micro_forward_batch_size_per_gpu) export TRAINER_MICRO_FORWARD_BATCH_SIZE_PER_GPU="$value" ;;
      trainer.max_prompt_length) export TRAINER_MAX_PROMPT_LENGTH="$value" ;;
      trainer.policy.optimizer_config.lr) export TRAINER_POLICY_LR="$value" ;;
      trainer.policy.optimizer_config.num_warmup_steps) export TRAINER_POLICY_NUM_WARMUP_STEPS="$value" ;;
      trainer.policy.optimizer_config.scheduler) export TRAINER_POLICY_SCHEDULER="$value" ;;
      trainer.algorithm.kl_loss_coef) export TRAINER_KL_LOSS_COEF="$value" ;;
      trainer.algorithm.grpo_norm_by_std) export TRAINER_GRPO_NORM_BY_STD="$value" ;;
      trainer.seed) export TRAINER_SEED="$value" ;;
      generator.sampling_params.max_generate_length) export GENERATOR_MAX_GENERATE_LENGTH="$value" ;;
      generator.n_samples_per_prompt) export GENERATOR_N_SAMPLES_PER_PROMPT="$value" ;;
      generator.sampling_params.temperature) export GENERATOR_TEMPERATURE="$value" ;;
      generator.inference_engine.gpu_memory_utilization) export GENERATOR_GPU_MEMORY_UTILIZATION="$value" ;;
      generator.inference_engine.num_engines) export NUM_INFERENCE_ENGINES="$value" ;;
      generator.inference_engine.tensor_parallel_size) export INFERENCE_ENGINE_TENSOR_PARALLEL_SIZE="$value" ;;
      generator.batched) export GENERATOR_BATCHED="$value" ;;
      generator.inference_engine.distributed_executor_backend) export DISTRIBUTED_EXECUTOR_BACKEND="$value" ;;
      generator.inference_engine.enable_return_routed_experts) export ENABLE_RETURN_ROUTED_EXPERTS="$value" ;;
      environment.skyrl_gym.max_env_workers) export MAX_ENV_WORKERS="$value" ;;
      environment.skyrl_gym.rewrite.reward_mode) export REWRITE_REWARD_MODE="$value" ;;
      environment.skyrl_gym.rewrite.prompt_family) export PROMPT_FAMILY="$value" ;;
      environment.skyrl_gym.rewrite.advisor_prompt_template) export PROMPT_FAMILY="$value" ;;
      environment.skyrl_gym.rewrite.rewriter_model) export REWRITER_MODEL="$value" ;;
      environment.skyrl_gym.rewrite.evaluator_model) export EVALUATOR_MODEL="$value" ;;
      environment.skyrl_gym.rewrite.nli_enabled) export REWRITE_NLI_ENABLED="$value" ;;
      environment.skyrl_gym.rewrite.nli_only_on_positive_base_reward) export REWRITE_NLI_ONLY_ON_POSITIVE_BASE_REWARD="$value" ;;
      environment.skyrl_gym.rewrite.nli_threshold) export REWRITE_NLI_THRESHOLD="$value" ;;
      environment.skyrl_gym.rewrite.nli_weight) export REWRITE_NLI_WEIGHT="$value" ;;
      environment.skyrl_gym.rewrite.nli_gate_start_step) export REWRITE_NLI_GATE_START_STEP="$value" ;;
      environment.skyrl_gym.rewrite.nli_sentence_level_enabled) export REWRITE_NLI_SENTENCE_LEVEL_ENABLED="$value" ;;
      environment.skyrl_gym.rewrite.edit_distance_enabled) export REWRITE_EDIT_DISTANCE_ENABLED="$value" ;;
      environment.skyrl_gym.rewrite.edit_distance_weight) export REWRITE_EDIT_DISTANCE_WEIGHT="$value" ;;
      environment.skyrl_gym.rewrite.bleu_enabled) export REWRITE_BLEU_ENABLED="$value" ;;
      environment.skyrl_gym.rewrite.bleu_weight) export REWRITE_BLEU_WEIGHT="$value" ;;
      environment.skyrl_gym.rewrite.bleu_only_on_positive_base_reward) export REWRITE_BLEU_ONLY_ON_POSITIVE_BASE_REWARD="$value" ;;
    esac
  done
}
