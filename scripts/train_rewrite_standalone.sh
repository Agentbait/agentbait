#!/bin/bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT_DIR}/scripts/_skyrl_env.sh"

if [[ "${USE_RAY_UV_RUNTIME_ENV_HOOK:-1}" == "1" ]]; then
  export RAY_RUNTIME_ENV_HOOK=ray._private.runtime_env.uv_runtime_env_hook.hook
else
  unset RAY_RUNTIME_ENV_HOOK
fi
export DATA_DIR="${DATA_DIR:-${ROOT_DIR}/data/rewrite_standalone}"
export TRAIN_FILE="${TRAIN_FILE:-${DATA_DIR}/train.parquet}"
export VAL_FILE="${VAL_FILE:-${DATA_DIR}/validation.parquet}"
export NUM_GPUS="${NUM_GPUS:-4}"
export NUM_INFERENCE_ENGINES="${NUM_INFERENCE_ENGINES:-$NUM_GPUS}"
export INFERENCE_ENGINE_TENSOR_PARALLEL_SIZE="${INFERENCE_ENGINE_TENSOR_PARALLEL_SIZE:-1}"
export LOGGER="${LOGGER:-wandb}"
export POLICY_MODEL_PATH="${POLICY_MODEL_PATH:-Qwen/Qwen3.5-0.8B}"
export ENABLE_THINKING="${ENABLE_THINKING:-false}"
export RUN_NAME="${RUN_NAME:-rewrite_standalone}"
if [[ -n "${ADVISOR_RUNS_ROOT:-}" && ! -d "$ADVISOR_RUNS_ROOT" ]]; then
  echo "ADVISOR_RUNS_ROOT does not exist: $ADVISOR_RUNS_ROOT" >&2
  echo "Create or mount it first, so runs do not accidentally spill onto the wrong disk." >&2
  exit 1
fi
export ADVISOR_RUNS_ROOT="${ADVISOR_RUNS_ROOT:-${SCRATCH_ROOT:-$HOME/advisor_runs}}"
DIRECT_EXPERIMENT_ROOT="${ADVISOR_RUNS_ROOT}/experiments/rewrite_standalone/${RUN_NAME}/direct"
export EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-$DIRECT_EXPERIMENT_ROOT}"
export CKPT_PATH="${CKPT_PATH:-$EXPERIMENT_ROOT/ckpts}"
export EXPORT_PATH="${EXPORT_PATH:-$EXPERIMENT_ROOT/exports}"
export REWRITE_PROMPT_DATASET_NUM_WORKERS="${REWRITE_PROMPT_DATASET_NUM_WORKERS:-4}"
export MAX_CKPTS_TO_KEEP="${MAX_CKPTS_TO_KEEP:-1}"
export BATCHED="${BATCHED:-false}"

if [[ ! -f "$TRAIN_FILE" || ! -f "$VAL_FILE" ]]; then
  echo "Missing rewrite dataset files." >&2
  echo "  TRAIN_FILE=$TRAIN_FILE" >&2
  echo "  VAL_FILE=$VAL_FILE" >&2
  if [[ -d "${ROOT_DIR}/data" ]]; then
    echo "Available rewrite datasets under ${ROOT_DIR}/data:" >&2
    find "${ROOT_DIR}/data" -maxdepth 1 -mindepth 1 -type d -name 'rewrite*' \
      -exec test -f "{}/train.parquet" ';' -print \
      | sed "s#${ROOT_DIR}/data/##" \
      | sort \
      | sed 's/^/  - /' >&2 || true
  fi
  echo "Point DATA_DIR / TRAIN_FILE / VAL_FILE at an existing dataset, or generate one with advisor_models.rewrite.datasets.standalone." >&2
  exit 1
fi

policy_model_name="${POLICY_MODEL_PATH##*/}"
if [[ -z "${LORA_TARGET_MODULES:-}" ]]; then
  if [[ "$POLICY_MODEL_PATH" == Qwen/Qwen3-* || "$POLICY_MODEL_PATH" == Qwen/Qwen3.* || "$policy_model_name" == Qwen3-* || "$policy_model_name" == Qwen3.* ]]; then
    # Qwen3/Qwen3.5 use fused qkv/gate-up paths in inference; a narrower PEFT target list
    # avoids vLLM LoRA activation failures with the generic "all-linear" setting.
    export LORA_TARGET_MODULES="['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']"
  else
    export LORA_TARGET_MODULES="all-linear"
  fi
fi

effective_batched="${BATCHED}"
normalized_args=()
for raw_arg in "$@"; do
  if [[ "$raw_arg" == +* ]]; then
    echo "Unsupported Hydra-style override: $raw_arg" >&2
    echo "Use the exact typed form without a leading '+': key=value" >&2
    exit 2
  fi
  normalized_args+=("$raw_arg")
  case "$raw_arg" in
    generator.batched=*)
      effective_batched="${raw_arg#*=}"
      ;;
  esac
done

chat_template_args=()
if [[ "${effective_batched}" != "true" ]]; then
  chat_template_args=(generator.chat_template_kwargs.enable_thinking="${ENABLE_THINKING}")
fi

rewrite_env_args=()
if [[ -n "${EVALUATOR_MODEL:-}" ]]; then
  rewrite_env_args+=("environment.skyrl_gym.rewrite_standalone.evaluator_model=${EVALUATOR_MODEL}")
fi
if [[ -n "${EVALUATOR_API_BASE:-}" ]]; then
  rewrite_env_args+=("environment.skyrl_gym.rewrite_standalone.evaluator_api_base=${EVALUATOR_API_BASE}")
fi
if [[ -n "${REWRITE_EVALUATOR_MAX_TOKENS:-}" ]]; then
  rewrite_env_args+=("environment.skyrl_gym.rewrite_standalone.evaluator_max_new_tokens=${REWRITE_EVALUATOR_MAX_TOKENS}")
fi

"${TRAIN_ENV_PYTHON}" -m advisor_models.rewrite.entrypoints.main_standalone \
  data.train_data="['$TRAIN_FILE']" \
  data.val_data="['$VAL_FILE']" \
  trainer.algorithm.advantage_estimator="grpo" \
  trainer.policy.model.path="$POLICY_MODEL_PATH" \
  trainer.policy.language_model_only=true \
  trainer.ref.language_model_only=true \
  trainer.placement.colocate_all="${COLOCATE_ALL:-true}" \
  trainer.strategy="${TRAINER_STRATEGY:-fsdp}" \
  trainer.placement.policy_num_gpus_per_node=$NUM_GPUS \
  trainer.placement.ref_num_gpus_per_node=$NUM_GPUS \
  generator.inference_engine.num_engines=$NUM_INFERENCE_ENGINES \
  generator.inference_engine.tensor_parallel_size=$INFERENCE_ENGINE_TENSOR_PARALLEL_SIZE \
  generator.inference_engine.distributed_executor_backend="${DISTRIBUTED_EXECUTOR_BACKEND:-mp}" \
  generator.inference_engine.enable_return_routed_experts="${ENABLE_RETURN_ROUTED_EXPERTS:-false}" \
  generator.inference_engine.enable_pd="${ENABLE_PD:-false}" \
  trainer.epochs="${EPOCHS:-1}" \
  trainer.train_batch_size="${TRAIN_BATCH_SIZE:-16}" \
  trainer.policy_mini_batch_size="${POLICY_MINI_BATCH_SIZE:-4}" \
  trainer.micro_forward_batch_size_per_gpu="${MICRO_FORWARD_BATCH_SIZE_PER_GPU:-2}" \
  trainer.micro_train_batch_size_per_gpu="${MICRO_TRAIN_BATCH_SIZE_PER_GPU:-2}" \
  trainer.policy.optimizer_config.lr="${LEARNING_RATE:-3e-7}" \
  trainer.policy.model.lora.target_modules="${LORA_TARGET_MODULES}" \
  trainer.algorithm.kl_loss_coef="${KL_LOSS_COEF:-0.003}" \
  trainer.eval_interval="${EVAL_INTERVAL:-50}" \
  trainer.ckpt_interval="${CKPT_INTERVAL:-200}" \
  trainer.max_ckpts_to_keep="${MAX_CKPTS_TO_KEEP}" \
  trainer.hf_save_interval="${HF_SAVE_INTERVAL:--1}" \
  generator.sampling_params.max_generate_length="${MAX_GENERATE_LENGTH:-1024}" \
  generator.inference_engine.backend="${GENERATOR_BACKEND:-vllm}" \
  generator.inference_engine.run_engines_locally="${RUN_ENGINES_LOCALLY:-true}" \
  generator.inference_engine.weight_sync_backend="${WEIGHT_SYNC_BACKEND:-nccl}" \
  generator.inference_engine.language_model_only=true \
  generator.batched="${BATCHED}" \
  ${chat_template_args[@]+"${chat_template_args[@]}"} \
  ${rewrite_env_args[@]+"${rewrite_env_args[@]}"} \
  environment.env_class=rewrite_standalone \
  generator.n_samples_per_prompt="${N_SAMPLES_PER_PROMPT:-4}" \
  trainer.logger="$LOGGER" \
  trainer.project_name="${PROJECT_NAME:-advisor-models}" \
  trainer.run_name="$RUN_NAME" \
  trainer.resume_mode="${RESUME_MODE:-null}" \
  trainer.ckpt_path="$CKPT_PATH" \
  trainer.export_path="$EXPORT_PATH" \
  ${normalized_args[@]+"${normalized_args[@]}"}
