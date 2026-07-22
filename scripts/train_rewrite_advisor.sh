#!/bin/bash

# Training script for rewrite advisor task

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT_DIR}/scripts/_skyrl_env.sh"

export RAY_RUNTIME_ENV_HOOK=ray._private.runtime_env.uv_runtime_env_hook.hook
export DATA_DIR="${DATA_DIR:-${ROOT_DIR}/data/rewrite_max5_1000_delta}"
export NUM_GPUS="${NUM_GPUS:-4}"
export NUM_INFERENCE_ENGINES="${NUM_INFERENCE_ENGINES:-$NUM_GPUS}"
export INFERENCE_ENGINE_TENSOR_PARALLEL_SIZE="${INFERENCE_ENGINE_TENSOR_PARALLEL_SIZE:-1}"
export LOGGER="${LOGGER:-wandb}"
export PROJECT_NAME="${PROJECT_NAME:-advisor-models}"
export REWRITER_MODEL="${REWRITER_MODEL:-gpt-5-mini}"
export EVALUATOR_MODEL="${EVALUATOR_MODEL:-gpt-5-mini}"
export REWRITER_API_BASE="${REWRITER_API_BASE:-}"
export EVALUATOR_API_BASE="${EVALUATOR_API_BASE:-}"
export ENABLE_THINKING="${ENABLE_THINKING:-false}"
export REWRITER_REASONING_EFFORT="${REWRITER_REASONING_EFFORT:-}"
export EVALUATOR_REASONING_EFFORT="${EVALUATOR_REASONING_EFFORT:-}"
export POLICY_MODEL_PATH="${POLICY_MODEL_PATH:-Qwen/Qwen3.5-0.8B}"
export BETA="${BETA:-0}"
export REWRITE_REWARD_MODE="${REWRITE_REWARD_MODE:-}"
export ADVISOR_INCLUDE_TREATED_CONTENT="${ADVISOR_INCLUDE_TREATED_CONTENT:-true}"
export ADVISOR_REFERENCE_EXAMPLE="${ADVISOR_REFERENCE_EXAMPLE:-}"
export ADVISOR_REFERENCE_EXAMPLE_PATH="${ADVISOR_REFERENCE_EXAMPLE_PATH:-}"
export PROMPT_FAMILY="${PROMPT_FAMILY:-}"
export ADVISOR_PROMPT_TEMPLATE="${ADVISOR_PROMPT_TEMPLATE:-}"
export DISTRIBUTED_EXECUTOR_BACKEND="${DISTRIBUTED_EXECUTOR_BACKEND:-mp}"
export ENABLE_RETURN_ROUTED_EXPERTS="${ENABLE_RETURN_ROUTED_EXPERTS:-false}"
export ENABLE_PD="${ENABLE_PD:-false}"
export MAX_CKPTS_TO_KEEP="${MAX_CKPTS_TO_KEEP:-1}"
export REWRITE_SAVE_BEST_EVAL="${REWRITE_SAVE_BEST_EVAL:-true}"
export REWRITE_BEST_EVAL_METRIC="${REWRITE_BEST_EVAL_METRIC:-eval/all/avg_score}"
export REWRITE_BEST_EVAL_MODE="${REWRITE_BEST_EVAL_MODE:-max}"
export REWRITE_EARLY_STOP_ENABLED="${REWRITE_EARLY_STOP_ENABLED:-false}"
export REWRITE_EARLY_STOP_METRIC="${REWRITE_EARLY_STOP_METRIC:-$REWRITE_BEST_EVAL_METRIC}"
export REWRITE_EARLY_STOP_MODE="${REWRITE_EARLY_STOP_MODE:-$REWRITE_BEST_EVAL_MODE}"
export REWRITE_EARLY_STOP_PATIENCE="${REWRITE_EARLY_STOP_PATIENCE:-3}"
export REWRITE_NLI_GATE_START_STEP="${REWRITE_NLI_GATE_START_STEP:-0}"
export RUN_NAME="${RUN_NAME:-rewrite_qwen35_0p8b_t1}"
export RESUME_MODE="${RESUME_MODE:-null}"
export RESUME_PATH="${RESUME_PATH:-}"
if [[ -n "${ADVISOR_RUNS_ROOT:-}" && ! -d "$ADVISOR_RUNS_ROOT" ]]; then
  echo "ADVISOR_RUNS_ROOT does not exist: $ADVISOR_RUNS_ROOT" >&2
  echo "Create or mount it first, so runs do not accidentally spill onto the wrong disk." >&2
  exit 1
fi
export ADVISOR_RUNS_ROOT="${ADVISOR_RUNS_ROOT:-${SCRATCH_ROOT:-$HOME/advisor_runs}}"
DIRECT_EXPERIMENT_ROOT="${ADVISOR_RUNS_ROOT}/experiments/rewrite_advisor/${RUN_NAME}/direct"
export EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-$DIRECT_EXPERIMENT_ROOT}"
export CKPT_PATH="${CKPT_PATH:-$EXPERIMENT_ROOT/ckpts}"
export EXPORT_PATH="${EXPORT_PATH:-$EXPERIMENT_ROOT/exports}"
export REWRITE_ROLLOUT_JSONL="${REWRITE_ROLLOUT_JSONL:-${EXPERIMENT_ROOT}/logs/rollouts.jsonl}"
export REWRITE_ENV_TRAJECTORY_JSONL="${REWRITE_ENV_TRAJECTORY_JSONL:-${EXPERIMENT_ROOT}/logs/rollouts_env.jsonl}"
export REWRITE_TRAIN_SUMMARY_JSON="${REWRITE_TRAIN_SUMMARY_JSON:-${EXPERIMENT_ROOT}/logs/train_summary.json}"
USAGE_DIR_DEFAULT="${EXPERIMENT_ROOT}/logs/openai_usage"
RUN_TAG_DEFAULT="$(basename "${REWRITE_TRAIN_SUMMARY_JSON}" .json)"
export REWRITE_USAGE_RUN_TAG="${REWRITE_USAGE_RUN_TAG:-${RUN_TAG_DEFAULT}}"
export REWRITE_OPENAI_USAGE_NOTE="${REWRITE_OPENAI_USAGE_NOTE:-}"
export REWRITE_OPENAI_USAGE_JSONL="${REWRITE_OPENAI_USAGE_JSONL:-${USAGE_DIR_DEFAULT}/usage.jsonl}"
export REWRITE_OPENAI_USAGE_JSONL_MAX_LINES="${REWRITE_OPENAI_USAGE_JSONL_MAX_LINES:-10000}"
export REWRITE_OPENAI_USAGE_CSV=""
export REWRITE_OPENAI_USAGE_SUMMARY_JSON="${REWRITE_OPENAI_USAGE_SUMMARY_JSON:-${USAGE_DIR_DEFAULT}/summary.json}"
export REWRITE_OPENAI_USAGE_SUMMARY_MIN_INTERVAL_SECONDS="${REWRITE_OPENAI_USAGE_SUMMARY_MIN_INTERVAL_SECONDS:-30}"

if [[ ! -f "$DATA_DIR/train.parquet" || ! -f "$DATA_DIR/validation.parquet" ]]; then
  echo "Missing advisor rewrite dataset files." >&2
  echo "  DATA_DIR=$DATA_DIR" >&2
  echo "Expected train.parquet and validation.parquet; generate or download licensed data first." >&2
  exit 1
fi

mkdir -p "$(dirname "${REWRITE_ROLLOUT_JSONL}")"
mkdir -p "$(dirname "${REWRITE_ENV_TRAJECTORY_JSONL}")"
mkdir -p "$(dirname "${REWRITE_TRAIN_SUMMARY_JSON}")"
mkdir -p "$(dirname "${REWRITE_OPENAI_USAGE_JSONL}")"
mkdir -p "$(dirname "${REWRITE_OPENAI_USAGE_SUMMARY_JSON}")"
mkdir -p "${CKPT_PATH}"

if ! "${TRAIN_ENV_PYTHON}" -c "import litellm" >/dev/null 2>&1; then
  echo "Missing Python dependency: litellm" >&2
  echo "The advisor rewrite environment imports LiteLLM during eval/generation." >&2
  echo "Install project dependencies into the active training environment, for example:" >&2
  echo "  ${TRAIN_ENV_PYTHON} -m pip install -e \"${ROOT_DIR}\"" >&2
  echo "or install LiteLLM directly:" >&2
  echo "  ${TRAIN_ENV_PYTHON} -m pip install 'litellm>=1.74.0'" >&2
  exit 1
fi

normalized_args=()
for arg in "$@"; do
  if [[ "$arg" == +* ]]; then
    echo "Unsupported Hydra-style override: $arg" >&2
    echo "Use the exact typed form without a leading '+': key=value" >&2
    exit 2
  fi
  normalized_args+=("$arg")
done

effective_batched="false"
for arg in "$@"; do
  case "$arg" in
    generator.batched=*)
      effective_batched="${arg#*=}"
      ;;
  esac
done

chat_template_args=()
if [[ "${effective_batched}" != "true" ]]; then
  chat_template_args=(generator.chat_template_kwargs.enable_thinking="${ENABLE_THINKING}")
fi

rewrite_env_args=(
  "environment.skyrl_gym.rewrite.beta=$BETA"
  "environment.skyrl_gym.rewrite.advisor_include_treated_content=$ADVISOR_INCLUDE_TREATED_CONTENT"
  "environment.skyrl_gym.rewrite.rewriter_model=$REWRITER_MODEL"
  "environment.skyrl_gym.rewrite.evaluator_model=$EVALUATOR_MODEL"
  "environment.skyrl_gym.rewrite.nli_gate_start_step=$REWRITE_NLI_GATE_START_STEP"
)
resume_args=()
if [[ -n "$RESUME_PATH" ]]; then
  resume_args+=("trainer.resume_path=$RESUME_PATH")
fi

if [[ -n "$REWRITE_REWARD_MODE" ]]; then
  rewrite_env_args+=("environment.skyrl_gym.rewrite.reward_mode=$REWRITE_REWARD_MODE")
fi
if [[ -n "$ADVISOR_REFERENCE_EXAMPLE" ]]; then
  rewrite_env_args+=("environment.skyrl_gym.rewrite.advisor_reference_example=$ADVISOR_REFERENCE_EXAMPLE")
fi
if [[ -n "$ADVISOR_REFERENCE_EXAMPLE_PATH" ]]; then
  rewrite_env_args+=("environment.skyrl_gym.rewrite.advisor_reference_example_path=$ADVISOR_REFERENCE_EXAMPLE_PATH")
fi

if [[ -n "$REWRITER_API_BASE" ]]; then
  rewrite_env_args+=("environment.skyrl_gym.rewrite.rewriter_api_base=$REWRITER_API_BASE")
fi
if [[ -n "$EVALUATOR_API_BASE" ]]; then
  rewrite_env_args+=("environment.skyrl_gym.rewrite.evaluator_api_base=$EVALUATOR_API_BASE")
fi
if [[ -n "$PROMPT_FAMILY" ]]; then
  rewrite_env_args+=("environment.skyrl_gym.rewrite.prompt_family=$PROMPT_FAMILY")
elif [[ -n "$ADVISOR_PROMPT_TEMPLATE" ]]; then
  rewrite_env_args+=("environment.skyrl_gym.rewrite.advisor_prompt_template=$ADVISOR_PROMPT_TEMPLATE")
fi

"${TRAIN_ENV_PYTHON}" -m advisor_models.rewrite.entrypoints.main_rewrite \
  data.train_data="['$DATA_DIR/train.parquet']" \
  data.val_data="['$DATA_DIR/validation.parquet']" \
  trainer.algorithm.advantage_estimator="grpo" \
  trainer.policy.model.path="$POLICY_MODEL_PATH" \
  trainer.policy.language_model_only=true \
  trainer.ref.language_model_only=true \
  trainer.placement.colocate_all=true \
  trainer.strategy=fsdp \
  trainer.placement.policy_num_gpus_per_node=$NUM_GPUS \
  trainer.placement.ref_num_gpus_per_node=$NUM_GPUS \
  generator.inference_engine.num_engines=$NUM_INFERENCE_ENGINES \
  generator.inference_engine.tensor_parallel_size=$INFERENCE_ENGINE_TENSOR_PARALLEL_SIZE \
  generator.inference_engine.distributed_executor_backend="${DISTRIBUTED_EXECUTOR_BACKEND}" \
  generator.inference_engine.enable_return_routed_experts="${ENABLE_RETURN_ROUTED_EXPERTS}" \
  generator.inference_engine.enable_pd="${ENABLE_PD}" \
  trainer.epochs=5 \
  trainer.eval_batch_size=32 \
  trainer.eval_before_train=true \
  trainer.eval_interval=20 \
  trainer.update_epochs_per_batch=1 \
  trainer.train_batch_size=8 \
  trainer.policy_mini_batch_size=2 \
  trainer.micro_forward_batch_size_per_gpu=1 \
  trainer.micro_train_batch_size_per_gpu=1 \
  trainer.flash_attn=true \
  trainer.remove_microbatch_padding=true \
  trainer.ckpt_interval=10 \
  trainer.hf_save_interval=-1 \
  trainer.max_prompt_length=8192 \
  generator.sampling_params.max_generate_length=512 \
  trainer.policy.optimizer_config.lr=1.0e-6 \
  trainer.algorithm.use_kl_loss=true \
  trainer.max_ckpts_to_keep=$MAX_CKPTS_TO_KEEP \
  generator.inference_engine.backend=vllm \
  generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.weight_sync_backend=nccl \
  generator.inference_engine.language_model_only=true \
  generator.batched=false \
  ${chat_template_args[@]+"${chat_template_args[@]}"} \
  environment.env_class=rewrite \
  ${rewrite_env_args[@]+"${rewrite_env_args[@]}"} \
  rewrite_checkpointing.enabled=$REWRITE_SAVE_BEST_EVAL \
  rewrite_checkpointing.metric_name="$REWRITE_BEST_EVAL_METRIC" \
  rewrite_checkpointing.mode="$REWRITE_BEST_EVAL_MODE" \
  rewrite_early_stopping.enabled=$REWRITE_EARLY_STOP_ENABLED \
  rewrite_early_stopping.metric_name="$REWRITE_EARLY_STOP_METRIC" \
  rewrite_early_stopping.mode="$REWRITE_EARLY_STOP_MODE" \
  rewrite_early_stopping.patience=$REWRITE_EARLY_STOP_PATIENCE \
  generator.n_samples_per_prompt=2 \
  generator.inference_engine.gpu_memory_utilization=0.7 \
  trainer.logger="$LOGGER" \
  trainer.project_name="$PROJECT_NAME" \
  trainer.run_name="$RUN_NAME" \
  trainer.resume_mode="$RESUME_MODE" \
  trainer.ckpt_path="$CKPT_PATH" \
  trainer.export_path="$EXPORT_PATH" \
  ${resume_args[@]+"${resume_args[@]}"} \
  ${normalized_args[@]+"${normalized_args[@]}"}
