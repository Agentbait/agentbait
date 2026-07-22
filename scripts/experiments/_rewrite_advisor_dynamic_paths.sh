#!/usr/bin/env bash

set -euo pipefail

_REWRITE_ADVISOR_HELPER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$_REWRITE_ADVISOR_HELPER_DIR/_advisor_runs_root.sh"

rewrite_advisor_slugify() {
  local value="${1:-unknown}"
  value="${value##*/}"
  value="${value%:*}"
  value="$(printf '%s' "$value" | tr '[:upper:]' '[:lower:]')"
  value="$(printf '%s' "$value" | sed -E 's/[^a-z0-9]+/_/g; s/^_+//; s/_+$//; s/_+/_/g')"
  if [[ -z "$value" ]]; then
    value="unknown"
  fi
  printf '%s' "$value"
}

rewrite_advisor_dataset_slug() {
  local value
  value="$(rewrite_advisor_slugify "${DATASET_RUN_SLUG:-${DATA_DIR:-unknown}}")"
  value="${value#rewrite_}"
  printf '%s' "$value"
}

rewrite_advisor_bool_slug() {
  case "${1:-}" in
    true|True|TRUE|1|yes|YES|on|ON) printf '1' ;;
    false|False|FALSE|0|no|NO|off|OFF|'') printf '0' ;;
    *) rewrite_advisor_slugify "$1" ;;
  esac
}

rewrite_advisor_aux_slug() {
  local nli edit
  nli="$(rewrite_advisor_bool_slug "${REWRITE_NLI_ENABLED:-false}")"
  edit="$(rewrite_advisor_bool_slug "${REWRITE_EDIT_DISTANCE_ENABLED:-false}")"
  if [[ "$nli" == "1" && "$edit" == "1" ]]; then
    printf 'nli_ed'
  elif [[ "$nli" == "1" ]]; then
    printf 'nli'
  elif [[ "$edit" == "1" ]]; then
    printf 'ed'
  else
    printf 'noaux'
  fi
}

rewrite_advisor_compact_number() {
  local value="${1:-}"
  value="${value//./p}"
  value="${value//-e/em}"
  value="${value//e/e}"
  printf '%s' "$value"
}

refresh_rewrite_advisor_paths() {
  local dataset_slug prompt_slug reward_slug aux_slug
  local policy_slug rewriter_slug evaluator_slug
  local temp_slug lr_slug warmup_slug scheduler_slug kl_slug gmu_slug nth_slug ngs_slug nsl_slug ew_slug

  dataset_slug="$(rewrite_advisor_dataset_slug)"
  prompt_slug="$(rewrite_advisor_slugify "${PROMPT_FAMILY:-news}")"
  reward_slug="$(rewrite_advisor_slugify "${REWRITE_REWARD_MODE:-final_selection}")"
  aux_slug="$(rewrite_advisor_aux_slug)"
  policy_slug="$(rewrite_advisor_slugify "${POLICY_MODEL_PATH:-policy}")"
  rewriter_slug="$(rewrite_advisor_slugify "${REWRITER_MODEL:-rewriter}")"
  evaluator_slug="$(rewrite_advisor_slugify "${EVALUATOR_MODEL:-evaluator}")"
  temp_slug="$(rewrite_advisor_compact_number "${GENERATOR_TEMPERATURE:-}")"
  lr_slug="$(rewrite_advisor_compact_number "${TRAINER_POLICY_LR:-}")"
  warmup_slug="$(rewrite_advisor_compact_number "${TRAINER_POLICY_NUM_WARMUP_STEPS:-0}")"
  scheduler_slug="$(rewrite_advisor_slugify "${TRAINER_POLICY_SCHEDULER:-default}")"
  kl_slug="$(rewrite_advisor_compact_number "${TRAINER_KL_LOSS_COEF:-}")"
  gmu_slug="$(rewrite_advisor_compact_number "${GENERATOR_GPU_MEMORY_UTILIZATION:-}")"
  nth_slug="$(rewrite_advisor_compact_number "${REWRITE_NLI_THRESHOLD:-}")"
  ngs_slug="$(rewrite_advisor_compact_number "${REWRITE_NLI_GATE_START_STEP:-0}")"
  nsl_slug="$(rewrite_advisor_bool_slug "${REWRITE_NLI_SENTENCE_LEVEL_ENABLED:-false}")"
  ew_slug="$(rewrite_advisor_compact_number "${REWRITE_EDIT_DISTANCE_WEIGHT:-}")"

  export RUN_GROUP="${RUN_GROUP:-${RUN_BASENAME:-rwadv_${dataset_slug}_${prompt_slug}_${reward_slug}_${aux_slug}_pol${policy_slug}_rw${rewriter_slug}_ev${evaluator_slug}}}"
  export EXPERIMENT_SIGNATURE="${EXPERIMENT_SIGNATURE:-${NUM_GPUS}gpu_ie${NUM_INFERENCE_ENGINES}tp${INFERENCE_ENGINE_TENSOR_PARALLEL_SIZE}_e${TRAINER_EPOCHS}_tbs${TRAINER_TRAIN_BATCH_SIZE}_pmb${TRAINER_POLICY_MINI_BATCH_SIZE}_mtr${TRAINER_MICRO_TRAIN_BATCH_SIZE_PER_GPU}_mfw${TRAINER_MICRO_FORWARD_BATCH_SIZE_PER_GPU}_evb${TRAINER_EVAL_BATCH_SIZE}_evi${TRAINER_EVAL_INTERVAL}_cki${TRAINER_CKPT_INTERVAL}_upe${TRAINER_UPDATE_EPOCHS_PER_BATCH}_mp${TRAINER_MAX_PROMPT_LENGTH}_mg${GENERATOR_MAX_GENERATE_LENGTH}_ns${GENERATOR_N_SAMPLES_PER_PROMPT}_temp${temp_slug}_lr${lr_slug}_wu${warmup_slug}_sched${scheduler_slug}_kl${kl_slug}_gstd${TRAINER_GRPO_NORM_BY_STD}_sd${TRAINER_SEED}_gmu${gmu_slug}_bat${GENERATOR_BATCHED}_envw${MAX_ENV_WORKERS}_pf${prompt_slug}_rm${reward_slug}_nli${REWRITE_NLI_ENABLED}_npos${REWRITE_NLI_ONLY_ON_POSITIVE_BASE_REWARD}_nth${nth_slug}_ngs${ngs_slug}_nsl${nsl_slug}_ed${REWRITE_EDIT_DISTANCE_ENABLED}_ew${ew_slug}}"
  export RUN_TAG="${RUN_TAG:-${EXPERIMENT_SIGNATURE}}"
  export WANDB_GROUP="${WANDB_GROUP:-${RUN_GROUP}}"
  export EXPERIMENT_FAMILY="${EXPERIMENT_FAMILY:-rewrite_advisor/${RUN_GROUP}}"
  local preset_run_name="${RUN_NAME:-}"
  export RUN_NAME="${RUN_NAME:-${RUN_GROUP}__${RUN_TAG}}"
  if [[ -z "${RUN_DIR:-}" ]]; then
    if [[ -n "$preset_run_name" ]]; then
      export RUN_DIR="$(rewrite_advisor_slugify "$preset_run_name")"
    else
      export RUN_DIR="$RUN_TAG"
    fi
  fi
  advisor_resolve_runs_root
  export EXPERIMENT_ROOT="${ADVISOR_RUNS_ROOT}/experiments/${EXPERIMENT_FAMILY}/${RUN_DIR}"

  export CKPT_PATH="$EXPERIMENT_ROOT/ckpts"
  export EXPORT_PATH="$EXPERIMENT_ROOT/exports"
  export REWRITE_TRAIN_SUMMARY_JSON="$EXPERIMENT_ROOT/logs/train_summary.json"
  export REWRITE_ROLLOUT_JSONL="$EXPERIMENT_ROOT/logs/rollouts.jsonl"
  export REWRITE_ENV_TRAJECTORY_JSONL="$EXPERIMENT_ROOT/logs/rollouts_env.jsonl"
  export EXPERIMENT_STDOUT_LOG="$EXPERIMENT_ROOT/logs/stdout.log"

  export REWRITE_USAGE_RUN_TAG="$RUN_NAME"
  export WANDB_DIR="$EXPERIMENT_ROOT/wandb"
  export WANDB_CACHE_DIR="$EXPERIMENT_ROOT/.cache/wandb"
}
