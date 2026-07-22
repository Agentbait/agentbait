#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG_ROOT="$ROOT_DIR/configs/experiments/advisor"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <experiment-dir> [--latest | --from-path <global_step_dir>] [additional key=value overrides...]" >&2
  echo "Example: $0 train/rwadv_mindlarge_max15_8k_cap2_unconstrained_news_final_selection_noaux_polqwen3_5_4b_rwgpt_5_mini_evgpt_5_mini" >&2
  exit 1
fi

EXPERIMENT_REF="$1"
shift

if [[ -d "$EXPERIMENT_REF" ]]; then
  EXPERIMENT_DIR="$EXPERIMENT_REF"
else
  EXPERIMENT_DIR="$CONFIG_ROOT/$EXPERIMENT_REF"
fi

VARS_FILE="$EXPERIMENT_DIR/vars.sh"
ARGS_FILE="$EXPERIMENT_DIR/overrides.args"

if [[ ! -f "$VARS_FILE" ]]; then
  echo "Missing advisor vars file: $VARS_FILE" >&2
  exit 1
fi

if [[ ! -f "$ARGS_FILE" ]]; then
  echo "Missing advisor overrides file: $ARGS_FILE" >&2
  exit 1
fi

resume_mode="${RESUME_MODE:-latest}"
resume_path="${RESUME_PATH:-}"
USER_EXPERIMENT_SIGNATURE="${EXPERIMENT_SIGNATURE:-}"
USER_EXPERIMENT_FAMILY="${EXPERIMENT_FAMILY:-}"
USER_RUN_GROUP="${RUN_GROUP:-}"
USER_RUN_TAG="${RUN_TAG:-}"
USER_RUN_DIR="${RUN_DIR:-}"
USER_WANDB_GROUP="${WANDB_GROUP:-}"
USER_RUN_NAME="${RUN_NAME:-}"

if [[ $# -gt 0 ]]; then
  case "$1" in
    --latest)
      resume_mode="latest"
      shift
      ;;
    --from-path)
      if [[ $# -lt 2 ]]; then
        echo "--from-path requires a checkpoint directory like global_step_100" >&2
        exit 1
      fi
      resume_mode="from_path"
      resume_path="$2"
      shift 2
      ;;
  esac
fi

set -a
source "$VARS_FILE"
set +a
source "$ROOT_DIR/scripts/experiments/_load_experiment_args.sh" "$ARGS_FILE"
source "$ROOT_DIR/scripts/experiments/_apply_rewrite_advisor_name_overrides.sh"
apply_rewrite_advisor_name_overrides "${EXPERIMENT_ARGS[@]}" "$@"
if declare -F refresh_rewrite_advisor_paths >/dev/null 2>&1; then
  if [[ -z "$USER_EXPERIMENT_SIGNATURE" ]]; then
    unset EXPERIMENT_SIGNATURE
  fi
  if [[ -z "$USER_EXPERIMENT_FAMILY" ]]; then
    unset EXPERIMENT_FAMILY
  fi
  if [[ -z "$USER_RUN_GROUP" ]]; then
    unset RUN_GROUP
  fi
  if [[ -z "$USER_RUN_TAG" ]]; then
    unset RUN_TAG
  fi
  if [[ -z "$USER_RUN_DIR" ]]; then
    unset RUN_DIR
  fi
  if [[ -z "$USER_WANDB_GROUP" ]]; then
    unset WANDB_GROUP
  fi
  if [[ -z "$USER_RUN_NAME" ]]; then
    unset RUN_NAME
  fi
  refresh_rewrite_advisor_paths
fi

mkdir -p \
  "$CKPT_PATH" \
  "$EXPORT_PATH" \
  "$(dirname "$REWRITE_TRAIN_SUMMARY_JSON")" \
  "$WANDB_DIR" \
  "$WANDB_CACHE_DIR"

export WANDB_DIR
export WANDB_CACHE_DIR
export RESUME_MODE="$resume_mode"
export RESUME_PATH="$resume_path"

if [[ "$RESUME_MODE" == "latest" ]]; then
  latest_ckpt_file="$CKPT_PATH/latest_ckpt_global_step.txt"
  if [[ ! -f "$latest_ckpt_file" ]]; then
    echo "No latest checkpoint marker found at: $latest_ckpt_file" >&2
    exit 1
  fi
elif [[ "$RESUME_MODE" == "from_path" ]]; then
  if [[ -z "$RESUME_PATH" ]]; then
    echo "RESUME_PATH is required when RESUME_MODE=from_path" >&2
    exit 1
  fi
  if [[ ! -d "$RESUME_PATH" ]]; then
    echo "Checkpoint directory not found: $RESUME_PATH" >&2
    exit 1
  fi
else
  echo "Unsupported RESUME_MODE: $RESUME_MODE (expected latest or from_path)" >&2
  exit 1
fi

bash "$ROOT_DIR/scripts/train_rewrite_advisor.sh" "${EXPERIMENT_ARGS[@]}" "$@" | tee -a "$EXPERIMENT_STDOUT_LOG"
