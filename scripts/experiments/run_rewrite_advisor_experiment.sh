#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG_ROOT="$ROOT_DIR/configs/experiments/advisor"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <experiment-dir> [additional key=value overrides...]" >&2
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

USER_EXPERIMENT_SIGNATURE="${EXPERIMENT_SIGNATURE:-}"
USER_EXPERIMENT_FAMILY="${EXPERIMENT_FAMILY:-}"
USER_RUN_GROUP="${RUN_GROUP:-}"
USER_RUN_TAG="${RUN_TAG:-}"
USER_RUN_DIR="${RUN_DIR:-}"
USER_WANDB_GROUP="${WANDB_GROUP:-}"
USER_RUN_NAME="${RUN_NAME:-}"

set -a
source "$VARS_FILE"
set +a
CONFIG_EXPERIMENT_SIGNATURE="${EXPERIMENT_SIGNATURE:-}"
CONFIG_EXPERIMENT_FAMILY="${EXPERIMENT_FAMILY:-}"
CONFIG_RUN_GROUP="${RUN_GROUP:-}"
CONFIG_RUN_TAG="${RUN_TAG:-}"
CONFIG_RUN_DIR="${RUN_DIR:-}"
CONFIG_WANDB_GROUP="${WANDB_GROUP:-}"
CONFIG_RUN_NAME="${RUN_NAME:-}"
source "$ROOT_DIR/scripts/experiments/_load_experiment_args.sh" "$ARGS_FILE"
source "$ROOT_DIR/scripts/experiments/_apply_rewrite_advisor_name_overrides.sh"
apply_rewrite_advisor_name_overrides "${EXPERIMENT_ARGS[@]}" "$@"
if declare -F refresh_rewrite_advisor_paths >/dev/null 2>&1; then
  if [[ -z "$USER_EXPERIMENT_SIGNATURE" ]]; then
    if [[ -n "$CONFIG_EXPERIMENT_SIGNATURE" ]]; then
      export EXPERIMENT_SIGNATURE="$CONFIG_EXPERIMENT_SIGNATURE"
    else
      unset EXPERIMENT_SIGNATURE
    fi
  fi
  if [[ -z "$USER_EXPERIMENT_FAMILY" ]]; then
    if [[ -n "$CONFIG_EXPERIMENT_FAMILY" ]]; then
      export EXPERIMENT_FAMILY="$CONFIG_EXPERIMENT_FAMILY"
    else
      unset EXPERIMENT_FAMILY
    fi
  fi
  if [[ -z "$USER_RUN_GROUP" ]]; then
    if [[ -n "$CONFIG_RUN_GROUP" ]]; then
      export RUN_GROUP="$CONFIG_RUN_GROUP"
    else
      unset RUN_GROUP
    fi
  fi
  if [[ -z "$USER_RUN_TAG" ]]; then
    if [[ -n "$CONFIG_RUN_TAG" ]]; then
      export RUN_TAG="$CONFIG_RUN_TAG"
    else
      unset RUN_TAG
    fi
  fi
  if [[ -z "$USER_RUN_DIR" ]]; then
    if [[ -n "$CONFIG_RUN_DIR" ]]; then
      export RUN_DIR="$CONFIG_RUN_DIR"
    else
      unset RUN_DIR
    fi
  fi
  if [[ -z "$USER_WANDB_GROUP" ]]; then
    if [[ -n "$CONFIG_WANDB_GROUP" ]]; then
      export WANDB_GROUP="$CONFIG_WANDB_GROUP"
    else
      unset WANDB_GROUP
    fi
  fi
  if [[ -z "$USER_RUN_NAME" ]]; then
    if [[ -n "$CONFIG_RUN_NAME" ]]; then
      export RUN_NAME="$CONFIG_RUN_NAME"
    else
      unset RUN_NAME
    fi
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

bash "$ROOT_DIR/scripts/train_rewrite_advisor.sh" "${EXPERIMENT_ARGS[@]}" "$@" | tee "$EXPERIMENT_STDOUT_LOG"
