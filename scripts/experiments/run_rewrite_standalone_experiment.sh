#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG_ROOT="$ROOT_DIR/configs/experiments/standalone"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <experiment-dir> [additional key=value overrides...]" >&2
  echo "Example: $0 template/rewrite_standalone_template" >&2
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
  echo "Missing standalone vars file: $VARS_FILE" >&2
  exit 1
fi

if [[ ! -f "$ARGS_FILE" ]]; then
  echo "Missing standalone overrides file: $ARGS_FILE" >&2
  exit 1
fi

set -a
source "$VARS_FILE"
set +a
source "$ROOT_DIR/scripts/experiments/_load_experiment_args.sh" "$ARGS_FILE"
source "$ROOT_DIR/scripts/experiments/_apply_rewrite_standalone_name_overrides.sh"
apply_rewrite_standalone_name_overrides "${EXPERIMENT_ARGS[@]}" "$@"

mkdir_paths=("$CKPT_PATH" "$EXPORT_PATH")
if [[ -n "${REWRITE_TRAIN_SUMMARY_JSON:-}" ]]; then
  mkdir_paths+=("$(dirname "$REWRITE_TRAIN_SUMMARY_JSON")")
fi
if [[ -n "${REWRITE_ROLLOUT_JSONL:-}" ]]; then
  mkdir_paths+=("$(dirname "$REWRITE_ROLLOUT_JSONL")")
fi
if [[ -n "${REWRITE_ENV_TRAJECTORY_JSONL:-}" ]]; then
  mkdir_paths+=("$(dirname "$REWRITE_ENV_TRAJECTORY_JSONL")")
fi
if [[ -n "${EXPERIMENT_STDOUT_LOG:-}" ]]; then
  mkdir_paths+=("$(dirname "$EXPERIMENT_STDOUT_LOG")")
fi
if [[ -n "${WANDB_DIR:-}" ]]; then
  mkdir_paths+=("$WANDB_DIR")
fi
if [[ -n "${WANDB_CACHE_DIR:-}" ]]; then
  mkdir_paths+=("$WANDB_CACHE_DIR")
fi

mkdir -p "${mkdir_paths[@]}"

export WANDB_DIR="${WANDB_DIR:-}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-}"

if [[ -n "${EXPERIMENT_STDOUT_LOG:-}" ]]; then
  bash "$ROOT_DIR/scripts/train_rewrite_standalone.sh" "${EXPERIMENT_ARGS[@]}" "$@" | tee "$EXPERIMENT_STDOUT_LOG"
else
  bash "$ROOT_DIR/scripts/train_rewrite_standalone.sh" "${EXPERIMENT_ARGS[@]}" "$@"
fi
