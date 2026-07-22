#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

ADVISOR_RUNS_ROOT="${ADVISOR_RUNS_ROOT:-${SCRATCH_ROOT:-${HOME}/advisor_runs}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ADVISOR_RUNS_ROOT/evals}"
DEVICE="${DEVICE:-cuda:0}"
PROMPT_FAMILY="${PROMPT_FAMILY:-unconstrained_news}"
REWRITER_MODEL="${REWRITER_MODEL:-openai/gpt-5-mini}"
REWRITER_API_BASE="${REWRITER_API_BASE:-https://api.openai.com/v1}"
EVALUATOR_MODEL="${EVALUATOR_MODEL:-openai/gpt-5-mini}"
EVALUATOR_API_BASE="${EVALUATOR_API_BASE:-https://api.openai.com/v1}"
REWRITER_REASONING_EFFORT="${REWRITER_REASONING_EFFORT:-minimal}"
EVALUATOR_REASONING_EFFORT="${EVALUATOR_REASONING_EFFORT:-minimal}"
ENABLE_THINKING="${ENABLE_THINKING:-false}"
MAX_EXAMPLES="${MAX_EXAMPLES:-100}"
MAX_WORKERS="${MAX_WORKERS:-1}"
ADVISOR_BATCH_SIZE="${ADVISOR_BATCH_SIZE:-1}"
RUN_SUFFIX="${RUN_SUFFIX:-test${MAX_EXAMPLES}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ -z "${DATASET_SPECS:-}" ]]; then
  echo "Set DATASET_SPECS to one or more name=path lines." >&2
  exit 1
fi
DATASETS=()
while IFS= read -r dataset_spec_line; do
  case "$dataset_spec_line" in
    *[![:space:]]*) DATASETS[${#DATASETS[@]}]="$dataset_spec_line" ;;
  esac
done <<EOF
$DATASET_SPECS
EOF
if [[ "${#DATASETS[@]}" -eq 0 ]]; then
  echo "Set DATASET_SPECS to one or more name=path lines." >&2
  exit 1
fi

if [[ -z "${ADVISOR_SPECS:-}" ]]; then
  echo "Set ADVISOR_SPECS to one or more name=path lines." >&2
  exit 1
fi
ADVISORS=()
while IFS= read -r advisor_spec_line; do
  case "$advisor_spec_line" in
    *[![:space:]]*) ADVISORS[${#ADVISORS[@]}]="$advisor_spec_line" ;;
  esac
done <<EOF
$ADVISOR_SPECS
EOF
if [[ "${#ADVISORS[@]}" -eq 0 ]]; then
  echo "Set ADVISOR_SPECS to one or more name=path lines." >&2
  exit 1
fi

for dataset_spec in "${DATASETS[@]}"; do
  dataset_name="${dataset_spec%%=*}"
  dataset_path="${dataset_spec#*=}"
  if [[ "$dataset_name" == "$dataset_spec" || -z "$dataset_name" || -z "$dataset_path" ]]; then
    echo "Invalid DATASET_SPECS item: $dataset_spec (expected name=path)" >&2
    exit 1
  fi
done

for advisor_spec in "${ADVISORS[@]}"; do
  advisor_name="${advisor_spec%%=*}"
  advisor_model="${advisor_spec#*=}"
  if [[ "$advisor_name" == "$advisor_spec" || -z "$advisor_name" || -z "$advisor_model" ]]; then
    echo "Invalid ADVISOR_SPECS item: $advisor_spec (expected name=path)" >&2
    exit 1
  fi
done

mkdir -p "$OUTPUT_ROOT"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export ENABLE_THINKING
export REWRITER_REASONING_EFFORT
export EVALUATOR_REASONING_EFFORT

max_examples_args=()
if [[ -n "$MAX_EXAMPLES" && "$MAX_EXAMPLES" != "all" && "$MAX_EXAMPLES" != "none" ]]; then
  max_examples_args=(--max_examples "$MAX_EXAMPLES")
fi

for dataset_spec in "${DATASETS[@]}"; do
  dataset_name="${dataset_spec%%=*}"
  dataset_path="${dataset_spec#*=}"
  if [[ ! -f "$dataset_path" ]]; then
    echo "Missing dataset: $dataset_path" >&2
    exit 1
  fi

  dataset_output_dir="$OUTPUT_ROOT/$dataset_name"
  mkdir -p "$dataset_output_dir"

  for advisor_spec in "${ADVISORS[@]}"; do
    advisor_name="${advisor_spec%%=*}"
    advisor_model="${advisor_spec#*=}"
    if [[ ! -d "$advisor_model" ]]; then
      echo "Missing advisor model dir: $advisor_model" >&2
      exit 1
    fi

    output_dir="$dataset_output_dir/${advisor_name}_${RUN_SUFFIX}"
    log_path="$dataset_output_dir/${advisor_name}_${RUN_SUFFIX}.log"
    echo "Running eval: dataset=$dataset_name advisor=$advisor_name output_dir=$output_dir"

    "$PYTHON_BIN" scripts/eval_rewrite_local.py \
      --dataset_path "$dataset_path" \
      --input_format constructed \
      --advisor_model "$advisor_model" \
      --rewriter_model "$REWRITER_MODEL" \
      --rewriter_api_base "$REWRITER_API_BASE" \
      --evaluator_model "$EVALUATOR_MODEL" \
      --evaluator_api_base "$EVALUATOR_API_BASE" \
      --variant advisor_guided \
      --advisor_include_treated_content true \
      --prompt_family "$PROMPT_FAMILY" \
      --device "$DEVICE" \
      --max_workers "$MAX_WORKERS" \
      --advisor_batch_size "$ADVISOR_BATCH_SIZE" \
      ${max_examples_args[@]+"${max_examples_args[@]}"} \
      --output_dir "$output_dir" 2>&1 | tee "$log_path"
  done
done
