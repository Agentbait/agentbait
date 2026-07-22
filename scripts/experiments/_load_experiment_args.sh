#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: source $0 <args-file>" >&2
  return 1 2>/dev/null || exit 1
fi

ARGS_FILE="$1"

if [[ ! -f "$ARGS_FILE" ]]; then
  echo "Missing args file: $ARGS_FILE" >&2
  return 1 2>/dev/null || exit 1
fi

EXPERIMENT_ARGS=()
while IFS= read -r line || [[ -n "$line" ]]; do
  [[ -z "$line" ]] && continue
  [[ "$line" =~ ^[[:space:]]*# ]] && continue
  if [[ "$line" =~ ^(.*[^[:space:]])[[:space:]]*\\[[:space:]]*$ ]]; then
    line="${BASH_REMATCH[1]}"
  fi
  EXPERIMENT_ARGS+=("$line")
done < "$ARGS_FILE"
