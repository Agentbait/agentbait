#!/usr/bin/env bash

set -euo pipefail

advisor_resolve_runs_root() {
  local fallback_root="${1:-${ADVISOR_DEFAULT_RUNS_ROOT:-$HOME/advisor_runs}}"
  local explicit_runs_root="${ADVISOR_RUNS_ROOT:-}"
  local resolved_root

  if [[ -n "$explicit_runs_root" ]]; then
    resolved_root="$explicit_runs_root"
    if [[ ! -d "$resolved_root" ]]; then
      echo "ADVISOR_RUNS_ROOT does not exist: $resolved_root" >&2
      echo "Create or mount it first, so runs do not accidentally spill onto the wrong disk." >&2
      exit 1
    fi
  elif [[ -n "${SCRATCH_ROOT:-}" ]]; then
    resolved_root="$SCRATCH_ROOT"
  else
    resolved_root="$fallback_root"
  fi

  export ADVISOR_RUNS_ROOT="$resolved_root"
  export SCRATCH_ROOT="${SCRATCH_ROOT:-$resolved_root}"
}
