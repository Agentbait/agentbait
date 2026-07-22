#!/bin/bash

# Resolve and verify the only SkyRL checkout supported by this release.

if [[ -z "${ROOT_DIR:-}" ]]; then
  ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi

export SKYRL_ROOT="${SKYRL_ROOT:-${ROOT_DIR}/SkyRL}"
export SKYRL_PINNED_COMMIT="4033b9703b06c58067f2ea1d3d2b0ca73c4d227d"

if [[ ! -e "${SKYRL_ROOT}/.git" || ! -d "${SKYRL_ROOT}/skyrl" ]]; then
  echo "SKYRL_ROOT is not a unified SkyRL Git checkout: ${SKYRL_ROOT}" >&2
  exit 1
fi

skyrl_actual_commit="$(git -C "${SKYRL_ROOT}" rev-parse HEAD 2>/dev/null || true)"
if [[ "${skyrl_actual_commit}" != "${SKYRL_PINNED_COMMIT}" ]]; then
  echo "Unsupported SkyRL revision at ${SKYRL_ROOT}" >&2
  echo "  expected: ${SKYRL_PINNED_COMMIT}" >&2
  echo "  actual:   ${skyrl_actual_commit:-unresolved}" >&2
  exit 1
fi

if ! git -C "${SKYRL_ROOT}" diff --quiet HEAD --; then
  echo "SkyRL has tracked local changes; reproducible launch refused: ${SKYRL_ROOT}" >&2
  echo "Use a clean checkout at ${SKYRL_PINNED_COMMIT}." >&2
  exit 1
fi

skyrl_untracked="$(git -C "${SKYRL_ROOT}" status --porcelain --untracked-files=all --ignored=no)"
if [[ -n "${skyrl_untracked}" ]]; then
  echo "SkyRL has untracked, non-ignored files; reproducible launch refused: ${SKYRL_ROOT}" >&2
  echo "Only files ignored by the pinned checkout, such as .venv and caches, are allowed." >&2
  exit 1
fi

export SKYRL_PYTHONPATH="${SKYRL_ROOT}"
case ":${PYTHONPATH:-}:" in
  *":${SKYRL_PYTHONPATH}:"*) ;;
  *) export PYTHONPATH="${SKYRL_PYTHONPATH}${PYTHONPATH:+:${PYTHONPATH}}" ;;
esac
export ADVISOR_SKYRL_RUNTIME_VERIFIED="${SKYRL_PINNED_COMMIT}"

if [[ -n "${SKYRL_ENV_PYTHON:-}" ]]; then
  export TRAIN_ENV_PYTHON="${SKYRL_ENV_PYTHON}"
elif [[ -x "${SKYRL_ROOT}/.venv/bin/python" ]]; then
  export TRAIN_ENV_PYTHON="${SKYRL_ROOT}/.venv/bin/python"
else
  export TRAIN_ENV_PYTHON="${PYTHON:-python3}"
fi

if [[ ! -x "${TRAIN_ENV_PYTHON}" ]] && ! command -v "${TRAIN_ENV_PYTHON}" >/dev/null 2>&1; then
  echo "SkyRL training interpreter is not executable: ${TRAIN_ENV_PYTHON}" >&2
  exit 1
fi
