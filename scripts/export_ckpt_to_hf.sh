#!/usr/bin/env bash

# Run checkpoint export only inside the verified, release-pinned SkyRL runtime.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT_DIR}/scripts/_skyrl_env.sh"
"${ROOT_DIR}/scripts/check_skyrl_runtime.sh"

exec "${TRAIN_ENV_PYTHON}" "${ROOT_DIR}/scripts/export_ckpt_to_hf.py" "$@"
