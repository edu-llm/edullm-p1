#!/usr/bin/env bash
# Read-only RHO-1 mask agreement for a smaller Instruct reference (see mask_match.py). 1 GPU, qos=normal.
set -Eeuo pipefail
: "${RUN_DIR:?}"
: "${OUT_DIR:?}"
: "${REF_RUN:?}"
cd "${RUN_DIR}"
SCRIPTS_DIR="${SCRIPTS_DIR:-${RUN_DIR}/scripts-smallref}"
REPO_DIR="${REPO_DIR:-${RUN_DIR}/OLMo-core-smallref}"
# shellcheck disable=SC1091
source "${SCRIPTS_DIR}/common.sh"
# shellcheck disable=SC1091
source "${VENV}/bin/activate"
export PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/.edullm"
export EDULLM_INPUT_MANIFEST="${INPUT_MANIFEST}"
export WANDB_MODE=disabled
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
"${PYTHON}" "${OUT_DIR}/mask_match.py" \
  --edullm-dir "${REPO_DIR}/.edullm" \
  --runs-dir "${RUN_DIR}/runs" \
  --ref-run "${REF_RUN}" \
  --out-dir "${OUT_DIR}"
