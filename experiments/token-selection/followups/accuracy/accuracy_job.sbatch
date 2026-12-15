#!/usr/bin/env bash
# Answer-selection accuracy (accuracy_eval.py) for ONE final checkpoint on one GPU.
# One job per run: ARM names it (one of the ten runs in accuracy_eval.py's ARMS).
# PREFLIGHT=1 runs the script's --preflight mode instead (CPU only, a few requests per label).
# Adapted from ../itemloss/itemloss_job.sbatch. Read-only on runs/; writes only under OUT_DIR.
set -Eeuo pipefail
: "${RUN_DIR:?}"
: "${OUT_DIR:?}"
: "${ARM:?}"
cd "${RUN_DIR}"
SCRIPTS_DIR="${SCRIPTS_DIR:-${RUN_DIR}/scripts}"
REPO_DIR="${REPO_DIR:-${RUN_DIR}/OLMo-core}"
# shellcheck disable=SC1091
source "${SCRIPTS_DIR}/common.sh"
# shellcheck disable=SC1091
source "${VENV}/bin/activate"
export PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/.edullm"
export EDULLM_INPUT_MANIFEST="${INPUT_MANIFEST}"
export WANDB_MODE=disabled
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

PF=()
if [[ "${PREFLIGHT:-0}" == 1 ]]; then
  PF=(--preflight --preflight-requests "${PREFLIGHT_REQUESTS:-2}")
  echo "PREFLIGHT on $(hostname), CPU only, arm ${ARM}"
else
  echo "arm ${ARM} on $(hostname)"
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
fi
echo "OLMO_FLASH_ATTENTION=${OLMO_FLASH_ATTENTION} OLMO_ATTN_BACKEND=${OLMO_ATTN_BACKEND} REPO_DIR=${REPO_DIR}"

"${PYTHON}" "${OUT_DIR}/accuracy_eval.py" \
  --edullm-dir "${REPO_DIR}/.edullm" \
  --runs-dir "${RUN_DIR}/runs" \
  --arms "${ARM}" \
  --out-dir "${OUT_DIR}" ${PF[@]+"${PF[@]}"}
