#!/usr/bin/env bash
# Follow-ups 5 and 6 on ONE GPU (same L40S for both, so no hardware confound):
#   itemloss_eval.py  per-item OLMES task-loss bpb, all 40,582 items, 10 final checkpoints
#   heldout_loss.py   held-out LM loss on each run's never-trained tail, same 10 checkpoints
# PREFLIGHT=1 runs both scripts' --preflight mode (CPU only, a few requests/instances).
# Read-only on runs/; everything is written under OUT_DIR.
set -Eeuo pipefail
: "${RUN_DIR:?}"
: "${OUT_DIR:?}"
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

PF=()
if [[ "${PREFLIGHT:-0}" == 1 ]]; then
  PF=(--preflight)
  echo "PREFLIGHT on $(hostname), CPU only"
else
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
fi
echo "OLMO_FLASH_ATTENTION=${OLMO_FLASH_ATTENTION} OLMO_ATTN_BACKEND=${OLMO_ATTN_BACKEND} REPO_DIR=${REPO_DIR}"

status=0
"${PYTHON}" "${OUT_DIR}/itemloss_eval.py" \
  --edullm-dir "${REPO_DIR}/.edullm" \
  --runs-dir "${RUN_DIR}/runs" \
  --out-dir "${OUT_DIR}" ${PF[@]+"${PF[@]}"} || status=$?
echo "itemloss_eval.py exit ${status}"

status6=0
"${PYTHON}" "${OUT_DIR}/heldout_loss.py" \
  --edullm-dir "${REPO_DIR}/.edullm" \
  --runs-dir "${RUN_DIR}/runs" \
  --out-dir "${OUT_DIR}" ${PF[@]+"${PF[@]}"} || status6=$?
echo "heldout_loss.py exit ${status6}"

if (( status != 0 || status6 != 0 )); then
  exit 1
fi
