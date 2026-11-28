#!/usr/bin/env bash
# Full-corpus reference scoring with a smaller Instruct reference (see score_reference_small.py).
set -Eeuo pipefail
: "${RUN_DIR:?}" "${OUT_DIR:?}" "${REF_RUN:?}"
cd "${RUN_DIR}"
SCRIPTS_DIR="${SCRIPTS_DIR:-${RUN_DIR}/scripts-smallref}"
REPO_DIR="${REPO_DIR:-${RUN_DIR}/OLMo-core-smallref}"
export SCRIPTS_DIR REPO_DIR
# shellcheck disable=SC1091
source "${SCRIPTS_DIR}/common.sh"
# shellcheck disable=SC1091
source "${VENV}/bin/activate"
export PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/.edullm"
echo "host=$(hostname) start=$(date -Is) ref=${REF_RUN} stage=${STAGE_ROOT}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
exec "${PYTHON}" "${OUT_DIR}/score_reference_small.py" \
  --reference "${RUN_ROOT}/${REF_RUN}/checkpoints/step940/model_eval.pt" \
  --farmshare-dir "${REPO_DIR}/.edullm/farmshare" \
  --stage-root "${STAGE_ROOT}" \
  --output-root "${OUT_DIR}/table" \
  --work-dir "${OUT_DIR}/dataset-work"
