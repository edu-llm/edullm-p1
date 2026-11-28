#!/usr/bin/env bash
# Fold all parallel chunks into the main table: verify each chunk's bytes on disk against its
# worker's hash, rebuild progress.json, then let the unchanged score_reference.main() run its
# parity check on the whole table and write manifest.json (complete=true).
set -Eeuo pipefail
: "${RUN_DIR:?}" "${OUT_DIR:?}" "${REF_PATH:?}"
cd "${RUN_DIR}"
SCRIPTS_DIR="${SCRIPTS_DIR:-${RUN_DIR}/scripts-smallref}"
REPO_DIR="${REPO_DIR:-${RUN_DIR}/OLMo-core-smallref}"
export SCRIPTS_DIR REPO_DIR
# shellcheck disable=SC1091
source "${SCRIPTS_DIR}/common.sh"
# shellcheck disable=SC1091
source "${VENV}/bin/activate"
export OMP_NUM_THREADS=2
export PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/.edullm"
export SCORE_MAX_CHUNKS=0
echo "host=$(hostname) start=$(date -Is) job=${SLURM_JOB_ID:-} assemble ref=${REF_PATH}"
"${PYTHON}" "${OUT_DIR}/par_common.py" assemble --out "${OUT_DIR}"
echo "assembled progress.json at $(date -Is); running the final parity check + manifest"
"${PYTHON}" "${OUT_DIR}/score_reference_chunked.py" \
  --reference "${REF_PATH}" \
  --farmshare-dir "${REPO_DIR}/.edullm/farmshare" \
  --stage-root "${STAGE_ROOT}" \
  --output-root "${OUT_DIR}/table" \
  --work-dir "${OUT_DIR}/dataset-work"
echo "done $(date -Is)"
"${PYTHON}" -c 'import json,sys; m=json.load(open(sys.argv[1])); print("manifest complete=%s mean_ce=%s parity=%s/%s" % (m.get("complete"), m.get("mean_ce"), m.get("parity_max_abs_diff"), m.get("parity_mask_agreement")))' "${OUT_DIR}/table/manifest.json"
