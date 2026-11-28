#!/usr/bin/env bash
# Validation of the per-chunk worker: re-score chunk 0 into a PRIVATE file (the main table is
# never touched) and compare its hash with the hash the sequential run recorded for chunk 0.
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
echo "host=$(hostname) start=$(date -Is) job=${SLURM_JOB_ID:-} TEST chunk 0 ref=${REF_PATH}"
"${PYTHON}" "${OUT_DIR}/slice_worker.py" \
  --reference "${REF_PATH}" \
  --farmshare-dir "${REPO_DIR}/.edullm/farmshare" \
  --chunk-index 0 \
  --par-dir "${OUT_DIR}/parallel-test" \
  --stage-root "${STAGE_ROOT}"
"${PYTHON}" - "${OUT_DIR}" <<'PY'
import json, sys
out = sys.argv[1]
main = json.load(open(f"{out}/table/progress.json"))["chunk_sha256"][0]
test = json.load(open(f"{out}/parallel-test/chunk-00000/manifest.json"))
print("main chunk0 sha256 :", main)
print("test chunk0 sha256 :", test["chunk_sha256"][0], "| complete:", test["complete"], "| rows:", test["rows"])
print("parity (private run):", test.get("parity_max_abs_diff"), test.get("parity_mask_agreement"))
print("RESULT:", "MATCH" if test["chunk_sha256"][0] == main else "MISMATCH")
PY
echo "done $(date -Is)"
