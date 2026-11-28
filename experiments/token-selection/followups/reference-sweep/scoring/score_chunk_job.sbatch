#!/usr/bin/env bash
# One job = one resume-safe chunk (SCORE_MAX_CHUNKS, default 1) of a full-corpus reference-scoring
# pass. Each job queues its own successor (afterany) before it starts working, so the chain needs
# only two Slurm submissions at a time, and stops itself when the table is complete, when two
# consecutive jobs make no progress (MAX_FAILS), or after MAX_SEQ jobs.
set -Eeuo pipefail
: "${RUN_DIR:?}" "${OUT_DIR:?}" "${REF_PATH:?}"
SEQ="${SEQ:-0}"; MAX_SEQ="${MAX_SEQ:-100}"; MAX_FAILS="${MAX_FAILS:-3}"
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
export SCORE_MAX_CHUNKS="${SCORE_MAX_CHUNKS:-1}"
echo "host=$(hostname) start=$(date -Is) job=${SLURM_JOB_ID:-} seq=${SEQ} ref=${REF_PATH}"

manifest="${OUT_DIR}/table/manifest.json"
is_complete() {
  "${PYTHON}" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("complete") else 1)' "${manifest}" 2>/dev/null
}
if is_complete; then echo "table already complete; chain ends"; exit 0; fi

# Progress guard: if the previous job in the chain did not advance next_row, count a failure.
cur=$("${PYTHON}" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("next_row",0))' "${OUT_DIR}/table/progress.json" 2>/dev/null || echo 0)
prev=$(cat "${OUT_DIR}/last_next_row" 2>/dev/null || echo -1)
fails=$(cat "${OUT_DIR}/fails" 2>/dev/null || echo 0)
if [[ "${cur}" == "${prev}" ]]; then fails=$((fails + 1)); else fails=0; fi
echo "${cur}" > "${OUT_DIR}/last_next_row"; echo "${fails}" > "${OUT_DIR}/fails"
echo "next_row=${cur} consecutive_no_progress=${fails}"
if (( fails >= MAX_FAILS )); then echo "no progress in ${fails} consecutive jobs; chain stopped"; exit 3; fi

NEXT=""
if (( SEQ + 1 < MAX_SEQ )); then
  for _try in 1 2 3; do
    if NEXT=$(bash "${OUT_DIR}/chain_submit.sh" "$((SEQ + 1))" "${SLURM_JOB_ID}"); then break; fi
    NEXT=""; sleep 5
  done
  if [[ -n "${NEXT}" ]]; then echo "queued successor ${NEXT}"; else echo "WARNING: could not queue a successor; the chain ends after this job"; fi
fi

rc=0
"${PYTHON}" "${OUT_DIR}/score_reference_chunked.py" \
  --reference "${REF_PATH}" \
  --farmshare-dir "${REPO_DIR}/.edullm/farmshare" \
  --stage-root "${STAGE_ROOT}" \
  --output-root "${OUT_DIR}/table" \
  --work-dir "${OUT_DIR}/dataset-work" || rc=$?
echo "python exit=${rc} end=$(date -Is)"
if is_complete; then
  echo "table complete"
  if [[ -n "${NEXT}" ]]; then scancel "${NEXT}" || true; fi
fi
exit "${rc}"
