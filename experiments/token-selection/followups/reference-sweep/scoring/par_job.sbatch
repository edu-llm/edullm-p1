#!/usr/bin/env bash
# One job = one 65,536-row chunk, chosen at run time by an atomic claim, so chunks are scored
# in parallel by however many jobs the cluster lets run. Each job queues its own successor
# (afterany) before it works, and the job that finishes the last chunk submits the assembly job.
set -Eeuo pipefail
: "${RUN_DIR:?}" "${OUT_DIR:?}" "${REF_PATH:?}"
CHAIN="${CHAIN:-0}"; SEQ="${SEQ:-0}"; MAX_SEQ="${MAX_SEQ:-80}"; MAX_FAILS="${MAX_FAILS:-6}"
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
PAR="${OUT_DIR}/parallel"
echo "host=$(hostname) start=$(date -Is) job=${SLURM_JOB_ID:-} chain=${CHAIN} seq=${SEQ} ref=${REF_PATH}"

maybe_assemble() {
  if "${PYTHON}" "${OUT_DIR}/par_common.py" all_done --out "${OUT_DIR}"; then
    if mkdir "${PAR}/assemble.lock" 2>/dev/null; then
      if A=$(bash "${OUT_DIR}/asm_submit.sh"); then echo "all chunks done; submitted assemble job ${A}"
      else echo "WARNING: all chunks done but the assemble job could not be submitted"; fi
    fi
  fi
}

idx=$("${PYTHON}" "${OUT_DIR}/par_common.py" claim --out "${OUT_DIR}" --job "${SLURM_JOB_ID}")
echo "claim -> ${idx}"
case "${idx}" in
  NONE) echo "no chunk left to claim; this chain ends"; exit 0 ;;
  ASSEMBLE) maybe_assemble; exit 0 ;;
esac

fails=$(cat "${PAR}/fails" 2>/dev/null || echo 0)
if (( fails >= MAX_FAILS )); then echo "${fails} failed jobs in a row; chain stopped"; exit 3; fi

NEXT=""
if (( SEQ + 1 < MAX_SEQ )) && "${PYTHON}" "${OUT_DIR}/par_common.py" has_unclaimed --out "${OUT_DIR}"; then
  for _try in 1 2 3; do
    if NEXT=$(bash "${OUT_DIR}/par_submit.sh" "${CHAIN}" "$((SEQ + 1))" "${SLURM_JOB_ID}"); then break; fi
    NEXT=""; sleep 5
  done
  if [[ -n "${NEXT}" ]]; then echo "queued successor ${NEXT}"; else echo "WARNING: could not queue a successor"; fi
fi

rc=0
"${PYTHON}" "${OUT_DIR}/slice_worker.py" \
  --reference "${REF_PATH}" \
  --farmshare-dir "${REPO_DIR}/.edullm/farmshare" \
  --chunk-index "${idx}" \
  --par-dir "${PAR}" \
  --main-table "${OUT_DIR}/table/scores.f32" \
  --stage-root "${STAGE_ROOT}" || rc=$?
echo "python exit=${rc} end=$(date -Is)"
if (( rc == 0 )); then echo 0 > "${PAR}/fails"; else echo "$((fails + 1))" > "${PAR}/fails"; fi
if (( rc == 0 )); then maybe_assemble; fi
exit "${rc}"
