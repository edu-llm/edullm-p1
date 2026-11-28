#!/usr/bin/env bash
# Whichever of the twin jobs (QOS normal and QOS gpu, same name) starts first runs the
# check; the other is cancelled. Slurm here rejects a QOS list, so two submissions stand in.
set -Eeuo pipefail
: "${OUT_DIR:?}" "${TAG:?}"
mkdir "${OUT_DIR}/lock-${TAG}" 2>/dev/null || { echo "twin already running; exiting"; exit 0; }
squeue -h --me -n "${SLURM_JOB_NAME}" -t PD -o %i | xargs -r scancel
exec bash "${OUT_DIR}/grad_fidelity_job.sbatch"
