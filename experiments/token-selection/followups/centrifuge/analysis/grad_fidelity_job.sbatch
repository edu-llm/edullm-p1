#!/usr/bin/env bash
# 1-GPU gradient fidelity check: regular RHO-1 trainer vs the maximally optimized one
# (Centrifuge + 32Ki microbatch) at checkpoints of the reported rho-1 run. Read-only.
set -Eeuo pipefail
: "${RUN_DIR:?}" "${OUT_DIR:?}" "${STEPS:?}" "${TAG:?}"
cd "${RUN_DIR}"
STEPS="$(printf '%s' "${STEPS}" | tr -d "'" | tr '+,' '  ')"  # sbatch --export cannot carry spaces: accept 125+625+...
SCRIPTS_DIR="${SCRIPTS_DIR:-${RUN_DIR}/scripts}"
REPO_DIR="${REPO_DIR:-${RUN_DIR}/OLMo-core-cf}"
source "${SCRIPTS_DIR}/common.sh"
source "${VENV}/bin/activate"
export PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/.edullm"
export EDULLM_INPUT_MANIFEST="${RUN_DIR}/inputs/centrifuge/ready.json" WANDB_MODE=disabled
echo "host=$(hostname) steps=${STEPS} repeat=${REPEAT:-0}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "no GPU visible (expected only in PREFLIGHT=1)"
# What the reported run logged at step s+1 (the step that trained on batch s).
LOG="${RUN_DIR}/logs/train-rho-1-1767877.out"
if [[ -f "${LOG}" ]]; then for s in ${STEPS}; do
  n=$((s + 1))
  awk -v pat="\\[step=${n}/2360" -v nxt="\\[step=$((n + 1))/2360" \
    '$0 ~ pat {on=1; next} $0 ~ nxt {on=0} on && /train\/CE loss/ {print "logged step '"${n}"': " $0}' "${LOG}" | sed 's/^ *//' | head -3
done; else echo "reported-run log not found (${LOG}); skipping the logged-CE lines"; fi
"${PYTHON}" -m torch.distributed.run --standalone --nproc-per-node=1 \
  "${GF_DIR:-${OUT_DIR}}/${GF_SCRIPT:-grad_fidelity.py}" \
  --edullm-dir "${REPO_DIR}/.edullm" --runs-dir "${RUN_DIR}/runs" --out-dir "${OUT_DIR}" \
  --steps ${STEPS} --tag "${TAG}" $([[ "${REPEAT:-0}" == 1 ]] && echo --repeat) $([[ "${PREFLIGHT:-0}" == 1 ]] && echo --preflight)
