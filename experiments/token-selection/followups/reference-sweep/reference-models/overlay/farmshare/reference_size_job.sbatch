#!/usr/bin/env bash
# Smaller Instruct references (190M, 60M): microbatch throughput sweep, then a
# smoke test of each arm's real launch path on the 1-GPU lane.
#
# Submitted by hand (1 GPU, qos=normal). Runs, in order: the token-selection
# unit tests, reference_size_bench.py for every (arm, rank microbatch) in
# SWEEP_<arm> (OOMs are recorded, not fatal), then launch.sh for each arm
# exactly as the 370M reference was launched (EDULLM_LOCAL=1, TRAIN_GPUS=1),
# with W&B disabled and RUN_ROOT inside BENCH_DIR, killed after SMOKE_MINUTES.
# A healthy smoke run writes the step-0 checkpoint, evaluates it with the
# 20-label suite, and trains a few steps. Nothing outside BENCH_DIR is written.
set -Eeuo pipefail
: "${RUN_DIR:?}"
: "${BENCH_DIR:?}"
cd "${RUN_DIR}"
SCRIPTS_DIR="${SCRIPTS_DIR:-${RUN_DIR}/scripts}"
# shellcheck disable=SC1091
source "${SCRIPTS_DIR}/common.sh"
# shellcheck disable=SC1091
source "${VENV}/bin/activate"

export PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/.edullm"
export EDULLM_INPUT_MANIFEST="${INPUT_MANIFEST}"
export WANDB_MODE=disabled

ARMS="${ARMS:-instruct-reference-60m instruct-reference-190m}"
SWEEP_STEPS="${SWEEP_STEPS:-6}"
SWEEP_WARMUP="${SWEEP_WARMUP:-2}"
SMOKE_MINUTES="${SMOKE_MINUTES:-22}"
declare -A SWEEP=(
  [instruct-reference-60m]="${SWEEP_60M:-16384 32768 65536 131072}"
  [instruct-reference-190m]="${SWEEP_190M:-16384 32768 65536}"
)

mkdir -p "${BENCH_DIR}"
echo "refsize repo=${REPO_DIR} commit=$(cat "${REPO_DIR}/.edullm/GIT_COMMIT" 2>/dev/null || echo unknown)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

"${PYTHON}" -m pytest -q -p no:cacheprovider "${REPO_DIR}/.edullm/tests/test_token_selection_370m.py" \
  -k "smaller_instruct or evaluator_picks or follow_up_arms or statically_assembles or identity"

if [[ "${SKIP_SWEEP:-0}" != "1" ]]; then
  for arm in ${ARMS}; do
    for mb in ${SWEEP[${arm}]}; do
      tag="${arm}-mb${mb}"
      echo "=== sweep ${tag} $(date -u +%FT%TZ)"
      "${PYTHON}" -m torch.distributed.run --standalone --nproc-per-node=1 \
        "${REPO_DIR}/.edullm/reference_size_bench.py" \
        --arm "${arm}" \
        --rank-microbatch-tokens "${mb}" \
        --steps "${SWEEP_STEPS}" \
        --warmup-steps "${SWEEP_WARMUP}" \
        --work-dir "${BENCH_DIR}/work-${tag}" \
        --result-json "${BENCH_DIR}/${tag}.json" \
        > "${BENCH_DIR}/${tag}.log" 2>&1 \
        && grep '^BENCH ' "${BENCH_DIR}/${tag}.log" | cut -c1-400 \
        || { echo "sweep ${tag} FAILED: $(grep -m1 -oE 'OutOfMemoryError|CUDA out of memory|Error[^ ]*' "${BENCH_DIR}/${tag}.log" || echo unknown)"; }
    done
  done
fi

for arm in ${ARMS}; do
  echo "=== smoke ${arm} $(date -u +%FT%TZ)"
  rc=0
  RUN_ROOT="${BENCH_DIR}/runs" ARM="${arm}" RECOVERY_MODE=fresh EDULLM_LOCAL=1 TRAIN_GPUS=1 \
    timeout --signal=INT --kill-after=60 "${SMOKE_MINUTES}m" bash "${SCRIPTS_DIR}/launch.sh" \
    > "${BENCH_DIR}/smoke-${arm}.log" 2>&1 || rc=$?
  root="${BENCH_DIR}/runs/${arm}"
  echo "smoke ${arm} exit=${rc} (124/130 = stopped by the time limit)"
  ls "${root}/checkpoints" 2>/dev/null | tr '\n' ' '; echo
  ls "${root}/progress/task_loss" 2>/dev/null | tr '\n' ' '; echo
  grep -E '\[step=[0-9]+/' "${BENCH_DIR}/smoke-${arm}.log" | tail -1
  grep -E 'TPS \(actual avg\)|GPU active mem \(GiB\)|MFU \(actual avg\)|data loading' "${BENCH_DIR}/smoke-${arm}.log" | tail -4
  grep -E 'Traceback|Error' "${BENCH_DIR}/smoke-${arm}.log" | grep -v UserWarning | tail -3
done
echo "=== done $(date -u +%FT%TZ)"
