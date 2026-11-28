#!/usr/bin/env bash
# Launch one token-selection arm after staging completes.
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"
# shellcheck disable=SC1091
source "${VENV}/bin/activate"

ARM="${ARM:-attention}"
RECOVERY_MODE="${RECOVERY_MODE:-fresh}"

[[ -f "${INPUT_MANIFEST}" ]] || {
  echo "stage inputs first: ${INPUT_MANIFEST}" >&2
  exit 2
}
if [[ -f "${WANDB_ENV_FILE}" ]]; then
  # shellcheck disable=SC1090
  source "${WANDB_ENV_FILE}"
fi
[[ -n "${WANDB_API_KEY:-}" ]] || {
  echo "WANDB_API_KEY is required (${WANDB_ENV_FILE})" >&2
  exit 2
}

export PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/.edullm"
ARM="${ARM}" "${PYTHON}" -c \
  'import os; from token_selection_370m.arms import get_arm; get_arm(os.environ["ARM"])' \
  >/dev/null

arm_root="${RUN_ROOT}/${ARM}"
mkdir -p "${arm_root}"/{checkpoints,work,progress}
identity_file="${arm_root}/run.env"
shopt -s nullglob dotglob
checkpoint_entries=("${arm_root}/checkpoints"/*)
shopt -u nullglob dotglob
case "${RECOVERY_MODE}" in
  fresh)
    if [[ -e "${identity_file}" || ${#checkpoint_entries[@]} -ne 0 ]]; then
      echo "fresh run refuses existing state under ${arm_root}" >&2
      exit 2
    fi
    umask 077
    run_name="token-selection-${ARM}-farmshare-$(date -u +%Y%m%d-%H%M%S)"
    wandb_id="$("${PYTHON}" -c 'import secrets; print(secrets.token_hex(16))')"
    printf "export EDULLM_RUN_ID='%s'\nexport WANDB_RUN_ID='%s'\n" \
      "${run_name}" "${wandb_id}" > "${identity_file}"
    export WANDB_RESUME=never
    recovery=()
    ;;
  resume)
    [[ -f "${identity_file}" ]] || {
      echo "resume requires ${identity_file}" >&2
      exit 2
    }
    export WANDB_RESUME=must
    recovery=(--resume)
    ;;
  retry-start)
    [[ -f "${identity_file}" ]] || {
      echo "retry-start requires ${identity_file}" >&2
      exit 2
    }
    shopt -s nullglob
    step_entries=("${arm_root}/checkpoints"/step*)
    shopt -u nullglob
    [[ ${#step_entries[@]} -eq 0 ]] || {
      echo "retry-start is only valid before the first checkpoint; use resume" >&2
      exit 2
    }
    rm -f \
      "${arm_root}/checkpoints/run_fingerprint.json" \
      "${arm_root}/progress/run_identity.json"
    export WANDB_RESUME=allow
    recovery=()
    ;;
  branch)
    # A follow-up arm's first launch: start from its parent's permanent
    # checkpoint at the switch step. Re-running before the arm has written a
    # checkpoint of its own is allowed (it reuses the same W&B run); after
    # that, continue with RECOVERY_MODE=resume like any other arm.
    read -r parent switch_step < <(ARM="${ARM}" "${PYTHON}" -c \
      'import os; from token_selection_370m.arms import get_arm; a = get_arm(os.environ["ARM"]); print(a.branch_from or "", a.full_loss_from_step or "")')
    [[ -n "${parent}" && -n "${switch_step}" ]] || {
      echo "${ARM} is not a follow-up arm with a branch parent" >&2
      exit 2
    }
    branch_checkpoint="${RUN_ROOT}/${parent}/checkpoints/step${switch_step}"
    parent_results="${RUN_ROOT}/${parent}/progress/task_loss"
    [[ -f "${branch_checkpoint}/model_and_optim/.metadata" ]] || {
      echo "parent checkpoint is not materialized: ${branch_checkpoint}" >&2
      exit 2
    }
    [[ -f "${parent_results}/step${switch_step}_task_loss.json" ]] || {
      echo "parent has no step-${switch_step} eval: ${parent_results}" >&2
      exit 2
    }
    shopt -s nullglob
    step_entries=("${arm_root}/checkpoints"/step*)
    shopt -u nullglob
    [[ ${#step_entries[@]} -eq 0 ]] || {
      echo "branch is only valid before the arm's first own checkpoint; use resume" >&2
      exit 2
    }
    # The parent's W&B run, whose steps 0..switch the entrypoint replays into
    # this arm's own run so its curves are complete from step 0.
    [[ -f "${RUN_ROOT}/${parent}/run.env" ]] || {
      echo "parent has no ${RUN_ROOT}/${parent}/run.env (its W&B run id)" >&2
      exit 2
    }
    parent_wandb_id="$(source "${RUN_ROOT}/${parent}/run.env"; printf '%s' "${WANDB_RUN_ID:-}")"
    [[ -n "${parent_wandb_id}" ]] || {
      echo "parent run.env has no WANDB_RUN_ID" >&2
      exit 2
    }
    export EDULLM_PARENT_WANDB_RUN_ID="${parent_wandb_id}"
    umask 077
    if [[ -f "${identity_file}" ]]; then
      export WANDB_RESUME=allow
    else
      run_name="token-selection-${ARM}-farmshare-$(date -u +%Y%m%d-%H%M%S)"
      wandb_id="$("${PYTHON}" -c 'import secrets; print(secrets.token_hex(16))')"
      printf "export EDULLM_RUN_ID='%s'\nexport WANDB_RUN_ID='%s'\n" \
        "${run_name}" "${wandb_id}" > "${identity_file}"
      export WANDB_RESUME=never
    fi
    rm -f \
      "${arm_root}/checkpoints/run_fingerprint.json" \
      "${arm_root}/progress/run_identity.json"
    # The arm is the parent model through the switch, so it inherits the
    # parent's evals up to and including that step, and marks the switch step
    # durable so the task-loss callback doesn't wait for a step-${switch_step}
    # checkpoint inside this arm's own (empty) save folder.
    mkdir -p "${arm_root}/progress/task_loss"
    for result in "${parent_results}"/step*_task_loss.json; do
      step="${result##*/step}"
      step="${step%_task_loss.json}"
      [[ "${step}" =~ ^[0-9]+$ ]] && (( step <= switch_step )) || continue
      cp -p "${result}" "${arm_root}/progress/task_loss/"
    done
    BRANCH_CHECKPOINT="${branch_checkpoint}" PROGRESS_DIR="${arm_root}/progress" \
      SWITCH_STEP="${switch_step}" "${PYTHON}" -c \
      'import os
from production_contract.checkpoint import write_last_durable_step
write_last_durable_step(
    os.environ["PROGRESS_DIR"],
    int(os.environ["SWITCH_STEP"]),
    extra={"branched_from": os.environ["BRANCH_CHECKPOINT"]},
)'
    recovery=(--branch-checkpoint "${branch_checkpoint}")
    ;;
  *)
    echo "RECOVERY_MODE must be fresh, retry-start, resume, or branch" >&2
    exit 2
  ;;
esac
# shellcheck disable=SC1090
source "${identity_file}"

export EDULLM_INPUT_MANIFEST="${INPUT_MANIFEST}"
# Production never pre-sets WANDB_MODE, so this stays "online" there; a
# smoke test can export WANDB_MODE=offline before invoking this script.
export WANDB_MODE="${WANDB_MODE:-online}"

# Every production launch runs at TRAIN_GPUS=4, matching recipe.py's
# PRODUCTION_WORLD_SIZE exactly, so the entrypoint's topology assertion
# always passes here. EDULLM_LOCAL=1 bypasses that assertion for a smoke
# test at a different GPU count; set it (and, if running eval there,
# TASK_LOSS_NPROC) yourself before invoking this script, it is never set
# automatically.

exec "${PYTHON}" -m torch.distributed.run --standalone --nproc-per-node="${TRAIN_GPUS}" \
  "${REPO_DIR}/.edullm/token_selection_entrypoint.py" \
  --arm "${ARM}" \
  --save-folder "${arm_root}/checkpoints" \
  --work-dir "${arm_root}/work" \
  --progress-dir "${arm_root}/progress" \
  --task-loss-script "${REPO_DIR}/.edullm/eval_task_loss_olmo_core.py" \
  "${recovery[@]}"
