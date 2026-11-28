"""Replay a parent arm's W&B history into a branched follow-up run.

A follow-up arm (``ArmSpec.branch_from``) starts from its parent's checkpoint at
the switch step, so its own W&B run would otherwise begin at that step. Before
the first training step, this copies the parent's logged points for steps
0..switch (train metrics and evals) into the follow-up's run at their original
steps, so the follow-up's curves are complete from step 0. Those points are the
parent's own: the two runs are the same model through the switch.

W&B drops any point whose step is behind the highest step already logged, so
this can only ever happen at the start of a run. It therefore fails closed, and
cross-checks the parent's eval points against the task-loss results already
copied beside the follow-up, rather than letting a missing or wrong history
become permanent.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Callable, ClassVar, Mapping, Optional, Sequence

from olmo_core.distributed.utils import get_rank
from olmo_core.train.callbacks import Callback

from production_contract.task_loss import task_loss_metrics, validate_task_loss_result
from production_contract.wandb_artifacts import wandb_run_from_trainer

log = logging.getLogger(__name__)

LADDER_INTERVAL = 125
MIN_TRAIN_STEP_COVERAGE = 0.9
TRAIN_KEY = "train/CE loss"
EVAL_KEY = "eval/macro_bpb"
EVAL_TOLERANCE = 1e-6


def fetch_parent_history(path: str, max_step: int) -> list[dict[str, Any]]:
    """Every row the parent's W&B run logged for steps 0..max_step (read-only)."""
    import wandb

    run = wandb.Api(timeout=120).run(path)
    return [
        dict(row)
        for row in run.scan_history(min_step=0, max_step=int(max_step) + 1, page_size=1000)
    ]


def merge_history(rows: Sequence[Mapping[str, Any]], max_step: int) -> dict[int, dict[str, float]]:
    """Rows sharing a step merged; only finite numbers kept; W&B-internal keys dropped."""
    merged: dict[int, dict[str, float]] = {}
    for row in rows:
        step = row.get("_step")
        if isinstance(step, bool) or not isinstance(step, (int, float)):
            continue
        if step < 0 or step > max_step:
            continue
        target = merged.setdefault(int(step), {})
        for key, value in row.items():
            if key.startswith("_") or isinstance(value, bool):
                continue
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                continue
            target[key] = value
    return {step: metrics for step, metrics in merged.items() if metrics}


def verify_history(
    merged: Mapping[int, Mapping[str, float]], results_dir: Path, branch_step: int
) -> None:
    """Fail unless the history is the parent's, complete through ``branch_step``."""
    results_dir = Path(results_dir)
    for step in range(0, branch_step + 1, LADDER_INTERVAL):
        local = validate_task_loss_result(results_dir / f"step{step}_task_loss.json")
        expected = task_loss_metrics(local)[EVAL_KEY]
        logged = merged.get(step, {}).get(EVAL_KEY)
        if logged is None:
            raise ValueError(f"parent W&B history has no {EVAL_KEY} at step {step}")
        if abs(logged - expected) > EVAL_TOLERANCE:
            raise ValueError(
                f"parent W&B {EVAL_KEY} at step {step} ({logged}) does not match the "
                f"copied task-loss result ({expected}): wrong parent run?"
            )
    covered = sum(1 for step in range(1, branch_step + 1) if TRAIN_KEY in merged.get(step, {}))
    if covered < MIN_TRAIN_STEP_COVERAGE * branch_step:
        raise ValueError(
            f"parent W&B history has {TRAIN_KEY} at only {covered} of steps 1..{branch_step}"
        )


def replay_history(run: Any, merged: Mapping[int, Mapping[str, float]]) -> int:
    """Log each merged step in order; returns the number of steps logged."""
    for step in sorted(merged):
        run.log(dict(merged[step]), step=step)
    return len(merged)


class ParentHistoryReplayCallback(Callback):
    """Copies the parent's steps 0..``branch_step`` into this run, once, before training."""

    # Below every priority-0 callback, so WandBCallback.pre_train has already
    # started the run when this runs.
    priority: ClassVar[int] = -1

    def __init__(
        self,
        *,
        parent_run_id: str,
        branch_from: str,
        branch_step: int,
        results_dir: str | Path,
        fetch: Optional[Callable[[str, int], list[dict[str, Any]]]] = None,
    ) -> None:
        self.parent_run_id = str(parent_run_id)
        self.branch_from = str(branch_from)
        self.branch_step = int(branch_step)
        self.results_dir = Path(results_dir)
        self._fetch = fetch or fetch_parent_history

    def pre_train(self) -> None:
        wandb_callback = self.trainer.callbacks.get("wandb")
        if get_rank() != 0 or wandb_callback is None or not getattr(wandb_callback, "enabled", True):
            return
        run = wandb_run_from_trainer(self.trainer)
        if run is None:
            raise RuntimeError("W&B run is not started; cannot replay the parent's history")
        path = f"{run.entity}/{run.project}/{self.parent_run_id}"
        merged = merge_history(self._fetch(path, self.branch_step), self.branch_step)
        verify_history(merged, self.results_dir, self.branch_step)
        run.config.update(
            {
                "branch_from": self.branch_from,
                "full_loss_from_step": self.branch_step,
                "branch_parent_wandb_run": path,
            },
            allow_val_change=True,
        )
        logged = replay_history(run, merged)
        log.info(f"Replayed {logged} steps of {path} (steps 0..{self.branch_step}) into this run")
