"""The centrifuge arms differ from "rho-1" only in the backward, microbatch and logging."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

EDULLM_ROOT = Path(__file__).resolve().parents[1]
if str(EDULLM_ROOT) not in sys.path:
    sys.path.insert(0, str(EDULLM_ROOT))

from token_selection_370m import recipe  # noqa: E402
from token_selection_370m.arms import ARM_SPECS, get_arm  # noqa: E402

CENTRIFUGE_ARMS = {"rho-1-cf32k": 32_768, "rho-1-cf16k": 16_384}


def test_centrifuge_arms_are_rho1_with_only_backward_microbatch_and_logging_changed():
    base = get_arm("rho-1")
    for name, microbatch in CENTRIFUGE_ARMS.items():
        arm = get_arm(name)
        assert arm.centrifuge and arm.rank_microbatch_tokens == microbatch
        assert arm.wandb_project == "token-selection-centrifuge"
        assert arm.run_id == f"{name}-regmix10b"
        assert dataclasses.replace(
            arm,
            name=base.name,
            run_id=base.run_id,
            wandb_project_override=base.wandb_project_override,
            rank_microbatch_tokens=base.rank_microbatch_tokens,
            centrifuge=False,
        ) == base


def test_no_other_arm_uses_centrifuge():
    assert {name for name, arm in ARM_SPECS.items() if arm.centrifuge} == set(CENTRIFUGE_ARMS)


def test_centrifuge_microbatches_divide_the_global_batch_on_4_gpus():
    for microbatch in CENTRIFUGE_ARMS.values():
        assert microbatch % recipe.SEQUENCE_LENGTH == 0
        assert recipe.GLOBAL_BATCH_TOKENS % (microbatch * 4) == 0


def test_recipe_installs_centrifuge_only_for_opted_in_arms():
    source = Path(recipe.__file__).read_text()
    assert "if arm.centrifuge:" in source
    assert "centrifuge.install(model)" in source
    assert 'getattr(model, "_centrifuge_installed", False)' in source
    assert '**({"centrifuge": True} if arm.centrifuge else {})' in source
