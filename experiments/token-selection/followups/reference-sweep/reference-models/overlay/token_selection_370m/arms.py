"""Immutable scientific identities for the approved 370M arms.

Every arm below runs through the same entrypoint, the same
``TokenWeightedTrainModule``, and the same FarmShare 4xL40S hardware contract
(``PRODUCTION_WORLD_SIZE`` in ``recipe.py``). There is no RunPod path in this
tree: corpora are read from local FarmShare paths staged by ``farmshare/stage_local.py``, bound by the per-file sha256
recorded in this repository's ``datasets/manifests/<corpus>/outputs.json``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

Method = Literal[
    "rho_excess",
    "rel_ema",
    "middle_ppl",
    "attention_topk",
    "blade",
    "random",
    "full",
]

REGMIX = "pretrain/regmix-10b"
# BLADE's L_val stream, and the Instruct reference arm's own training corpus.
REFHQ_INSTRUCT = "pretrain/refhq-instruct"

# Symbolic reference contract, resolved to a local, materialized .pt file by
# farmshare/stage_local.py once instruct-reference has produced the
# checkpoint.
INSTRUCT_REFERENCE_CONTRACT = "instruct-reference-370m/checkpoints/step940"
# Symbolic contract for the offline per-instance reference-loss table (see
# token_selection_370m/reference_scores.py), resolved to a local directory by
# farmshare/score_reference.py once it has scored the whole RegMix corpus
# against the checkpoint above. RHO-1 and Perplexity both read it.
REFERENCE_SCORES_CONTRACT = "instruct-reference-370m-step940/regmix-10b-v1"


@dataclass(frozen=True)
class ArmSpec:
    name: str
    method: Method
    dataset_id: str
    run_id: str
    keep_fraction: float = 1.0
    max_tokens: Optional[int] = 9_900_000_000
    wandb_project_override: Optional[str] = None
    reference_contract: Optional[str] = None
    reference_scores_contract: Optional[str] = None
    ema_seed: Optional[Literal["zero"]] = None
    ema_tau: Optional[float] = None
    requires_refhq_stream: bool = False
    init_seed: int = 6198
    data_seed: int = 42
    rank_microbatch_tokens: int = 16_384
    # Follow-up arms only (see FOLLOW_UP_ARM_SPECS): train every step after
    # ``full_loss_from_step`` on all valid tokens, as the full-loss control
    # does, and start from ``branch_from``'s permanent checkpoint at exactly
    # that step instead of from scratch -- the two runs are identical up to
    # the switch, so replaying it would only re-derive the same weights.
    full_loss_from_step: Optional[int] = None
    branch_from: Optional[str] = None
    # ``TransformerConfig`` factory name. Every reported arm is olmo2_370M; only
    # the smaller Instruct references in REFERENCE_SIZE_ARM_SPECS differ.
    model: str = "olmo2_370M"

    def __post_init__(self) -> None:
        if (self.full_loss_from_step is None) != (self.branch_from is None):
            raise ValueError("full_loss_from_step and branch_from must be set together")
        if self.full_loss_from_step is not None:
            # Only methods with no state carried across steps: an EMA history
            # or attention baseline would silently stop advancing at the switch.
            if self.method not in ("rho_excess", "middle_ppl", "random"):
                raise ValueError(f"{self.method} cannot switch to full loss mid-run")
            if self.full_loss_from_step <= 0 or self.full_loss_from_step % 125:
                raise ValueError("full_loss_from_step must be a positive ladder step")

    @property
    def wandb_project(self) -> str:
        return self.wandb_project_override or "token-selection"


ARM_SPECS: dict[str, ArmSpec] = {
    # ---- Reference (trained in this study; no other trainer produces it) ----
    # Same "full" method / stock-equivalent loss as the full-loss control, just
    # on a different corpus and for a different step count.
    "instruct-reference": ArmSpec(
        "instruct-reference",
        "full",
        REFHQ_INSTRUCT,
        "instruct-reference-370m",
        keep_fraction=1.0,
        max_tokens=None,  # one whole-stream epoch of refhq-instruct's train split
    ),
    # ---- Reported arms: full-loss control, five selection arms, two random-control seeds ----
    "full-loss-control": ArmSpec(
        "full-loss-control",
        "full",
        REGMIX,
        "full-loss-control-regmix10b",
        keep_fraction=1.0,
    ),
    "rho-1": ArmSpec(
        "rho-1",
        "rho_excess",
        REGMIX,
        "rho-1-regmix10b",
        keep_fraction=0.6,
        reference_contract=INSTRUCT_REFERENCE_CONTRACT,
        reference_scores_contract=REFERENCE_SCORES_CONTRACT,
    ),
    "rel-ema-exp": ArmSpec(
        "rel-ema-exp",
        "rel_ema",
        REGMIX,
        "rel-ema-exp-regmix10b",
        keep_fraction=0.6,
        ema_seed="zero",
        ema_tau=300.0,
    ),
    "perplexity": ArmSpec(
        "perplexity",
        "middle_ppl",
        REGMIX,
        "perplexity-regmix10b",
        keep_fraction=0.6,
        reference_contract=INSTRUCT_REFERENCE_CONTRACT,
        reference_scores_contract=REFERENCE_SCORES_CONTRACT,
    ),
    "attention": ArmSpec(
        "attention",
        "attention_topk",
        REGMIX,
        "attention-regmix10b",
        keep_fraction=0.6,
    ),
    "blade": ArmSpec(
        "blade",
        "blade",
        REGMIX,
        "blade-regmix10b",
        keep_fraction=0.6,
        requires_refhq_stream=True,
        # BLADE holds both the proxy and the dynamic reference resident (plus
        # both optimizers) during its K-update sync; confirmed by a FarmShare
        # smoke test that 16Ki OOMs a 44 GiB L40S (39.47 GiB already in use,
        # short by 6.12 GiB for the lm_head logits of one more microbatch).
        rank_microbatch_tokens=8_192,
    ),
    "random-control": ArmSpec(
        "random-control",
        "random",
        REGMIX,
        "random-control-regmix10b",
        keep_fraction=0.6,
        init_seed=6198,
        data_seed=42,
    ),
    "random-control-seed69": ArmSpec(
        "random-control-seed69",
        "random",
        REGMIX,
        "random-control-seed69-regmix10b",
        keep_fraction=0.6,
        init_seed=12345,
        data_seed=69,
    ),
}


def _rho1_switch(step: int) -> ArmSpec:
    return ArmSpec(
        f"rho1-switch{step}",
        "rho_excess",
        REGMIX,
        f"rho1-switch{step}-regmix10b",
        keep_fraction=0.6,
        reference_contract=INSTRUCT_REFERENCE_CONTRACT,
        reference_scores_contract=REFERENCE_SCORES_CONTRACT,
        full_loss_from_step=step,
        branch_from="rho-1",
    )


# Follow-ups, kept apart from the nine reported arms above: RHO-1's selection
# through a fixed step, then full loss to the end of the same 2360-step run.
FOLLOW_UP_ARM_SPECS: dict[str, ArmSpec] = {
    spec.name: spec for spec in (_rho1_switch(625), _rho1_switch(1000))
}


def _instruct_reference(model: str, size: str, rank_microbatch_tokens: int) -> ArmSpec:
    return ArmSpec(
        f"instruct-reference-{size}",
        "full",
        REFHQ_INSTRUCT,
        f"instruct-reference-{size}",
        keep_fraction=1.0,
        max_tokens=None,
        rank_microbatch_tokens=rank_microbatch_tokens,
        model=model,
    )


# Cheaper Instruct references: instruct-reference's exact recipe (corpus, one
# epoch, 940 steps, global batch, LR schedule, seeds, checkpoint ladder) with
# only the model config swapped. The rank microbatch is a throughput setting
# (gradient accumulation over the same global batch), sized to fill a 44 GiB
# L40S for each model.
REFERENCE_SIZE_ARM_SPECS: dict[str, ArmSpec] = {
    spec.name: spec
    for spec in (
        _instruct_reference("olmo2_190M", "190m", 32_768),
        _instruct_reference("olmo2_60M", "60m", 32_768),
    )
}


def all_arm_names() -> tuple[str, ...]:
    return (*ARM_SPECS, *FOLLOW_UP_ARM_SPECS, *REFERENCE_SIZE_ARM_SPECS)


def get_arm(name: str) -> ArmSpec:
    spec = ARM_SPECS.get(name) or FOLLOW_UP_ARM_SPECS.get(name) or REFERENCE_SIZE_ARM_SPECS.get(name)
    if spec is None:
        raise ValueError(
            f"unknown token-selection arm {name!r}; expected one of {sorted(all_arm_names())}"
        )
    return spec
