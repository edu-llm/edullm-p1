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
    # Route the training backward through token_selection_370m.centrifuge (sparse
    # backward over kept tokens only; an approximate gradient, see that module).
    centrifuge: bool = False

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


# RHO-1 with the Centrifuge sparse backward (rho-1-cf32k / rho-1-cf16k): a
# wall-clock comparison against the standard dense-backward "rho-1" run. Same
# method, keep fraction, corpus, seeds, student and reference-score table; the
# backward skips dropped tokens (no gradient into their K/V), which frees enough
# memory to double the rank microbatch. cf16k keeps the production microbatch
# as a fallback if 32Ki does not fit on 4 GPUs. Logged to their own W&B project
# so they cannot be mistaken for reported arms.
from dataclasses import replace as _replace  # noqa: E402

for _name, _microbatch in (("rho-1-cf32k", 32_768), ("rho-1-cf16k", 16_384)):
    ARM_SPECS[_name] = _replace(
        ARM_SPECS["rho-1"],
        name=_name,
        run_id=f"{_name}-regmix10b",
        wandb_project_override="token-selection-centrifuge",
        rank_microbatch_tokens=_microbatch,
        centrifuge=True,
    )


def get_arm(name: str) -> ArmSpec:
    try:
        return ARM_SPECS[name]
    except KeyError:
        raise ValueError(
            f"unknown token-selection arm {name!r}; expected one of {sorted(ARM_SPECS)}"
        ) from None
