#!/usr/bin/env python3
"""Throughput benchmark for an Instruct-reference arm at a given rank microbatch.

Trains the arm's exact model and loss ("full" through ``TokenWeightedTrainModule``,
HSDP bf16, compiled blocks, the 4,194,304-token global batch) on its own corpus
for a fixed number of steps from a fresh initialization, with no checkpoints, no
W&B and no evals, and reports steady-state throughput and peak GPU memory. Used
to pick each reference size's ``rank_microbatch_tokens`` (gradient accumulation
over the same global batch, so it changes speed, not the optimization).

Run under torchrun (``--nproc-per-node`` 1, matching the reference's 1-GPU lane),
with ``EDULLM_INPUT_MANIFEST`` pointing at the staged ``ready.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

EDULLM_DIR = Path(__file__).resolve().parent
if str(EDULLM_DIR) not in sys.path:
    sys.path.insert(0, str(EDULLM_DIR))

from token_selection_370m.arms import get_arm  # noqa: E402
from token_selection_370m.recipe import (  # noqa: E402
    GLOBAL_BATCH_TOKENS,
    SEQUENCE_LENGTH,
    _custom_module,
    _loader,
    _train_module_config,
    total_steps,
)
from token_selection_entrypoint import resolve_corpus, runtime_environment  # noqa: E402


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    result.add_argument("--arm", required=True)
    result.add_argument("--rank-microbatch-tokens", type=int, default=None)
    result.add_argument("--steps", type=int, required=True)
    result.add_argument("--warmup-steps", type=int, default=2)
    result.add_argument("--work-dir", type=Path, required=True)
    result.add_argument("--result-json", type=Path, required=True)
    return result


def _timer_callback(args, report_base: dict[str, Any]):
    import torch

    from olmo_core.distributed.utils import get_rank
    from olmo_core.train.callbacks import Callback

    class BenchTimerCallback(Callback):
        priority = -100

        def __init__(self) -> None:
            self.start: Optional[float] = None
            self.marks: list[float] = []

        def pre_train(self) -> None:
            torch.cuda.synchronize()
            self.start = time.perf_counter()

        def post_step(self) -> None:
            torch.cuda.synchronize()
            self.marks.append(time.perf_counter())

        def post_train(self) -> None:
            assert self.start is not None
            durations = [b - a for a, b in zip([self.start, *self.marks[:-1]], self.marks)]
            steady = durations[args.warmup_steps :]
            tps = GLOBAL_BATCH_TOKENS * len(steady) / sum(steady) if steady else None
            report = {
                **report_base,
                "step_seconds": durations,
                "steady_seconds_per_step": (sum(steady) / len(steady)) if steady else None,
                "steady_tokens_per_second": tps,
                "model_tflops_per_second": (
                    tps * report_base["train_flops_per_token"] / 1e12 if tps else None
                ),
                "max_memory_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "max_memory_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                "gpu_memory_gib": torch.cuda.get_device_properties(0).total_memory / 2**30,
            }
            if tps:
                report["projected_hours_for_run"] = report["total_steps"] * report["steady_seconds_per_step"] / 3600
            if get_rank() == 0:
                args.result_json.parent.mkdir(parents=True, exist_ok=True)
                args.result_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                print("BENCH " + json.dumps({k: v for k, v in report.items() if k != "step_seconds"}), flush=True)

    return BenchTimerCallback()


def main() -> None:
    args = parser().parse_args()
    if args.steps <= args.warmup_steps:
        raise SystemExit("--steps must exceed --warmup-steps")
    arm = get_arm(args.arm)
    microbatch = args.rank_microbatch_tokens or arm.rank_microbatch_tokens
    if GLOBAL_BATCH_TOKENS % microbatch or microbatch % SEQUENCE_LENGTH:
        raise SystemExit(f"rank microbatch {microbatch} must divide {GLOBAL_BATCH_TOKENS}")
    corpus = resolve_corpus(
        dataset_id=arm.dataset_id,
        version=os.environ.get("EDULLM_DATASET_VERSION", "latest"),
        tokenizer_id="tokenizer/dolma2-bpe",
    )

    import torch

    from olmo_core.nn.transformer import TransformerConfig
    from olmo_core.train import Duration, LoadStrategy, TrainerConfig
    from olmo_core.train.callbacks import CheckpointerCallback
    from olmo_core.train import prepare_training_environment, teardown_training_environment
    from olmo_core.utils import seed_all

    from token_selection_370m.train_module import TokenSelectionConfig

    prepare_training_environment(seed=6198)
    try:
        torch.set_float32_matmul_precision("high")
        seed_all(6198)
        model_config = getattr(TransformerConfig, arm.model)(
            vocab_size=corpus.tokenizer.padded_vocab_size(), init_seed=arm.init_seed
        )
        model = model_config.build(init_device="meta")
        matmul_params = model_config.num_non_embedding_params + model_config.d_model * model_config.vocab_size
        forward_flops = 2 * matmul_params + 4 * model_config.n_layers * SEQUENCE_LENGTH * model_config.d_model
        steps_for_run = total_steps(int(arm.max_tokens or corpus.rows or 0))
        selection = TokenSelectionConfig(
            method=arm.method,
            keep_fraction=arm.keep_fraction,
            total_steps=args.steps,
            seed=arm.data_seed,
        )
        train_module = _custom_module(model, _train_module_config(microbatch), selection)
        loader = _loader(
            corpus, work_dir=args.work_dir / "data", seed=arm.data_seed,
            process_group=train_module.dp_process_group,
        )
        report_base = {
            "arm": arm.name,
            "model": arm.model,
            "rank_microbatch_tokens": microbatch,
            "global_batch_tokens": GLOBAL_BATCH_TOKENS,
            "steps": args.steps,
            "warmup_steps": args.warmup_steps,
            "total_steps": steps_for_run,
            "train_flops_per_token": 3 * forward_flops,
            "environment": runtime_environment(),
        }
        trainer = (
            TrainerConfig(
                save_folder=str(args.work_dir / "unused-save-folder"),
                work_dir=str(args.work_dir / "trainer"),
                load_strategy=LoadStrategy.never,
                max_duration=Duration.steps(args.steps),
                no_checkpoints=True,
            )
            .with_callback("checkpointer", CheckpointerCallback(enabled=False))
            .with_callback("bench_timer", _timer_callback(args, report_base))
            .build(train_module, loader)
        )
        trainer.fit()
    finally:
        teardown_training_environment()


if __name__ == "__main__":
    main()
