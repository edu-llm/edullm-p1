#!/usr/bin/env python3
"""Per-item OLMES task-loss bpb for the token-selection 370M final checkpoints (follow-up 5).

The paper's task-loss eval (``eval_task_loss_olmo_core.py``) saves only the 20
per-label averages. This wrapper imports that script's own functions unchanged
(``build_eval_config``, ``build_label_evaluator``, ``build_model``,
``load_model``, ``model_logits``, ``require_suite``, ``TASK_LABELS``) and runs
the same suite with the same settings -- device_eval_batch_size=1, bf16
autocast, torch SDPA, every one of the 40,582 items -- on one GPU, but keeps
``evaluator.eval_metric.loglikelihoods`` (doc_id, cont_id, bpb) before
``compute()`` reduces it. Rows are deduped by doc_id exactly as
``ICLMetric.compute()`` does (first occurrence kept; with world_size=1 the
DistributedSampler adds no padding duplicates anyway).

Outputs, per run, under ``--out-dir/item5/<arm>/``:
  step<N>_items.jsonl.gz   one row per item: {"label", "doc_id", "bpb"}
  step<N>_summary.json     per-label n_items, mean of the item rows, the
                           evaluator's own compute() value, the saved
                           progress/task_loss/step<N>_task_loss.json value, and
                           the absolute differences; "complete": true marks a
                           finished run, which a resubmitted job skips.

Self-check: the per-label mean of the item rows must reproduce the saved
``task_loss_bpb``; any |diff| > 1e-3 is flagged in the summary and the log, and
the job keeps going.

--preflight runs on CPU: it checks every input path for every run, builds all
20 evaluators, loads one checkpoint and scores --preflight-requests requests
per label. It writes nothing under runs/; outputs go to --out-dir only.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import os
import sys
import tempfile
import time
from datetime import timedelta
from pathlib import Path

ARMS = (
    "full-loss-control",
    "random-control",
    "random-control-seed69",
    "rho-1",
    "blade",
    "perplexity",
    "attention",
    "rel-ema-exp",
    "rho1-switch625",
    "rho1-switch1000",
)
MODEL_EVAL_BYTES = 1_896_148_100
FLAG_THRESHOLD = 1e-3

log = logging.getLogger("itemloss_eval")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--edullm-dir", type=Path, required=True, help="dir holding eval_task_loss_olmo_core.py")
    p.add_argument("--runs-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--step", type=int, default=2360)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--preflight-requests", type=int, default=2)
    return p.parse_args()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_inputs(runs_dir: Path, arms: list[str], step: int, labels: tuple[str, ...]) -> dict[str, dict]:
    """Every run must have its step's model_eval.pt and a complete saved task-loss file."""
    found: dict[str, dict] = {}
    problems: list[str] = []
    for arm in arms:
        ckpt = runs_dir / arm / "checkpoints" / f"step{step}"
        model_eval = ckpt / "model_eval.pt"
        saved = runs_dir / arm / "progress" / "task_loss" / f"step{step}_task_loss.json"
        if not model_eval.is_file():
            problems.append(f"{arm}: missing {model_eval}")
            continue
        if model_eval.stat().st_size != MODEL_EVAL_BYTES:
            problems.append(f"{arm}: {model_eval} is {model_eval.stat().st_size} bytes, expected {MODEL_EVAL_BYTES}")
        if not saved.is_file():
            problems.append(f"{arm}: missing {saved}")
            continue
        payload = json.loads(saved.read_text(encoding="utf-8"))
        values = payload.get("task_loss_bpb") or {}
        missing = [label for label in labels if not isinstance(values.get(label), (int, float))]
        if missing:
            problems.append(f"{arm}: saved task loss lacks {len(missing)} labels (first {missing[0]})")
        if int(payload.get("step", -1)) != step:
            problems.append(f"{arm}: saved task loss is for step {payload.get('step')}, expected {step}")
        found[arm] = {
            "checkpoint": str(ckpt),
            "model_eval": str(model_eval),
            "saved_task_loss": str(saved),
            "saved_checkpoint_field": payload.get("checkpoint"),
            "saved_world_size": payload.get("world_size"),
            "saved_macro_mean": payload.get("macro_mean"),
            "saved_task_loss_bpb": {label: float(values[label]) for label in labels if label in values},
        }
        log.info("input ok: %s (saved world_size=%s, macro=%.6f)", arm, payload.get("world_size"),
                 float(payload.get("macro_mean") or float("nan")))
    if problems:
        for problem in problems:
            log.error("INPUT PROBLEM: %s", problem)
        raise SystemExit(f"{len(problems)} input problems; see log")
    return found


def init_single_rank_process_group(ev) -> None:
    """Same world_size=1 gloo/file-store init as eval_task_loss_olmo_core.main()."""
    import torch.distributed as dist

    ev._default_single_rank_env()
    if dist.is_initialized():
        return
    rendezvous = Path(tempfile.mkdtemp(prefix="itemloss-rendezvous-")) / "store"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous}",
        rank=0,
        world_size=1,
        timeout=timedelta(minutes=60),
    )


def per_item_rows(metric) -> tuple[dict[int, float], int]:
    """(doc_id -> bpb) from ICLMetric.loglikelihoods, first occurrence kept, as compute() does."""
    import torch

    if not metric.loglikelihoods:
        return {}, 0
    stacked = torch.stack([t.detach().reshape(3) for t in metric.loglikelihoods]).cpu().double()
    values: dict[int, float] = {}
    duplicates = 0
    for doc_id, cont_id, value in stacked.tolist():
        if int(cont_id) != 0:
            raise RuntimeError(f"bpb label scored a non-gold continuation (cont_id={cont_id})")
        key = int(doc_id)
        if key in values:
            duplicates += 1
            continue
        values[key] = float(value)
    return values, duplicates


def write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sys.path.insert(0, str(args.edullm_dir))
    import torch

    import eval_task_loss_olmo_core as ev
    from olmo.util import prepare_cli_environment

    t_start = time.time()
    arms = [a for a in args.arms.split(",") if a]
    ev_path = Path(ev.__file__).resolve()
    log.info("evaluator module %s sha256=%s", ev_path, sha256_file(ev_path))
    log.info("torch %s cuda_available=%s OLMO_FLASH_ATTENTION=%s OLMO_ATTN_BACKEND=%s",
             torch.__version__, torch.cuda.is_available(),
             os.environ.get("OLMO_FLASH_ATTENTION"), os.environ.get("OLMO_ATTN_BACKEND"))
    inputs = check_inputs(args.runs_dir, arms, args.step, ev.TASK_LABELS)
    log.info("all %d runs have step%d model_eval.pt and a complete saved task-loss file", len(inputs), args.step)

    init_single_rank_process_group(ev)
    prepare_cli_environment()
    ev.require_suite()

    if args.preflight:
        device = torch.device("cpu")
        model = ev.TransformerConfig.olmo2_370M(
            vocab_size=ev.EMBEDDING_SIZE,
            attn_backend=ev.AttentionBackendName.torch,
        ).build(init_device="cpu")
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    else:
        if not torch.cuda.is_available():
            raise SystemExit("GPU mode needs CUDA; use --preflight on a CPU node")
        torch.cuda.set_device(0)
        device = torch.device("cuda", 0)
        log.info("GPU %s", torch.cuda.get_device_name(0))
        model = ev.build_model()

    def logits(input_ids):
        # The production function: torch.no_grad + torch.autocast("cuda", bfloat16).
        # On a CPU-only preflight node CUDA autocast is unavailable and torch
        # disables it (fp32), which is fine for a smoke test of the code path.
        return ev.model_logits(model, input_ids)

    config = ev.build_eval_config(1)
    tokenizer = ev.Tokenizer.from_train_config(config)
    t0 = time.time()
    evaluators = {}
    for label in ev.TASK_LABELS:
        evaluators[label] = ev.build_label_evaluator(config, tokenizer, device, label, 1)
    expected_docs = {
        label: len({int(s["doc_id"]) for s in evaluator.eval_loader.dataset.samples})
        for label, evaluator in evaluators.items()
    }
    log.info("built 20 evaluators in %.0fs; %d items in total", time.time() - t0, sum(expected_docs.values()))
    if sum(expected_docs.values()) != 40_582:
        raise SystemExit(f"suite has {sum(expected_docs.values())} items, expected 40,582")

    out_root = args.out_dir / ("item5-preflight" if args.preflight else "item5")
    run_arms = arms[:1] if args.preflight else arms
    for arm in run_arms:
        info = inputs[arm]
        arm_dir = out_root / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        summary_path = arm_dir / f"step{args.step}_summary.json"
        if summary_path.is_file() and json.loads(summary_path.read_text()).get("complete"):
            log.info("%s: already complete, skipping", arm)
            continue
        t_arm = time.time()
        step = ev.load_model(Path(info["checkpoint"]), model)
        if step != args.step:
            raise SystemExit(f"{arm}: model_eval.pt is step {step}, expected {args.step}")
        model.eval()
        log.info("%s: loaded step %d in %.0fs", arm, step, time.time() - t_arm)
        rows_path = arm_dir / f"step{args.step}_items.jsonl.gz"
        tmp_rows = rows_path.with_suffix(".gz.tmp")
        per_label: dict[str, dict] = {}
        with gzip.open(tmp_rows, "wt", encoding="utf-8") as fh:
            for label in ev.TASK_LABELS:
                t_label = time.time()
                evaluator = evaluators[label]
                evaluator.reset_metrics()
                batches = 0
                for batch in evaluator.eval_loader:
                    batch = {
                        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
                        for key, value in batch.items()
                    }
                    evaluator.eval_metric.update(batch, logits(batch["input_ids"]))
                    batches += 1
                    if args.preflight and batches >= args.preflight_requests:
                        break
                values, duplicates = per_item_rows(evaluator.eval_metric)
                metrics = evaluator.compute_metrics()
                if len(metrics) != 1:
                    raise SystemExit(f"{label}: expected one metric, got {list(metrics)}")
                evaluator_value = float(next(iter(metrics.values())))
                if not args.preflight and len(values) != expected_docs[label]:
                    raise SystemExit(f"{arm} {label}: {len(values)} item rows, expected {expected_docs[label]}")
                for doc_id in sorted(values):
                    fh.write(json.dumps({"label": label, "doc_id": doc_id, "bpb": values[doc_id]}) + "\n")
                mean_items = sum(values.values()) / len(values)
                saved = info["saved_task_loss_bpb"][label]
                entry = {
                    "n_items": len(values),
                    "n_batches": batches,
                    "duplicate_rows_dropped": duplicates,
                    "mean_from_items": mean_items,
                    "evaluator_compute": evaluator_value,
                    "saved_task_loss_bpb": saved,
                    "abs_diff_items_vs_evaluator": abs(mean_items - evaluator_value),
                    "abs_diff_items_vs_saved": abs(mean_items - saved),
                    "seconds": round(time.time() - t_label, 1),
                }
                per_label[label] = entry
                flag = "" if args.preflight or entry["abs_diff_items_vs_saved"] <= FLAG_THRESHOLD else "  FLAG >1e-3"
                log.info("%s %-40s n=%5d mean=%.6f saved=%.6f |diff|=%.2e (%.0fs)%s", arm, label, len(values),
                         mean_items, saved, entry["abs_diff_items_vs_saved"], entry["seconds"], flag)
        os.replace(tmp_rows, rows_path)
        max_diff = max(e["abs_diff_items_vs_saved"] for e in per_label.values())
        max_eval_diff = max(e["abs_diff_items_vs_evaluator"] for e in per_label.values())
        macro = sum(e["mean_from_items"] for e in per_label.values()) / len(per_label)
        summary = {
            "arm": arm,
            "step": step,
            "preflight": bool(args.preflight),
            "checkpoint": info["checkpoint"],
            "saved_task_loss": info["saved_task_loss"],
            "saved_world_size": info["saved_world_size"],
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "device_eval_batch_size": 1,
            "world_size": 1,
            "n_items": sum(e["n_items"] for e in per_label.values()),
            "macro_from_items": macro,
            "saved_macro_mean": info["saved_macro_mean"],
            "max_abs_diff_items_vs_saved": max_diff,
            "max_abs_diff_items_vs_evaluator": max_eval_diff,
            "flagged_labels": [] if args.preflight else
            [label for label, e in per_label.items() if e["abs_diff_items_vs_saved"] > FLAG_THRESHOLD],
            "labels": per_label,
            "rows_file": str(rows_path),
            "seconds": round(time.time() - t_arm, 1),
            "complete": not args.preflight,
        }
        write_json_atomic(summary_path, summary)
        log.info("%s: done in %.0fs; %d items; macro=%.6f (saved %.6f); max|diff| vs saved=%.2e, vs evaluator=%.2e",
                 arm, summary["seconds"], summary["n_items"], macro, float(info["saved_macro_mean"] or float("nan")),
                 max_diff, max_eval_diff)
    log.info("item 5 finished in %.0fs", time.time() - t_start)


if __name__ == "__main__":
    main()
