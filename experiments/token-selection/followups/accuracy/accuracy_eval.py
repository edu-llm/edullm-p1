#!/usr/bin/env python3
"""Answer-selection accuracy on the paper's 20 OLMES 5-shot labels, for one or more final checkpoints.

The paper reports task-loss bits per byte from the ``*_rc_5shot_bpb`` labels,
which score only the gold continuation. Each of those labels has an
``*_rc_5shot`` sibling in the installed ai2-olmo (``olmo.eval.downstream``)
that reads the same OLMES request files and scores every answer choice; its
metric type comes from the request file's ``primary_metric`` (per-character
normalized log-likelihood, ``len_norm``, for every label here except BoolQ,
which uses the raw sum, ``acc``). ai2-olmo raises if a label asks for a
different metric than the file, so the metric is OLMES's own choice for each
task.

Like ``../itemloss/itemloss_eval.py`` (follow-up 5), this wrapper imports
``eval_task_loss_olmo_core.py`` unchanged (``build_eval_config``,
``build_label_evaluator``, ``build_model``, ``load_model``, ``model_logits``,
``TASK_LABELS``) and keeps its settings: device_eval_batch_size=1, bf16
autocast, torch SDPA, every request of every item, one GPU.

Outputs, per run, under ``--out-dir/acc/<arm>/``:
  step<N>_rows.jsonl.gz   one row per scored continuation: {"label", "doc_id",
                          "cont_id", "label_id", "sum_ll", "value_ev", "bpb_ev",
                          "str_len", "byte_len", "tok_len"}. sum_ll is the summed
                          natural-log probability of the continuation tokens,
                          taken in fp32 from the model's (bf16) logits; any
                          normalization can be recomputed from it offline.
                          value_ev and bpb_ev replicate ICLMetric.update's own
                          arithmetic in the logits' dtype (see batch_rows).
  step<N>_summary.json    per label: metric type, item and request counts, the
                          reported accuracy (fp32 scores), the evaluator's own
                          accuracy (bf16 scores) and its replica from the rows,
                          raw and per-character accuracy, tie counts, and the
                          gold continuation's bpb from the rows next to the
                          saved progress/task_loss value; "complete": true
                          marks a finished run, which a resubmitted job skips.

Why two scores: under bf16 autocast ICLMetric rounds each choice's score to
bf16 (relative step 2**-8), which can tie two choices; argmax then takes the
first. The reported accuracy uses the fp32 scores, which do not tie that way;
the evaluator's accuracy is kept beside it.

Self-checks (a failure stops the run):
  * each accuracy label covers exactly the items of its bpb label (same
    doc_ids); the suite totals 40,582 items;
  * every item's every continuation is scored once (after the doc_id/cont_id
    dedup that ICLMetric.compute() applies);
  * the bf16 replica equals the evaluator's stored value for every
    continuation, and its accuracy equals the evaluator's exactly;
  * the fp32 scores are within 2% of the evaluator's (bf16 rounding only).
Flagged, not fatal: a label whose gold-continuation bpb (bf16 replica)
differs from the saved task loss by more than 1e-3.

--preflight runs on CPU: it checks every input path for every requested run,
builds all 40 evaluators, compares their item sets, loads the first
checkpoint and scores --preflight-requests requests per label, with the logits
cast to bf16 so the GPU's dtype path is exercised. It writes only under
--out-dir (``acc-preflight/``).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import math
import os
import sys
import tempfile
import time
from collections import defaultdict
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
N_ITEMS = 40_582
BPB_FLAG = 1e-3
EXACT_TOL = 1e-6  # bf16 replica vs the evaluator's stored value (should be bit-identical)
FP32_TOL = 2e-2   # fp32 score vs the evaluator's bf16 value: a few bf16 rounding steps at most
COUNT_TOL = 0.01  # evaluator accuracy (float32) times n vs the integer count of correct items from the rows
LOG2_E = 1.0 / math.log(2.0)

log = logging.getLogger("accuracy_eval")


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


def acc_label(bpb_label: str) -> str:
    if not bpb_label.endswith("_rc_5shot_bpb"):
        raise SystemExit(f"unexpected task label {bpb_label!r}")
    return bpb_label[: -len("_bpb")]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_inputs(runs_dir: Path, arms: list[str], step: int, labels: tuple[str, ...]) -> dict[str, dict]:
    """Every run must have its step's model_eval.pt and a complete saved task-loss file (as in item 5)."""
    found: dict[str, dict] = {}
    problems: list[str] = []
    for arm in arms:
        if arm not in ARMS:
            problems.append(f"{arm}: not one of the paper's ten runs")
            continue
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
            "saved_task_loss": str(saved),
            "saved_macro_mean": payload.get("macro_mean"),
            "saved_task_loss_bpb": {label: float(values[label]) for label in labels if label in values},
        }
        log.info("input ok: %s (saved macro bpb=%.6f)", arm, float(payload.get("macro_mean") or float("nan")))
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
    rendezvous = Path(tempfile.mkdtemp(prefix="accuracy-rendezvous-")) / "store"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous}",
        rank=0,
        world_size=1,
        timeout=timedelta(minutes=60),
    )


def write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def batch_rows(batch: dict, logits, metric_type: str, log2_e: float) -> list[dict]:
    """One row per request in the batch.

    On the GPU the logits are bf16 (bf16 autocast in model_logits), and ICLMetric
    does all its arithmetic in that dtype, so its stored per-choice value is
    rounded to bf16 (relative step 2**-8). That rounding can tie two choices, and
    argmax then picks the first. So each row carries two scores:
      value_ev / bpb_ev  ICLMetric.update's arithmetic, replicated op for op in the
                         logits' dtype; must equal the evaluator's stored value
                         exactly (the alignment check) and reproduce the saved
                         task-loss bpb for the gold continuation;
      sum_ll             the same log-probabilities taken in fp32 from the same
                         logits; the reported accuracy uses these (no bf16 ties).
    """
    import torch
    import torch.nn.functional as F

    log_probs = F.log_softmax(logits, dim=-1)
    log_probs32 = F.log_softmax(logits.float(), dim=-1)
    rows = []
    for idx in range(len(batch["doc_id"])):
        ctx_len = int(batch["ctx_len"][idx])
        cont_len = int(batch["cont_len"][idx])
        cont_tokens = batch["continuation"][idx][:cont_len].unsqueeze(-1)
        window = slice(ctx_len - 1, ctx_len + cont_len - 1)
        sum_ev = torch.gather(log_probs[idx][window], 1, cont_tokens).sum()
        if metric_type == "len_norm":
            value_ev = sum_ev / batch["cont_str_len"][idx]
        else:
            value_ev = sum_ev
        bpb_ev = -sum_ev / batch["cont_byte_len"][idx] * log2_e
        sum32 = torch.gather(log_probs32[idx][window], 1, cont_tokens).sum()
        rows.append({
            "doc_id": int(batch["doc_id"][idx]),
            "cont_id": int(batch["cont_id"][idx]),
            "label_id": int(batch["label_id"][idx]),
            "sum_ll": float(sum32),
            "value_ev": float(value_ev.float()),
            "bpb_ev": float(bpb_ev.float()),
            "str_len": int(batch["cont_str_len"][idx]),
            "byte_len": int(batch["cont_byte_len"][idx]),
            "tok_len": cont_len,
        })
    return rows


def argmax_first(values: list[float]) -> int:
    """torch.argmax's choice: the first index holding the maximum."""
    best = 0
    for i, v in enumerate(values):
        if v > values[best]:
            best = i
    return best


def score_items(rows: list[dict], metric_type: str, *, full: bool, expected_conts: dict[int, int] | None) -> dict:
    """Per-item correctness under each normalization, with ICLMetric.compute()'s dedup and skip rules."""
    by_doc: dict[int, dict[int, dict]] = defaultdict(dict)
    duplicates = 0
    gold: dict[int, int] = {}
    for row in rows:
        gold.setdefault(row["doc_id"], row["label_id"])
        conts = by_doc[row["doc_id"]]
        if row["cont_id"] in conts:
            duplicates += 1
            continue
        conts[row["cont_id"]] = row
    items = {}
    skipped = 0
    for doc_id, conts in by_doc.items():
        n = len(conts)
        if any(cont_id >= n for cont_id in conts):
            skipped += 1
            continue
        if full and expected_conts is not None and n != expected_conts[doc_id]:
            raise SystemExit(f"doc {doc_id}: {n} continuations scored, expected {expected_conts[doc_id]}")
        ordered = [conts[i] for i in range(n)]
        raw = [r["sum_ll"] for r in ordered]
        per_char = [r["sum_ll"] / r["str_len"] for r in ordered]
        primary = per_char if metric_type == "len_norm" else raw
        ev = [r["value_ev"] for r in ordered]
        label = gold[doc_id]
        g = ordered[label] if 0 <= label < n else None
        items[doc_id] = {
            "correct": int(argmax_first(primary) == label),
            "correct_evaluator": int(argmax_first(ev) == label),
            "correct_raw": int(argmax_first(raw) == label),
            "correct_per_char": int(argmax_first(per_char) == label),
            "tie_evaluator": int(ev.count(max(ev)) > 1),
            "tie_fp32": int(primary.count(max(primary)) > 1),
            "gold_bpb_evaluator": g["bpb_ev"] if g is not None else float("nan"),
            "gold_bpb_fp32": (-g["sum_ll"] / g["byte_len"] * LOG2_E) if g is not None else float("nan"),
            "n_choices": n,
        }
    if full and skipped:
        raise SystemExit(f"{skipped} items have continuations missing")
    return {"items": items, "duplicates": duplicates, "skipped": skipped}


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sys.path.insert(0, str(args.edullm_dir))
    import torch

    import eval_task_loss_olmo_core as ev
    from olmo.eval import downstream
    from olmo.eval.downstream import label_to_task_map
    from olmo.util import prepare_cli_environment

    log2_e = downstream.LOG_2_OF_E  # the constant ICLMetric's bpb uses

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
    labels = {bpb: acc_label(bpb) for bpb in ev.TASK_LABELS}
    missing = [a for a in labels.values() if a not in label_to_task_map]
    if missing:
        raise SystemExit(f"installed ai2-olmo lacks {len(missing)} accuracy labels (first {missing[0]})")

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

    config = ev.build_eval_config(1)
    tokenizer = ev.Tokenizer.from_train_config(config)
    t0 = time.time()
    evaluators = {}
    plan = {}
    for bpb, acc in labels.items():
        gold_only = ev.build_label_evaluator(config, tokenizer, device, bpb, 1)
        evaluator = ev.build_label_evaluator(config, tokenizer, device, acc, 1)
        bpb_docs = {int(s["doc_id"]) for s in gold_only.eval_loader.dataset.samples}
        samples = evaluator.eval_loader.dataset.samples
        conts: dict[int, set[int]] = defaultdict(set)
        for s in samples:
            conts[int(s["doc_id"])].add(int(s["cont_id"]))
        if set(conts) != bpb_docs:
            raise SystemExit(f"{acc}: item set differs from {bpb} ({len(conts)} vs {len(bpb_docs)} docs)")
        for doc_id, ids in conts.items():
            if ids != set(range(len(ids))):
                raise SystemExit(f"{acc} doc {doc_id}: continuation ids {sorted(ids)} are not 0..n-1")
        metric_type = evaluator.eval_metric.metric_type
        if metric_type not in ("len_norm", "acc"):
            raise SystemExit(f"{acc}: unexpected metric type {metric_type!r}")
        evaluators[bpb] = evaluator
        plan[bpb] = {
            "acc_label": acc,
            "metric_type": metric_type,
            "n_items": len(conts),
            "n_requests": len(samples),
            "expected_conts": {d: len(ids) for d, ids in conts.items()},
        }
        del gold_only
    n_items = sum(p["n_items"] for p in plan.values())
    n_requests = sum(p["n_requests"] for p in plan.values())
    log.info("built 40 evaluators in %.0fs; %d items, %d requests (%.2f per item)",
             time.time() - t0, n_items, n_requests, n_requests / n_items)
    for bpb, p in plan.items():
        log.info("  %-34s %-8s items=%5d requests=%6d", p["acc_label"], p["metric_type"], p["n_items"], p["n_requests"])
    if n_items != N_ITEMS:
        raise SystemExit(f"suite has {n_items} items, expected {N_ITEMS}")

    out_root = args.out_dir / ("acc-preflight" if args.preflight else "acc")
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
        rows_path = arm_dir / f"step{args.step}_rows.jsonl.gz"
        tmp_rows = rows_path.with_suffix(".gz.tmp")
        per_label: dict[str, dict] = {}
        with gzip.open(tmp_rows, "wt", encoding="utf-8") as fh:
            for bpb, evaluator in evaluators.items():
                p = plan[bpb]
                t_label = time.time()
                evaluator.reset_metrics()
                rows: list[dict] = []
                batches = 0
                for batch in evaluator.eval_loader:
                    batch = {
                        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
                        for key, value in batch.items()
                    }
                    logits = ev.model_logits(model, batch["input_ids"])
                    if args.preflight:
                        # CUDA autocast is off on a CPU node, so the logits are fp32 there; cast them
                        # to the GPU's bf16 so the preflight exercises the bf16 replica checks.
                        logits = logits.to(torch.bfloat16)
                    evaluator.eval_metric.update(batch, logits)
                    rows.extend(batch_rows(batch, logits, p["metric_type"], log2_e))
                    batches += 1
                    if args.preflight and batches >= args.preflight_requests:
                        break
                # The evaluator's stored per-continuation values must match the rows.
                stored = {}
                for t in evaluator.eval_metric.loglikelihoods:
                    doc_id, cont_id, value = (float(x) for x in t.detach().reshape(3).cpu().tolist())
                    stored.setdefault((int(doc_id), int(cont_id)), value)
                # The bf16 replica must equal the evaluator's stored value exactly; the fp32
                # score may differ from it only by bf16 rounding (a gross gap means misalignment).
                worst_ev = 0.0
                worst_fp32 = 0.0
                for row in rows:
                    theirs = stored[(row["doc_id"], row["cont_id"])]
                    worst_ev = max(worst_ev, abs(row["value_ev"] - theirs) / max(1.0, abs(theirs)))
                    mine = row["sum_ll"] / row["str_len"] if p["metric_type"] == "len_norm" else row["sum_ll"]
                    worst_fp32 = max(worst_fp32, abs(mine - theirs) / max(1e-2, abs(theirs)))
                if worst_ev > EXACT_TOL:
                    raise SystemExit(f"{arm} {p['acc_label']}: bf16 replica differs from evaluator values by {worst_ev:.2e}")
                if worst_fp32 > FP32_TOL:
                    raise SystemExit(f"{arm} {p['acc_label']}: fp32 scores differ from evaluator values by {worst_fp32:.2e}")
                metrics = evaluator.compute_metrics()
                if len(metrics) != 1:
                    raise SystemExit(f"{p['acc_label']}: expected one metric, got {list(metrics)}")
                evaluator_acc = float(next(iter(metrics.values())))
                scored = score_items(rows, p["metric_type"], full=not args.preflight,
                                     expected_conts=p["expected_conts"])
                items = scored["items"]
                if not args.preflight and len(items) != p["n_items"]:
                    raise SystemExit(f"{arm} {p['acc_label']}: {len(items)} items scored, expected {p['n_items']}")
                n = len(items)
                correct_ev_rows = sum(i["correct_evaluator"] for i in items.values())
                acc_ev_rows = correct_ev_rows / n
                # compute_metrics() returns a float32 tensor, so compare item counts, not the
                # fractions: float32 rounding moves accuracy * n by under 1e-3 for n <= 10,042.
                if abs(correct_ev_rows - evaluator_acc * n) > COUNT_TOL:
                    raise SystemExit(f"{arm} {p['acc_label']}: evaluator accuracy from rows {correct_ev_rows}/{n} "
                                     f"!= evaluator {evaluator_acc:.8f} ({evaluator_acc * n:.4f} items)")
                for row in rows:
                    fh.write(json.dumps({"label": p["acc_label"], **row}) + "\n")
                mean = lambda key: sum(i[key] for i in items.values()) / n  # noqa: E731
                saved = info["saved_task_loss_bpb"][bpb]
                gold_bpb_ev = mean("gold_bpb_evaluator")
                entry = {
                    "acc_label": p["acc_label"],
                    "bpb_label": bpb,
                    "metric_type": p["metric_type"],
                    "n_items": n,
                    "n_requests": len(rows),
                    "n_batches": batches,
                    "duplicate_rows_dropped": scored["duplicates"],
                    "accuracy": mean("correct"),
                    "accuracy_evaluator": evaluator_acc,
                    "accuracy_evaluator_from_rows": acc_ev_rows,
                    "accuracy_raw": mean("correct_raw"),
                    "accuracy_per_char": mean("correct_per_char"),
                    "items_tied_evaluator": sum(i["tie_evaluator"] for i in items.values()),
                    "items_tied_fp32": sum(i["tie_fp32"] for i in items.values()),
                    "mean_choices": mean("n_choices"),
                    "max_rel_diff_replica_vs_evaluator": worst_ev,
                    "max_rel_diff_fp32_vs_evaluator": worst_fp32,
                    "gold_bpb_evaluator_from_rows": gold_bpb_ev,
                    "gold_bpb_fp32_from_rows": mean("gold_bpb_fp32"),
                    "saved_task_loss_bpb": saved,
                    "abs_diff_gold_bpb_vs_saved": abs(gold_bpb_ev - saved),
                    "seconds": round(time.time() - t_label, 1),
                }
                per_label[bpb] = entry
                flag = "" if args.preflight or entry["abs_diff_gold_bpb_vs_saved"] <= BPB_FLAG else "  FLAG bpb >1e-3"
                log.info("%s %-34s n=%5d req=%6d acc=%.4f (evaluator %.4f, %d ties; raw %.4f, per-char %.4f) "
                         "gold bpb=%.6f saved=%.6f (%.0fs)%s",
                         arm, p["acc_label"], n, len(rows), entry["accuracy"], evaluator_acc,
                         entry["items_tied_evaluator"], entry["accuracy_raw"], entry["accuracy_per_char"],
                         gold_bpb_ev, saved, entry["seconds"], flag)
        os.replace(tmp_rows, rows_path)
        k = len(per_label)
        summary = {
            "arm": arm,
            "step": step,
            "preflight": bool(args.preflight),
            "checkpoint": info["checkpoint"],
            "saved_task_loss": info["saved_task_loss"],
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "device_eval_batch_size": 1,
            "world_size": 1,
            "n_items": sum(e["n_items"] for e in per_label.values()),
            "n_requests": sum(e["n_requests"] for e in per_label.values()),
            "macro_accuracy": sum(e["accuracy"] for e in per_label.values()) / k,
            "macro_accuracy_evaluator": sum(e["accuracy_evaluator"] for e in per_label.values()) / k,
            "macro_accuracy_raw": sum(e["accuracy_raw"] for e in per_label.values()) / k,
            "macro_accuracy_per_char": sum(e["accuracy_per_char"] for e in per_label.values()) / k,
            "items_tied_evaluator": sum(e["items_tied_evaluator"] for e in per_label.values()),
            "macro_gold_bpb_from_rows": sum(e["gold_bpb_evaluator_from_rows"] for e in per_label.values()) / k,
            "saved_macro_bpb": info["saved_macro_mean"],
            "max_abs_diff_gold_bpb_vs_saved": max(e["abs_diff_gold_bpb_vs_saved"] for e in per_label.values()),
            "flagged_labels": [] if args.preflight else
            [e["acc_label"] for e in per_label.values() if e["abs_diff_gold_bpb_vs_saved"] > BPB_FLAG],
            "labels": per_label,
            "rows_file": str(rows_path),
            "seconds": round(time.time() - t_arm, 1),
            "complete": not args.preflight,
        }
        write_json_atomic(summary_path, summary)
        log.info("%s: done in %.0fs; %d items, %d requests; macro accuracy=%.4f (evaluator %.4f, %d ties); "
                 "macro gold bpb=%.6f (saved %.6f); max|bpb diff|=%.2e; flagged=%s", arm, summary["seconds"],
                 summary["n_items"], summary["n_requests"], summary["macro_accuracy"],
                 summary["macro_accuracy_evaluator"], summary["items_tied_evaluator"],
                 summary["macro_gold_bpb_from_rows"],
                 float(info["saved_macro_mean"] or float("nan")), summary["max_abs_diff_gold_bpb_vs_saved"],
                 summary["flagged_labels"])
    log.info("accuracy eval finished in %.0fs", time.time() - t_start)


if __name__ == "__main__":
    main()
