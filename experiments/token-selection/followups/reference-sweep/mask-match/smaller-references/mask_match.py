#!/usr/bin/env python3
"""How closely do cheaper Instruct-reference checkpoints reproduce RHO-1's masks?

Read-only analysis. On a fixed random sample of RegMix-10B instances it scores:
  * each checkpoint of the --ref-run reference (instruct-reference, or a smaller
    one such as instruct-reference-60m) in --ref-steps (model_eval.pt, already
    materialized beside every checkpoint; the model size is read off the
    checkpoint's own shapes), and
  * each RHO-1 training checkpoint in --train-steps (the "current" model),
then builds RHO-1 masks exactly as production does
(``selection_weights("rho_excess", ...)``: per-row top 60% of current minus
reference CE, the arm's data seed for the tie-break) and compares each cheaper
reference's mask with the production mask (reference losses read from the
offline step-940 table the RHO-1 run actually used).

Also reported, as yardsticks:
  * parity: this script's own step-940 scoring vs the offline table (numerics floor),
  * the random-control mask (chance floor, about 0.60 overlap),
  * Perplexity-arm (middle 60% by reference CE) mask agreement, for free.

Nothing under runs/ or inputs/ is written; outputs go to --out-dir only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--edullm-dir", type=Path, required=True)
    p.add_argument("--runs-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--rows", type=int, default=1024)
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--ref-run", default="instruct-reference")
    p.add_argument("--ref-steps", default="125,250,375,500,625,750,940")
    p.add_argument("--train-steps", default="125,625,1250,2250")
    p.add_argument("--microbatch", type=int, default=8)
    return p.parse_args()


def row_spearman(a: torch.Tensor, b: torch.Tensor, valid: torch.Tensor) -> float:
    """Mean over rows of the Spearman correlation on valid positions (no ties expected)."""
    out = []
    for i in range(a.shape[0]):
        m = valid[i]
        x, y = a[i][m].double(), b[i][m].double()
        rx = x.argsort().argsort().double()
        ry = y.argsort().argsort().double()
        rx -= rx.mean()
        ry -= ry.mean()
        out.append(float((rx * ry).sum() / (rx.norm() * ry.norm())))
    return float(np.mean(out))


def overlap(mask: torch.Tensor, target: torch.Tensor) -> float:
    """Share of the target mask's kept tokens that ``mask`` also keeps."""
    return float((mask & target).sum() / target.sum())


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.edullm_dir))
    from olmo_core.data import NumpyFSLDatasetConfig
    from olmo_core.data.utils import get_labels
    from olmo_core.nn.transformer import TransformerConfig

    from token_selection_370m.arms import get_arm
    from token_selection_370m.recipe import SEQUENCE_LENGTH, immutable_corpus_binding, reference_digest
    from token_selection_370m.reference_scores import ReferenceScoreTable
    from token_selection_370m.selection import per_row_middle, selection_weights
    from token_selection_entrypoint import resolve_corpus, resolve_reference_path, resolve_reference_scores

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    arm = get_arm("rho-1")
    perplexity = get_arm("perplexity")
    corpus = resolve_corpus(
        dataset_id=arm.dataset_id,
        version=os.environ.get("EDULLM_DATASET_VERSION", "latest"),
        tokenizer_id="tokenizer/dolma2-bpe",
    )
    reference_path = resolve_reference_path(arm.reference_contract)
    table_root, _ = resolve_reference_scores(arm.reference_scores_contract)
    table = ReferenceScoreTable(
        table_root,
        expected_reference_sha256=reference_digest(reference_path),
        expected_corpus_binding=immutable_corpus_binding(arm.dataset_id, corpus),
    )
    dataset = NumpyFSLDatasetConfig(
        paths=list(corpus.paths),
        sequence_length=SEQUENCE_LENGTH,
        tokenizer=corpus.tokenizer,
        dtype=corpus.dtype,
        work_dir=str(args.out_dir / "dataset-work"),
    ).build()
    dataset.prepare()
    if len(dataset) != int(table.manifest["rows"]):
        raise SystemExit(f"dataset rows {len(dataset)} != table rows {table.manifest['rows']}")

    rng = np.random.default_rng(args.sample_seed)
    rows = np.sort(rng.choice(len(dataset), size=args.rows, replace=False))
    index = torch.from_numpy(rows.astype(np.int64))
    ids = torch.stack([dataset[int(i)]["input_ids"] for i in rows]).long()
    labels = get_labels({"input_ids": ids})
    valid = labels != -100
    table_ce = table.gather(index, device=torch.device("cpu"))
    print(f"sampled {args.rows} instances; valid/row={int(valid[0].sum())}; {time.time()-t0:.0f}s", flush=True)

    device = torch.device("cuda", 0)
    # (d_model, n_layers) -> TransformerConfig factory, as eval_task_loss_olmo_core.EVAL_MODELS.
    sizes = {(1024, 16): "olmo2_370M", (768, 12): "olmo2_190M", (384, 8): "olmo2_60M"}
    models: dict[str, torch.nn.Module] = {}

    def model_for(state: dict) -> torch.nn.Module:
        d_model = int(state["embeddings.weight"].shape[1])
        n_layers = len({k.split(".")[1] for k in state if k.startswith("blocks.")})
        name = sizes[(d_model, n_layers)]
        if name not in models:
            m = getattr(TransformerConfig, name)(vocab_size=corpus.tokenizer.padded_vocab_size()).build(
                init_device="cuda"
            )
            m.eval()
            for parameter in m.parameters():
                parameter.requires_grad_(False)
            models[name] = m
        return models[name]

    @torch.no_grad()
    def score(checkpoint: Path) -> torch.Tensor:
        path = checkpoint / "model_eval.pt"
        if not path.is_file():
            raise SystemExit(f"missing {path} (this script never materializes checkpoints)")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        model = model_for(payload["model"])
        model.float().load_state_dict(payload["model"], strict=True)
        model.to(torch.bfloat16)
        out = torch.empty(ids.shape, dtype=torch.float32)
        for start in range(0, ids.shape[0], args.microbatch):
            stop = min(start + args.microbatch, ids.shape[0])
            o = model(
                ids[start:stop].to(device),
                labels=labels[start:stop].to(device),
                loss_reduction="none",
                return_logits=False,
            )
            out[start:stop] = o.ce_loss.reshape(stop - start, -1).float().cpu()
        print(f"scored {checkpoint} (step {payload.get('step')}); {time.time()-t0:.0f}s", flush=True)
        return out

    ref_steps = [int(s) for s in args.ref_steps.split(",") if s]
    train_steps = [int(s) for s in args.train_steps.split(",") if s]
    ref_ce = {s: score(args.runs_dir / args.ref_run / "checkpoints" / f"step{s}") for s in ref_steps}
    train_ce = {s: score(args.runs_dir / "rho-1" / "checkpoints" / f"step{s}") for s in train_steps}

    report: dict = {
        "ref_run": args.ref_run,
        "rows": args.rows,
        "sample_seed": args.sample_seed,
        "keep_fraction": arm.keep_fraction,
        "data_seed": arm.data_seed,
        "table_root": str(table_root),
        "ref_steps": ref_steps,
        "train_steps": train_steps,
    }
    # The table is the 370M step-940 reference, so this is a numerics floor only for
    # that run; for a smaller reference it is the per-token CE gap to the 370M.
    if 940 in ref_ce:
        diff = (ref_ce[940] - table_ce)[valid].abs()
        key = "parity_step940_vs_table" if args.ref_run == "instruct-reference" else "step940_ce_gap_vs_table"
        report[key] = {
            "max_abs_ce_diff": float(diff.max()),
            "mean_abs_ce_diff": float(diff.mean()),
        }

    # Reference-only comparisons (independent of the training model).
    report["reference_ce_vs_table"] = {
        str(s): {
            "mean_ce": float(ce[valid].mean()),
            "row_spearman": row_spearman(ce, table_ce, valid),
            "perplexity_mask_overlap": overlap(
                per_row_middle(ce, perplexity.keep_fraction, valid),
                per_row_middle(table_ce, perplexity.keep_fraction, valid),
            ),
        }
        for s, ce in ref_ce.items()
    }
    report["table_mean_ce"] = float(table_ce[valid].mean())

    def rho_mask(current: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        return selection_weights(
            "rho_excess",
            valid=valid,
            keep_fraction=arm.keep_fraction,
            seed=arm.data_seed,
            index=index,
            current=current,
            reference=reference,
        ).bool()

    random_mask = selection_weights(
        "random", valid=valid, keep_fraction=arm.keep_fraction, seed=arm.data_seed, index=index
    ).bool()
    report["rho1"] = {}
    for t, current in train_ce.items():
        production = rho_mask(current, table_ce)
        row = {
            "kept_fraction": float(production[valid].float().mean()),
            "random_overlap": overlap(random_mask, production),
            "by_reference_step": {},
        }
        for s, reference in ref_ce.items():
            row["by_reference_step"][str(s)] = {
                "mask_overlap": overlap(rho_mask(current, reference), production),
                "excess_row_spearman": row_spearman(current - reference, current - table_ce, valid),
            }
        report["rho1"][str(t)] = row

    out = args.out_dir / "mask_match.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("RESULT " + json.dumps(report), flush=True)
    print("\nRHO-1 mask overlap with production (rows = training step, cols = reference step)")
    print("train  random  " + "  ".join(f"{s:>6}" for s in ref_steps))
    for t in train_steps:
        r = report["rho1"][str(t)]
        cells = "  ".join(f"{r['by_reference_step'][str(s)]['mask_overlap']:6.4f}" for s in ref_steps)
        print(f"{t:>5}  {r['random_overlap']:6.4f}  {cells}")
    print(f"done in {time.time()-t0:.0f}s; wrote {out}", flush=True)


if __name__ == "__main__":
    main()
