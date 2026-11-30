#!/usr/bin/env python3
"""Follow-ups 5 and 6: task loss without contaminated items, and held-out LM loss.

Reads the job's outputs under ``results/`` (copied from FarmShare, SHA-256 checked):

* Follow-up 5. ``results/item5/<arm>/step2360_items.jsonl.gz`` holds every run's bpb on each
  of the 40,582 task-loss items at the final checkpoint. Joined with
  ``../../contamination/matches_<corpus>.csv.gz`` (one row per item, ``stem_matched`` or
  ``gold_matched`` = the item is matched in that corpus), it gives each run's macro on four
  item sets: all items, without the items matched in the Instruct reference corpus
  (``refhq-new-v1``), without those matched in the training corpus (``regmix-10b``), and
  without either. Every run is scored on the same items, so a run's difference from the
  full-loss control on a set is paired by item.
* Follow-up 6. ``results/item6/<arm>/step2360_heldout.csv.gz`` holds each run's cross-entropy
  on the 51,876 never-trained sequences at the end of its own instance order. Nine runs
  share the seed-42 order, so their tails are the same sequences and their differences are
  paired by sequence; the second random control (seed 69) has a different tail and is
  reported on its own.

Both macros of the paper are reported: the 20-label mean (Table 1) and the 10-benchmark
mean (Appendix D, ``per_benchmark.py``). Differences are arm minus the full-loss control
(positive = worse than the control). CIs and p come from 20,000 paired bootstrap draws
(seed 0) over evaluation items (stratified by label) or held-out sequences; they measure
evaluation-sample noise only, not seed noise, and the p convention is
``fit_and_plot.delta_stats``'s (twice the share of draws on the side opposite the point
estimate).

``--blade-reference-order`` (optional) is BLADE's seed-59 order file
(``runs/blade/work/blade/blade-reference-train/global_indices_dataset_size4885156_epoch1_seed59_v1.npy``
on FarmShare). BLADE's dynamic reference reads 75 batches of 2,048 sequences from it at
each of its six syncs, the first 921,600 positions; with it, the held-out comparison is
repeated without the tail sequences BLADE's reference read.

Usage:  python analyze.py [--blade-reference-order PATH]   # writes itemloss_results.json
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TS = HERE.parents[1]
sys.path.insert(0, str(TS))
import fit_and_plot as fp  # noqa: E402
from per_benchmark import BENCHMARKS, benchmark  # noqa: E402

RESULTS = HERE / "results"
CONTAM = TS / "contamination"
OUT = HERE / "itemloss_results.json"
STEP = 2360
N_BOOT = 20_000
SEED = 0
BASE = "full-loss-control"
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
CORPORA = {"reference": "refhq-new-v1", "training": "regmix-10b"}
SUBSETS = ("all_items", "without_reference_matched", "without_training_matched", "without_either")
BLADE_SYNCS, BLADE_K, GLOBAL_BATCH = 6, 75, 2048
CHUNK = 1_000


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_matches(corpus: str) -> dict[tuple[str, int], bool]:
    path = CONTAM / f"matches_{corpus}.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out = {(r["label"], int(r["doc_id"])): r["stem_matched"] == "1" or r["gold_matched"] == "1" for r in rows}
    assert len(out) == len(rows) == 40_582, (path, len(out), len(rows))
    return out


def load_items(arm: str) -> dict[str, dict[int, float]]:
    summary = json.loads((RESULTS / "item5" / arm / f"step{STEP}_summary.json").read_text(encoding="utf-8"))
    assert summary["complete"] and summary["max_abs_diff_items_vs_saved"] <= 1e-3, (arm, summary["max_abs_diff_items_vs_saved"])
    per: dict[str, dict[int, float]] = {}
    with gzip.open(RESULTS / "item5" / arm / f"step{STEP}_items.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            per.setdefault(r["label"], {})[int(r["doc_id"])] = float(r["bpb"])
    assert sum(len(v) for v in per.values()) == 40_582 and len(per) == 20, arm
    macro = float(np.mean([np.mean(list(v.values())) for v in per.values()]))
    assert abs(macro - summary["saved_macro_mean"]) < 1e-6, (arm, macro, summary["saved_macro_mean"])
    return per


def macros(label_means: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(20-label macro, 10-benchmark macro) from per-label means (arrays broadcast over draws)."""
    m20 = np.mean([label_means[l] for l in label_means], axis=0)
    groups: dict[str, list[np.ndarray]] = {}
    for l, v in label_means.items():
        groups.setdefault(benchmark(l), []).append(v)
    assert set(groups) == set(BENCHMARKS), sorted(groups)
    m10 = np.mean([np.mean(groups[b], axis=0) for b in BENCHMARKS], axis=0)
    return m20, m10


def follow_up_5() -> dict:
    items = {arm: load_items(arm) for arm in ARMS}
    labels = sorted(items[BASE])
    matched = {k: load_matches(c) for k, c in CORPORA.items()}
    rng = np.random.default_rng(SEED)
    out: dict = {"corpora": CORPORA, "subsets": {}}
    for subset in SUBSETS:
        point: dict[str, dict[str, float]] = {}
        boot_means: dict[str, dict[str, np.ndarray]] = {a: {} for a in ARMS}
        point_means: dict[str, dict[str, float]] = {a: {} for a in ARMS}
        n_kept = {}
        for label in labels:
            docs = sorted(items[BASE][label])
            keep = []
            for d in docs:
                ref, train = matched["reference"][(label, d)], matched["training"][(label, d)]
                drop = {"all_items": False, "without_reference_matched": ref,
                        "without_training_matched": train, "without_either": ref or train}[subset]
                if not drop:
                    keep.append(d)
            n_kept[label] = len(keep)
            assert keep, (subset, label)
            mat = np.array([[items[a][label][d] for d in keep] for a in ARMS])  # arms x items
            for i, a in enumerate(ARMS):
                point_means[a][label] = float(mat[i].mean())
            draws = np.empty((len(ARMS), N_BOOT))
            for s in range(0, N_BOOT, CHUNK):
                idx = rng.integers(0, len(keep), size=(min(CHUNK, N_BOOT - s), len(keep)))
                draws[:, s:s + idx.shape[0]] = mat[:, idx].mean(axis=2)
            for i, a in enumerate(ARMS):
                boot_means[a][label] = draws[i]
        res_arms = {}
        boot = {a: macros(boot_means[a]) for a in ARMS}
        for a in ARMS:
            p20, p10 = macros({l: np.float64(v) for l, v in point_means[a].items()})
            row = {"macro_20_labels": float(p20), "macro_10_benchmarks": float(p10)}
            if a != BASE:
                for j, name in enumerate(("macro_20_labels", "macro_10_benchmarks")):
                    st = fp.delta_stats(boot[a][j], boot[BASE][j], row[name] - (macros(
                        {l: np.float64(v) for l, v in point_means[BASE].items()})[j]))
                    row[f"delta_{name}"] = {k: st[k] for k in ("delta", "ci_lo", "ci_hi", "p_two_sided")}
            row["per_benchmark"] = {b: float(np.mean([point_means[a][l] for l in labels if benchmark(l) == b]))
                                    for b in BENCHMARKS}
            res_arms[a] = row
        out["subsets"][subset] = {
            "n_items": int(sum(n_kept.values())),
            "n_items_per_label": n_kept,
            "arms": res_arms,
        }
    return out


def load_heldout(arm: str) -> dict:
    summary = json.loads((RESULTS / "item6" / arm / f"step{STEP}_summary.json").read_text(encoding="utf-8"))
    assert summary["complete"], arm
    with gzip.open(RESULTS / "item6" / arm / f"step{STEP}_heldout.csv.gz", "rt", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    pos = np.array([int(r["position"]) for r in rows])
    inst = np.array([int(r["instance"]) for r in rows])
    ce = np.array([float(r["ce_sum_nats"]) for r in rows])
    nb = np.array([int(r["n_bytes"]) for r in rows])
    nt = np.array([int(r["n_tokens"]) for r in rows])
    assert len(rows) == summary["n_rows"] and abs(ce.sum() - summary["ce_sum_nats"]) < 1e-3 * summary["n_rows"]
    assert nb.sum() == summary["n_bytes"] and nt.sum() == summary["n_tokens"], arm
    return {"order_seed": summary["order_seed"], "position": pos, "instance": inst, "ce": ce, "bytes": nb, "tokens": nt}


def bpb(ce: np.ndarray, nb: np.ndarray) -> float:
    return float(ce.sum() / (math.log(2) * nb.sum()))


def heldout_compare(h: dict[str, dict], arms: list[str], keep: np.ndarray, rng) -> dict:
    """bpb per arm on the kept rows, and paired row-bootstrap deltas vs BASE."""
    n = int(keep.sum())
    nb = h[BASE]["bytes"][keep]
    ce = np.stack([h[a]["ce"][keep] for a in arms])
    boot = np.empty((len(arms), N_BOOT))
    for s in range(0, N_BOOT, CHUNK):
        idx = rng.integers(0, n, size=(min(CHUNK, N_BOOT - s), n))
        boot[:, s:s + idx.shape[0]] = ce[:, idx].sum(axis=2) / (math.log(2) * nb[idx].sum(axis=1))
    res = {"n_rows": n, "arms": {}}
    base_i = arms.index(BASE)
    for i, a in enumerate(arms):
        row = {"bits_per_byte": bpb(ce[i], nb), "ce_nats_per_token": float(ce[i].sum() / h[a]["tokens"][keep].sum())}
        if a != BASE:
            st = fp.delta_stats(boot[i], boot[base_i], row["bits_per_byte"] - bpb(ce[base_i], nb))
            row["delta_bits_per_byte"] = {k: st[k] for k in ("delta", "ci_lo", "ci_hi", "p_two_sided")}
        res["arms"][a] = row
    return res


def follow_up_6(blade_order: Path | None) -> dict:
    h = {a: load_heldout(a) for a in ARMS}
    paired = [a for a in ARMS if h[a]["order_seed"] == 42]
    assert len(paired) == 9 and "random-control-seed69" not in paired
    for a in paired:
        assert np.array_equal(h[a]["instance"], h[BASE]["instance"]) and np.array_equal(h[a]["bytes"], h[BASE]["bytes"]), a
    rng = np.random.default_rng(SEED)
    out = {"seed42_tail": heldout_compare(h, paired, np.ones(len(h[BASE]["ce"]), bool), rng)}
    s69 = h["random-control-seed69"]
    out["seed69_tail"] = {"arm": "random-control-seed69", "n_rows": len(s69["ce"]),
                          "bits_per_byte": bpb(s69["ce"], s69["bytes"]),
                          "ce_nats_per_token": float(s69["ce"].sum() / s69["tokens"].sum()),
                          "overlap_with_seed42_tail": int(np.isin(s69["instance"], h[BASE]["instance"]).sum())}
    if blade_order is not None:
        order = np.fromfile(blade_order, dtype=np.uint32)  # raw uint32, read as heldout_loss.py does
        assert order.size == 4_885_156, order.size
        read = order[: BLADE_SYNCS * BLADE_K * GLOBAL_BATCH]
        keep = ~np.isin(h[BASE]["instance"], read)
        res = heldout_compare(h, paired, keep, np.random.default_rng(SEED))
        res.update(order_file=blade_order.name, order_sha256=sha256(blade_order),
                   positions_read=int(read.size), tail_rows_read=int((~keep).sum()))
        out["seed42_tail_without_blade_reference_reads"] = res
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--blade-reference-order", type=Path, default=None)
    args = ap.parse_args()
    out = {
        "generated_by": "experiments/token-selection/followups/itemloss/analyze.py",
        "step": STEP,
        "base": BASE,
        "n_boot": N_BOOT,
        "bootstrap_seed": SEED,
        "note": ("delta = arm minus the full-loss control (positive = worse). CI and p from paired bootstrap "
                 "draws over evaluation items (stratified by label) or held-out sequences: evaluation-sample "
                 "noise only, not seed noise. p_two_sided is twice the share of draws on the side opposite "
                 "delta; 0.0 means no draw crossed zero."),
        "follow_up_5": follow_up_5(),
        "follow_up_6": follow_up_6(args.blade_reference_order),
    }

    def rnd(x):
        if isinstance(x, float):
            return round(x, 6)
        if isinstance(x, dict):
            return {k: rnd(v) for k, v in x.items()}
        if isinstance(x, list):
            return [rnd(v) for v in x]
        return x

    OUT.write_text(json.dumps(rnd(out), indent=1) + "\n", encoding="utf-8")
    f5 = out["follow_up_5"]["subsets"]
    print("Follow-up 5: macro bpb at step 2360 and delta vs the full-loss control (positive = worse)")
    for subset, s in f5.items():
        print(f"\n[{subset}] {s['n_items']} items")
        for a, r in s["arms"].items():
            line = f"  {a:<24} m20 {r['macro_20_labels']:.4f}  m10 {r['macro_10_benchmarks']:.4f}"
            if a != BASE:
                d20, d10 = r["delta_macro_20_labels"], r["delta_macro_10_benchmarks"]
                line += (f"  d20 {d20['delta']:+.4f} [{d20['ci_lo']:+.4f},{d20['ci_hi']:+.4f}] p={d20['p_two_sided']:.4f}"
                         f"  d10 {d10['delta']:+.4f} [{d10['ci_lo']:+.4f},{d10['ci_hi']:+.4f}] p={d10['p_two_sided']:.4f}")
            print(line)
    f6 = out["follow_up_6"]
    for key in ("seed42_tail", "seed42_tail_without_blade_reference_reads"):
        if key not in f6:
            continue
        print(f"\nFollow-up 6 [{key}] {f6[key]['n_rows']} rows")
        for a, r in f6[key]["arms"].items():
            line = f"  {a:<24} bpb {r['bits_per_byte']:.4f}  CE {r['ce_nats_per_token']:.4f}"
            if a != BASE:
                d = r["delta_bits_per_byte"]
                line += f"  delta {d['delta']:+.4f} [{d['ci_lo']:+.4f},{d['ci_hi']:+.4f}] p={d['p_two_sided']:.4f}"
            print(line)
    s = f6["seed69_tail"]
    print(f"\n  random-control-seed69 (own tail, {s['n_rows']} rows, {s['overlap_with_seed42_tail']} shared): "
          f"bpb {s['bits_per_byte']:.4f}  CE {s['ce_nats_per_token']:.4f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
