#!/usr/bin/env python3
"""Answer-selection accuracy at the final checkpoint, paired against the full-loss control.

Reads ``accuracy_eval.py``'s outputs under ``results/`` (copied from FarmShare, SHA-256
checked): ``results/acc/<arm>/step2360_rows.jsonl.gz`` holds every run's log-likelihood of
every answer choice of the 40,582 items behind the paper's 20 task-loss labels, and
``step2360_summary.json`` its per-label accuracies.

Each item is re-scored from the rows: the predicted choice is the argmax (first index on
ties, as ICLMetric does) of the fp32 summed log-likelihood, divided by the choice's
character length for every label whose OLMES primary metric is ``len_norm`` (all but BoolQ,
whose metric is ``acc``, the raw sum). The re-scored per-label accuracies must equal the
job's summary exactly. The evaluator's own bf16 accuracy is reported alongside: under bf16
autocast, ICLMetric's per-choice scores are rounded to bf16, which can tie choices, and its
argmax then picks the first one.

Both macros of the paper are reported: the 20-label mean (Table 1) and the 10-benchmark mean
(Appendix D, ``per_benchmark.py``), plus the MMLU mean of its 8 labels, where the step-625
switch's task-loss gain sits, and the 10-benchmark mean without BoolQ. At this scale BoolQ accuracy
mostly tracks which answer a run nearly always picks (``boolq_share_predicting_yes``; 62.2% of the
gold answers are "yes"), which moves the 10-benchmark mean by up to about 2.4 points on its own. Differences are arm minus the full-loss control in
accuracy points (positive = more accurate than the control), plus RHO-1 minus the first random
control (the paper's Section 3.1 comparison) and the second random control minus the first.
CIs and p come from 20,000 paired bootstrap draws (seed 0) over evaluation items, stratified
by label; they measure evaluation-sample noise only, not seed noise, and p follows
``fit_and_plot.delta_stats`` (twice the share of draws on the side opposite the point estimate).

Usage:  python analyze.py [--results-dir DIR] [--out PATH]   # writes accuracy_results.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TS = HERE.parents[1]
sys.path.insert(0, str(TS))
import fit_and_plot as fp  # noqa: E402
from per_benchmark import BENCHMARKS, benchmark  # noqa: E402

STEP = 2360
N_ITEMS = 40_582
N_BOOT = 20_000
SEED = 0
CHUNK = 1_000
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
# (arm, reference) pairs beyond "every arm vs the full-loss control".
EXTRA_PAIRS = (("rho-1", "random-control"), ("random-control-seed69", "random-control"))


def argmax_first(values: list[float]) -> int:
    best = 0
    for i, v in enumerate(values):
        if v > values[best]:
            best = i
    return best


def load_arm(results: Path, arm: str) -> tuple[dict, dict[str, dict[int, tuple[int, int, int, int]]]]:
    """Summary and per-item (fp32 correct, evaluator correct, n_choices, fp32 predicted index), keyed by label then doc."""
    d = results / "acc" / arm
    summary = json.loads((d / f"step{STEP}_summary.json").read_text(encoding="utf-8"))
    assert summary["complete"] and not summary["flagged_labels"], (arm, summary["flagged_labels"])
    assert summary["n_items"] == N_ITEMS and len(summary["labels"]) == 20, arm
    metric = {e["acc_label"]: e["metric_type"] for e in summary["labels"].values()}
    conts: dict[str, dict[int, dict[int, dict]]] = {}
    with gzip.open(d / f"step{STEP}_rows.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            # ICLMetric.compute() keeps the first row of a duplicated (doc, cont).
            conts.setdefault(r["label"], {}).setdefault(int(r["doc_id"]), {}).setdefault(int(r["cont_id"]), r)
    items: dict[str, dict[int, tuple[int, int, int, int]]] = {}
    for label, docs in conts.items():
        out = {}
        for doc, cs in docs.items():
            n = len(cs)
            assert sorted(cs) == list(range(n)), (arm, label, doc)
            ordered = [cs[i] for i in range(n)]
            gold = int(ordered[0]["label_id"])
            assert all(int(r["label_id"]) == gold for r in ordered) and 0 <= gold < n, (arm, label, doc)
            if metric[label] == "len_norm":
                primary = [r["sum_ll"] / r["str_len"] for r in ordered]
            else:
                assert metric[label] == "acc", metric[label]
                primary = [r["sum_ll"] for r in ordered]
            pred = argmax_first(primary)
            out[doc] = (int(pred == gold), int(argmax_first([r["value_ev"] for r in ordered]) == gold), n, pred)
        items[label] = out
    assert sum(len(v) for v in items.values()) == N_ITEMS, arm
    for e in summary["labels"].values():
        got = items[e["acc_label"]]
        assert len(got) == e["n_items"], (arm, e["acc_label"])
        acc = sum(t[0] for t in got.values()) / len(got)
        acc_ev = sum(t[1] for t in got.values()) / len(got)
        assert abs(acc - e["accuracy"]) < 1e-12, (arm, e["acc_label"], acc, e["accuracy"])
        assert abs(acc_ev - e["accuracy_evaluator_from_rows"]) < 1e-12, (arm, e["acc_label"], acc_ev)
        # The evaluator's own figure is a float32 tensor, so it matches to float32 precision only.
        assert abs(acc_ev - e["accuracy_evaluator"]) < 1e-6, (arm, e["acc_label"], acc_ev, e["accuracy_evaluator"])
    return summary, items


def macros(label_means: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(20-label macro, 10-benchmark macro) from per-label means (arrays broadcast over draws)."""
    m20 = np.mean([label_means[l] for l in label_means], axis=0)
    groups: dict[str, list[np.ndarray]] = {}
    for l, v in label_means.items():
        groups.setdefault(benchmark(l), []).append(v)
    assert set(groups) == set(BENCHMARKS), sorted(groups)
    m10 = np.mean([np.mean(groups[b], axis=0) for b in BENCHMARKS], axis=0)
    return m20, m10


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", type=Path, default=HERE / "results")
    ap.add_argument("--out", type=Path, default=HERE / "accuracy_results.json")
    args = ap.parse_args()

    loaded = {arm: load_arm(args.results_dir, arm) for arm in ARMS}
    items = {arm: loaded[arm][1] for arm in ARMS}
    labels = sorted(items[BASE])
    for arm in ARMS:
        assert sorted(items[arm]) == labels, arm
        for label in labels:
            assert sorted(items[arm][label]) == sorted(items[BASE][label]), (arm, label)
            assert all(items[arm][label][d][2] == items[BASE][label][d][2] for d in items[BASE][label]), (arm, label)

    rng = np.random.default_rng(SEED)
    point = {a: {} for a in ARMS}
    point_ev = {a: {} for a in ARMS}
    boot = {a: {} for a in ARMS}
    chance = {}
    for label in labels:
        docs = sorted(items[BASE][label])
        mat = np.array([[items[a][label][d][0] for d in docs] for a in ARMS], dtype=np.float64)
        chance[label] = float(np.mean([1.0 / items[BASE][label][d][2] for d in docs]))
        draws = np.empty((len(ARMS), N_BOOT))
        for s in range(0, N_BOOT, CHUNK):
            idx = rng.integers(0, len(docs), size=(min(CHUNK, N_BOOT - s), len(docs)))
            draws[:, s:s + idx.shape[0]] = mat[:, idx].mean(axis=2)
        for i, a in enumerate(ARMS):
            point[a][label] = float(mat[i].mean())
            point_ev[a][label] = float(np.mean([items[a][label][d][1] for d in docs]))
            boot[a][label] = draws[i]

    boot_m = {a: macros(boot[a]) for a in ARMS}
    pt = {a: macros({l: np.float64(v) for l, v in point[a].items()}) for a in ARMS}
    pt_ev = {a: macros({l: np.float64(v) for l, v in point_ev[a].items()}) for a in ARMS}
    names = ("macro_20_labels", "macro_10_benchmarks")

    mmlu = [l for l in labels if benchmark(l) == "mmlu"]
    assert len(mmlu) == 8, mmlu

    def delta(a: str, b: str) -> dict:
        out = {}
        for j, name in enumerate(names):
            st = fp.delta_stats(boot_m[a][j], boot_m[b][j], float(pt[a][j] - pt[b][j]))
            out[name] = {k: st[k] for k in ("delta", "ci_lo", "ci_hi", "p_two_sided")}
        # MMLU alone (mean of its 8 labels), where the step-625 switch's task-loss gain sits.
        ma = np.mean([boot[a][l] for l in mmlu], axis=0)
        mb = np.mean([boot[b][l] for l in mmlu], axis=0)
        pd = float(np.mean([point[a][l] for l in mmlu]) - np.mean([point[b][l] for l in mmlu]))
        st = fp.delta_stats(ma, mb, pd)
        out["mmlu_8_labels"] = {k: st[k] for k in ("delta", "ci_lo", "ci_hi", "p_two_sided")}
        # The 10-benchmark mean without BoolQ, whose accuracy at this scale mostly tracks which answer a run
        # always picks (see boolq_share_predicting_yes).
        rest = [bm for bm in BENCHMARKS if bm != "boolq"]
        def m9(x):
            return np.mean([np.mean([x[l] for l in labels if benchmark(l) == bm], axis=0) for bm in rest], axis=0)
        st = fp.delta_stats(m9(boot[a]), m9(boot[b]), float(m9(point[a]) - m9(point[b])))
        out["macro_9_benchmarks_without_boolq"] = {k: st[k] for k in ("delta", "ci_lo", "ci_hi", "p_two_sided")}
        return out

    arms_out = {}
    for a in ARMS:
        summary = loaded[a][0]
        row = {
            "macro_20_labels": float(pt[a][0]),
            "macro_10_benchmarks": float(pt[a][1]),
            "evaluator_bf16_macro_20_labels": float(pt_ev[a][0]),
            "evaluator_bf16_macro_10_benchmarks": float(pt_ev[a][1]),
            "items_tied_evaluator_bf16": int(summary["items_tied_evaluator"]),
            "per_benchmark": {b: float(np.mean([point[a][l] for l in labels if benchmark(l) == b])) for b in BENCHMARKS},
            "per_label": {l: point[a][l] for l in labels},
            "boolq_share_predicting_yes": float(np.mean([t[3] == 0 for l in labels if benchmark(l) == "boolq"
                                                          for t in items[a][l].values()])),
            "macro_gold_bpb_from_rows": float(summary["macro_gold_bpb_from_rows"]),
            "saved_macro_bpb": float(summary["saved_macro_bpb"]),
        }
        if a != BASE:
            row["delta_vs_full_loss_control"] = delta(a, BASE)
        arms_out[a] = row

    ch20, ch10 = macros({l: np.float64(v) for l, v in chance.items()})
    out = {
        "generated_by": "experiments/token-selection/followups/accuracy/analyze.py",
        "step": STEP,
        "n_items": N_ITEMS,
        "base": BASE,
        "n_boot": N_BOOT,
        "bootstrap_seed": SEED,
        "metric": ("answer-selection accuracy on the OLMES 5-shot rc tasks behind the paper's 20 task-loss labels; "
                   "fp32 log-likelihoods, per-character normalized except BoolQ (raw), first index on ties"),
        "note": ("accuracies are fractions; delta = first arm minus the second (positive = more accurate). CI and p "
                 "from paired bootstrap draws over evaluation items, stratified by label: evaluation-sample noise "
                 "only, not seed noise. p_two_sided is twice the share of draws on the side opposite delta; 0.0 means "
                 "no draw crossed zero."),
        "chance": {"macro_20_labels": float(ch20), "macro_10_benchmarks": float(ch10), "per_label": chance},
        # BoolQ has two choices, so the gold index is the prediction when correct and the other choice otherwise.
        "boolq_share_gold_yes": float(np.mean([(t[3] if t[0] else 1 - t[3]) == 0 for l in labels
                                               if benchmark(l) == "boolq" for t in items[BASE][l].values()])),
        "arms": arms_out,
        "extra_pairs": {f"{a}_minus_{b}": delta(a, b) for a, b in EXTRA_PAIRS},
    }

    def rnd(x):
        if isinstance(x, float):
            return round(x, 6)
        if isinstance(x, dict):
            return {k: rnd(v) for k, v in x.items()}
        return x

    args.out.write_text(json.dumps(rnd(out), indent=1) + "\n", encoding="utf-8")
    print(f"Accuracy at step {STEP} ({N_ITEMS} items); chance m20 {ch20:.4f} m10 {ch10:.4f}")
    for a, r in arms_out.items():
        line = (f"  {a:<24} m20 {r['macro_20_labels']:.4f} m10 {r['macro_10_benchmarks']:.4f}"
                f" (bf16 m20 {r['evaluator_bf16_macro_20_labels']:.4f}, {r['items_tied_evaluator_bf16']} ties)")
        if a != BASE:
            d20 = r["delta_vs_full_loss_control"]["macro_20_labels"]
            d10 = r["delta_vs_full_loss_control"]["macro_10_benchmarks"]
            line += (f"  d20 {100 * d20['delta']:+.2f} [{100 * d20['ci_lo']:+.2f},{100 * d20['ci_hi']:+.2f}] p={d20['p_two_sided']:.4f}"
                     f"  d10 {100 * d10['delta']:+.2f} [{100 * d10['ci_lo']:+.2f},{100 * d10['ci_hi']:+.2f}] p={d10['p_two_sided']:.4f}")
            dm = r["delta_vs_full_loss_control"]["mmlu_8_labels"]
            line += f"  mmlu {100 * dm['delta']:+.2f} [{100 * dm['ci_lo']:+.2f},{100 * dm['ci_hi']:+.2f}] p={dm['p_two_sided']:.4f}"
            d9 = r["delta_vs_full_loss_control"]["macro_9_benchmarks_without_boolq"]
            line += f"  d9 {100 * d9['delta']:+.2f} p={d9['p_two_sided']:.4f}  boolq-yes {r['boolq_share_predicting_yes']:.3f}"
        print(line)
    for k, v in out["extra_pairs"].items():
        d20, d10 = v["macro_20_labels"], v["macro_10_benchmarks"]
        print(f"  {k:<44} d20 {100 * d20['delta']:+.2f} [{100 * d20['ci_lo']:+.2f},{100 * d20['ci_hi']:+.2f}] "
              f"p={d20['p_two_sided']:.4f}  d10 {100 * d10['delta']:+.2f} p={d10['p_two_sided']:.4f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
