#!/usr/bin/env python3
"""Per-benchmark results and a 10-benchmark macro (paper Appendix D).

Imports fit_and_plot.py unchanged. It reads token_selection_370m_per_label.json (each
run's 20 per-label task-loss bpb at every evaluated step, from the runs' on-disk
evaluations) and:

  * checks that the mean of the 20 labels reproduces every committed macro curve
    (token_selection_370m_wandb_curves.json and token_selection_370m_followup_curves.json),
  * reports each run's bpb on each of the 10 benchmarks at the final evaluation (step 2360),
    averaging a benchmark's labels first (MMLU has 8 labels; ARC-Easy, ARC-Challenge and
    OpenBookQA have 2 each; the other six have 1), and
  * builds a 10-benchmark macro (the unweighted mean of those 10 benchmark scores, so MMLU
    gets 10% of the weight instead of 40%) and refits it under the paper protocol (alpha-free
    power law on steps >= 1000, 20,000 paired residual-bootstrap draws, seed 0, two-run fit
    for the random control), comparing every arm with both controls and the switch runs
    with RHO-1.

Usage:  python per_benchmark.py      # prints the numbers, writes token_selection_370m_per_benchmark.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import fit_and_plot as fp

HERE = Path(__file__).resolve().parent
PER_LABEL = json.loads((HERE / "token_selection_370m_per_label.json").read_text(encoding="utf-8"))["runs"]
FOLLOWUP = json.loads((HERE / "token_selection_370m_followup_curves.json").read_text(encoding="utf-8"))["arms"]
OUT = HERE / "token_selection_370m_per_benchmark.json"
FINAL_STEP = "2360"
BENCHMARKS = ("mmlu", "arc_easy", "arc_challenge", "openbookqa", "hellaswag", "piqa",
              "winogrande", "boolq", "csqa", "socialiqa")
# Runs in Table 1 and Section 4.2, in the paper's order.
TABLE_RUNS = ("control", "random_control", "random_control_seed69", "rho_1", "blade", "middle_ppl",
              "attention", "rel_ema", "sw625", "sw1000")
SWITCHES = ("sw625", "sw1000")


def benchmark(label: str) -> str:
    return next(b for b in BENCHMARKS if label.startswith(b))


def steps_of(key: str) -> list[str]:
    return sorted(PER_LABEL[key]["steps"], key=int)


def label_macro(key: str, step: str) -> float:
    labels = PER_LABEL[key]["steps"][step]
    assert len(labels) == 20, (key, step, len(labels))
    return float(np.mean(list(labels.values())))


def by_benchmark(key: str, step: str) -> dict[str, float]:
    groups: dict[str, list[float]] = {}
    for label, v in PER_LABEL[key]["steps"][step].items():
        groups.setdefault(benchmark(label), []).append(v)
    assert set(groups) == set(BENCHMARKS), (key, step, sorted(groups))
    return {b: float(np.mean(groups[b])) for b in BENCHMARKS}


def check_against_committed() -> None:
    committed = {k: v for k, v in fp.load_curves_from_json().items()}
    for key in ("sw625", "sw1000", "ref190m", "ref375", "ref60m"):
        s, y = np.array(FOLLOWUP[key]["steps"], float), np.array(FOLLOWUP[key]["curve"], float)
        order = np.argsort(s)
        committed[key] = (s[order], y[order])
    for key, (steps, curve) in committed.items():
        mine = np.array([label_macro(key, str(int(s))) for s in steps])
        assert [int(s) for s in steps] == [int(s) for s in steps_of(key)], key
        err = float(np.max(np.abs(mine - curve)))
        assert err < 1e-6, f"{key}: 20-label mean differs from the committed curve by {err}"
    print(f"20-label means reproduce all {len(committed)} committed macro curves (max error < 1e-6)")


def curves_10() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {}
    for key in PER_LABEL:
        ks = steps_of(key)
        out[key] = (np.array([int(s) for s in ks], float),
                    np.array([np.mean(list(by_benchmark(key, s).values())) for s in ks]))
    return out


def main() -> None:
    check_against_committed()
    out = {"generated_by": "experiments/token-selection/per_benchmark.py", "n_boot": fp.N_BOOT,
           "benchmarks": list(BENCHMARKS), "final_step": int(FINAL_STEP)}

    # Final-evaluation bpb by benchmark (lower is better).
    table = {}
    for key in TABLE_RUNS:
        bench = by_benchmark(key, FINAL_STEP)
        row = {b: round(v, 4) for b, v in bench.items()}
        row["macro_20_labels"] = round(label_macro(key, FINAL_STEP), 4)
        row["macro_10_benchmarks"] = round(float(np.mean(list(bench.values()))), 4)
        table[key] = row
    # The random control's two runs, averaged (the value Figure 1 draws).
    seeds = [table[k] for k in fp.RANDOM_SEED_KEYS]
    table["random_control_two_run_mean"] = {c: round(float(np.mean([r[c] for r in seeds])), 4) for c in seeds[0]}
    out["final_eval_by_benchmark"] = table
    print(f"\nbpb at step {FINAL_STEP} by benchmark")
    print(f"{'run':<24}" + "".join(f"{b[:9]:>10}" for b in BENCHMARKS) + f"{'macro20':>10}{'macro10':>10}")
    for key, row in table.items():
        print(f"{key:<24}" + "".join(f"{row[b]:>10.4f}" for b in BENCHMARKS)
              + f"{row['macro_20_labels']:>10.4f}{row['macro_10_benchmarks']:>10.4f}")

    # 10-benchmark macro under the paper protocol.
    cur = curves_10()
    res = fp.fit_all({k: cur[k] for k in fp.ORDER + list(fp.RANDOM_SEED_KEYS)})
    for key in SWITCHES:
        steps, loss = cur[key]
        m = steps >= fp.MIN_STEP
        res[key] = fp.bootstrap_arm(steps[m], loss[m], float(steps[-1]))
        res[key].update(observed=float(loss[-1]))

    def r4(x: float) -> float:
        return round(float(x), 4)

    fits = {}
    for key in list(fp.ORDER) + list(SWITCHES):
        r = res[key]
        fits[key] = {"fitted_final": r4(r["fitted_final"]), "ci": [r4(r["ci_lo"]), r4(r["ci_hi"])],
                     "observed": r4(r["observed"]), "alpha": r4(r["alpha"])}
    deltas = {}
    for key in [k for k in fp.ORDER if k != "control"] + list(SWITCHES):
        for base in ("control", "random_control") + (("rho_1",) if key in SWITCHES else ()):
            if key == base:
                continue
            st = fp.paired_delta(res[key], res[base])
            deltas[f"{key} - {base}"] = {"delta": r4(st["delta"]), "ci": [r4(st["ci_lo"]), r4(st["ci_hi"])],
                                          "p_two_sided": round(st["p_two_sided"], 5)}
    out["macro_10_benchmarks"] = {"fits": fits, "deltas": deltas}
    print("\n10-benchmark macro, fitted finals (fit from step 1000)")
    for key, f in fits.items():
        print(f"    {key:<16} {f['fitted_final']:.4f}  CI {f['ci']}  observed {f['observed']:.4f}  alpha {f['alpha']}")
    print("10-benchmark macro, paired differences (positive = worse than the base)")
    for name, d in deltas.items():
        print(f"    {name:<32} {d['delta']:+.4f}  CI {d['ci']}  two-sided p {d['p_two_sided']}")
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
