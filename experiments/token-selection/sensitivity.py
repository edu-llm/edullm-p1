#!/usr/bin/env python3
"""Sensitivity of the headline comparisons to the fit window, and fit-free checks.

Imports fit_and_plot.py unchanged. For each headline comparison it reports:

  * the paired-bootstrap difference in fitted finals with the fit window starting at
    step 750, 1000 (the paper protocol) and 1250 (20,000 draws, seed 0, alpha re-fitted
    on every draw, small-sample residual rescaling), and
  * a fit-free check: the difference in the mean of the last four evaluations
    (steps 2000, 2125, 2250 and 2360).

It also splits the step-625 switch's lead over the full-loss control by benchmark, from
token_selection_370m_switch_per_task.json (per-label bpb at the last four evaluations).

Usage:  python sensitivity.py      # prints the numbers, writes token_selection_370m_sensitivity.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import fit_and_plot as fp

HERE = Path(__file__).resolve().parent
FOLLOWUP = json.loads((HERE / "token_selection_370m_followup_curves.json").read_text(encoding="utf-8"))["arms"]
PER_TASK = json.loads((HERE / "token_selection_370m_switch_per_task.json").read_text(encoding="utf-8"))["arms"]
OUT = HERE / "token_selection_370m_sensitivity.json"
WINDOWS = (750, 1000, 1250)
LAST_STEPS = (2000, 2125, 2250, 2360)
COMPARISONS = [
    ("RHO-1 - full-loss control", "rho_1", "control"),
    ("RHO-1 - random control (two-run)", "rho_1", "random_control"),
    ("Random control (two-run) - full-loss control", "random_control", "control"),
    ("Step-625 switch - full-loss control", "sw625", "control"),
    ("Step-1000 switch - full-loss control", "sw1000", "control"),
]
BENCHMARKS = ("mmlu", "arc_easy", "arc_challenge", "openbookqa", "hellaswag", "piqa",
              "winogrande", "boolq", "csqa", "socialiqa")


def curves() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = fp.load_curves_from_json()
    for key in ("sw625", "sw1000"):
        s, y = np.array(FOLLOWUP[key]["steps"], float), np.array(FOLLOWUP[key]["curve"], float)
        order = np.argsort(s)
        out[key] = (s[order], y[order])
    return out


def fit(cur: dict, key: str, start: int) -> dict:
    if key == "random_control":
        ks = fp.RANDOM_SEED_KEYS
        steps = np.concatenate([cur[k][0][cur[k][0] >= start] for k in ks])
        loss = np.concatenate([cur[k][1][cur[k][0] >= start] for k in ks])
        return fp.bootstrap_arm(steps, loss, 2360.0)
    steps, loss = cur[key]
    m = steps >= start
    return fp.bootstrap_arm(steps[m], loss[m], float(steps[-1]))


def last_mean(cur: dict, key: str) -> float:
    keys = fp.RANDOM_SEED_KEYS if key == "random_control" else (key,)
    vals = [cur[k][1][np.isin(cur[k][0], LAST_STEPS)] for k in keys]
    assert all(v.size == len(LAST_STEPS) for v in vals)
    return float(np.mean(vals))


def benchmark(label: str) -> str:
    return next(b for b in BENCHMARKS if label.startswith(b))


def main() -> None:
    cur = curves()
    fits = {start: {} for start in WINDOWS}
    out = {"generated_by": "experiments/token-selection/sensitivity.py", "n_boot": fp.N_BOOT,
           "windows": list(WINDOWS), "last_steps": list(LAST_STEPS), "comparisons": {}}
    for name, a, b in COMPARISONS:
        row = {}
        for start in WINDOWS:
            for k in (a, b):
                if k not in fits[start]:
                    fits[start][k] = fit(cur, k, start)
            st = fp.paired_delta(fits[start][a], fits[start][b])
            row[f"fit_from_{start}"] = {"delta": round(st["delta"], 4),
                                        "ci": [round(st["ci_lo"], 4), round(st["ci_hi"], 4)],
                                        "p_two_sided": round(st["p_two_sided"], 5)}
        row["last_four_mean_delta"] = round(last_mean(cur, a) - last_mean(cur, b), 4)
        out["comparisons"][name] = row
        print(name)
        for k, v in row.items():
            print(f"    {k:<22} {v}")

    # Step-625 switch vs full-loss control, by benchmark (positive = switch ahead).
    ctl, sw = PER_TASK["control"]["steps"], PER_TASK["sw625"]["steps"]
    split = {}
    for when, steps in (("step_2360", ["2360"]), ("last_four_mean", [str(s) for s in LAST_STEPS])):
        per_label = {t: float(np.mean([ctl[s][t] - sw[s][t] for s in steps])) for t in ctl["2360"]}
        margin = sum(per_label.values()) / len(per_label)
        by_bench: dict[str, list[float]] = {}
        for t, v in per_label.items():
            by_bench.setdefault(benchmark(t), []).append(v)
        split[when] = {
            "macro_margin": round(margin, 4),
            "labels_ahead": sum(v > 0 for v in per_label.values()),
            "contribution_to_macro": {k: round(sum(v) / len(per_label), 4) for k, v in by_bench.items()},
        }
        print(f"step-625 switch lead by benchmark ({when}): {split[when]}")
    out["switch625_lead_by_benchmark"] = split
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
