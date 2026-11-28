#!/usr/bin/env python3
"""Fitted finals, 95% CIs and paired differences for the five follow-up runs (Sections 4.2, 4.4).

Imports fit_and_plot.py unchanged and applies the paper protocol (alpha-free power-law fit on
steps >= 1000, 20,000 paired residual-bootstrap draws, seed 0) to the switch runs and the three
cheaper-reference RHO-1 runs in token_selection_370m_followup_curves.json, comparing each with
the full-loss control, the two-run random control and RHO-1. The Centrifuge run (Section 4.3)
is scored by followups/centrifuge/analysis/compare_cf_run.py.

Usage:  python followup_stats.py      # prints the numbers, writes token_selection_370m_followup_stats.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import fit_and_plot as fp

HERE = Path(__file__).resolve().parent
FOLLOWUP = json.loads((HERE / "token_selection_370m_followup_curves.json").read_text(encoding="utf-8"))["arms"]
OUT = HERE / "token_selection_370m_followup_stats.json"
BASES = ("control", "random_control", "rho_1")


def main() -> None:
    res = fp.fit_all(fp.load_curves_from_json())
    for key in ("sw625", "sw1000", "ref190m", "ref375", "ref60m"):
        arm = FOLLOWUP[key]
        steps, loss = np.array(arm["steps"], float), np.array(arm["curve"], float)
        order = np.argsort(steps)
        steps, loss = steps[order], loss[order]
        m = steps >= fp.MIN_STEP
        res[key] = fp.bootstrap_arm(steps[m], loss[m], float(steps[-1]))
        res[key].update(label=arm["label"], observed=float(loss[-1]))

    def r4(x: float) -> float:
        return round(float(x), 4)

    out = {
        "generated_by": "experiments/token-selection/followup_stats.py",
        "method": fp.METHOD_STRING,
        "p_value_note": (
            "delta = difference of the fitted finals; CI and p from the paired draws. p_two_sided is twice "
            "the share of the 20,000 paired draws on the side opposite delta; 0.0 means no draw crossed "
            "zero (p_two_sided < 0.0001)"
        ),
        "arms": {},
    }
    for key in ("sw625", "sw1000", "ref190m", "ref375", "ref60m"):
        r = res[key]
        row = {
            "label": r["label"],
            "fitted_final": r4(r["fitted_final"]),
            "observed": r4(r["observed"]),
            "ci": [r4(r["ci_lo"]), r4(r["ci_hi"])],
            "alpha": r4(r["alpha"]),
            "deltas": {},
        }
        for base in BASES:
            st = fp.paired_delta(r, res[base])
            row["deltas"][base] = {
                "delta": r4(st["delta"]),
                "ci": [r4(st["ci_lo"]), r4(st["ci_hi"])],
                "p_two_sided": round(st["p_two_sided"], 5),
            }
        out["arms"][key] = row
        print(f"{r['label']:<40} fitted {row['fitted_final']:.4f}  observed {row['observed']:.4f}  CI {row['ci']}")
        for base, d in row["deltas"].items():
            print(f"    - {base:<15} delta {d['delta']:+.4f}  CI {d['ci']}  two-sided p {d['p_two_sided']}")
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
