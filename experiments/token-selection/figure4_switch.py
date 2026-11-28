"""Figure 4 (Section 4.2): fit_and_plot.figure1, unchanged, with the switch runs swapped in.

Only the arm list changes: full-loss control, RHO-1 and the two switch runs, all four
in the rescaled inset. Each switch run is drawn from its switch step on; before that
it is RHO-1's own curve, which is already drawn. The switch-run curves come from
token_selection_370m_followup_curves.json.

Usage:  python figure4_switch.py      # writes figures/figure4_switch_runs.png
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import fit_and_plot as fp  # noqa: E402

HERE = Path(__file__).resolve().parent
FOLLOWUP = json.loads((HERE / "token_selection_370m_followup_curves.json").read_text(encoding="utf-8"))["arms"]
OUT = HERE / "figures" / "figure4_switch_runs.png"

curves = fp.load_curves_from_json()
results = {k: {"steps": curves[k][0], "loss": curves[k][1]} for k in ("control", "rho_1")}
for key in ("sw625", "sw1000"):
    arm = FOLLOWUP[key]
    steps = np.array(arm["steps"], dtype=float)
    loss = np.array(arm["curve"], dtype=float)
    m = steps >= arm["switch_step"]
    results[key] = {"steps": steps[m], "loss": loss[m]}

fp.ORDER = ["control", "rho_1", "sw625", "sw1000"]
fp.INSET_KEYS = tuple(fp.ORDER)
fp.LEGEND.update({"sw625": "Step-625 switch", "sw1000": "Step-1000 switch"})
fp.COLOR.update({"sw625": "#ff7f0e", "sw1000": "#17becf"})
fp.LINESTYLE.update({"sw625": "-", "sw1000": "-"})
fp.MARKER.update({"sw625": "v", "sw1000": "D"})

# figure1 leaves 0.20 bpb of headroom for its seven-arm legend; with four arms the
# y-axis tops out near 2.0. Cap the main axes there and move the legend into the
# empty band above the mid-run curves, clear of the step-500 points.
YMAX = 2.0
_subplots = plt.subplots


def _subplots_capped(*args, **kwargs):
    fig, ax = _subplots(*args, **kwargs)
    set_ylim, legend = ax.set_ylim, ax.legend

    def capped(lo=None, hi=None, **kw):
        if np.iterable(lo):  # matplotlib's own calls pass a (bottom, top) pair
            lo, hi = lo
        return set_ylim(lo, YMAX, **kw)

    ax.set_ylim = capped
    ax.legend = lambda **kw: legend(**{**kw, "loc": "upper center", "bbox_to_anchor": (0.32, 0.99)})
    return fig, ax


with tempfile.TemporaryDirectory() as tmp:
    plt.subplots = _subplots_capped
    try:
        fp.figure1(results, Path(tmp))
    finally:
        plt.subplots = _subplots
    OUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(Path(tmp) / "figure1_training_curves.png", OUT)
print(f"wrote {OUT}")
