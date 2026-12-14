"""Figure 5 (Section 4.4): RHO-1 training curves by reference model, Figure 1 style.

The full-reference RHO-1 curve comes from token_selection_370m_wandb_curves.json; the
three cheaper-reference runs (190M, 370M step-375, 60M) come from
token_selection_370m_followup_curves.json.

Usage:  python figure5_reference_sweep.py      # writes figures/figure5_reference_sweep.png
"""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
F1 = 1.28
MAIN = json.loads((HERE / "token_selection_370m_wandb_curves.json").read_text(encoding="utf-8"))["arms"]
FOLLOWUP = json.loads((HERE / "token_selection_370m_followup_curves.json").read_text(encoding="utf-8"))["arms"]
OUT = HERE / "figures" / "figure5_reference_sweep.png"


def curve(arm):
    return np.array(arm["steps"], float), np.array(arm["curve"], float)


series = [
    ("RHO-1, 370M reference (full)", "#1f77b4", "-", "o", *curve(MAIN["rho_1"])),
    ("RHO-1, 190M reference", "#2ca02c", "-", "D", *curve(FOLLOWUP["ref190m"])),
    ("RHO-1, 370M step-375 reference", "#ff7f0e", "--", "^", *curve(FOLLOWUP["ref375"])),
    ("RHO-1, 60M reference", "#d62728", "-", "s", *curve(FOLLOWUP["ref60m"])),
]
for *_, xs, ys in series:
    assert len(xs) == 20 and xs[-1] == 2360
# The step-375 and 60M curves nearly coincide over the final steps, so the step-375
# series is dashed with hollow markers to keep the two apart, in the inset too.
HOLLOW = {"RHO-1, 370M step-375 reference"}


def face(label, color):
    return "white" if label in HOLLOW else color


def z(label):
    # draw the hollow series above the filled one it overlaps, so both stay visible
    return 3 if label in HOLLOW else 2


fig, ax = plt.subplots(figsize=(12, 6.9333), dpi=150)
for label, color, ls, mk, xs, ys in series:
    m = xs >= 500
    ax.plot(xs[m], ys[m], color=color, linestyle=ls, marker=mk, markersize=7, linewidth=1.8, label=label,
            markerfacecolor=face(label, color), markeredgewidth=1.6, zorder=z(label))
ax.set_xlabel("Training step", fontsize=17 * F1)
ax.set_ylabel("Macro task-loss bits-per-byte (lower is better)", fontsize=15 * F1)
ax.set_xlim(500, 2420)
ax.tick_params(labelsize=14 * F1)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
allv = np.concatenate([ys[xs >= 500] for *_, xs, ys in series])
ax.set_ylim(allv.min() - 0.02, allv.max() + 0.20)
ax.legend(fontsize=12.5 * F1, ncol=1, loc="upper left", bbox_to_anchor=(0.005, 0.99),
          handletextpad=0.4, handlelength=1.6, borderpad=0.35, labelspacing=0.35)

lo_x, hi_x = 1880, 2420
inset = ax.inset_axes((0.60, 0.50, 0.38, 0.37))
tail = []
for label, color, ls, mk, xs, ys in series:
    m = xs >= lo_x
    px, py = xs[m], ys[m]
    prev = np.flatnonzero(xs < lo_x)
    added = False
    if prev.size and px.size:
        i = prev[-1]
        x0, y0, x1, y1 = xs[i], ys[i], px[0], py[0]
        y_edge = y0 + (y1 - y0) * (lo_x - x0) / (x1 - x0)
        px = np.concatenate(([lo_x], px))
        py = np.concatenate(([y_edge], py))
        added = True
    inset.plot(px, py, color=color, linestyle=ls, marker=mk, markersize=6, linewidth=1.6,
               markerfacecolor=face(label, color), markeredgewidth=1.5, zorder=z(label),
               markevery=slice(1, None) if added else None)
    tail.extend(ys[m].tolist())
inset.set_xlim(lo_x, hi_x)
inset.set_ylim(min(tail) - 0.012, max(tail) + 0.024)
inset.set_title("final steps, rescaled", fontsize=12.5 * F1, style="italic")
inset.tick_params(labelsize=11 * F1)
inset.set_facecolor("white")
inset.set_zorder(6)
inset.patch.set_alpha(1.0)
y0, y1 = inset.get_ylim()
ax.add_patch(Rectangle((lo_x, y0), hi_x - lo_x, y1 - y0, fill=False, edgecolor="#555555", linewidth=1.1, zorder=5))
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=150, facecolor="white")
print(OUT, [(s[0], round(float(s[5][-1]), 4)) for s in series])
