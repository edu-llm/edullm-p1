#!/usr/bin/env python3
"""Treat the Centrifuge run (rho-1-cf32k) as one more arm under the paper's protocol.

Imports experiments/token-selection/fit_and_plot.py and flops.py unchanged and adds the arm:
  * Table 1 row (fitted final + 95% CI, alpha-free, steps >= 1000, 10k draws, seed 0),
    paired deltas vs the full-loss control, the pooled random control and RHO-1, and the
    overlapping-CI pairs with every arm; Figures 1 and 2 with the arm (written to --out-dir);
  * per-task differences against RHO-1 at step 2360 (on-disk task-loss files);
  * the paired step-by-step training-loss gap and grad norm (W&B; same batches, same order);
  * measured compute (W&B _runtime per step; Slurm wall times) and a FLOPs row in the
    flops.py convention.

Usage: python compare_cf_run.py --repo-dir <edullm checkout> --task-loss-dir <dir> --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

CF = "rho_1_cf32k"
WANDB_RHO1 = "eduLLM/token-selection/bad4d901c4579b8c0319ebcec43ba765"
WANDB_CF = "eduLLM/token-selection-centrifuge/253bb159c92f06252a2b7735dfac2ac9"
# Slurm wall times (sacct Elapsed), 4x L40S each.
WALL_S = {"rho_1": 16 * 3600 + 54 * 60 + 41, CF: 13 * 3600 + 2 * 60 + 34}  # jobs 1767877, 1902689
JOB = {"rho_1": "1767877 (oat-03)", CF: "1902689 (oat-05)"}
GPUS = 4


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo-dir", type=Path, required=True)
    p.add_argument("--task-loss-dir", type=Path, required=True, help="holds rho-1/ and rho-1-cf32k/ progress/task_loss")
    p.add_argument("--out-dir", type=Path, required=True)
    return p.parse_args()


def task_loss(dir_: Path, run: str) -> dict[int, dict]:
    out = {}
    for f in (dir_ / run / "progress" / "task_loss").glob("step*_task_loss.json"):
        d = json.loads(f.read_text())
        out[int(d["step"])] = d
    return dict(sorted(out.items()))


def history(api, path: str, keys: list[str]) -> dict[int, dict]:
    rows: dict[int, dict] = {}
    for r in api.run(path).scan_history(keys=["_step", *keys]):
        rows.setdefault(int(r["_step"]), r)
    return dict(sorted(rows.items()))


def main() -> None:
    args = parse_args()
    ts_dir = args.repo_dir / "experiments" / "token-selection"
    sys.path.insert(0, str(ts_dir))
    import fit_and_plot as fp
    import flops

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"protocol": "experiments/token-selection/fit_and_plot.py (unchanged, imported)"}

    # ---- curves -----------------------------------------------------------------------
    curves = fp.load_curves_from_json()
    tl = {k: task_loss(args.task_loss_dir, run) for k, run in (("rho_1", "rho-1"), (CF, "rho-1-cf32k"))}
    for k in ("rho_1", CF):
        for s, d in tl[k].items():
            mean = float(np.mean(list(d["task_loss_bpb"].values())))
            if abs(mean - d["macro_mean"]) > 1e-9:
                raise SystemExit(f"{k}@{s}: macro_mean {d['macro_mean']} != task mean {mean}")
    steps = np.array(list(tl["rho_1"]), float)
    if not np.array_equal(steps, curves["rho_1"][0]) or not np.allclose(
        [d["macro_mean"] for d in tl["rho_1"].values()], curves["rho_1"][1], atol=1e-12
    ):
        raise SystemExit("on-disk rho-1 task loss does not match the committed curve cache")
    curves[CF] = (np.array(list(tl[CF]), float), np.array([d["macro_mean"] for d in tl[CF].values()]))

    import wandb

    api = wandb.Api(timeout=120)
    wb_eval = history(api, WANDB_CF, ["eval/macro_bpb"])
    diff = max(abs(wb_eval[int(s)]["eval/macro_bpb"] - v) for s, v in zip(*curves[CF]) if int(s) in wb_eval)
    missing = [int(s) for s in curves[CF][0] if int(s) not in wb_eval]
    print(f"cf32k eval: on-disk vs W&B max |diff| {diff:.2e}; steps missing in W&B {missing}")
    report["cf_eval_vs_wandb"] = {"max_abs_diff": diff, "missing_steps": missing}

    # ---- paper protocol with the extra arm -------------------------------------------
    i = fp.ORDER.index("rho_1") + 1
    fp.ARMS.insert(i, (CF, "RHO-1 Centrifuge", "RHO-1 Centrifuge (32Ki)", "#17becf", "-.", "X"))
    fp.ORDER.insert(i, CF)
    fp.LABEL[CF], fp.LEGEND[CF], fp.COLOR[CF], fp.LINESTYLE[CF], fp.MARKER[CF] = fp.ARMS[i][1:]
    fp.INSET_KEYS = (*fp.INSET_KEYS, CF)
    res = fp.fit_all(curves)
    paper = json.loads((ts_dir / "token_selection_370m_final_numbers.json").read_text())
    r = res["rho_1"]
    print(f"rho_1 fitted {r['fitted_final']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]")
    report["reproduces_paper_rho_1"] = [round(r["fitted_final"], 4), round(r["ci_lo"], 4), round(r["ci_hi"], 4)]
    fp.print_table1(res)
    fp.print_deltas(res)
    report["table1"] = {
        k: {kk: float(res[k][kk]) for kk in ("fitted_final", "ci_lo", "ci_hi", "observed", "alpha")} for k in fp.ORDER
    }
    report["deltas"] = {
        f"{CF} - {b}": fp.delta_stats(res[CF]["boot"], res[b]["boot"]) for b in ("rho_1", "control", "random_control")
    }
    report["overlapping_ci_with"] = [
        k for k in fp.ORDER if k != CF and not (res[k]["ci_hi"] < res[CF]["ci_lo"] or res[CF]["ci_hi"] < res[k]["ci_lo"])
    ]
    report["eval_gap_by_step"] = {
        int(s): float(c - b) for s, c, b in zip(curves[CF][0], curves[CF][1], curves["rho_1"][1])
    }
    print("\ncf32k - rho_1 by eval step:", {k: round(v, 4) for k, v in report["eval_gap_by_step"].items()})
    fp.figure1(res, out_dir)
    fp.figure2(res, out_dir)
    report["paper_final_numbers_file"] = str(ts_dir / "token_selection_370m_final_numbers.json")
    del paper

    # ---- per-task at 2360 -------------------------------------------------------------
    a, b = tl[CF][2360]["task_loss_bpb"], tl["rho_1"][2360]["task_loss_bpb"]
    per_task = {t: {"cf32k": a[t], "rho_1": b[t], "diff": a[t] - b[t]} for t in b}
    report["per_task_2360"] = per_task
    worse = sum(v["diff"] > 0 for v in per_task.values())
    print(f"\nPer-task at 2360 (cf32k - rho_1): worse on {worse}/{len(per_task)}")
    for t, v in sorted(per_task.items(), key=lambda kv: -kv[1]["diff"]):
        print(f"  {t:<40} {v['rho_1']:.4f} -> {v['cf32k']:.4f}  {v['diff']:+.4f}")

    # Sensitivity (not the paper protocol): the same fit on the macro over the 19 non-BoolQ tasks.
    def macro_wo(k: str) -> tuple[np.ndarray, np.ndarray]:
        st_ = np.array(list(tl[k]), float)
        v = [np.mean([x for t, x in d["task_loss_bpb"].items() if not t.startswith("boolq")]) for d in tl[k].values()]
        return st_, np.array(v)
    sens = {}
    for k in ("rho_1", CF):
        st_, v = macro_wo(k)
        m = st_ >= fp.MIN_STEP
        sens[k] = fp.bootstrap_arm(st_[m], v[m], float(st_[-1]))
    dd = fp.delta_stats(sens[CF]["boot"], sens["rho_1"]["boot"])
    report["sensitivity_without_boolq"] = {
        **{k: {kk: float(sens[k][kk]) for kk in ("fitted_final", "ci_lo", "ci_hi")} for k in sens},
        f"{CF} - rho_1": dd,
    }
    print(f"\nwithout BoolQ: rho_1 {sens['rho_1']['fitted_final']:.4f}, cf32k {sens[CF]['fitted_final']:.4f}, "
          f"delta {dd['delta']:.4f} [{dd['ci_lo']:.4f}, {dd['ci_hi']:.4f}]")

    # ---- paired training loss ---------------------------------------------------------
    keys = ["train/CE loss", "train/CE loss (all tokens)", "optim/total grad norm", "throughput/device/TPS"]
    h = {"rho_1": history(api, WANDB_RHO1, keys), CF: history(api, WANDB_CF, keys)}
    kept = history(api, WANDB_CF, ["centrifuge/kept row fraction"])
    common = sorted(set(h["rho_1"]) & set(h[CF]))
    print(f"\ntrain history: {len(h['rho_1'])} / {len(h[CF])} steps, {len(common)} in common")

    def arr(k: str, key: str) -> np.ndarray:
        return np.array([h[k][s][key] for s in common], float)

    st = np.array(common)
    windows = [(1, 125), (126, 500), (501, 1000), (1001, 1500), (1501, 2000), (2001, 2360)]
    train = {"first_steps": {}, "windows": {}}
    for s in (1, 5, 10):
        if s in h["rho_1"] and s in h[CF]:
            train["first_steps"][s] = {k: h[k][s]["train/CE loss"] for k in ("rho_1", CF)}
    sel_d = arr(CF, "train/CE loss") - arr("rho_1", "train/CE loss")
    all_d = arr(CF, "train/CE loss (all tokens)") - arr("rho_1", "train/CE loss (all tokens)")
    gn_r = arr(CF, "optim/total grad norm") / arr("rho_1", "optim/total grad norm")
    for lo, hi in windows:
        m = (st >= lo) & (st <= hi)
        train["windows"][f"{lo}-{hi}"] = {
            "selected_ce_diff_mean": float(sel_d[m].mean()),
            "all_token_ce_diff_mean": float(all_d[m].mean()),
            "all_token_ce_cf_higher_share": float((all_d[m] > 0).mean()),
            "grad_norm_ratio_median": float(np.median(gn_r[m])),
        }
    report["train_loss_paired"] = train
    print("first steps CE:", train["first_steps"])
    for w, v in train["windows"].items():
        print(f"  steps {w:<10} sel CE {v['selected_ce_diff_mean']:+.4f}  all-token CE {v['all_token_ce_diff_mean']:+.4f}"
              f"  cf higher {v['all_token_ce_cf_higher_share']:.0%}  grad-norm ratio {v['grad_norm_ratio_median']:.3f}")

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
    k = 25
    smooth = lambda x: np.convolve(x, np.ones(k) / k, mode="valid")  # noqa: E731
    ax.plot(st[k - 1 :], smooth(all_d), color="#17becf", label="all-token CE")
    ax.plot(st[k - 1 :], smooth(sel_d), color="#1f77b4", linestyle="--", label="selected-token CE")
    ax.axhline(0, color="#999999", linewidth=1)
    ax.set_xlabel("Training step")
    ax.set_ylabel(f"Centrifuge - RHO-1 train CE ({k}-step mean)")
    ax.legend()
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "train_ce_gap.png", facecolor="white")
    plt.close(fig)

    # ---- measured compute -------------------------------------------------------------
    # W&B flushes metrics in buffered batches, so _runtime is not a per-step clock; the
    # instantaneous per-device throughput is. Steady state excludes the first 10 steps and
    # every step right after an eval/checkpoint (multiples of 125).
    comp = {}
    for kk in ("rho_1", CF):
        s_ = np.array(sorted(h[kk]))
        sps = flops.GLOBAL_BATCH_TOKENS / (GPUS * np.array([h[kk][s]["throughput/device/TPS"] for s in s_], float))
        steady = (s_ > 10) & ((s_ - 1) % 125 != 0) & (s_ <= 2360)
        med = float(np.median(sps[steady]))
        comp[kk] = {
            "job": JOB[kk],
            "s_per_step_median": med,
            "train_only_h_est": med * 2360 / 3600,
            "eval_checkpoint_startup_overhead_h": (WALL_S[kk] - med * 2360) / 3600,
            "wall_h": WALL_S[kk] / 3600,
            "gpu_h": GPUS * WALL_S[kk] / 3600,
            "train_only_gpu_h_est": GPUS * med * 2360 / 3600,
        }
    comp["speedup_s_per_step"] = comp["rho_1"]["s_per_step_median"] / comp[CF]["s_per_step_median"]
    comp["speedup_wall"] = WALL_S["rho_1"] / WALL_S[CF]
    report["measured_compute"] = comp
    print("\nmeasured compute:", json.dumps(comp, indent=1))

    # ---- FLOPs row (flops.py convention: batch forwards) ------------------------------
    kept_vals = [v["centrifuge/kept row fraction"] for v in kept.values() if v["centrifuge/kept row fraction"] is not None]
    f = float(np.mean(kept_vals))
    mm_bwd = 4 * flops.N  # dX and dW for every matmul parameter, per token
    att_bwd_full = 8 * flops.L * flops.T * flops.D  # dP, dV, dQ, dK
    att_bwd_cf = 4 * flops.L * flops.T * flops.D * (f + f * f)  # dP, dQ kept x all; dK, dV kept x kept
    assert abs(mm_bwd + att_bwd_full - 2 * flops.FWD_PER_TOKEN) < 1
    step_bf = 1 + (f * mm_bwd + att_bwd_cf) / flops.FWD_PER_TOKEN
    tab = flops.table()
    ctrl = tab["Full-loss control"]["in_run_1e18"]
    offline_ref = tab["RHO-1"]["total_1e18"] - tab["RHO-1"]["in_run_1e18"]
    in_run = flops.TRAIN_STEPS * step_bf * flops.BF / 1e18
    row = {
        "kept_row_fraction_mean": f,
        "batch_forwards_per_step": step_bf,
        "in_run_1e18": in_run,
        "total_1e18": in_run + offline_ref,
        "in_run_rel_control": in_run / ctrl,
        "total_rel_control": (in_run + offline_ref) / ctrl,
        "rho_1_row": tab["RHO-1"],
    }
    report["flops"] = row
    print("\nFLOPs:", json.dumps(row, indent=1))

    (out_dir / "compare_cf_run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {out_dir / 'compare_cf_run.json'}")


if __name__ == "__main__":
    main()
