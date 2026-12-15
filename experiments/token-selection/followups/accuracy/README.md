# Answer-selection accuracy at the final checkpoints

The paper's metric is task-loss bits per byte: the loss of the gold continuation only, not
whether the model picks it. This follow-up measures answer-selection accuracy on the same
40,582 items, for the same 10 runs' final (step 2360) checkpoints: full-loss control, both
random-control runs, RHO-1, BLADE, Perplexity, Attention, EMA excess loss (run ID REL-EMA), and
the step-625 and step-1000 switch runs. It is a secondary check on observed finals; there are no
accuracy curves or power-law fits.

- `accuracy_eval.py` imports `../../olmo_core_token_selection/eval_task_loss_olmo_core.py`
  unchanged. For each of the paper's 20 `*_rc_5shot_bpb` labels it runs the `*_rc_5shot`
  sibling, which has the same items but scores every answer choice (148,840 requests; batch
  size 1, bf16 autocast, torch SDPA). The metric follows the OLMES request file: length-normalized
  accuracy (summed log-likelihood per character) for every label except BoolQ, which uses the raw
  sum. It writes one row per choice (summed log-likelihood in fp32, string, byte and token lengths)
  plus an exact replica of the evaluator's own bf16 score.
- Self-checks in every job: the gold choice's bpb rebuilt from the rows reproduces the saved
  `progress/task_loss/step2360_task_loss.json` for all 20 labels (largest gap 1.5e-7 bpb), the bf16
  replica reproduces the evaluator's per-item scores bit for bit, and the item counts match.
- Reported accuracy uses the fp32 scores. Under bf16, 744 to 959 items per run tie between two
  choices and the evaluator then takes the first; its own bf16 accuracy is kept in the results and
  differs from the fp32 figure by at most 0.10 points on the 20-label macro.

`PREFLIGHT=1` runs a CPU-only check that scores a few requests per label. On FarmShare the jobs ran
from `analysis/accuracy-20261215-072659/` under the token-selection run directory: CPU preflight
job 2155219 (passed), then one job per checkpoint on the `normal` partition (1 L40S, 4 CPUs,
16,000 MB, 1.5 h limit, about 40 minutes and 7.6 GB peak each), jobs 2155204 to 2155212 and
2155284, all on 2026-12-15 and all exiting 0.

## Results

`results/` holds the jobs' outputs, copied from FarmShare and checked against `results/SHA256SUMS`
(the Slurm logs stay on FarmShare as `job-<id>-<arm>.out` and `.err`). `analyze.py` re-scores
every item from the rows, checks the re-scored accuracies against each job's summary, and writes
`accuracy_results.json`:

```
python analyze.py   # about 1 minute on CPU
```

Accuracies are percentages. Differences are the run minus the full-loss control, in accuracy
points (positive = more accurate). CIs and p come from 20,000 paired bootstrap draws over items
(seed 0, stratified by label), so they reflect evaluation sampling only, not run-to-run noise;
p < 0.0001 means no draw crossed zero. Chance is 28.92% on the 20-label macro and 32.84% on the
10-benchmark macro.

| Run | 20-label macro | 10-benchmark macro | MMLU (8 labels) | 20-label difference | 10-benchmark difference | MMLU difference | 9 benchmarks, no BoolQ | BoolQ "yes" answers |
|---|---|---|---|---|---|---|---|---|
| Full-loss control | 31.00 | 36.66 | 25.30 | | | | | 83.7% |
| Random control (seed 42) | 31.01 | 36.68 | 25.31 | 0.01 [−0.54, 0.54], p = 0.980 | 0.03 [−0.55, 0.59], p = 0.930 | 0.01 [−0.90, 0.90], p = 0.992 | −0.28 [−0.90, 0.33], p = 0.381 | 97.6% |
| Random control (seed 69) | 31.40 | 36.88 | 25.70 | 0.40 [−0.18, 0.97], p = 0.175 | 0.22 [−0.38, 0.82], p = 0.473 | 0.40 [−0.59, 1.38], p = 0.432 | 0.27 [−0.37, 0.91], p = 0.416 | 78.5% |
| RHO-1 | 31.26 | 36.68 | 25.44 | 0.26 [−0.29, 0.81], p = 0.357 | 0.02 [−0.55, 0.59], p = 0.949 | 0.14 [−0.80, 1.10], p = 0.782 | −0.31 [−0.93, 0.30], p = 0.314 | 97.9% |
| BLADE | 29.65 | 34.21 | 25.07 | −1.35 [−1.97, −0.71], p < 0.0001 | −2.45 [−3.11, −1.78], p < 0.0001 | −0.23 [−1.32, 0.86], p = 0.672 | −0.75 [−1.43, −0.07], p = 0.032 | 19.8% |
| Perplexity | 30.47 | 35.82 | 25.12 | −0.53 [−1.13, 0.08], p = 0.089 | −0.84 [−1.48, −0.20], p = 0.012 | −0.18 [−1.23, 0.87], p = 0.742 | −0.42 [−1.10, 0.26], p = 0.225 | 68.7% |
| Attention | 30.08 | 34.55 | 25.44 | −0.92 [−1.59, −0.25], p = 0.008 | −2.11 [−2.85, −1.39], p < 0.0001 | 0.13 [−0.96, 1.22], p = 0.826 | −0.10 [−0.85, 0.64], p = 0.788 | 1.0% |
| EMA excess loss (REL-EMA) | 29.38 | 33.58 | 24.87 | −1.62 [−2.25, −0.99], p < 0.0001 | −3.07 [−3.76, −2.39], p < 0.0001 | −0.43 [−1.52, 0.66], p = 0.432 | −1.17 [−1.85, −0.48], p = 0.0009 | 4.0% |
| Switch at step 625 | 31.34 | 37.01 | 25.42 | 0.34 [−0.21, 0.89], p = 0.217 | 0.35 [−0.23, 0.92], p = 0.234 | 0.11 [−0.81, 1.05], p = 0.815 | −0.01 [−0.64, 0.61], p = 0.969 | 99.9% |
| Switch at step 1000 | 31.24 | 36.81 | 25.55 | 0.24 [−0.32, 0.80], p = 0.403 | 0.16 [−0.41, 0.73], p = 0.590 | 0.25 [−0.71, 1.21], p = 0.626 | −0.23 [−0.85, 0.40], p = 0.471 | 99.9% |

RHO-1 minus the seed-42 random control: 0.25 [−0.30, 0.80], p = 0.366 on the 20-label macro and
0.00 [−0.56, 0.56], p = 0.980 on the 10-benchmark macro. The seed-69 random control minus the
seed-42 one: 0.39 [−0.16, 0.94], p = 0.169 and 0.19 [−0.40, 0.80], p = 0.518.

What the numbers show:

- Every run is close to chance: 29.4% to 31.4% on the 20-label macro against 28.9% for chance.
  MMLU is at chance for every run (24.9% to 25.7% against 25%).
- The step-625 switch's task-loss gain, which comes from MMLU, does not show up as answer
  selection: its MMLU accuracy is 0.11 points above the control's, with a CI of [−0.81, 1.05].
  Neither switch run, RHO-1, nor the second random control differs clearly from the full-loss
  control on any of the four summaries.
- The arms that trail in task loss also trail in accuracy: EMA excess loss, BLADE and Attention
  are clearly below the control on both macros, and Perplexity on the 10-benchmark macro.
- BoolQ accuracy at this scale mostly reflects which answer a run nearly always gives (62.2% of
  the gold answers are "yes"). The switch runs answer "yes" to 99.9% of questions and score the
  majority rate, 62.1%; Attention and EMA excess loss answer "no" to 96% or more and score 38.3%.
  BoolQ is a tenth of the 10-benchmark macro, so this alone moves it by up to 2.4 points. Without
  BoolQ, Attention's gap shrinks from −2.11 to −0.10 points, while EMA excess loss (−1.17) and
  BLADE (−0.75) stay clearly below the control.
- ARC-Challenge accuracy is below chance for every run (20.6% to 23.3% against 25%).
