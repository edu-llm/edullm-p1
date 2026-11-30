# Follow-ups 5 and 6: per-item task loss and held-out LM loss

Both evaluations run in one Slurm job on one L40S (`itemloss_job.sbatch`), so the per-item
re-score and the held-out loss share hardware, for the 10 runs' final (step 2360) checkpoints:
full-loss control, both random-control runs, RHO-1, BLADE, Perplexity, Attention, REL-EMA,
and the step-625 and step-1000 switch runs.

- `itemloss_eval.py` (follow-up 5) imports `eval_task_loss_olmo_core.py` unchanged and runs the
  paper's OLMES 5-shot RC task-loss suite on all 40,582 items (batch size 1, bf16 autocast,
  torch SDPA), keeping each item's bpb. A summary per run checks that the per-label means of the
  item rows reproduce the saved `progress/task_loss/step2360_task_loss.json`. Joined with
  `../../contamination/matches_*.csv.gz` (built by `../../contamination/item_matches.py`), the
  rows give the macro with matched items removed, from the same run as the full macro.
- `heldout_loss.py` (follow-up 6, adapted from `../reference-sweep/mask-match/370m-checkpoints/mask_match.py`)
  scores each run's never-trained tail of its own saved instance order (positions 4,833,280 to
  4,885,155: 51,876 sequences, 106,242,048 tokens; seed 42 for nine runs, seed 69 for the second
  random control) and writes one row per sequence (CE sum in nats, token and byte counts), so
  rows can be dropped later, for example those BLADE's reference read.

`PREFLIGHT=1` runs both scripts' CPU-only `--preflight` mode. On FarmShare the job ran from
`analysis/itemloss-20261129-164305/` under the token-selection run directory: CPU preflight
job 2039067 (passed), GPU job 2041653 (`gpu` partition and QoS, 1 L40S, 17 CPUs, 68,000 MB, 8 h;
it ran 2026-11-29 20:22 to 2026-11-30 01:49 on oat-04 and exited 0).

## Results

`results/` holds the job's outputs, copied from FarmShare and SHA-256 checked (the Slurm logs stay on
FarmShare, as `job-2041653.out` and `.err`). `analyze.py` reads them and writes `itemloss_results.json`:

```
python analyze.py --blade-reference-order <BLADE's seed-59 order file>   # about 4 minutes on CPU
```

Every run's item rows reproduce its saved per-label task loss to within 1.6e-7 bpb (the check
allows 1e-3). Differences are arm minus the full-loss control at step 2360 (observed finals,
not fitted; positive = worse). CIs and p come from 20,000 paired bootstrap draws over items
(stratified by label) or held-out sequences, so they reflect evaluation sampling only, not
run-to-run noise.

20-label macro difference from the full-loss control, by item set:

| Run | All 40,582 items | Without the 2,432 reference-matched | Without either corpus's 3,079 matched | Held-out bpb difference |
| --- | --- | --- | --- | --- |
| Random control (seed-42 order) | 0.0104 | 0.0115 | 0.0115 | 0.0078 |
| Random control (seed-69 order) | 0.0140 | 0.0157 | 0.0160 | 0.0082 (own tail, unpaired) |
| RHO-1 | 0.0150 | 0.0194 | 0.0194 | 0.1516 |
| BLADE | 0.0743 | 0.0784 | 0.0784 | 0.2181 |
| Perplexity | 0.1706 | 0.1734 | 0.1738 | 0.2140 |
| Attention | 0.2378 | 0.2336 | 0.2339 | 0.1688 |
| REL-EMA | 0.2656 | 0.2687 | 0.2694 | 0.1745 |
| Step-625 switch | −0.0076 | −0.0047 | −0.0045 | 0.0028 |
| Step-1000 switch | −0.0001 | 0.0025 | 0.0027 | 0.0114 |

The full-loss control scores 1.6793, 1.6694 and 1.6715 bpb on the three item sets and 0.9906
bpb on the held-out tail.

- Dropping the reference-matched items narrows the step-625 switch's lead from 0.0076 to
  0.0047 bpb (95% CI [0.0002, 0.0092], p = 0.0391). Most of the change comes from MMLU's
  validation labels, where a sixth to a half of the items are matched. The shift is not specific to the
  arms that score against the reference: it moves their differences by 0.0025 to 0.0044 bpb
  and those of the random controls, Attention and REL-EMA by −0.0042 to 0.0031 bpb.
- Dropping the training-matched items changes no difference by more than 0.0005 bpb.
- Under the 10-benchmark macro (`../../per_benchmark.py`), both switch runs trail the control
  on all four item sets (step 625 by 0.0140 to 0.0143 bpb, step 1000 by 0.0181 to 0.0187).
- Held-out loss: the full-loss control is lowest. The two random-control runs, each on its own
  tail, differ by 0.0005 bpb. CI half-widths are at most 0.0005 bpb.
- BLADE's dynamic reference reads the first 921,600 positions of its seed-59 order (75 batches of
  2,048 at each of six syncs), which include 9,916 of the 51,876 tail sequences. BLADE's own
  model never trains on them; dropping them changes no held-out difference by more than 0.0002 bpb.
