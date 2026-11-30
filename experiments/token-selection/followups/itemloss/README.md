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
job 2039067 (passed), GPU job 2041653 (`gpu` partition and QoS, 1 L40S, 17 CPUs, 68,000 MB, 8 h).
