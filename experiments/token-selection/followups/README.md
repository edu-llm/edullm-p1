# Follow-up experiments (paper Section 4)

The code behind the paper's follow-up experiments: the switch runs (Sections 4.1 and
4.2), the Centrifuge-style sparse backward (Section 4.3) and the reference-model sweep
(Section 4.4). Every follow-up ran on FarmShare under the same contract as the reported
arms (same entrypoint, train module, corpus, seeds, batch and checkpoint/eval ladder),
from an OLMo-core tree that is the vendored base,
[`../olmo_core_token_selection/`](../olmo_core_token_selection/) (fork commit `64c28145`),
with a few files added or replaced. Each `overlay/` folder below holds exactly those
files, at the paths they have inside `.edullm/`.

The files are copied from the trees the runs used. The only edits are the same
comment-only wording changes this repository made to the base tree (commit `e33e701`):
the `arms.py` and entrypoint docstrings, one `arms.py` comment, and one test assertion.
Rebuilding each tree from the base plus its overlays reproduces the as-run tree apart from
those comment edits (here and in the base) and the `tar -m` flag that commit `a587abb`
added to the base's `farmshare/sync_repo.sh`.

## Rebuilding a tree

```bash
mkdir -p tree/.edullm
cp -r ../olmo_core_token_selection/. tree/.edullm/
cp -r switch/overlay/. tree/.edullm/       # then each further overlay, in the order below
# OLMo-core library: src/ from edu-llm/OLMo-core at 64c28145, the same for every tree
```

| Tree | Used for | Overlays, in order | Source | `git_commit` the runs recorded |
| --- | --- | --- | --- | --- |
| switch | Sections 4.1 and 4.2 | `switch/` | OLMo-core `0fe9b5e0` (branch `edullm/token-selection-370m-switch`) | `0fe9b5e0` |
| reference models | Section 4.4 references, scoring and mask match | `switch/`, `reference-sweep/reference-models/` | OLMo-core `4f2df893` (branch `edullm/token-selection-small-reference`) | `4f2df893` |
| Centrifuge | Section 4.3 | `centrifuge/` | uncommitted tree: `64c28145` plus the five overlay files | `64c28145` (identity also carries `centrifuge: true`) |
| `rho-1-ref190m`, `rho-1-ref375`, `rho-1-ref60m` | Section 4.4 RHO-1 runs | `reference-sweep/rho-1-<ref>/` | uncommitted tree: `64c28145` plus that `arms.py` | `64c28145` |

The follow-up commits touch `.edullm/` only, and every tree on FarmShare carries the same
OLMo-core `src/`.

Tests: in a rebuilt tree, `PYTHONPATH=src:.edullm python -m pytest .edullm/tests -q` runs
on CPU. The Centrifuge tests exercise the sparse backward through its plain-math path; the
Triton kernels need a GPU. The base test `test_exact_approved_arm_family_and_wandb_routing`
fails in the Centrifuge and `rho-1-ref*` trees, which add arms to `ARM_SPECS` without
updating that test. `conftest.py` here only keeps a
root-level `pytest` from collecting the overlay tests in place.

## Runs

| Arm | Section | W&B run | Slurm job, hardware |
| --- | --- | --- | --- |
| `rho1-switch625` | 4.1, 4.2 | `eduLLM/token-selection/22df68cb1dcb811efcbc32a06d0baa9f` | 1798726, 4×L40S |
| `rho1-switch1000` | 4.1, 4.2 | `eduLLM/token-selection/2562382f3bd05f37ad4c9dc499e24818` | 1798727, 4×L40S |
| `rho-1-cf32k` | 4.3 | `eduLLM/token-selection-centrifuge/253bb159c92f06252a2b7735dfac2ac9` | 1902689, 4×L40S |
| `instruct-reference-190m` | 4.4 | `eduLLM/token-selection/348a63d3d1e797c8aa12cd3c995e7134` | 1819858, 1×L40S |
| `instruct-reference-60m` | 4.4 | `eduLLM/token-selection/3c4fec508e0a0dae5d1de8b15a687f7d` | 1819857, 1×L40S |
| `rho-1-ref190m` | 4.4 | `eduLLM/token-selection-ref190m/8e6906d13f1cf74bac393ea256fe41e3` | 1851266, 4×L40S |
| `rho-1-ref375` | 4.4 | `eduLLM/token-selection-ref375/3b67dae7d8ee6d38afdf85a0a76977e1` | 1851267, 4×L40S |
| `rho-1-ref60m` | 4.4 | `eduLLM/token-selection-ref60m/4af2158cc2e257e2eae1f8441f180650` | 1966906, 4×L40S |

Every 4×L40S run was launched like a reported arm (`train_job.sbatch` with `ARM`,
`REPO_DIR` set to its tree and `TRAIN_GPUS=4`). The task-loss curves of the switch runs
and the three `rho-1-ref*` runs are in
[`../token_selection_370m_followup_curves.json`](../token_selection_370m_followup_curves.json),
drawn by [`../figure4_switch.py`](../figure4_switch.py) and
[`../figure5_reference_sweep.py`](../figure5_reference_sweep.py) and scored under the paper
protocol (fitted finals, 95% CIs, paired differences) by
[`../followup_stats.py`](../followup_stats.py).

## Sections 4.1 and 4.2: switch runs (`switch/`)

`rho1-switch625` and `rho1-switch1000` (`FOLLOW_UP_ARM_SPECS` in `arms.py`) are the `rho-1`
spec plus `full_loss_from_step` (625 or 1000) and `branch_from="rho-1"`. They start from
RHO-1's own permanent checkpoint at the switch step, instead of retraining the identical
first steps, and train every later step on all valid tokens.

- `train_module.py`: `TokenSelectionState.effective_method()` returns `"full"` once the
  completed step count reaches the switch, so with a switch at 625, steps 1 to 625 select
  and step 626 is the first full-loss step.
- `token_selection_entrypoint.py`: `--branch-checkpoint` accepts only the parent's
  step-N checkpoint whose fingerprint matches the parent arm's identity
  (`assert_branch_parent`), then loads it like a resume, so the optimizer state, LR
  schedule and data order continue from step N.
- `farmshare/launch.sh`: `RECOVERY_MODE=branch` copies the parent's task-loss results up to
  step N, marks step N durable, and passes the parent's W&B run id on.
- `wandb_history.py`: replays the parent's W&B history for steps 0 to N into the new run,
  so its curves start at step 0.
- `recipe.py`: adds `full_loss_from_step` and `branch_from` to the run identity of these
  two arms only.

Both runs used `RECOVERY_MODE=branch` with this tree's `farmshare/` as `SCRIPTS_DIR`.

## Section 4.3: Centrifuge-style sparse backward (`centrifuge/`)

`rho-1-cf32k` is the `rho-1` spec with `centrifuge=True`, a 32Ki-token rank microbatch and
its own W&B project; nothing else changes (`tests/test_centrifuge_arms.py` checks this).
`rho-1-cf16k` is the same at 16Ki, kept as a fallback in case 32Ki did not fit; no
training run used it, and `grad_diag.py` uses it as the 16Ki comparison.

- `token_selection_370m/centrifuge.py`: the sparse backward after Chai et al. (ICLR 2026,
  arXiv:2502.00340). Dropped tokens' keys and values get no gradient, and every block's
  backward runs on the kept rows only, with Triton attention kernels. `install()` swaps it
  into the model before parallelization, `CentrifugeTrainModule` captures each step's keep
  mask, and `CentrifugeStatsCallback` logs `centrifuge/kept row fraction` and fails the run
  if a step skipped the sparse backward. The file is the one at OLMo-core `54abfd27`
  (branch `edullm/token-selection-370m-centrifuge`, a benchmark path then) plus a docstring
  update and `CentrifugeStatsCallback`. `tests/test_centrifuge.py` is unchanged from that
  commit.
- `token_selection_370m/arms.py`: the `ArmSpec.centrifuge` field and the two arms.
- `token_selection_370m/recipe.py`: installs Centrifuge, picks `CentrifugeTrainModule`,
  adds the stats callback, and adds `centrifuge: true` to the identity, all only when
  `arm.centrifuge` is set.

The run used the base tree's `farmshare/` and the same input manifest as `rho-1`
(`RECOVERY_MODE=fresh`).

`analysis/`:

- `grad_fidelity.py`: at RHO-1 checkpoints, the gradient of one full production batch
  under the regular trainer (16Ki), under Centrifuge at 32Ki, and under the regular trainer
  on the next batch (the batch-to-batch floor), plus a repeat for the comparison's own
  noise. Job 1900445, steps 125, 625, 1250 and 2250, `TAG=all4b`, `REPEAT=1`, output
  `grad_fidelity_all4b.json`.
- `grad_diag.py`: splits the same gradient error into kernel error (Triton against the
  math path), microbatch effect (16Ki against 32Ki) and the intended approximation (math
  path against the regular trainer). Job 1902706, steps 125 and 1250, output
  `grad_diag_diag1.json`.
- `grad_fidelity_guard.sbatch` runs `grad_fidelity_job.sbatch` (1×L40S, Centrifuge tree,
  `GF_SCRIPT` picks the script).
- `compare_cf_run.py`: scores `rho-1-cf32k` as one more arm under the paper protocol by
  importing [`../fit_and_plot.py`](../fit_and_plot.py) and [`../flops.py`](../flops.py)
  unchanged: fitted final with 95% CI, paired differences, per-task differences at step
  2360, the paired training-loss gap, measured seconds per step and a FLOPs row. It reads
  both runs' on-disk task-loss files and their W&B histories:
  `python compare_cf_run.py --repo-dir <checkout> --task-loss-dir <dir> --out-dir <dir>`.
  Output `compare_cf_run.json`.

## Section 4.4: reference-model sweep (`reference-sweep/`)

### Smaller references (`reference-models/`)

`instruct-reference-190m` and `instruct-reference-60m` (`REFERENCE_SIZE_ARM_SPECS` in
`arms.py`) repeat `instruct-reference`'s recipe (corpus, one epoch, 940 steps, global
batch, LR schedule, seeds, checkpoint ladder) with only the model swapped: `olmo2_190M`
(d_model 768, 12 layers, 12 heads) or `olmo2_60M` (384, 8, 8), and a 32Ki rank microbatch,
a throughput setting only. `recipe.py` builds the model named by `ArmSpec.model`;
`eval_task_loss_olmo_core.py` and `farmshare/attention_diagnostic.py` pick the model size
from the checkpoint's own shapes. `reference_size_bench.py` and
`farmshare/reference_size_job.sbatch` are the throughput benchmark used to size the
microbatch. Both references trained like the 370M reference, on one L40S
(`qos=normal`, `TRAIN_GPUS=1`, `EDULLM_LOCAL=1`).

### Offline scoring tables (`scoring/`)

Each RHO-1 sweep arm reads a full-corpus reference-loss table, built by
`farmshare/score_reference.py` (unchanged from the base) through thin wrappers, all run
under the reference-models tree:

- 60M step 940: `score_reference_small.py` via `score_small_job.sbatch` (jobs 1830968,
  which hit its 12 h limit, and 1842921, which resumed from the checkpointed chunks). The
  wrapper takes the checkpoint from `--reference`, builds the model from the checkpoint's
  shapes, and never registers the table in `ready.json`.
- 190M step 940 and 370M step 375 (`instruct-reference`'s own step-375 checkpoint): the
  same wrapper with a chunk budget (`score_reference_chunked.py`, `chunk_limit.py`), one
  65,536-row chunk per job, chained by `score_chunk_job.sbatch` and `chain_submit.sh.tmpl`.
  The remaining chunks were then scored in parallel (`par_job.sbatch`,
  `par_submit.sh.tmpl`, `slice_worker.py`, `par_common.py`), the worker first checked
  against the sequential run's hash for chunk 0 of the 190M table (`par_test.sbatch`,
  job 1849364), and the chunks
  folded into the table by `asm_job.sbatch` (`asm_submit.sh.tmpl`), which reruns
  `score_reference.py`'s parity check and writes the manifest. The 190M table scored
  chunks 0 to 72 in sequence and 73 to 74 in parallel; the step-375 table, 0 to 33 and 34
  to 74.
- The `.tmpl` files are the submit scripts with the per-table values left as
  placeholders: `__E__` the experiment directory, `__OUT__` the table's output directory,
  `__REF__` the reference checkpoint, `__NAME__` and `__ASMNAME__` the job names
  (`score190`/`par190`/`asm190`, `score375`/`par375`/`asm375`), `__TIME__` the job time
  limit (35 min for 190M, 50 min for step 375) and `__NICE__` (empty for 190M,
  `--nice=100` for step 375).
- `tables/` holds each finished table's `manifest.json`: per-chunk sha256, the reference
  checkpoint's sha256, the corpus binding and the parity check. The tables themselves
  (40 GB each) are not included.

### RHO-1 with each reference (`rho-1-ref190m/`, `rho-1-ref375/`, `rho-1-ref60m/`)

Each tree's `arms.py` appends one arm,
`dataclasses.replace(ARM_SPECS["rho-1"], name=..., run_id=..., wandb_project_override=...)`.
The reference itself is swapped through the input manifest (`EDULLM_INPUT_MANIFEST`): each
run's manifest is `rho-1`'s with its two reference entries pointed at the smaller
reference, so each run records `rho-1`'s contract strings but its own
`reference_sha256` and `reference_scores_sha256`.

| Arm | `instruct-reference-370m/checkpoints/step940` resolves to | `instruct-reference-370m-step940/regmix-10b-v1` resolves to |
| --- | --- | --- |
| `rho-1-ref190m` | `runs/instruct-reference-190m/checkpoints/step940/model_eval.pt` | the 190M step-940 table |
| `rho-1-ref375` | `runs/instruct-reference/checkpoints/step375/model_eval.pt` | the 370M step-375 table |
| `rho-1-ref60m` | `runs/instruct-reference-60m/checkpoints/step940/model_eval.pt` | the 60M step-940 table |

The three runs used the base tree's `farmshare/` (`RECOVERY_MODE=fresh`).

### Mask match (`mask-match/`)

`mask_match.py` takes 1,024 RegMix-10B instances (sample seed 0, 2,097,152 tokens), builds
RHO-1 masks exactly as production does (`selection_weights("rho_excess", ...)`, top 60%
per row of current minus reference loss, data seed 42 for ties) with the RHO-1 checkpoints
at steps 125, 625, 1250 and 2250 as the current model, and reports for each reference
checkpoint the fraction of the production mask's kept tokens (the offline 370M step-940
table) that its mask also keeps. A random mask gives 0.60.

- `370m-checkpoints/`: scores `instruct-reference`'s own checkpoints (steps 125 to 940).
  Job 1819536, run from OLMo-core `54abfd27`, whose arm, selection, scoring and
  input-resolution code match the base. Output `mask_match.json`.
- `smaller-references/`: the same script with `--ref-run` and model-size detection. Jobs
  1826263 (60M) and 1829555 (190M), reference-models tree. Outputs `mask_match_60m.json`
  and `mask_match_190m.json` (each written as `mask_match.json`).

The paper's numbers are the means over the four RHO-1 checkpoints of
`rho1.<step>.by_reference_step.<ref step>.mask_overlap`: 0.804 for the 370M step-375
checkpoint, 0.809 for 190M step 940, 0.760 for 60M step 940, against a random overlap of
0.600 (`rho1.<step>.random_overlap`).
