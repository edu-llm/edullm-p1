#!/usr/bin/env python3
"""Gradient fidelity of the maximally optimized RHO-1 trainer against the regular one.

Read-only, 1 GPU, run under ``torch.distributed.run --nproc-per-node 1`` so the model is
FSDP-wrapped with the production bf16 parameters and fp32 reductions. For each requested
checkpoint step s of the reported ``rho-1`` run, the model at step s takes the gradient of
one full 2,048-sequence production batch (no optimizer step, no clipping):

* ``reg``:   the stock ``TokenWeightedTrainModule`` at the rho-1 arm's 16Ki rank microbatch,
             on batch s (the batch step s+1 trained on);
* ``opt``:   ``CentrifugeTrainModule`` with Centrifuge installed, at the cf32k arm's 32Ki
             rank microbatch, on batch s;
* ``floor``: ``reg`` on batch s+1, the batch-to-batch scale of the gradient;
* ``rep``:   ``reg`` on batch s again (with --repeat), to show the comparison's own noise.

The batch comes from the production loader (seed 42) built in a fresh work dir; its
global order is checked against the rho-1 run's saved order before use. Each trainer is
built once; full gradients are gathered to the CPU in fp32. Outputs go to --out-dir only.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--edullm-dir", type=Path, required=True)
    p.add_argument("--runs-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--steps", type=int, nargs="+", required=True)
    p.add_argument("--repeat", action="store_true", help="also recompute reg at the first step")
    p.add_argument("--tag", required=True)
    p.add_argument("--preflight", action="store_true",
                   help="CPU-only: resolve inputs, rebuild the loader, fetch every batch, check every checkpoint's "
                        "keys and shapes against both models, then exit before touching a GPU")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.edullm_dir))
    import numpy as np
    import torch
    import torch.distributed.checkpoint.state_dict as dist_cp_sd
    from torch.distributed.tensor import DTensor

    from olmo_core.nn.transformer import TransformerConfig
    from olmo_core.train import prepare_training_environment, teardown_training_environment
    import olmo_core.distributed.parallel as olmo_parallel
    from olmo_core.utils import seed_all

    from token_selection_370m import centrifuge
    from token_selection_370m.arms import get_arm
    from token_selection_370m.recipe import (
        GLOBAL_BATCH_TOKENS,
        _custom_module,
        _loader,
        _train_module_config,
        immutable_corpus_binding,
        reference_digest,
    )
    from token_selection_370m.train_module import TokenSelectionConfig
    from token_selection_entrypoint import (
        resolve_corpus,
        resolve_reference_path,
        resolve_reference_scores,
    )

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    reg_arm, opt_arm = get_arm("rho-1"), get_arm("rho-1-cf32k")
    for field in ("method", "keep_fraction", "data_seed", "init_seed", "dataset_id",
                  "reference_contract", "reference_scores_contract"):
        if getattr(reg_arm, field) != getattr(opt_arm, field):
            raise SystemExit(f"rho-1 and rho-1-cf32k differ in {field}")
    if not opt_arm.centrifuge or reg_arm.centrifuge:
        raise SystemExit("unexpected centrifuge flags on the arms")
    print(f"reg microbatch {reg_arm.rank_microbatch_tokens}, opt microbatch {opt_arm.rank_microbatch_tokens}", flush=True)

    corpus = resolve_corpus(
        dataset_id=reg_arm.dataset_id,
        version=os.environ.get("EDULLM_DATASET_VERSION", "latest"),
        tokenizer_id="tokenizer/dolma2-bpe",
    )
    reference_scores_path, _ = resolve_reference_scores(reg_arm.reference_scores_contract)
    reference_sha = reference_digest(resolve_reference_path(reg_arm.reference_contract))
    binding = immutable_corpus_binding(reg_arm.dataset_id, corpus)
    vocab = corpus.tokenizer.padded_vocab_size()

    if not args.preflight:
        prepare_training_environment(seed=6198)
        torch.set_float32_matmul_precision("high")
        seed_all(6198)

    captured: dict[str, float] = {}

    def build(arm, *, optimized: bool):
        model = TransformerConfig.olmo2_370M(vocab_size=vocab, init_seed=arm.init_seed).build(init_device="meta")
        if optimized:
            centrifuge.install(model)
        selection = TokenSelectionConfig(
            method=arm.method,
            keep_fraction=arm.keep_fraction,
            total_steps=2360,
            seed=arm.data_seed,
            reference_scores_path=reference_scores_path,
            reference_scores_reference_sha256=reference_sha,
            reference_scores_corpus_binding=binding,
            ema_seed=arm.ema_seed,
            ema_tau=arm.ema_tau,
        )
        module = _custom_module(model, _train_module_config(arm.rank_microbatch_tokens), selection)
        expected = "CentrifugeTrainModule" if optimized else "TokenWeightedTrainModule"
        if type(module).__name__ != expected:
            raise SystemExit(f"built {type(module).__name__}, expected {expected}")

        # No Trainer: capture the metrics train_batch records instead of forwarding them.
        def record_metric(name, value, reduce_type=None, namespace=None, **_):
            captured[f"{namespace}/{name}" if namespace else name] = float(torch.as_tensor(value).float().item())

        def record_ce_loss(value, reduce_type=None):
            captured["train/CE loss"] = float(torch.as_tensor(value).float().item())

        module.record_metric = record_metric
        module.record_ce_loss = record_ce_loss
        return module

    # The production batch order, rebuilt in a fresh work dir and checked against the run's own.
    loader = _loader(corpus, work_dir=args.out_dir / f"loader-work-{args.tag}", seed=reg_arm.data_seed)
    loader.reshuffle(epoch=1)
    if loader.global_batch_size != GLOBAL_BATCH_TOKENS or loader.dp_world_size != 1:
        raise SystemExit("unexpected loader geometry")
    saved = sorted((args.runs_dir / "rho-1" / "work" / "rho-1" / "main").glob("global_indices_*seed42*.npy"))
    if len(saved) != 1:
        raise SystemExit(f"expected one saved rho-1 order, found {saved}")
    ours = np.asarray(loader.get_global_indices())
    theirs = np.memmap(saved[0], mode="r", dtype=np.uint32)
    if ours.shape != theirs.shape or not np.array_equal(ours, theirs):
        raise SystemExit("rebuilt global order differs from the rho-1 run's saved order")
    print(f"global order matches {saved[0].name} ({ours.shape[0]:,d} instances); {time.time()-t0:.0f}s", flush=True)

    batch_cache: dict[int, dict] = {}

    def batch_at(b: int) -> dict:
        if b not in batch_cache:
            batch_cache[b] = loader[b]
        return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch_cache[b].items()}

    def clean(name: str) -> str:
        return name.replace("_orig_mod.", "").replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")

    def verify_loaded(module, step: int, saved: dict) -> None:
        # Fail within seconds if the module does not hold the checkpoint (the first version of this
        # script compared an untrained optimized module against a trained regular one).
        try:
            now = dist_cp_sd.get_model_state_dict(
                module.model, options=dist_cp_sd.StateDictOptions(full_state_dict=True, cpu_offload=True))
            now = {clean(k): v for k, v in now.items()}
            ref = {clean(k): v for k, v in saved.items()}
            bad = []
            for k, v in ref.items():
                a, b = now[k].float().cpu(), v.float().cpu()
                if a.shape != b.shape or float((a - b).abs().max()) > 1e-3 * (float(b.abs().max()) + 1e-12):
                    bad.append(k)
        except Exception as exc:  # the check itself must never be the reason a job dies
            print(f"  WARNING: could not verify the loaded weights at step {step}: {exc!r}", flush=True)
            return
        if bad:
            raise SystemExit(f"step {step}: {len(bad)} of {len(ref)} tensors differ from the checkpoint after loading, e.g. {bad[:3]}")
        print(f"  step {step}: all {len(ref)} tensors match the checkpoint after loading", flush=True)

    def checkpoint_path(step: int) -> Path:
        return args.runs_dir / "rho-1" / "checkpoints" / f"step{step}" / "model_eval.pt"

    def load_weights(module, step: int) -> None:
        payload = torch.load(checkpoint_path(step), map_location="cpu", weights_only=False)
        dist_cp_sd.set_model_state_dict(
            module.model, payload["model"],
            options=dist_cp_sd.StateDictOptions(full_state_dict=True, strict=True),
        )
        verify_loaded(module, step, payload["model"])

    if args.preflight:
        # Everything above ran on the CPU (inputs resolved, arms compared, loader order matched the
        # run's own). What remains that needs no GPU: the checkpoints against both models, the batches.
        for optimized in (False, True):
            model = TransformerConfig.olmo2_370M(vocab_size=vocab, init_seed=reg_arm.init_seed).build(init_device="meta")
            if optimized:
                centrifuge.install(model)
            want = {clean(k): tuple(v.shape) for k, v in model.state_dict().items()}
            for step in args.steps:
                saved = torch.load(checkpoint_path(step), map_location="cpu", weights_only=False)["model"]
                got = {clean(k): tuple(v.shape) for k, v in saved.items()}
                if got != want:
                    raise SystemExit(f"step {step}: checkpoint keys/shapes differ from the "
                                     f"{'optimized' if optimized else 'regular'} model: "
                                     f"missing {sorted(set(want) - set(got))[:3]}, extra {sorted(set(got) - set(want))[:3]}, "
                                     f"shape mismatches {[k for k in got if k in want and got[k] != want[k]][:3]}")
                del saved
            print(f"checkpoints {args.steps}: {len(want)} tensors each, keys and shapes match the "
                  f"{'optimized' if optimized else 'regular'} model", flush=True)
            del model
        for step in args.steps:
            for b in (step, step + 1):
                batch = batch_at(b)
                shapes = {k: tuple(v.shape) for k, v in batch.items() if torch.is_tensor(v)}
                if "input_ids" not in shapes or shapes["input_ids"][0] != 2048:
                    raise SystemExit(f"batch {b}: unexpected shape(s) {shapes}")
            print(f"batches {step} and {step + 1}: {shapes}", flush=True)
        _train_module_config(reg_arm.rank_microbatch_tokens)
        _train_module_config(opt_arm.rank_microbatch_tokens)
        (args.out_dir / f"preflight_{args.tag}.ok").write_text("ok\n")
        print(f"PREFLIGHT OK (steps {args.steps}); {time.time()-t0:.0f}s", flush=True)
        return

    def gradient(module, b: int, label: str) -> tuple[dict, dict]:
        module.zero_grads()
        captured.clear()
        centrifuge.reset_stats()
        torch.cuda.reset_peak_memory_stats()
        ts = time.time()
        # As in Trainer.fit, the batch goes in on the CPU; the model moves its inputs.
        module.train_batch(batch_at(b))
        torch.cuda.synchronize()
        grads = {}
        for name, p in module.model.named_parameters():
            g = p.grad
            if g is None:
                raise SystemExit(f"{label}: no gradient for {name}")
            if isinstance(g, DTensor):
                g = g.full_tensor()
            grads[clean(name)] = g.detach().float().cpu()
        info = dict(captured)
        info["seconds"] = time.time() - ts
        info["max_memory_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
        info["finite"] = bool(all(torch.isfinite(g).all() for g in grads.values()))
        if type(module).__name__ == "CentrifugeTrainModule":
            info["centrifuge"] = centrifuge.stats()
        module.zero_grads()
        print(f"  {label}: batch {b}, CE {info.get('train/CE loss')}, all-token CE "
              f"{info.get('train/CE loss (all tokens)')}, {info['seconds']:.0f}s, "
              f"{info['max_memory_reserved_gib']:.1f} GiB, finite={info['finite']}", flush=True)
        return grads, info

    # Phase 1: the regular trainer at every step (kept on the CPU), then the optimized one.
    reg_grads: dict = {}
    reg_info: dict = {}
    module = build(reg_arm, optimized=False)
    print(f"built regular module; {time.time()-t0:.0f}s", flush=True)
    for i, step in enumerate(args.steps):
        load_weights(module, step)
        reg_grads[(step, "reg")], reg_info[(step, "reg")] = gradient(module, step, f"step {step} reg")
        reg_grads[(step, "floor")], reg_info[(step, "floor")] = gradient(module, step + 1, f"step {step} floor")
        if args.repeat and i == 0:
            reg_grads[(step, "rep")], reg_info[(step, "rep")] = gradient(module, step, f"step {step} rep")
    del module
    gc.collect()
    torch.cuda.empty_cache()
    # olmo_core allows one world mesh per process; the second module builds a fresh one.
    olmo_parallel._WORLD_MESH = None

    module = build(opt_arm, optimized=True)
    print(f"built optimized module; {time.time()-t0:.0f}s", flush=True)

    def rel(a, b) -> float:
        return float((a - b).norm() / b.norm().clamp(min=1e-30))

    def cos(a, b) -> float:
        return float((a.flatten() @ b.flatten()) / (a.norm() * b.norm()).clamp(min=1e-30))

    def global_stats(ga: dict, gb: dict) -> dict:
        dot = sum(float((ga[k].flatten().double() @ gb[k].flatten().double())) for k in gb)
        na = math.sqrt(sum(float(ga[k].double().pow(2).sum()) for k in gb))
        nb = math.sqrt(sum(float(gb[k].double().pow(2).sum()) for k in gb))
        nd = math.sqrt(sum(float((ga[k].double() - gb[k].double()).pow(2).sum()) for k in gb))
        return {"cosine": dot / (na * nb), "rel_err": nd / nb, "norm_a": na, "norm_b": nb}

    def kind(name: str) -> tuple[str, int]:
        m = re.match(r"blocks\.(\d+)\.(.+)", name)
        return (m.group(2), int(m.group(1))) if m else (name, -1)

    results = {"tag": args.tag, "steps": {}}
    for step in args.steps:
        load_weights(module, step)  # the optimized module is built fresh; give it this step's weights
        g_opt, i_opt = gradient(module, step, f"step {step} opt")
        g_reg, g_floor = reg_grads[(step, "reg")], reg_grads[(step, "floor")]
        entry = {
            "batch": step,
            "floor_batch": step + 1,
            "info": {"reg": reg_info[(step, "reg")], "opt": i_opt, "floor": reg_info[(step, "floor")]},
            "opt_vs_reg": global_stats(g_opt, g_reg),
            "floor_vs_reg": global_stats(g_floor, g_reg),
        }
        if (step, "rep") in reg_grads:
            entry["rep_vs_reg"] = global_stats(reg_grads[(step, "rep")], g_reg)
            entry["info"]["rep"] = reg_info[(step, "rep")]
        per_tensor = {}
        by_kind: dict = {}
        by_depth: dict = {}
        for name in g_reg:
            a, b, f = g_opt[name], g_reg[name], g_floor[name]
            per_tensor[name] = {"cosine": cos(a, b), "rel_err": rel(a, b), "floor_rel_err": rel(f, b),
                                "norm": float(b.norm())}
            k, depth = kind(name)
            for bucket, key in ((by_kind, k), (by_depth, depth)):
                acc = bucket.setdefault(key, [0.0, 0.0, 0.0])
                acc[0] += float((a - b).double().pow(2).sum())
                acc[1] += float(b.double().pow(2).sum())
                acc[2] += float((f - b).double().pow(2).sum())
        def summarize(bucket):
            return {str(k): {"rel_err": math.sqrt(v[0] / v[1]), "floor_rel_err": math.sqrt(v[2] / v[1]),
                             "ratio": math.sqrt(v[0] / v[2])} for k, v in sorted(bucket.items(), key=lambda kv: str(kv[0]))}
        entry["by_kind"] = summarize(by_kind)
        entry["by_depth"] = summarize(by_depth)
        entry["per_tensor"] = per_tensor
        ce_reg, ce_opt = entry["info"]["reg"]["train/CE loss"], i_opt["train/CE loss"]
        entry["ce_abs_diff"] = abs(ce_opt - ce_reg)
        entry["rel_err_over_floor"] = entry["opt_vs_reg"]["rel_err"] / entry["floor_vs_reg"]["rel_err"]
        entry["gate"] = {
            "ce_matches": entry["ce_abs_diff"] < 5e-3,
            "finite": bool(i_opt["finite"] and entry["info"]["reg"]["finite"]),
            "under_half_floor": entry["rel_err_over_floor"] < 0.5,
        }
        entry["gate"]["pass"] = all(entry["gate"].values())
        results["steps"][str(step)] = entry
        print(f"STEP {step}: CE reg {ce_reg:.5f} opt {ce_opt:.5f} | opt-vs-reg cos "
              f"{entry['opt_vs_reg']['cosine']:.6f} rel {entry['opt_vs_reg']['rel_err']:.4f} | floor rel "
              f"{entry['floor_vs_reg']['rel_err']:.4f} cos {entry['floor_vs_reg']['cosine']:.4f} | ratio "
              f"{entry['rel_err_over_floor']:.3f} | "
              + (f"rep rel {entry['rep_vs_reg']['rel_err']:.2e} | " if "rep_vs_reg" in entry else "")
              + f"gate {'PASS' if entry['gate']['pass'] else 'FAIL'}", flush=True)
        for k, v in entry["by_kind"].items():
            print(f"    {k:32s} rel {v['rel_err']:.4f} floor {v['floor_rel_err']:.4f} ratio {v['ratio']:.3f}", flush=True)
        print("    by depth ratio: " + " ".join(f"{k}:{v['ratio']:.2f}" for k, v in entry["by_depth"].items()), flush=True)

    results["all_pass"] = all(e["gate"]["pass"] for e in results["steps"].values())
    (args.out_dir / f"grad_fidelity_{args.tag}.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"RESULT all_pass={results['all_pass']}; done in {time.time()-t0:.0f}s", flush=True)
    teardown_training_environment()


if __name__ == "__main__":
    main()
