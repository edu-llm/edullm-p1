#!/usr/bin/env python3
"""Diagnostic for the Centrifuge gradient check: is the gradient difference the intended approximation?

Read-only, 1 GPU, run under ``torch.distributed.run --nproc-per-node 1``. For each requested checkpoint
step s of the reported ``rho-1`` run, one full production batch (batch s) is differentiated by:

* ``reg``:   stock TokenWeightedTrainModule, 16Ki rank microbatch (exact loss-filtered gradient);
* ``t16``:   Centrifuge (Triton attention kernels), 16Ki microbatch (arm rho-1-cf16k);
* ``m16``:   the same module with the Triton kernels switched off (centrifuge._STATE.force_math_attention),
             i.e. the plain-math reference implementation of the same sparse backward;
* ``t32``:   Centrifuge (Triton), 32Ki microbatch (arm rho-1-cf32k, the planned full run).

Pairs reported (global cosine and relative error ||a-b||/||b||):
  t16 vs m16   kernel correctness at scale (should be ~1 / ~1e-2 or better);
  t16 vs t32   effect of the 32Ki microbatch alone (should be rounding);
  m16 vs reg   size of the intended approximation (dropped keys' and values' gradients);
  t16 vs reg, t32 vs reg   as in grad_fidelity.py.
Outputs go to --out-dir only.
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
    p.add_argument("--tag", required=True)
    p.add_argument("--repeat", action="store_true", help="accepted and ignored (shared job script)")
    p.add_argument("--preflight", action="store_true", help="CPU-only checks, then exit before touching a GPU")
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
    reg_arm, arm16, arm32 = get_arm("rho-1"), get_arm("rho-1-cf16k"), get_arm("rho-1-cf32k")
    for other in (arm16, arm32):
        for field in ("method", "keep_fraction", "data_seed", "init_seed", "dataset_id",
                      "reference_contract", "reference_scores_contract"):
            if getattr(reg_arm, field) != getattr(other, field):
                raise SystemExit(f"rho-1 and {other.name} differ in {field}")
        if not other.centrifuge or reg_arm.centrifuge:
            raise SystemExit("unexpected centrifuge flags on the arms")
    if (reg_arm.rank_microbatch_tokens, arm16.rank_microbatch_tokens, arm32.rank_microbatch_tokens) != (16384, 16384, 32768):
        raise SystemExit("unexpected microbatch sizes")
    print("microbatch reg/t16/t32: 16384/16384/32768", flush=True)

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

        def record_metric(name, value, reduce_type=None, namespace=None, **_):
            captured[f"{namespace}/{name}" if namespace else name] = float(torch.as_tensor(value).float().item())

        def record_ce_loss(value, reduce_type=None):
            captured["train/CE loss"] = float(torch.as_tensor(value).float().item())

        module.record_metric = record_metric
        module.record_ce_loss = record_ce_loss
        return module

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
    print(f"global order matches {saved[0].name}; {time.time()-t0:.0f}s", flush=True)

    batch_cache: dict[int, dict] = {}

    def batch_at(b: int) -> dict:
        if b not in batch_cache:
            batch_cache[b] = loader[b]
        return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch_cache[b].items()}

    def clean(name: str) -> str:
        return name.replace("_orig_mod.", "").replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")

    def dense(t):
        return t.full_tensor() if isinstance(t, DTensor) else t

    def checkpoint_path(step: int) -> Path:
        return args.runs_dir / "rho-1" / "checkpoints" / f"step{step}" / "model_eval.pt"

    def verify_loaded(module, step: int, saved_model: dict) -> None:
        try:
            now = dist_cp_sd.get_model_state_dict(
                module.model, options=dist_cp_sd.StateDictOptions(full_state_dict=True, cpu_offload=True))
            now = {clean(k): dense(v) for k, v in now.items()}
            ref = {clean(k): v for k, v in saved_model.items()}
            bad = []
            for k, v in ref.items():
                a, b = now[k].float().cpu(), dense(v).float().cpu()
                if a.shape != b.shape or float((a - b).abs().max()) > 1e-3 * (float(b.abs().max()) + 1e-12):
                    bad.append(k)
        except Exception as exc:  # the check itself must never be the reason a job dies
            print(f"  WARNING: could not verify the loaded weights at step {step}: {exc!r}", flush=True)
            return
        if bad:
            raise SystemExit(f"step {step}: {len(bad)} of {len(ref)} tensors differ from the checkpoint after loading, e.g. {bad[:3]}")
        print(f"  step {step}: all {len(ref)} tensors match the checkpoint after loading", flush=True)

    def load_weights(module, step: int) -> None:
        payload = torch.load(checkpoint_path(step), map_location="cpu", weights_only=False)
        dist_cp_sd.set_model_state_dict(
            module.model, payload["model"],
            options=dist_cp_sd.StateDictOptions(full_state_dict=True, strict=True),
        )
        verify_loaded(module, step, payload["model"])

    if args.preflight:
        for arm in (reg_arm, arm16, arm32):
            model = TransformerConfig.olmo2_370M(vocab_size=vocab, init_seed=arm.init_seed).build(init_device="meta")
            if arm.centrifuge:
                centrifuge.install(model)
            want = {clean(k): tuple(v.shape) for k, v in model.state_dict().items()}
            for step in args.steps:
                got = {clean(k): tuple(v.shape)
                       for k, v in torch.load(checkpoint_path(step), map_location="cpu", weights_only=False)["model"].items()}
                if got != want:
                    raise SystemExit(f"step {step}: checkpoint keys/shapes differ from the {arm.name} model")
            print(f"checkpoints {args.steps} match the {arm.name} model ({len(want)} tensors)", flush=True)
            del model
        for step in args.steps:
            shapes = {k: tuple(v.shape) for k, v in batch_at(step).items() if torch.is_tensor(v)}
            if "input_ids" not in shapes or shapes["input_ids"][0] != 2048:
                raise SystemExit(f"batch {step}: unexpected shape(s) {shapes}")
        for arm in (reg_arm, arm16, arm32):
            _train_module_config(arm.rank_microbatch_tokens)
        if not hasattr(centrifuge._STATE, "force_math_attention"):
            raise SystemExit("centrifuge has no force_math_attention switch")
        (args.out_dir / f"preflight_{args.tag}.ok").write_text("ok\n")
        print(f"PREFLIGHT OK (steps {args.steps}); {time.time()-t0:.0f}s", flush=True)
        return

    def gradient(module, step: int, label: str):
        module.zero_grads()
        captured.clear()
        centrifuge.reset_stats()
        torch.cuda.reset_peak_memory_stats()
        ts = time.time()
        module.train_batch(batch_at(step))
        torch.cuda.synchronize()
        grads = {}
        for name, p in module.model.named_parameters():
            g = p.grad
            if g is None:
                raise SystemExit(f"{label}: no gradient for {name}")
            grads[clean(name)] = dense(g).detach().float().cpu()
        info = dict(captured)
        info["seconds"] = time.time() - ts
        info["max_memory_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
        info["finite"] = bool(all(torch.isfinite(g).all() for g in grads.values()))
        if type(module).__name__ == "CentrifugeTrainModule":
            info["centrifuge"] = centrifuge.stats()
        module.zero_grads()
        print(f"  {label}: batch {step}, CE {info.get('train/CE loss')}, {info['seconds']:.0f}s, "
              f"{info['max_memory_reserved_gib']:.1f} GiB, finite={info['finite']}, "
              f"triton_calls={info.get('centrifuge', {}).get('triton_attention_calls')}", flush=True)
        return grads, info

    G: dict = {}
    INFO: dict = {}

    def phase(name, arm, optimized, run):
        module = build(arm, optimized=optimized)
        print(f"built {name} module; {time.time()-t0:.0f}s", flush=True)
        for step in args.steps:
            load_weights(module, step)
            run(module, step)
        del module
        gc.collect()
        torch.cuda.empty_cache()
        olmo_parallel._WORLD_MESH = None  # olmo_core allows one world mesh per process

    def run_reg(module, step):
        G[(step, "reg")], INFO[(step, "reg")] = gradient(module, step, f"step {step} reg")

    def run_t16(module, step):
        centrifuge._STATE.force_math_attention = False
        G[(step, "t16")], INFO[(step, "t16")] = gradient(module, step, f"step {step} t16 (triton)")
        centrifuge._STATE.force_math_attention = True
        try:
            G[(step, "m16")], INFO[(step, "m16")] = gradient(module, step, f"step {step} m16 (math attention)")
        finally:
            centrifuge._STATE.force_math_attention = False

    def run_t32(module, step):
        G[(step, "t32")], INFO[(step, "t32")] = gradient(module, step, f"step {step} t32 (triton)")

    phase("regular 16Ki", reg_arm, False, run_reg)
    phase("centrifuge 16Ki", arm16, True, run_t16)
    phase("centrifuge 32Ki", arm32, True, run_t32)

    def global_stats(ga: dict, gb: dict) -> dict:
        dot = sum(float(ga[k].flatten().double() @ gb[k].flatten().double()) for k in gb)
        na = math.sqrt(sum(float(ga[k].double().pow(2).sum()) for k in gb))
        nb = math.sqrt(sum(float(gb[k].double().pow(2).sum()) for k in gb))
        nd = math.sqrt(sum(float((ga[k].double() - gb[k].double()).pow(2).sum()) for k in gb))
        return {"cosine": dot / (na * nb), "rel_err": nd / nb}

    def kind(name: str):
        m = re.match(r"blocks\.(\d+)\.(.+)", name)
        return (m.group(2), int(m.group(1))) if m else (name, -1)

    def breakdown(ga: dict, gb: dict):
        by_kind: dict = {}
        by_depth: dict = {}
        for name in gb:
            k, depth = kind(name)
            d = float((ga[name].double() - gb[name].double()).pow(2).sum())
            n = float(gb[name].double().pow(2).sum())
            for bucket, key in ((by_kind, k), (by_depth, depth)):
                acc = bucket.setdefault(key, [0.0, 0.0])
                acc[0] += d
                acc[1] += n
        f = lambda b: {str(k): math.sqrt(v[0] / v[1]) for k, v in sorted(b.items(), key=lambda kv: str(kv[0]))}
        return f(by_kind), f(by_depth)

    pairs = [("t16", "m16"), ("t16", "t32"), ("m16", "reg"), ("t16", "reg"), ("t32", "reg")]
    results = {"tag": args.tag, "steps": {}}
    for step in args.steps:
        entry = {"info": {n: INFO[(step, n)] for n in ("reg", "t16", "m16", "t32")}, "pairs": {}}
        for a, b in pairs:
            entry["pairs"][f"{a}_vs_{b}"] = global_stats(G[(step, a)], G[(step, b)])
        for a, b in (("t16", "m16"), ("m16", "reg")):
            bk, bd = breakdown(G[(step, a)], G[(step, b)])
            entry[f"by_kind_{a}_vs_{b}"] = bk
            entry[f"by_depth_{a}_vs_{b}"] = bd
        results["steps"][str(step)] = entry
        print(f"STEP {step}: " + " | ".join(
            f"{k}: cos {v['cosine']:.6f} rel {v['rel_err']:.4f}" for k, v in entry["pairs"].items()), flush=True)
        print("    t16 vs m16 by kind: " + " ".join(f"{k}:{v:.4f}" for k, v in entry["by_kind_t16_vs_m16"].items()), flush=True)
        print("    m16 vs reg by depth: " + " ".join(f"{k}:{v:.2f}" for k, v in entry["by_depth_m16_vs_reg"].items()), flush=True)
    (args.out_dir / f"grad_diag_{args.tag}.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"RESULT written; done in {time.time()-t0:.0f}s", flush=True)
    teardown_training_environment()


if __name__ == "__main__":
    main()
