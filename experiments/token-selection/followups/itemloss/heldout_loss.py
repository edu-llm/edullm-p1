#!/usr/bin/env python3
"""Held-out LM loss on each run's never-trained tail of RegMix-10B (follow-up 6).

Adapted from ``followups/reference-sweep/mask-match/370m-checkpoints/mask_match.py``:
same corpus resolution (``resolve_corpus`` from the staged manifest), same
``NumpyFSLDatasetConfig`` dataset indexed by row, same ``model_eval.pt`` load
(``model.float().load_state_dict(strict=True)`` then ``model.to(bfloat16)``,
as training's bf16 compute), same per-token CE via
``model(ids, labels=get_labels(...), loss_reduction="none")``. What changes is
which rows are scored and what is written:

* Rows: every training run saved its flat-shuffled instance order as a raw
  uint32 permutation, ``runs/<arm>/work/<arm>/main/global_indices_dataset_size4885156_epoch1_seed<S>_v1.npy``.
  Training read positions 0 .. 2360*2048-1 = 4,833,279 of it, so positions
  4,833,280 .. 4,885,155 (51,876 instances, 106,242,048 tokens) were never
  trained on. Each run is scored on the tail of ITS OWN order file:
  seed 42 for nine runs, seed 69 for random-control-seed69.
* Output: one row per tail instance, so the analysis can later drop rows (for
  example the instances BLADE's reference read through its seed-59 stream).

Outputs, per run, under ``--out-dir/item6/<arm>/``:
  step<N>_heldout.csv.gz   position,instance,ce_sum_nats,n_tokens,n_bytes
                           (n_tokens = scored target positions, 2047 per row;
                           n_bytes = UTF-8 bytes of those target tokens,
                           special tokens counted as 0)
  step<N>_summary.json     totals, mean nats/token, bits/byte, order-file
                           identity; "complete": true marks a finished run.

--preflight runs on CPU: it checks every input path for every run (model_eval.pt,
order file size, seed and permutation, corpus files against the checkpoint's
data_paths.txt), then scores --preflight-instances tail instances with one
checkpoint through the same code path. Nothing under runs/ is written.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

ARMS = (
    "full-loss-control",
    "random-control",
    "random-control-seed69",
    "rho-1",
    "blade",
    "perplexity",
    "attention",
    "rel-ema-exp",
    "rho1-switch625",
    "rho1-switch1000",
)
EXPECTED_SEED = {arm: (69 if arm == "random-control-seed69" else 42) for arm in ARMS}
N_INSTANCES = 4_885_156
TRAINED_POSITIONS = 2360 * 2048  # 4,833,280: positions 0..4,833,279 were trained on
MODEL_EVAL_BYTES = 1_896_148_100
CORPUS_TOKENS = 10_004_807_041


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--edullm-dir", type=Path, required=True)
    p.add_argument("--runs-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--step", type=int, default=2360)
    p.add_argument("--start-position", type=int, default=TRAINED_POSITIONS)
    p.add_argument("--microbatch", type=int, default=8)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--preflight-instances", type=int, default=2)
    return p.parse_args()


def say(msg: str, t0: float) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{time.time() - t0:6.0f}s] {msg}", flush=True)


def order_file(runs_dir: Path, arm: str) -> tuple[Path, int]:
    main = runs_dir / arm / "work" / arm / "main"
    found = sorted(main.glob(f"global_indices_dataset_size{N_INSTANCES}_epoch1_seed*_v1.npy"))
    if len(found) != 1:
        raise SystemExit(f"{arm}: expected one saved order file in {main}, found {[p.name for p in found]}")
    seed = int(re.search(r"_seed(\d+)_v1\.npy$", found[0].name).group(1))
    return found[0], seed


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte-level BPE byte<->unicode map (the alphabet ByteLevel tokenizers use)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def token_byte_lengths(vocab_rows: int):
    """UTF-8 byte length of every token id (0 for special/added tokens), plus the tokenizer."""
    import olmo_data
    from tokenizers import Tokenizer

    path = Path(olmo_data.__file__).resolve().parent / "tokenizers" / "allenai_dolma2.json"
    tok = Tokenizer.from_file(str(path))
    pre = json.loads(tok.to_str()).get("pre_tokenizer") or {}
    kinds = json.dumps(pre)
    if "ByteLevel" not in kinds:
        return None, tok, f"pre_tokenizer is not ByteLevel ({kinds[:120]}); byte counts disabled"
    decoder = {c: b for b, c in bytes_to_unicode().items()}
    special = set(tok.get_added_tokens_decoder().keys())
    lengths = np.zeros(vocab_rows, dtype=np.int64)
    unknown = 0
    for piece, idx in tok.get_vocab(with_added_tokens=True).items():
        if idx >= vocab_rows:
            raise SystemExit(f"token id {idx} outside the model vocab ({vocab_rows})")
        if idx in special:
            continue
        try:
            lengths[idx] = len(bytes(decoder[ch] for ch in piece))
        except KeyError:
            unknown += 1
            lengths[idx] = len(piece.encode("utf-8"))
    return lengths, tok, f"{path.name}: {len(special)} special tokens at 0 bytes, {unknown} non-byte-level pieces"


def main() -> None:
    args = parse_args()
    t0 = time.time()
    sys.path.insert(0, str(args.edullm_dir))
    from olmo_core.data import NumpyFSLDatasetConfig
    from olmo_core.data.utils import get_labels
    from olmo_core.nn.attention import AttentionBackendName
    from olmo_core.nn.transformer import TransformerConfig

    from token_selection_370m.arms import get_arm
    from token_selection_370m.recipe import SEQUENCE_LENGTH
    from token_selection_entrypoint import resolve_corpus

    arms = [a for a in args.arms.split(",") if a]
    say(f"torch {torch.__version__} cuda_available={torch.cuda.is_available()} "
        f"OLMO_FLASH_ATTENTION={os.environ.get('OLMO_FLASH_ATTENTION')} "
        f"OLMO_ATTN_BACKEND={os.environ.get('OLMO_ATTN_BACKEND')}", t0)

    # ---- corpus: the staged manifest, cross-checked against every run's own data_paths.txt
    corpus = resolve_corpus(
        dataset_id=get_arm("rho-1").dataset_id,
        version=os.environ.get("EDULLM_DATASET_VERSION", "latest"),
        tokenizer_id="tokenizer/dolma2-bpe",
    )
    corpus_paths = [str(p) for p in corpus.paths]
    corpus_real = [os.path.realpath(p) for p in corpus_paths]
    total_bytes = sum(os.path.getsize(p) for p in corpus_paths)
    if total_bytes != CORPUS_TOKENS * 4:
        raise SystemExit(f"corpus is {total_bytes} bytes, expected {CORPUS_TOKENS * 4} (uint32 tokens)")
    say(f"corpus {corpus.dataset_id} {corpus.version}: {len(corpus_paths)} files, {total_bytes // 4:,d} tokens", t0)

    problems: list[str] = []
    orders: dict[str, tuple[Path, int]] = {}
    for arm in arms:
        ckpt = args.runs_dir / arm / "checkpoints" / f"step{args.step}"
        model_eval = ckpt / "model_eval.pt"
        if not model_eval.is_file() or model_eval.stat().st_size != MODEL_EVAL_BYTES:
            problems.append(f"{arm}: missing or wrong-size {model_eval}")
        listed = (ckpt / "data_paths.txt").read_text(encoding="utf-8").split() if (ckpt / "data_paths.txt").is_file() else None
        if listed is None:
            problems.append(f"{arm}: missing {ckpt / 'data_paths.txt'}")
        elif [os.path.realpath(p) for p in listed] != corpus_real:
            problems.append(f"{arm}: data_paths.txt differs from the staged corpus ({listed[:2]} vs {corpus_paths[:2]})")
        try:
            path, seed = order_file(args.runs_dir, arm)
        except SystemExit as exc:
            problems.append(str(exc))
            continue
        if path.stat().st_size != N_INSTANCES * 4:
            problems.append(f"{arm}: {path.name} is {path.stat().st_size} bytes, expected {N_INSTANCES * 4}")
        if seed != EXPECTED_SEED.get(arm, 42):
            problems.append(f"{arm}: order seed {seed}, expected {EXPECTED_SEED.get(arm, 42)}")
        orders[arm] = (path, seed)
    if problems:
        for problem in problems:
            say(f"INPUT PROBLEM: {problem}", t0)
        raise SystemExit(f"{len(problems)} input problems")

    # ---- order files: each must be a permutation; same-seed copies must be identical
    tails: dict[int, np.ndarray] = {}
    reference_copy: dict[int, np.ndarray] = {}
    order_sha: dict[str, str] = {}
    for arm, (path, seed) in orders.items():
        order = np.fromfile(path, dtype=np.uint32)
        if seed not in reference_copy:
            counts = np.bincount(order, minlength=N_INSTANCES)
            if order.shape[0] != N_INSTANCES or counts.max() != 1 or counts.min() != 1:
                raise SystemExit(f"{path} is not a permutation of {N_INSTANCES} instances")
            reference_copy[seed] = order
            tails[seed] = order[args.start_position:].copy()
        elif not np.array_equal(order, reference_copy[seed]):
            raise SystemExit(f"{arm}: {path.name} differs from another run's seed-{seed} order")
        order_sha[arm] = sha256_file(path)
    say("order files ok: " + ", ".join(f"seed {s}: {t.shape[0]:,d} tail instances" for s, t in tails.items()), t0)
    if 42 in tails and 69 in tails:
        say(f"seed-42 / seed-69 tail overlap: {np.intersect1d(tails[42], tails[69]).shape[0]:,d} instances", t0)

    dataset = NumpyFSLDatasetConfig(
        paths=corpus_paths,
        sequence_length=SEQUENCE_LENGTH,
        tokenizer=corpus.tokenizer,
        dtype=corpus.dtype,
        work_dir=str(args.out_dir / "dataset-work"),
    ).build()
    dataset.prepare()
    if len(dataset) != N_INSTANCES:
        raise SystemExit(f"dataset has {len(dataset)} instances, expected {N_INSTANCES}")

    vocab_rows = corpus.tokenizer.padded_vocab_size()
    byte_len, tok, note = token_byte_lengths(vocab_rows)
    say(f"byte lengths: {note}", t0)

    limit = args.preflight_instances if args.preflight else None
    tail_ids: dict[int, np.ndarray] = {}
    for seed, tail in tails.items():
        rows = tail[:limit] if limit else tail
        ids = np.empty((rows.shape[0], SEQUENCE_LENGTH), dtype=np.uint32)
        for j, instance in enumerate(rows):
            ids[j] = dataset[int(instance)]["input_ids"].numpy()
        tail_ids[seed] = ids
        say(f"read {rows.shape[0]:,d} seed-{seed} tail instances", t0)
    if byte_len is not None and args.preflight:
        for seed, ids in tail_ids.items():
            for row in ids[:2]:
                fast = int(byte_len[row[1:].astype(np.int64)].sum())
                slow = len(tok.decode(row[1:].tolist(), skip_special_tokens=True).encode("utf-8"))
                say(f"byte check seed {seed}: table {fast} vs decode {slow}", t0)

    device = torch.device("cpu") if args.preflight else torch.device("cuda", 0)
    if not args.preflight:
        if not torch.cuda.is_available():
            raise SystemExit("GPU mode needs CUDA; use --preflight on a CPU node")
        say(f"GPU {torch.cuda.get_device_name(0)}", t0)
    model = TransformerConfig.olmo2_370M(
        vocab_size=vocab_rows,
        attn_backend=AttentionBackendName.torch,
    ).build(init_device=device.type)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    out_root = args.out_dir / ("item6-preflight" if args.preflight else "item6")
    run_arms = arms[:1] if args.preflight else arms
    microbatch = 1 if args.preflight else args.microbatch
    for arm in run_arms:
        path, seed = orders[arm]
        arm_dir = out_root / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        summary_path = arm_dir / f"step{args.step}_summary.json"
        if summary_path.is_file() and json.loads(summary_path.read_text()).get("complete"):
            say(f"{arm}: already complete, skipping", t0)
            continue
        t_arm = time.time()
        payload = torch.load(args.runs_dir / arm / "checkpoints" / f"step{args.step}" / "model_eval.pt",
                             map_location="cpu", weights_only=False)
        if int(payload.get("step", -1)) != args.step:
            raise SystemExit(f"{arm}: model_eval.pt is step {payload.get('step')}, expected {args.step}")
        model.float().load_state_dict(payload["model"], strict=True)
        model.to(torch.bfloat16)
        del payload
        ids_all = tail_ids[seed]
        rows = tails[seed][: ids_all.shape[0]]
        ce_sum = np.zeros(rows.shape[0], dtype=np.float64)
        n_tok = np.zeros(rows.shape[0], dtype=np.int64)
        n_byte = np.zeros(rows.shape[0], dtype=np.int64)
        last = time.time()
        with torch.no_grad():
            for start in range(0, rows.shape[0], microbatch):
                stop = min(start + microbatch, rows.shape[0])
                ids = torch.from_numpy(ids_all[start:stop].astype(np.int64))
                labels = get_labels({"input_ids": ids})
                valid = labels != -100
                out = model(ids.to(device), labels=labels.to(device), loss_reduction="none", return_logits=False)
                ce = out.ce_loss.reshape(stop - start, -1).float().cpu().double()
                ce_sum[start:stop] = (ce * valid.double()).sum(dim=1).numpy()
                n_tok[start:stop] = valid.sum(dim=1).numpy()
                if byte_len is not None:
                    lab = labels.clamp(min=0).numpy()
                    n_byte[start:stop] = (byte_len[lab] * valid.numpy()).sum(axis=1)
                if time.time() - last > 120:
                    last = time.time()
                    done = stop / rows.shape[0]
                    say(f"{arm}: {stop:,d}/{rows.shape[0]:,d} rows ({100 * done:.1f}%), "
                        f"ETA {(time.time() - t_arm) * (1 - done) / done / 60:.0f} min", t0)
        rows_path = arm_dir / f"step{args.step}_heldout.csv.gz"
        tmp = rows_path.with_suffix(".gz.tmp")
        with gzip.open(tmp, "wt", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["position", "instance", "ce_sum_nats", "n_tokens", "n_bytes"])
            for j in range(rows.shape[0]):
                writer.writerow([args.start_position + j, int(rows[j]), repr(float(ce_sum[j])), int(n_tok[j]),
                                 int(n_byte[j]) if byte_len is not None else ""])
        os.replace(tmp, rows_path)
        total_ce, total_tok, total_byte = float(ce_sum.sum()), int(n_tok.sum()), int(n_byte.sum())
        summary = {
            "arm": arm,
            "step": args.step,
            "preflight": bool(args.preflight),
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "dtype": "bfloat16 weights (mask_match.py convention)",
            "microbatch": microbatch,
            "order_file": str(path),
            "order_seed": seed,
            "order_sha256": order_sha[arm],
            "start_position": args.start_position,
            "n_rows": int(rows.shape[0]),
            "ce_sum_nats": total_ce,
            "n_tokens": total_tok,
            "n_bytes": total_byte if byte_len is not None else None,
            "mean_ce_nats_per_token": total_ce / total_tok,
            "bits_per_byte": (total_ce / np.log(2) / total_byte) if (byte_len is not None and total_byte) else None,
            "byte_note": note,
            "rows_file": str(rows_path),
            "seconds": round(time.time() - t_arm, 1),
            "complete": not args.preflight,
        }
        tmp_s = summary_path.with_suffix(".json.tmp")
        tmp_s.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        os.replace(tmp_s, summary_path)
        say(f"{arm}: {rows.shape[0]:,d} rows, {total_tok:,d} tokens, CE {total_ce / total_tok:.5f} nats/token, "
            f"bpb {summary['bits_per_byte']}, {summary['seconds']:.0f}s", t0)
    say("item 6 finished", t0)


if __name__ == "__main__":
    main()
