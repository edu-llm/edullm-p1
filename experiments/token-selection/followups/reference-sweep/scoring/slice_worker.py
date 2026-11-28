#!/usr/bin/env python3
"""Score ONE 65,536-row chunk of the corpus, independently of the other chunks.

Runs the unchanged score_reference.main() on a view of rows [a, b) of the corpus with its own
private output root (progress.json + manifest.json, including score_reference's own parity
check). With --main-table, the worker's score array is a redirected view of the same rows of
the main table's scores.f32, so nothing is duplicated on disk; without it (test mode) the
scores go to a private file so the main table can never be touched.

Same model-size autodetect and no-ready.json behavior as score_reference_chunked.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import par_common as pc  # noqa: E402

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--reference", type=Path, required=True)
parser.add_argument("--farmshare-dir", type=Path, required=True)
parser.add_argument("--chunk-index", type=int, required=True)
parser.add_argument("--par-dir", type=Path, required=True)
parser.add_argument("--main-table", type=Path, default=None)
own, rest = parser.parse_known_args()
if "--output-root" in rest or "--work-dir" in rest:
    raise SystemExit("--output-root/--work-dir are derived from --par-dir/--chunk-index")
chunk_root = own.par_dir / f"chunk-{own.chunk_index:05d}"
sys.argv = [
    sys.argv[0],
    *rest,
    "--output-root",
    str(chunk_root),
    "--work-dir",
    str(own.par_dir / f"work-{own.chunk_index:05d}"),
]
sys.path.insert(0, str(own.farmshare_dir))

import score_reference as sr  # noqa: E402

reference = own.reference.resolve()
if not reference.is_file():
    raise SystemExit(f"missing reference checkpoint {reference}")

_state = torch.load(reference, map_location="cpu", weights_only=False)["model"]
_d_model = int(_state["embeddings.weight"].shape[1])
_n_layers = len({k.split(".")[1] for k in _state if k.startswith("blocks.")})
del _state
SIZES = {(1024, 16): "olmo2_370M", (768, 12): "olmo2_190M", (384, 8): "olmo2_60M"}
MODEL_NAME = SIZES[(_d_model, _n_layers)]
sr.LOG.info(
    "reference %s: d_model=%d n_layers=%d -> %s; chunk %d", reference, _d_model, _n_layers, MODEL_NAME, own.chunk_index
)


def build_scoring_module(microbatch_instances, vocab_size, device):
    model_config = getattr(sr.TransformerConfig, MODEL_NAME)(vocab_size=vocab_size, init_seed=0)
    model = model_config.build(init_device="meta")
    module_config = sr._train_module_config(microbatch_instances * sr.SEQUENCE_LENGTH)
    module_config.compile_model = False
    train_module = module_config.build(model, device=device)
    train_module.model.eval()
    for parameter in train_module.model.parameters():
        parameter.requires_grad_(False)
    return train_module


def update_ready_manifest(stage_root, output_root):
    sr.LOG.info("not registering %s in %s/ready.json (alternate-reference chunk)", output_root, stage_root)


class _Slice:
    """Rows [a, b) of the corpus dataset, indexed from 0."""

    def __init__(self, dataset, a: int, b: int):
        self.dataset, self.a, self.b = dataset, a, b

    def __len__(self) -> int:
        return self.b - self.a

    def __getitem__(self, i: int):
        if i < 0 or i >= len(self):
            raise IndexError(i)
        return self.dataset[self.a + i]


_original_build_dataset = sr.build_dataset


def build_dataset(corpus, work_dir):
    dataset = _original_build_dataset(corpus, work_dir)
    total = len(dataset)
    a = own.chunk_index * pc.CHUNK_ROWS
    b = min(a + pc.CHUNK_ROWS, total)
    if a >= total:
        raise SystemExit(f"chunk {own.chunk_index} starts at row {a} but the corpus has {total} rows")
    sr.LOG.info("chunk %d = corpus rows [%d, %d) of %d", own.chunk_index, a, b, total)
    private_scores = sr.reference_scores.table_file(chunk_root)
    if own.main_table is not None:
        pc.install_memmap_redirect(np, private_scores, own.main_table, total, sr.SEQUENCE_LENGTH, a, b)
        sr.LOG.info("scores for this chunk are written straight into %s rows [%d, %d)", own.main_table, a, b)
        # resuming a run that already checkpointed its chunk needs the (empty) private file to exist
        if sr.reference_scores.progress_file(chunk_root).is_file() and not private_scores.exists():
            private_scores.touch()
    return _Slice(dataset, a, b)


sr.build_scoring_module = build_scoring_module
sr.update_ready_manifest = update_ready_manifest
sr.build_dataset = build_dataset
sr.entrypoint.resolve_reference_path = lambda contract: str(reference)
sr.main()
