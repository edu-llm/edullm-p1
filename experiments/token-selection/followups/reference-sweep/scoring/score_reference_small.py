#!/usr/bin/env python3
"""Score the whole RegMix-10B corpus against a smaller Instruct reference.

Thin wrapper around farmshare/score_reference.py (the producer of the 370M
step-940 table), run unchanged except for three overrides:
  * the reference checkpoint is --reference (e.g. instruct-reference-60m's
    step940/model_eval.pt) instead of the ready.json reference contract,
  * the model is built from the architecture the checkpoint's own shapes
    imply (olmo2_60M / olmo2_190M / olmo2_370M), loaded strict as before,
  * ready.json is never touched: the table is not registered as the
    production reference scores, it just lands in --output-root.
All other arguments (--stage-root, --output-root, --work-dir, ...) pass through.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--reference", type=Path, required=True)
parser.add_argument("--farmshare-dir", type=Path, required=True)
own, rest = parser.parse_known_args()
if "--output-root" not in rest:
    raise SystemExit("--output-root is required (never write to the production table path)")
sys.argv = [sys.argv[0], *rest]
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
sr.LOG.info("reference %s: d_model=%d n_layers=%d -> %s", reference, _d_model, _n_layers, MODEL_NAME)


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
    sr.LOG.info("not registering %s in %s/ready.json (smaller-reference table)", output_root, stage_root)


sr.build_scoring_module = build_scoring_module
sr.update_ready_manifest = update_ready_manifest
sr.entrypoint.resolve_reference_path = lambda contract: str(reference)
sr.main()
