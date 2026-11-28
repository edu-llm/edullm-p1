"""CPU checks for the Centrifuge sparse backward (benchmark path only).

The reference is the unmodified olmo_core model trained with plain autograd,
with dropped positions' K and V detached at forward time (the gradient
semantics Centrifuge implements). The Centrifuge model must reproduce its loss
exactly and its gradients to float32 round-off, while computing the backward on
kept rows only.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch

EDULLM_ROOT = Path(__file__).resolve().parents[1]
if str(EDULLM_ROOT) not in sys.path:
    sys.path.insert(0, str(EDULLM_ROOT))

from olmo_core.nn.transformer import TransformerBlockType, TransformerConfig  # noqa: E402

from token_selection_370m import centrifuge  # noqa: E402

VOCAB = 128
B, T = 3, 40
N_LAYERS = 3
Z = 1e-5


def _tiny_model():
    config = TransformerConfig.llama_like(
        d_model=64,
        hidden_size_multiplier=1.5,
        n_layers=N_LAYERS,
        n_heads=4,
        vocab_size=VOCAB,
        block_name=TransformerBlockType.reordered_norm,
        qk_norm=True,
        rope_theta=500_000,
        layer_norm_eps=1e-6,
    )
    torch.manual_seed(0)
    model = config.build(init_device="cpu")
    model.init_weights(device=torch.device("cpu"))
    return model.float()


def _batch(keep_fraction: float, seed: int = 1):
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, VOCAB, (B, T), generator=generator)
    labels = torch.roll(ids, -1, dims=1)
    labels[:, -1] = -100
    weights = (torch.rand(B, T, generator=generator) < keep_fraction).float()
    weights[labels == -100] = 0.0
    return ids, labels, weights


def _detach_dropped_kv(model, keep: torch.Tensor) -> None:
    """Reference semantics: dropped positions' K and V are constants of the backward."""
    m = keep.bool()[:, :, None, None]
    for block in model.blocks.values():
        attention = block.attention
        original = attention.sdpa

        def sdpa(q, k, v, *args, _original=original, **kwargs):
            k = torch.where(m, k, k.detach())
            v = torch.where(m, v, v.detach())
            return _original(q, k, v, *args, **kwargs)

        attention.sdpa = sdpa


def _run(model, ids, labels, weights, *, capture: bool):
    model.zero_grad(set_to_none=True)
    output = model(ids, labels=labels, loss_reduction="none", z_loss_multiplier=Z)
    if capture:
        centrifuge.capture_keep_rows(output.loss)
    token_loss = output.loss.reshape(B, T)
    ((token_loss * weights).sum() / weights.sum()).backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters()}
    return output, grads


@pytest.fixture(autouse=True)
def _fresh_state():
    centrifuge.reset_stats()
    centrifuge._STATE.layout = None
    yield
    centrifuge._STATE.layout = None


def _assert_grads(reference, got, *, rtol=2e-5, atol=1e-6):
    assert reference.keys() == got.keys()
    for name in reference:
        torch.testing.assert_close(got[name], reference[name], rtol=rtol, atol=atol, msg=name)


@pytest.mark.parametrize("keep_fraction,seed", [(0.6, 1), (0.6, 2), (0.3, 3)])
def test_centrifuge_matches_loss_filtering_with_dropped_kv_detached(keep_fraction, seed):
    reference = _tiny_model()
    model = copy.deepcopy(reference)
    centrifuge.install(model)
    ids, labels, weights = _batch(keep_fraction, seed)
    _detach_dropped_kv(reference, weights)
    ref_out, ref_grads = _run(reference, ids, labels, weights, capture=False)
    out, grads = _run(model, ids, labels, weights, capture=True)
    torch.testing.assert_close(out.loss, ref_out.loss, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(out.ce_loss, ref_out.ce_loss, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(out.z_loss, ref_out.z_loss, rtol=1e-6, atol=1e-6)
    _assert_grads(ref_grads, grads)
    report = centrifuge.stats()
    assert report["block_backwards"] == N_LAYERS
    assert report["head_backwards"] == 1
    assert report["kept_row_fraction"] == pytest.approx(float(weights.mean()))


def test_every_token_kept_matches_the_original_model():
    original = _tiny_model()
    model = copy.deepcopy(original)
    centrifuge.install(model)
    ids, labels, _ = _batch(1.0)
    labels[:, -1] = 7  # every position valid
    weights = torch.ones(B, T)
    ref_out, ref_grads = _run(original, ids, labels, weights, capture=False)
    out, grads = _run(model, ids, labels, weights, capture=True)
    torch.testing.assert_close(out.loss, ref_out.loss, rtol=1e-6, atol=1e-6)
    _assert_grads(ref_grads, grads)


def test_the_kv_stop_is_what_differs_from_exact_loss_filtering():
    # Centrifuge is an approximation of the production gradient: dropped keys
    # no longer learn through kept queries. The LM head is unaffected.
    original = _tiny_model()
    model = copy.deepcopy(original)
    centrifuge.install(model)
    ids, labels, weights = _batch(0.6)
    _, exact = _run(original, ids, labels, weights, capture=False)
    _, approx = _run(model, ids, labels, weights, capture=True)
    torch.testing.assert_close(approx["lm_head.w_out.weight"], exact["lm_head.w_out.weight"], rtol=2e-5, atol=1e-6)
    assert not torch.allclose(approx["blocks.0.attention.w_k.weight"], exact["blocks.0.attention.w_k.weight"])


def test_split_attention_backward_matches_dense_attention_gradients():
    # The math reference for the Triton kernels (paper Eqs. 3-4) against
    # autograd through dense causal attention, gathered at the kept rows.
    torch.manual_seed(4)
    b, h, t, d = 2, 3, 24, 8
    q, k, v = (torch.randn(b, h, t, d) for _ in range(3))
    keep = torch.rand(b, t) < 0.5
    keep[:, 0] = True
    do = torch.randn(b, h, t, d) * keep[:, None, :, None]
    qr, kr, vr = (x.clone().requires_grad_() for x in (q, k, v))
    m = keep[:, None, :, None]
    out = torch.nn.functional.scaled_dot_product_attention(
        qr, torch.where(m, kr, kr.detach()), torch.where(m, vr, vr.detach()), is_causal=True
    )
    out.backward(do)
    o, lse = centrifuge._attention_forward(q, k, v)
    M = int(keep.sum(1).max())
    pos = torch.full((b, M), -1, dtype=torch.int32)
    for i in range(b):
        p = keep[i].nonzero().squeeze(1)
        pos[i, : p.numel()] = p.int()

    def gather(x):
        return torch.stack([
            torch.cat([x[i][:, keep[i]], x.new_zeros(h, M - int(keep[i].sum()), d)], dim=1)
            for i in range(b)
        ])

    lse_p = torch.stack([
        torch.cat([lse[i][:, keep[i]], lse.new_zeros(h, M - int(keep[i].sum()))], dim=1)
        for i in range(b)
    ])
    dop, op = gather(do), gather(o)
    delta = (dop * op).sum(-1)
    dq, dk, dv = centrifuge._attention_backward_math(
        gather(q), k, v, gather(k), gather(v), dop, lse_p, delta, pos, d**-0.5
    )
    for got, want in ((dq, qr.grad), (dk, kr.grad), (dv, vr.grad)):
        torch.testing.assert_close(got, gather(want), rtol=1e-5, atol=1e-5)
