"""Centrifuge sparse backward for token-filtered training.

After Chai et al., "Unlocking Full Efficiency of Token Filtering in Large Language
Model Training" (ICLR 2026, arXiv:2502.00340). Token filtering (RHO-1 here) zeroes
the loss on dropped tokens, but a plain backward still runs every operation over
every token, so it saves nothing. This module implements the paper's two
optimizations for this recipe's OLMo2-370M:

1. **Attention backward filtering** (paper Sec. 4.1, Eqs. 3-4). A dropped
   token's K and V receive no gradient. dK and dV are computed only for kept
   keys, from kept queries attending kept keys; dQ is computed only for kept
   queries, over all keys (kept and dropped). Two Triton kernels do this on
   gathered (position-sorted) kept rows, skipping every masked block.
2. **Sparsity propagation through the whole backward graph, as dense
   dimension-reduced ops** (paper Sec. 4.2). With (1), every gradient row at a
   dropped position is exactly zero in every layer, so the backward runs on the
   kept rows only: the cross-entropy gradient is computed for kept rows only,
   and every linear layer, RMSNorm, SwiGLU, RoPE and residual backward runs on
   ``N_kept`` rows with dense GEMMs/elementwise kernels. Each transformer block
   is one autograd Function whose backward gathers the kept rows of its saved
   activations; the forward is unchanged (full length).

The paper derives the per-op reduced backward automatically (Torchgen skeletons
plus prime-number dimension markers) so it works on any model; for this one fixed
architecture the same reduced backward is written out by hand below. The paper's
code is a C++ extension; here it is PyTorch plus Triton.

Gradient semantics: identical to loss-only filtering except that no gradient
flows into dropped tokens' K and V (and hence into anything below them). This is
the paper's approximation, not the production arms' exact gradient. Arms opt
in with ``ArmSpec.centrifuge``; ``recipe.build_trainer`` then installs it.

The keep mask is not known at forward time (RHO-1 scores tokens with the training
forward's own loss), so it is discovered at the start of each backward: a hook on
the per-token loss reads which rows received a nonzero gradient (the selection
weight is exactly zero on dropped tokens), and every block's backward uses it.
"""

from __future__ import annotations

import math
import os
import types
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.profiler import record_function as _region

from olmo_core.distributed.utils import get_local_tensor
from olmo_core.nn.lm_head import LMOutputWithLoss
from olmo_core.train import ReduceType
from olmo_core.train.callbacks import Callback

from .train_module import TokenWeightedTrainModule

try:  # Triton ships with CUDA builds of torch; CPU tests use the math path.
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only environments
    triton = None
    tl = None


# ---------------------------------------------------------------------------
# Per-backward keep layout
# ---------------------------------------------------------------------------


@dataclass
class _Layout:
    B: int
    T: int
    M: int  # max kept tokens in any row
    idx: Tensor  # (N,) flat kept rows, ascending
    pos: Tensor  # (N,) position of each kept row within its sequence
    pad_index: Tensor  # (N,) row in the (B*M) padded layout
    pos_pad: Tensor  # (B, M) int32 positions, -1 for padding
    slot: Tensor  # (B, M) int32 kept-row index n of each padded slot (0 for padding)


@dataclass
class _State:
    layout: Optional[_Layout] = None
    check: bool = field(default_factory=lambda: os.environ.get("EDULLM_CENTRIFUGE_CHECK") == "1")
    force_math_attention: bool = False  # tests: never use the Triton kernels
    backwards: int = 0
    kept_rows: int = 0
    total_rows: int = 0
    block_backwards: int = 0
    head_backwards: int = 0
    triton_attention_calls: int = 0
    max_attention_kernel_err: float = 0.0  # check mode: Triton vs math, relative


_STATE = _State()


def reset_stats() -> None:
    for name in (
        "backwards",
        "kept_rows",
        "total_rows",
        "block_backwards",
        "head_backwards",
        "triton_attention_calls",
    ):
        setattr(_STATE, name, 0)
    _STATE.max_attention_kernel_err = 0.0


def stats() -> dict[str, Any]:
    return {
        "backwards": _STATE.backwards,
        "kept_row_fraction": (_STATE.kept_rows / _STATE.total_rows) if _STATE.total_rows else None,
        "block_backwards": _STATE.block_backwards,
        "head_backwards": _STATE.head_backwards,
        "triton_attention_calls": _STATE.triton_attention_calls,
        "checked": _STATE.check,
        "max_attention_kernel_rel_err": _STATE.max_attention_kernel_err,
    }


def _capture_keep_rows(grad: Tensor) -> None:
    g = get_local_tensor(grad).detach()
    B = g.shape[0]
    mask = (g.reshape(B, -1) != 0)
    T = mask.shape[1]
    flat = mask.reshape(-1)
    idx = flat.nonzero().squeeze(1)
    counts = mask.sum(1)
    M = max(int(counts.max().item()), 1)
    rank = (mask.cumsum(1) - 1).reshape(-1).index_select(0, idx)
    row = torch.div(idx, T, rounding_mode="floor")
    pos = idx - row * T
    pad_index = row * M + rank
    pos_pad = torch.full((B * M,), -1, dtype=torch.int32, device=g.device)
    pos_pad.index_copy_(0, pad_index, pos.to(torch.int32))
    slot = torch.zeros((B * M,), dtype=torch.int32, device=g.device)
    slot.index_copy_(0, pad_index, torch.arange(idx.numel(), dtype=torch.int32, device=g.device))
    _STATE.layout = _Layout(B, T, M, idx, pos, pad_index, pos_pad.view(B, M), slot.view(B, M))
    _STATE.backwards += 1
    _STATE.kept_rows += int(idx.numel())
    _STATE.total_rows += int(flat.numel())


def capture_keep_rows(token_loss: Tensor) -> None:
    """Record the backward's keep mask from the per-token loss's gradient."""
    token_loss.register_hook(_capture_keep_rows)


def _layout(B: int, T: int) -> _Layout:
    layout = _STATE.layout
    if layout is None or layout.B != B or layout.T != T:
        raise RuntimeError("centrifuge backward ran without a captured keep mask for this batch")
    return layout


# ---------------------------------------------------------------------------
# Elementwise pieces (compiled on CUDA; plain PyTorch on CPU)
# ---------------------------------------------------------------------------


def _cuda_compiled(fn: Callable, *, dynamic: bool) -> Callable:
    compiled = torch.compile(fn, dynamic=dynamic)

    def dispatch(*args):
        first = next(a for a in args if isinstance(a, Tensor))
        return compiled(*args) if first.is_cuda else fn(*args)

    return dispatch


def _rms(x: Tensor, w: Tensor, eps: float, full_precision: bool) -> Tensor:
    """olmo_core RMSNorm.forward (weight, no bias)."""
    og = x.dtype
    xf = x.float() if full_precision else x
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (w.type_as(xf) * xf).to(og)


def _rms_bwd_impl(x: Tensor, w: Tensor, dy: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    xhat = xf * r
    dyf = dy.float()
    dw = (dyf * xhat).sum(0)
    dxhat = dyf * w.float()
    dx = r * (dxhat - xhat * (dxhat * xhat).mean(-1, keepdim=True))
    return dx.to(x.dtype), dw.to(w.dtype)


def _swiglu_impl(f1: Tensor, f3: Tensor) -> Tensor:
    return F.silu(f1) * f3


def _swiglu_bwd_impl(f1: Tensor, f3: Tensor, dg: Tensor) -> tuple[Tensor, Tensor]:
    f1f, f3f, dgf = f1.float(), f3.float(), dg.float()
    s = torch.sigmoid(f1f)
    silu = f1f * s
    df1 = dgf * f3f * (s * (1 + f1f * (1 - s)))
    df3 = dgf * silu
    return df1.to(f1.dtype), df3.to(f3.dtype)


def _rotate_half(t: Tensor) -> Tensor:
    t1, t2 = t.chunk(2, dim=-1)
    return torch.cat((-t2, t1), dim=-1)


def _rotate_half_t(t: Tensor) -> Tensor:
    t1, t2 = t.chunk(2, dim=-1)
    return torch.cat((t2, -t1), dim=-1)


def _rope_impl(t: Tensor, sin: Tensor, cos: Tensor, full_precision: bool) -> Tensor:
    """RotaryEmbedding._apply_rotary_pos_emb on (rows, heads, head_dim) with per-row sin/cos."""
    tf = t.float() if full_precision else t
    sin, cos = sin.type_as(tf)[:, None, :], cos.type_as(tf)[:, None, :]
    return (tf * cos + _rotate_half(tf) * sin).to(t.dtype)


def _rope_bwd_impl(dt: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    df = dt.float()
    sin, cos = sin.float()[:, None, :], cos.float()[:, None, :]
    return (df * cos + _rotate_half_t(df * sin)).to(dt.dtype)


# The *_rows pieces read their saved full-length inputs at the kept rows ``idx``
# themselves, so on CUDA Inductor fuses the gather into the elementwise kernel
# instead of materializing a gathered copy first.


def _rms_bwd_rows_impl(x_full: Tensor, idx: Tensor, w: Tensor, dy: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    return _rms_bwd_impl(x_full.index_select(0, idx), w, dy, eps)


def _swiglu_rows_bwd_impl(f1_full: Tensor, f3_full: Tensor, idx: Tensor, dg: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """SwiGLU output (for w2's gradient) and its input gradients, on the kept rows."""
    f1, f3 = f1_full.index_select(0, idx), f3_full.index_select(0, idx)
    df1, df3 = _swiglu_bwd_impl(f1, f3, dg)
    return _swiglu_impl(f1, f3), df1, df3


def _norm_rope_bwd_rows_impl(
    x_full: Tensor, idx: Tensor, w: Tensor, d_rot: Tensor, sin: Tensor, cos: Tensor, pos: Tensor, eps: float
) -> tuple[Tensor, Tensor]:
    """Backward of RoPE(RMSNorm(x)) for q or k at the kept rows; d_rot is (N, H, head_dim)."""
    dn = _rope_bwd_impl(d_rot, sin.index_select(0, pos), cos.index_select(0, pos))
    return _rms_bwd_impl(x_full.index_select(0, idx), w, dn.reshape(d_rot.shape[0], -1), eps)


def _delta_impl(do: Tensor, o: Tensor, n_heads: int) -> Tensor:
    """Flash backward's D = rowsum(dO * O), per kept row and head, (N, H) fp32."""
    return (do.float() * o.float()).view(do.shape[0], n_heads, -1).sum(-1)


def _ce_rows_grad_impl(
    logits: Tensor, idx: Tensor, lse: Tensor, labels: Tensor, d_ce: Tensor, d_z: Tensor,
    z_mult: float, ignore_index: int,
) -> Tensor:
    """d(ce + z)/d(logits) at the kept rows, in the logits' dtype, in one pass.

    Numerically the same as forming the fp32 gradient, subtracting d_ce at the
    label and casting: the label column is computed in fp32 and written once.
    """
    rows = logits.index_select(0, idx)
    valid = labels != ignore_index
    d_ce = torch.where(valid, d_ce, torch.zeros_like(d_ce))
    coef = d_ce + 2.0 * z_mult * lse * d_z
    grad = (torch.exp(rows.float() - lse[:, None]) * coef[:, None]).to(logits.dtype)
    label = labels.clamp(min=0)[:, None]
    p_label = torch.exp(rows.gather(1, label).squeeze(1).float() - lse)
    return grad.scatter(1, label, (p_label * coef - d_ce).to(logits.dtype)[:, None])


_rms_c = _cuda_compiled(_rms, dynamic=True)
_rms_bwd = _cuda_compiled(_rms_bwd_impl, dynamic=True)
_rms_bwd_rows = _cuda_compiled(_rms_bwd_rows_impl, dynamic=True)
_swiglu_rows_bwd = _cuda_compiled(_swiglu_rows_bwd_impl, dynamic=True)
_norm_rope_bwd_rows = _cuda_compiled(_norm_rope_bwd_rows_impl, dynamic=True)
_delta = _cuda_compiled(_delta_impl, dynamic=True)
_ce_rows_grad = _cuda_compiled(_ce_rows_grad_impl, dynamic=True)


# ---------------------------------------------------------------------------
# Attention: full forward (flash) and the split, filtered backward
# ---------------------------------------------------------------------------


def _attention_forward(q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
    """Causal attention on (B, H, T, D); returns the output and the log-sum-exp (B, H, T)."""
    if q.is_cuda:
        out, lse = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, True, False)[:2]
        return out, lse
    scale = 1.0 / math.sqrt(q.shape[-1])
    T = q.shape[-2]
    s = (q.float() @ k.float().transpose(-1, -2)) * scale
    causal = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
    s = s.masked_fill(~causal, float("-inf"))
    lse = torch.logsumexp(s, -1)
    out = (torch.exp(s - lse[..., None]) @ v.float()).to(q.dtype)
    return out, lse


def _attention_backward_math(qp, k_full, v_full, kp, vp, dop, lse, delta, pos, scale):
    """Reference for the split backward (paper Eqs. 3-4); all inputs (B, H, *, D)."""
    qf, dof = qp.float(), dop.float()
    qpos = pos[:, None, :, None].long()  # (B, 1, M, 1)
    valid_q = qpos >= 0
    # dQ: kept queries over all keys.
    T = k_full.shape[-2]
    kpos_full = torch.arange(T, device=qp.device)[None, None, None, :]
    allowed = (kpos_full <= qpos) & valid_q
    s = (qf @ k_full.float().transpose(-1, -2)) * scale
    p = torch.where(allowed, torch.exp(s - lse[..., None]), torch.zeros_like(s))
    dp = dof @ v_full.float().transpose(-1, -2)
    dq = ((p * (dp - delta[..., None])) @ k_full.float()) * scale
    # dK, dV: kept keys, from kept queries.
    kpos = pos[:, None, None, :].long()  # (B, 1, 1, M)
    allowed = (kpos <= qpos) & valid_q & (kpos >= 0)
    s = (qf @ kp.float().transpose(-1, -2)) * scale
    p = torch.where(allowed, torch.exp(s - lse[..., None]), torch.zeros_like(s))
    dv = p.transpose(-1, -2) @ dof
    dp = dof @ vp.float().transpose(-1, -2)
    dk = ((p * (dp - delta[..., None])).transpose(-1, -2) @ qf) * scale
    return dq.to(qp.dtype), dk.to(kp.dtype), dv.to(vp.dtype)


def _attention_backward_rows_math(qr, kr, v, do, lse, delta, lay, scale):
    """Reference for the row-indexed split backward, via the padded math above.

    ``qr``, ``kr``, ``v``: saved full-length (B, T, H, D) post-RoPE q, k and v;
    ``do``: (N, H, D) output gradient at the kept rows; ``lse``: (B, H, T);
    ``delta``: (N, H). Returns dq, dk, dv at the kept rows, (N, H, D).
    """
    B, T, H, D = qr.shape
    M, N = lay.M, lay.idx.numel()

    def pad(rows: Tensor) -> Tensor:
        full = rows.new_zeros((B * M, *rows.shape[1:]))
        full.index_copy_(0, lay.pad_index, rows)
        return full.view(B, M, *rows.shape[1:]).transpose(1, 2)

    def kept(t: Tensor) -> Tensor:
        return t.reshape(B * T, H, D).index_select(0, lay.idx)

    lse_p = lse.gather(2, lay.pos_pad.clamp(min=0).long()[:, None, :].expand(B, H, M))
    dq, dk, dv = _attention_backward_math(
        pad(kept(qr)), kr.transpose(1, 2), v.transpose(1, 2), pad(kept(kr)), pad(kept(v)),
        pad(do.reshape(N, H, D)), lse_p, pad(delta), lay.pos_pad, scale,
    )

    def unpad(t: Tensor) -> Tensor:
        return t.transpose(1, 2).reshape(B * M, H, D).index_select(0, lay.pad_index)

    return unpad(dq), unpad(dk), unpad(dv)


if triton is not None:

    # Both kernels walk the (B, M) slot grid of position-sorted kept tokens.
    # POS gives a slot's position (-1 for padding) and SLOT its kept-row index n.
    # Q, K, V and LSE are read from the saved full-length tensors at that
    # position; DO and DELTA, and the outputs, live in the kept-row layout. No
    # padded copy of anything is ever made.

    @triton.jit
    def _dq_kernel(
        Q, K, V, DO, LSE, DELTA, POS, SLOT, DQ,
        sqb, sqt, sqh, skb, skt, skh, svb, svt, svh, sdn, sdh, slb, slh, sen, spb,
        H, M, T, scale,
        HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        qpos = tl.load(POS + b * spb + offs_m, mask=offs_m < M, other=-1)
        slot = tl.load(SLOT + b * spb + offs_m, mask=offs_m < M, other=0)
        ok = qpos >= 0
        qrow = tl.where(ok, qpos, 0)
        q = tl.load(Q + b * sqb + qrow[:, None] * sqt + h * sqh + offs_d[None, :], mask=ok[:, None], other=0.0)
        kept_off = slot[:, None] * sdn + h * sdh + offs_d[None, :]
        do = tl.load(DO + kept_off, mask=ok[:, None], other=0.0)
        lse = tl.load(LSE + b * slb + h * slh + qrow, mask=ok, other=0.0)
        delta = tl.load(DELTA + slot * sen + h, mask=ok, other=0.0)
        dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        end = tl.max(qpos, 0) + 1
        for start_n in range(0, end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_ok = offs_n < T
            k = tl.load(K + b * skb + offs_n[:, None] * skt + h * skh + offs_d[None, :], mask=n_ok[:, None], other=0.0)
            v = tl.load(V + b * svb + offs_n[:, None] * svt + h * svh + offs_d[None, :], mask=n_ok[:, None], other=0.0)
            s = tl.dot(q, tl.trans(k)) * scale
            allowed = (offs_n[None, :] <= qpos[:, None]) & ok[:, None]
            p = tl.where(allowed, tl.exp(s - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dq += tl.dot(ds.to(k.dtype), k)
        dq = dq * scale
        tl.store(DQ + kept_off, dq.to(DQ.dtype.element_ty), mask=ok[:, None])

    @triton.jit
    def _dkv_kernel(
        Q, K, V, DO, LSE, DELTA, POS, SLOT, DK, DV,
        sqb, sqt, sqh, skb, skt, skh, svb, svt, svh, sdn, sdh, slb, slh, sen, spb,
        H, M, scale,
        HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)
        kpos = tl.load(POS + b * spb + offs_n, mask=offs_n < M, other=-1)
        kslot = tl.load(SLOT + b * spb + offs_n, mask=offs_n < M, other=0)
        k_ok = kpos >= 0
        krow = tl.where(k_ok, kpos, 0)
        k = tl.load(K + b * skb + krow[:, None] * skt + h * skh + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        v = tl.load(V + b * svb + krow[:, None] * svt + h * svh + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
        dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
        # Kept positions are sorted within each row, so queries before this key
        # block's first slot are all earlier than every key here: causally masked.
        for start_m in range(pid_n * BLOCK_N, M, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            qpos = tl.load(POS + b * spb + offs_m, mask=offs_m < M, other=-1)
            qslot = tl.load(SLOT + b * spb + offs_m, mask=offs_m < M, other=0)
            q_ok = qpos >= 0
            qrow = tl.where(q_ok, qpos, 0)
            q = tl.load(Q + b * sqb + qrow[:, None] * sqt + h * sqh + offs_d[None, :], mask=q_ok[:, None], other=0.0)
            do = tl.load(DO + qslot[:, None] * sdn + h * sdh + offs_d[None, :], mask=q_ok[:, None], other=0.0)
            lse = tl.load(LSE + b * slb + h * slh + qrow, mask=q_ok, other=0.0)
            delta = tl.load(DELTA + qslot * sen + h, mask=q_ok, other=0.0)
            s = tl.dot(q, tl.trans(k)) * scale
            allowed = (kpos[None, :] <= qpos[:, None]) & q_ok[:, None] & k_ok[None, :]
            p = tl.where(allowed, tl.exp(s - lse[:, None]), 0.0)
            dv += tl.dot(tl.trans(p.to(do.dtype)), do)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
        dk = dk * scale
        kept_off = kslot[:, None] * sdn + h * sdh + offs_d[None, :]
        tl.store(DK + kept_off, dk.to(DK.dtype.element_ty), mask=k_ok[:, None])
        tl.store(DV + kept_off, dv.to(DV.dtype.element_ty), mask=k_ok[:, None])


def _kernel_config(name: str, default: tuple[int, int, int, int]) -> dict[str, int]:
    """(BLOCK_M, BLOCK_N, num_warps, num_stages), overridable as "64,64,4,2" in the env."""
    raw = os.environ.get(name, "").strip()
    values = tuple(int(v) for v in raw.split(",")) if raw else default
    if len(values) != 4:
        raise ValueError(f"{name} must be BLOCK_M,BLOCK_N,num_warps,num_stages")
    return dict(zip(("BLOCK_M", "BLOCK_N", "num_warps", "num_stages"), values))


# Fastest correct configs in the 2026-10-09 L40S sweep (centrifuge_attn_bench.py).
_DQ_CONFIG = _kernel_config("EDULLM_CENTRIFUGE_DQ", (64, 64, 4, 3))
_DKV_CONFIG = _kernel_config("EDULLM_CENTRIFUGE_DKV", (64, 64, 4, 2))


def _kernel_args(qr, kr, v, do, lse, delta, lay):
    for t in (qr, kr, v, do):
        assert t.stride(-1) == 1
    return (
        qr.stride(0), qr.stride(1), qr.stride(2),
        kr.stride(0), kr.stride(1), kr.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        do.stride(0), do.stride(1),
        lse.stride(0), lse.stride(1),
        delta.stride(0),
        lay.pos_pad.stride(0),
    )


def _launch_dq(qr, kr, v, do, lse, delta, lay, scale, dq, config):
    B, T, H, D = qr.shape
    _dq_kernel[(triton.cdiv(lay.M, config["BLOCK_M"]), B * H)](
        qr, kr, v, do, lse, delta, lay.pos_pad, lay.slot, dq,
        *_kernel_args(qr, kr, v, do, lse, delta, lay),
        H, lay.M, T, scale,
        HEAD_DIM=D, **config,
    )


def _launch_dkv(qr, kr, v, do, lse, delta, lay, scale, dk, dv, config):
    B, T, H, D = qr.shape
    _dkv_kernel[(triton.cdiv(lay.M, config["BLOCK_N"]), B * H)](
        qr, kr, v, do, lse, delta, lay.pos_pad, lay.slot, dk, dv,
        *_kernel_args(qr, kr, v, do, lse, delta, lay),
        H, lay.M, scale,
        HEAD_DIM=D, **config,
    )


def _attention_backward_triton(qr, kr, v, do, lse, delta, lay, scale, *, dq_config=None, dkv_config=None):
    N, H, D = do.shape
    dq = torch.empty((N, H, D), dtype=qr.dtype, device=qr.device)
    dk = torch.empty((N, H, D), dtype=kr.dtype, device=kr.device)
    dv = torch.empty((N, H, D), dtype=v.dtype, device=v.device)
    assert lse.stride(-1) == 1 and delta.stride(-1) == 1 and lay.pos_pad.is_contiguous()
    with _region("cf_attn_dq_kernel"):
        _launch_dq(qr, kr, v, do, lse, delta, lay, scale, dq, dq_config or _DQ_CONFIG)
    with _region("cf_attn_dkv_kernel"):
        _launch_dkv(qr, kr, v, do, lse, delta, lay, scale, dk, dv, dkv_config or _DKV_CONFIG)
    _STATE.triton_attention_calls += 1
    return dq, dk, dv


def _attention_backward(*args):
    """Split attention backward at the kept rows; see _attention_backward_rows_math."""
    use_triton = triton is not None and args[0].is_cuda and not _STATE.force_math_attention
    if not use_triton:
        return _attention_backward_rows_math(*args)
    result = _attention_backward_triton(*args)
    if _STATE.check:
        reference = _attention_backward_rows_math(*args)
        for got, want in zip(result, reference):
            err = (got.float() - want.float()).abs().max() / want.float().abs().max().clamp(min=1e-12)
            _STATE.max_attention_kernel_err = max(_STATE.max_attention_kernel_err, float(err))
    return result


# ---------------------------------------------------------------------------
# One transformer block (reordered norm) as a single autograd Function
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _BlockSpec:
    n_heads: int
    head_dim: int
    eps_q: float
    eps_k: float
    eps_a: float
    eps_f: float
    fp_q: bool
    fp_k: bool
    fp_a: bool
    fp_f: bool
    rope_fp: bool


def _block_forward_impl(x, wq, wk, wv, wo, wqn, wkn, wan, w1, w3, w2, wfn, sin, cos, spec: _BlockSpec):
    B, T, Dm = x.shape
    q = F.linear(x, wq)
    k = F.linear(x, wk)
    v = F.linear(x, wv)
    qn = _rms(q, wqn, spec.eps_q, spec.fp_q).view(B * T, spec.n_heads, spec.head_dim)
    kn = _rms(k, wkn, spec.eps_k, spec.fp_k).view(B * T, spec.n_heads, spec.head_dim)
    pos_sin = sin.repeat(B, 1)
    pos_cos = cos.repeat(B, 1)
    qr = _rope_impl(qn, pos_sin, pos_cos, spec.rope_fp).view(B, T, spec.n_heads, spec.head_dim)
    kr = _rope_impl(kn, pos_sin, pos_cos, spec.rope_fp).view(B, T, spec.n_heads, spec.head_dim)
    vh = v.view(B, T, spec.n_heads, spec.head_dim)
    o, lse = _attention_forward(qr.transpose(1, 2), kr.transpose(1, 2), vh.transpose(1, 2))
    o = o.transpose(1, 2).reshape(B, T, Dm)
    y = F.linear(o, wo)
    h = x + _rms(y, wan, spec.eps_a, spec.fp_a)
    f1 = F.linear(h, w1)
    f3 = F.linear(h, w3)
    z = F.linear(F.silu(f1) * f3, w2)
    out = h + _rms(z, wfn, spec.eps_f, spec.fp_f)
    return out, q, k, v, qr, kr, o, lse, y, h, f1, f3, z


_block_forward = _cuda_compiled(_block_forward_impl, dynamic=False)


class _CentrifugeBlock(torch.autograd.Function):
    @staticmethod
    def forward(ctx, spec, sin, cos, x, wq, wk, wv, wo, wqn, wkn, wan, w1, w3, w2, wfn):
        with _region("cf_block_fwd"):
            out, q, k, v, qr, kr, o, lse, y, h, f1, f3, z = _block_forward(
                x, wq, wk, wv, wo, wqn, wkn, wan, w1, w3, w2, wfn, sin, cos, spec
            )
        ctx.spec = spec
        # Post-RoPE q is kept too (32 MiB a block at a 16Ki microbatch) so the
        # backward never recomputes the q/k norm and rotation.
        ctx.save_for_backward(
            sin, cos, x, q, k, v, qr, kr, o, lse, y, h, f1, f3, z,
            wq, wk, wv, wo, wqn, wkn, wan, w1, w3, w2, wfn,
        )
        return out

    @staticmethod
    def backward(ctx, dout):
        spec: _BlockSpec = ctx.spec
        (sin, cos, x, q, k, v, qr, kr, o, lse, y, h, f1, f3, z,
         wq, wk, wv, wo, wqn, wkn, wan, w1, w3, w2, wfn) = ctx.saved_tensors
        B, T, Dm = x.shape
        H, Dh = spec.n_heads, spec.head_dim
        lay = _layout(B, T)
        idx, N = lay.idx, lay.idx.numel()

        def flat(t: Tensor) -> Tensor:
            return t.reshape(B * T, -1)

        def rows(t: Tensor) -> Tensor:
            # Only for GEMM operands and the residual; elementwise pieces gather themselves.
            return flat(t).index_select(0, idx)

        with _region("cf_bwd_ffn"):
            d = rows(dout)
            # out = h + RMSNorm_f(z)
            dz, dwfn = _rms_bwd_rows(flat(z), idx, wfn, d, spec.eps_f)
            # z = SwiGLU(f1, f3) @ w2^T
            act, df1, df3 = _swiglu_rows_bwd(flat(f1), flat(f3), idx, dz.mm(w2))
            dw2 = dz.t().mm(act)
            hk = rows(h)
            dw1 = df1.t().mm(hk)
            dw3 = df3.t().mm(hk)
            dh = d.addmm(df1, w1).addmm_(df3, w3)
            # h = x + RMSNorm_a(y)
            dy, dwan = _rms_bwd_rows(flat(y), idx, wan, dh, spec.eps_a)
            # y = o @ wo^T
            ok = rows(o)
            dwo = dy.t().mm(ok)
            do = dy.mm(wo)
        with _region("cf_bwd_attn"):
            # Kept queries against all keys for dQ; kept keys from kept queries
            # for dK/dV. The kernels read q, k, v and lse from the saved
            # full-length tensors and write the kept rows directly.
            delta = _delta(do, ok, H)
            dqr, dkr, dvk = _attention_backward(
                qr, kr, v.view(B, T, H, Dh), do.view(N, H, Dh), lse, delta, lay, 1.0 / math.sqrt(Dh)
            )
        with _region("cf_bwd_qkv"):
            dq, dwqn = _norm_rope_bwd_rows(flat(q), idx, wqn, dqr, sin, cos, lay.pos, spec.eps_q)
            dk, dwkn = _norm_rope_bwd_rows(flat(k), idx, wkn, dkr, sin, cos, lay.pos, spec.eps_k)
            dvk = dvk.reshape(N, Dm)
            xk = rows(x)
            dwq = dq.t().mm(xk)
            dwk = dk.t().mm(xk)
            dwv = dvk.t().mm(xk)
            dxk = dh.addmm(dq, wq).addmm_(dk, wk).addmm_(dvk, wv)
            dx = x.new_zeros((B * T, Dm))
            dx.index_copy_(0, idx, dxk.to(dx.dtype))
        _STATE.block_backwards += 1
        return (
            None, None, None, dx.view(B, T, Dm),
            dwq, dwk, dwv, dwo, dwqn, dwkn, dwan, dw1, dw3, dw2, dwfn,
        )


@torch._dynamo.disable
def _apply_block(block, x: Tensor) -> Tensor:
    att, ffn = block.attention, block.feed_forward
    T = x.shape[1]
    sin, cos = att.rope._get_rotary_embedding(T, x.device)
    return _CentrifugeBlock.apply(
        block._centrifuge_spec, sin, cos, x,
        att.w_q.weight, att.w_k.weight, att.w_v.weight, att.w_out.weight,
        att.q_norm.weight, att.k_norm.weight, block.attention_norm.weight,
        ffn.w1.weight, ffn.w3.weight, ffn.w2.weight, block.feed_forward_norm.weight,
    )


def _block_forward_method(self, x: Tensor, *, loss_div_factor=None, **kwargs) -> Tensor:
    del loss_div_factor
    if kwargs:
        unsupported = sorted(k for k, value in kwargs.items() if value is not None)
        if unsupported:
            raise ValueError(f"centrifuge block does not support {unsupported}")
    return _apply_block(self, x)


# ---------------------------------------------------------------------------
# LM head + cross entropy: CE gradient for kept rows only
# ---------------------------------------------------------------------------


def _head_forward_impl(x, wn, w, labels, eps: float, fp: bool, z_mult: float, ignore_index: int):
    h = _rms(x, wn, eps, fp)
    logits = F.linear(h, w)
    lf = logits.float().view(-1, logits.shape[-1])
    labels = labels.reshape(-1)
    lse = torch.logsumexp(lf, -1)
    target = lf.gather(1, labels.clamp(min=0)[:, None]).squeeze(1)
    ce = torch.where(labels != ignore_index, lse - target, torch.zeros_like(lse))
    z = z_mult * lse.pow(2)  # cross_entropy_loss leaves z unmasked for reduction="none"
    return logits, lse, ce, z


_head_forward = _cuda_compiled(_head_forward_impl, dynamic=False)


class _CentrifugeHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, eps, fp, z_mult, ignore_index, x, wn, w, labels):
        with _region("cf_head_fwd"):
            logits, lse, ce, z = _head_forward(x, wn, w, labels, eps, fp, z_mult, ignore_index)
        ctx.consts = (eps, fp, z_mult, ignore_index)
        ctx.save_for_backward(x, wn, w, labels, logits, lse)
        return ce + z, ce, z

    @staticmethod
    def backward(ctx, d_loss, d_ce, d_z):
        with _region("cf_head_bwd"):
            return _CentrifugeHead._backward(ctx, d_loss, d_ce, d_z)

    @staticmethod
    def _backward(ctx, d_loss, d_ce, d_z):
        eps, fp, z_mult, ignore_index = ctx.consts
        x, wn, w, labels, logits, lse = ctx.saved_tensors
        B, T, Dm = x.shape
        lay = _layout(B, T)
        idx, N = lay.idx, lay.idx.numel()
        zero = torch.zeros_like(lse)
        g_loss = d_loss if d_loss is not None else zero
        g_ce = (g_loss + (d_ce if d_ce is not None else zero)).index_select(0, idx)
        g_z = (g_loss + (d_z if d_z is not None else zero)).index_select(0, idx)
        lse_k = lse.index_select(0, idx)
        labels_k = labels.reshape(-1).index_select(0, idx)
        xk = x.reshape(B * T, Dm).index_select(0, idx)
        hk = _rms_c(xk, wn, eps, fp)
        # One pass over all kept rows: the gradient kernel reads the saved
        # logits at those rows itself, and each weight-side GEMM runs once
        # (accumulating in fp32 internally, as autograd's would).
        dlogits = _ce_rows_grad(logits.view(B * T, -1), idx, lse_k, labels_k, g_ce, g_z, z_mult, ignore_index)
        dw = dlogits.t().mm(hk)
        dh = dlogits.mm(w)
        del dlogits
        dxk, dwn = _rms_bwd(xk, wn, dh, eps)
        dx = x.new_zeros((B * T, Dm))
        dx.index_copy_(0, idx, dxk.to(dx.dtype))
        _STATE.head_backwards += 1
        return None, None, None, None, dx.view(B, T, Dm), dwn, dw, None


@torch._dynamo.disable
def _apply_head(head, x: Tensor, labels: Tensor, z_mult: float, ignore_index: int):
    return _CentrifugeHead.apply(
        head.norm.eps, head.norm.full_precision, z_mult, ignore_index,
        x, head.norm.weight, head.w_out.weight, labels,
    )


def _head_forward_method(
    self,
    x: Tensor,
    *,
    labels: Optional[Tensor] = None,
    ignore_index: int = -100,
    loss_reduction: str = "mean",
    z_loss_multiplier: Optional[float] = None,
    loss_div_factor=None,
    return_logits: Optional[bool] = None,
    logits_to_keep=0,
):
    if (
        labels is None
        or loss_reduction != "none"
        or return_logits
        or not torch.is_grad_enabled()
        or not isinstance(logits_to_keep, int)
        or logits_to_keep != 0
    ):
        return self._centrifuge_original_forward(
            x,
            labels=labels,
            ignore_index=ignore_index,
            loss_reduction=loss_reduction,
            z_loss_multiplier=z_loss_multiplier,
            loss_div_factor=loss_div_factor,
            return_logits=return_logits,
            logits_to_keep=logits_to_keep,
        )
    B = x.shape[0]
    z_mult = float(z_loss_multiplier) if z_loss_multiplier is not None else 0.0
    loss, ce, z = _apply_head(self, x, labels, z_mult, ignore_index)
    return LMOutputWithLoss(
        logits=None,
        loss=loss.view(B, -1),
        ce_loss=ce.view(B, -1),
        z_loss=z.view(B, -1) if z_loss_multiplier is not None else None,
    )


# ---------------------------------------------------------------------------
# Installation
# ---------------------------------------------------------------------------


def _check_supported(block) -> _BlockSpec:
    att, ffn = block.attention, block.feed_forward
    if type(block).__name__ != "ReorderedNormTransformerBlock":
        raise ValueError(f"centrifuge supports reordered-norm blocks only, got {type(block).__name__}")
    if att.clip_qkv is not None or att.gate is not None or att.use_head_qk_norm:
        raise ValueError("centrifuge does not support qkv clipping, attention gates or head qk-norm")
    if getattr(att, "cp_enabled", False) or getattr(att, "kv_cache_manager", None):
        raise ValueError("centrifuge does not support context parallelism or KV caching")
    if att.rope is None or type(att.rope).__name__ != "RotaryEmbedding":
        raise ValueError("centrifuge expects the default RotaryEmbedding")
    if att.n_heads != getattr(att, "n_kv_heads", att.n_heads):
        raise ValueError("centrifuge supports multi-head attention (no GQA/MQA) only")
    for linear in (att.w_q, att.w_k, att.w_v, att.w_out, ffn.w1, ffn.w2, ffn.w3):
        if linear.bias is not None:
            raise ValueError("centrifuge supports bias-free linear layers only")
    for norm in (att.q_norm, att.k_norm, block.attention_norm, block.feed_forward_norm):
        if type(norm).__name__ != "RMSNorm" or norm.weight is None or norm.bias is not None:
            raise ValueError("centrifuge supports weighted, bias-free RMSNorm only")
    for stream in (block.attention_residual_stream, block.feed_forward_residual_stream):
        if stream.alpha != 1.0 or not isinstance(stream.dropout, torch.nn.Identity):
            raise ValueError("centrifuge supports plain residual adds only")
    if ffn.activation_fn is not F.silu:
        raise ValueError("centrifuge supports SwiGLU feed-forwards only")
    return _BlockSpec(
        n_heads=att.n_heads,
        head_dim=att.head_dim,
        eps_q=att.q_norm.eps,
        eps_k=att.k_norm.eps,
        eps_a=block.attention_norm.eps,
        eps_f=block.feed_forward_norm.eps,
        fp_q=bool(att.q_norm.full_precision),
        fp_k=bool(att.k_norm.full_precision),
        fp_a=bool(block.attention_norm.full_precision),
        fp_f=bool(block.feed_forward_norm.full_precision),
        rope_fp=bool(att.rope.full_precision),
    )


def install(model) -> None:
    """Route every block and the LM head through the Centrifuge sparse backward.

    Instance-level ``forward`` overrides only; olmo_core's classes are untouched.
    Call on the freshly built (meta-device) model, before the train module
    parallelizes and compiles it.
    """
    if getattr(model, "_centrifuge_installed", False):
        return
    # One shared spec object, so the compiled block forward (which guards on it)
    # compiles once for all blocks instead of once per block.
    specs: dict[_BlockSpec, _BlockSpec] = {}
    for block in model.blocks.values():
        spec = _check_supported(block)
        block._centrifuge_spec = specs.setdefault(spec, spec)
        block.forward = types.MethodType(_block_forward_method, block)
    head = model.lm_head
    norm = head.norm
    if norm is None or type(norm).__name__ != "RMSNorm" or norm.bias is not None or head.w_out.bias is not None:
        raise ValueError("centrifuge expects an RMSNorm LM head without biases")
    head._centrifuge_original_forward = head.forward
    head.forward = types.MethodType(_head_forward_method, head)
    model._centrifuge_installed = True


class CentrifugeTrainModule(TokenWeightedTrainModule):
    """``TokenWeightedTrainModule`` that hooks each training loss to capture its keep mask."""

    def model_forward(self, input_ids: Tensor, labels: Optional[Tensor] = None, **kwargs):
        output = super().model_forward(input_ids, labels=labels, **kwargs)
        if isinstance(output, LMOutputWithLoss) and output.loss is not None and output.loss.requires_grad:
            capture_keep_rows(output.loss)
        return output


class CentrifugeStatsCallback(Callback):
    """Logs each step's kept-row fraction; fails if a step skipped the sparse backward."""

    def pre_step(self, batch: dict[str, Any]) -> None:
        del batch
        reset_stats()

    def post_train_batch(self) -> None:
        s = stats()
        if not s["block_backwards"] or not s["head_backwards"]:
            raise RuntimeError("centrifuge arm ran a training step without the sparse backward")
        self.trainer.record_metric("centrifuge/kept row fraction", s["kept_row_fraction"], ReduceType.mean)
        self.trainer.record_metric("centrifuge/backwards", float(s["backwards"]), ReduceType.mean)
