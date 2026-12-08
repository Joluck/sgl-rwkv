# Adapted from flash-linear-attention (FLA) RWKV-7 / DPLR kernels for SGLang inference.
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
# Copyright 2025 SGLang Team
# Licensed under the Apache License, Version 2.0
"""Self-contained Triton kernels for RWKV-7 recurrent inference in SGLang.

Includes:
  - Token shift kernels integrated directly with SGLang's MambaPool conv state
    (single-token decode, packed varlen prefill/extend, and radix-cache tracking).
  - Fused elementwise RWKV-7 ops (addcmul_6, k_update, gate_output_correction, sqrelu).
  - In-place fused recurrent WKV kernel for decode (CUDA-Graph safe) and short extend.
  - Forward-only TensorCore DPLR chunked WKV kernel for long varlen prefill/extend
    with in-place MambaPool initial/final state I/O and lossless fp32 radix checkpoints.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.fla.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from sglang.kernels.ops.attention.fla.op import exp, exp2

RCP_LN2: float = 1.4426950408889634  # 1 / ln(2)


# ---------------------------------------------------------------------------
# Token-shift kernels (integrated with MambaPool conv_state [pool, 2*D, 1])
# ---------------------------------------------------------------------------


@triton.jit
def _rwkv7_token_shift_decode_kernel(
    x_ptr,
    delta_ptr,
    conv_state_ptr,
    state_indices_ptr,
    stride_x_n,
    stride_delta_n,
    stride_conv_slot,
    stride_conv_d,
    state_offset,
    D: tl.constexpr,
    BD: tl.constexpr,
):
    i_n = tl.program_id(0).to(tl.int64)
    i_d = tl.program_id(1).to(tl.int64)
    offs_d = i_d * BD + tl.arange(0, BD)
    mask_d = offs_d < D

    state_idx = tl.load(state_indices_ptr + i_n).to(tl.int64)
    p_delta = delta_ptr + i_n * stride_delta_n + offs_d
    if state_idx < 0:
        tl.store(p_delta, tl.zeros([BD], dtype=tl.float32).to(delta_ptr.dtype.element_ty), mask=mask_d)
        return

    p_x = x_ptr + i_n * stride_x_n + offs_d
    p_conv = (
        conv_state_ptr
        + state_idx * stride_conv_slot
        + (state_offset + offs_d) * stride_conv_d
    )

    cur = tl.load(p_x, mask=mask_d, other=0.0)
    prev = tl.load(p_conv, mask=mask_d, other=0.0).to(cur.dtype)
    tl.store(p_delta, prev - cur, mask=mask_d)
    tl.store(p_conv, cur.to(conv_state_ptr.dtype.element_ty), mask=mask_d)


def rwkv7_token_shift_decode(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    state_indices: torch.Tensor,
    state_offset: int,
) -> torch.Tensor:
    """In-place decode token shift reading/updating ``conv_state[slot, offset:offset+D, 0]``.

    CUDA-Graph safe: rows with ``state_indices[i] < 0`` output zeros without
    touching ``conv_state``.
    """
    assert x.ndim == 2
    N, D = x.shape
    delta = torch.empty_like(x)
    if N == 0:
        return delta
    BD = 256
    grid = (N, triton.cdiv(D, BD))
    _rwkv7_token_shift_decode_kernel[grid](
        x,
        delta,
        conv_state,
        state_indices,
        x.stride(0),
        delta.stride(0),
        conv_state.stride(0),
        conv_state.stride(1),
        state_offset,
        D=D,
        BD=BD,
        num_warps=4,
    )
    return delta


@triton.jit
def _rwkv7_token_shift_varlen_kernel(
    x_ptr,
    delta_ptr,
    conv_state_ptr,
    state_indices_ptr,
    query_start_loc_ptr,
    seq_idx_ptr,
    has_initial_state_ptr,
    stride_x_t,
    stride_delta_t,
    stride_conv_slot,
    stride_conv_d,
    state_offset,
    D: tl.constexpr,
    BD: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_d = tl.program_id(1).to(tl.int64)
    offs_d = i_d * BD + tl.arange(0, BD)
    mask_d = offs_d < D

    i_n = tl.load(seq_idx_ptr + i_t).to(tl.int64)
    bos = tl.load(query_start_loc_ptr + i_n).to(tl.int64)

    p_x = x_ptr + i_t * stride_x_t + offs_d
    cur = tl.load(p_x, mask=mask_d, other=0.0)

    if i_t == bos:
        state_idx = tl.load(state_indices_ptr + i_n).to(tl.int64)
        has_init = tl.load(has_initial_state_ptr + i_n).to(tl.int1)
        if (state_idx >= 0) & has_init:
            p_conv = (
                conv_state_ptr
                + state_idx * stride_conv_slot
                + (state_offset + offs_d) * stride_conv_d
            )
            prev = tl.load(p_conv, mask=mask_d, other=0.0).to(cur.dtype)
        else:
            prev = tl.zeros([BD], dtype=tl.float32).to(cur.dtype)
    else:
        p_prev = x_ptr + (i_t - 1) * stride_x_t + offs_d
        prev = tl.load(p_prev, mask=mask_d, other=0.0)

    p_delta = delta_ptr + i_t * stride_delta_t + offs_d
    tl.store(p_delta, prev - cur, mask=mask_d)


@triton.jit
def _rwkv7_update_conv_state_varlen_kernel(
    x_ptr,
    conv_state_ptr,
    state_indices_ptr,
    query_start_loc_ptr,
    stride_x_t,
    stride_conv_slot,
    stride_conv_d,
    state_offset,
    D: tl.constexpr,
    BD: tl.constexpr,
):
    i_n = tl.program_id(0).to(tl.int64)
    i_d = tl.program_id(1).to(tl.int64)
    offs_d = i_d * BD + tl.arange(0, BD)
    mask_d = offs_d < D

    state_idx = tl.load(state_indices_ptr + i_n).to(tl.int64)
    bos = tl.load(query_start_loc_ptr + i_n).to(tl.int64)
    eos = tl.load(query_start_loc_ptr + i_n + 1).to(tl.int64)
    if (state_idx < 0) | (eos <= bos):
        return

    p_last = x_ptr + (eos - 1) * stride_x_t + offs_d
    val = tl.load(p_last, mask=mask_d, other=0.0)
    p_conv = (
        conv_state_ptr
        + state_idx * stride_conv_slot
        + (state_offset + offs_d) * stride_conv_d
    )
    tl.store(p_conv, val.to(conv_state_ptr.dtype.element_ty), mask=mask_d)


def rwkv7_token_shift_varlen(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_idx: torch.Tensor,
    has_initial_state: torch.Tensor,
    state_offset: int,
) -> torch.Tensor:
    """Packed varlen extend token shift with race-free conv_state update.

    Reads initial state from ``conv_state[slot, offset:offset+D, 0]`` for
    sequences with ``has_initial_state[i] == True``, computes ``delta = prev - x``
    in parallel across all tokens, and then writes each sequence's last token
    into ``conv_state[slot, offset:offset+D, 0]``.
    """
    assert x.ndim == 2
    T, D = x.shape
    N = state_indices.shape[0]
    delta = torch.empty_like(x)
    if T == 0 or N == 0:
        return delta
    BD = 256
    seq_idx_flat = seq_idx.reshape(-1)
    _rwkv7_token_shift_varlen_kernel[(T, triton.cdiv(D, BD))](
        x,
        delta,
        conv_state,
        state_indices,
        query_start_loc,
        seq_idx_flat,
        has_initial_state,
        x.stride(0),
        delta.stride(0),
        conv_state.stride(0),
        conv_state.stride(1),
        state_offset,
        D=D,
        BD=BD,
        num_warps=4,
    )
    _rwkv7_update_conv_state_varlen_kernel[(N, triton.cdiv(D, BD))](
        x,
        conv_state,
        state_indices,
        query_start_loc,
        x.stride(0),
        conv_state.stride(0),
        conv_state.stride(1),
        state_offset,
        D=D,
        BD=BD,
        num_warps=4,
    )
    return delta


# ---------------------------------------------------------------------------
# Fused RWKV-7 elementwise ops
# ---------------------------------------------------------------------------


@triton.jit
def _rwkv7_addcmul_6_kernel(
    x_ptr,
    delta_ptr,
    xr_w_ptr,
    xw_w_ptr,
    xk_w_ptr,
    xv_w_ptr,
    xa_w_ptr,
    xg_w_ptr,
    out_r_ptr,
    out_w_ptr,
    out_k_ptr,
    out_v_ptr,
    out_a_ptr,
    out_g_ptr,
    stride_t,
    D: tl.constexpr,
    BD: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_d = tl.program_id(1).to(tl.int64)
    offs_d = i_d * BD + tl.arange(0, BD)
    mask = offs_d < D
    off = i_t * stride_t + offs_d

    x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
    d = tl.load(delta_ptr + off, mask=mask, other=0.0).to(tl.float32)

    wr = tl.load(xr_w_ptr + offs_d, mask=mask, other=0.0).to(tl.float32)
    ww = tl.load(xw_w_ptr + offs_d, mask=mask, other=0.0).to(tl.float32)
    wk = tl.load(xk_w_ptr + offs_d, mask=mask, other=0.0).to(tl.float32)
    wv = tl.load(xv_w_ptr + offs_d, mask=mask, other=0.0).to(tl.float32)
    wa = tl.load(xa_w_ptr + offs_d, mask=mask, other=0.0).to(tl.float32)
    wg = tl.load(xg_w_ptr + offs_d, mask=mask, other=0.0).to(tl.float32)

    out_dtype = out_r_ptr.dtype.element_ty
    tl.store(out_r_ptr + off, tl.fma(d, wr, x).to(out_dtype), mask=mask)
    tl.store(out_w_ptr + off, tl.fma(d, ww, x).to(out_dtype), mask=mask)
    tl.store(out_k_ptr + off, tl.fma(d, wk, x).to(out_dtype), mask=mask)
    tl.store(out_v_ptr + off, tl.fma(d, wv, x).to(out_dtype), mask=mask)
    tl.store(out_a_ptr + off, tl.fma(d, wa, x).to(out_dtype), mask=mask)
    tl.store(out_g_ptr + off, tl.fma(d, wg, x).to(out_dtype), mask=mask)


def rwkv7_addcmul_6(
    x: torch.Tensor,
    delta: torch.Tensor,
    x_r: torch.Tensor,
    x_w: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    x_a: torch.Tensor,
    x_g: torch.Tensor,
) -> Tuple[torch.Tensor, ...]:
    """Fused ``x + delta * x_*`` producing ``(xr, xw, xk, xv, xa, xg)``."""
    T, D = x.shape
    xr = torch.empty_like(x)
    xw = torch.empty_like(x)
    xk = torch.empty_like(x)
    xv = torch.empty_like(x)
    xa = torch.empty_like(x)
    xg = torch.empty_like(x)
    if T == 0:
        return xr, xw, xk, xv, xa, xg
    BD = 256
    _rwkv7_addcmul_6_kernel[(T, triton.cdiv(D, BD))](
        x,
        delta,
        x_r,
        x_w,
        x_k,
        x_v,
        x_a,
        x_g,
        xr,
        xw,
        xk,
        xv,
        xa,
        xg,
        x.stride(0),
        D=D,
        BD=BD,
        num_warps=4,
    )
    return xr, xw, xk, xv, xa, xg


@triton.jit
def _rwkv7_k_update_kernel(
    k_ptr,
    a_ptr,
    ka_ptr,
    out_ptr,
    stride_t,
    D: tl.constexpr,
    BD: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_d = tl.program_id(1).to(tl.int64)
    offs_d = i_d * BD + tl.arange(0, BD)
    mask = offs_d < D
    off = i_t * stride_t + offs_d

    k = tl.load(k_ptr + off, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(a_ptr + off, mask=mask, other=0.0).to(tl.float32)
    ka = tl.load(ka_ptr + offs_d, mask=mask, other=0.0).to(tl.float32)

    out = tl.fma(k * (a - 1.0), ka, k)
    tl.store(out_ptr + off, out.to(out_ptr.dtype.element_ty), mask=mask)


def rwkv7_k_update(
    k: torch.Tensor,
    a: torch.Tensor,
    k_a: torch.Tensor,
) -> torch.Tensor:
    """Fused ``k * (1 + (a - 1) * k_a)`` in fp32 FMA."""
    T, D = k.shape
    out = torch.empty_like(k)
    if T == 0:
        return out
    BD = 256
    _rwkv7_k_update_kernel[(T, triton.cdiv(D, BD))](
        k,
        a,
        k_a,
        out,
        k.stride(0),
        D=D,
        BD=BD,
        num_warps=4,
    )
    return out


@triton.jit
def _rwkv7_gate_output_correction_kernel(
    o_ptr,
    r_ptr,
    k_ptr,
    rk_ptr,
    v_ptr,
    g_ptr,
    out_ptr,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BT: tl.constexpr,
):
    i_t_blk = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)

    offs_t = i_t_blk * BT + tl.arange(0, BT)
    mask_t = offs_t < T

    offs_k = tl.arange(0, BK)
    mask_k = offs_k < K
    mask_tk = mask_t[:, None] & mask_k[None, :]

    offs_v = tl.arange(0, BV)
    mask_v = offs_v < V
    mask_tv = mask_t[:, None] & mask_v[None, :]

    rk = tl.load(rk_ptr + i_h * K + offs_k, mask=mask_k, other=0.0).to(tl.float32)

    base_rk = offs_t[:, None] * (H * K) + i_h * K + offs_k[None, :]
    r = tl.load(r_ptr + base_rk, mask=mask_tk, other=0.0).to(tl.float32)
    k = tl.load(k_ptr + base_rk, mask=mask_tk, other=0.0).to(tl.float32)
    corr_scalar = tl.sum(r * k * rk[None, :], axis=1)[:, None]

    base_v = offs_t[:, None] * (H * V) + i_h * V + offs_v[None, :]
    v = tl.load(v_ptr + base_v, mask=mask_tv, other=0.0).to(tl.float32)
    o = tl.load(o_ptr + base_v, mask=mask_tv, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + base_v, mask=mask_tv, other=0.0).to(tl.float32)

    out = (o + corr_scalar * v) * g
    tl.store(out_ptr + base_v, out.to(out_ptr.dtype.element_ty), mask=mask_tv)


def rwkv7_gate_output_correction(
    o: torch.Tensor,
    r: torch.Tensor,
    k: torch.Tensor,
    r_k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
) -> torch.Tensor:
    """Fused ``(o + ((r * k * r_k).sum(-1, keepdim=True) * v)) * g``.

    Shapes:
      o, g: ``[T, H * V]``
      r, k: ``[T, H, K]``
      r_k:  ``[H, K]``
      v:    ``[T, H, V]``
    """
    T, H, K = r.shape
    V = v.shape[-1]
    out = torch.empty_like(o)
    if T == 0:
        return out
    BK = triton.next_power_of_2(K)
    BV = triton.next_power_of_2(V)
    BT = 4 if T >= 4 else 1
    grid = (triton.cdiv(T, BT), H)
    _rwkv7_gate_output_correction_kernel[grid](
        o,
        r,
        k,
        r_k,
        v,
        g,
        out,
        T,
        H=H,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        BT=BT,
        num_warps=4,
    )
    return out


@triton.jit
def _rwkv7_sqrelu_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.maximum(x, 0.0)
    tl.store(out_ptr + offs, (r * r).to(out_ptr.dtype.element_ty), mask=mask)


def rwkv7_sqrelu(x: torch.Tensor) -> torch.Tensor:
    """Fused squared ReLU in fp32: ``relu(x.float())^2``."""
    out = torch.empty_like(x)
    numel = x.numel()
    if numel == 0:
        return out
    BLOCK = 1024
    _rwkv7_sqrelu_kernel[(triton.cdiv(numel, BLOCK),)](
        x, out, numel, BLOCK=BLOCK, num_warps=4
    )
    return out


# ---------------------------------------------------------------------------
# In-place Fused Recurrent WKV Kernels (Decode + Short Varlen Extend)
# ---------------------------------------------------------------------------


@triton.jit
def _fused_recurrent_rwkv7_decode_kernel(
    r_ptr,
    w_ptr,
    k_ptr,
    v_ptr,
    kk_ptr,
    a_ptr,
    o_ptr,
    ssm_states_ptr,
    state_indices_ptr,
    stride_state_slot,
    scale,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    NV = tl.cdiv(V, BV)
    i_v = pid % NV
    i_nh = pid // NV
    i_n = i_nh // H
    i_h = i_nh % H

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    p_o = o_ptr + (i_n * H + i_h) * V + o_v
    state_idx = tl.load(state_indices_ptr + i_n).to(tl.int64)
    if state_idx < 0:
        tl.store(p_o, tl.zeros([BV], dtype=tl.float32).to(o_ptr.dtype.element_ty), mask=mask_v)
        return

    p_h = (
        ssm_states_ptr
        + state_idx * stride_state_slot
        + i_h * (K * V)
        + o_k[:, None] * V
        + o_v[None, :]
    )
    b_h = tl.load(p_h, mask=mask_h, other=0.0).to(tl.float32)

    base_k = (i_n * H + i_h) * K + o_k
    base_v = (i_n * H + i_h) * V + o_v
    b_r = tl.load(r_ptr + base_k, mask=mask_k, other=0.0).to(tl.float32) * scale
    b_w = tl.load(w_ptr + base_k, mask=mask_k, other=0.0).to(tl.float32)
    b_k = tl.load(k_ptr + base_k, mask=mask_k, other=0.0).to(tl.float32)
    b_v = tl.load(v_ptr + base_v, mask=mask_v, other=0.0).to(tl.float32)
    b_kk = tl.load(kk_ptr + base_k, mask=mask_k, other=0.0).to(tl.float32)
    b_a = tl.load(a_ptr + base_k, mask=mask_k, other=0.0).to(tl.float32)

    b_act_a = -b_kk
    b_b = b_kk * b_a
    b_sa = tl.sum(b_act_a[:, None] * b_h, axis=0)
    b_h = exp(b_w)[:, None] * b_h + b_b[:, None] * b_sa[None, :]
    b_h += b_k[:, None] * b_v[None, :]
    b_o = tl.sum(b_h * b_r[:, None], axis=0)

    tl.store(p_o, b_o.to(o_ptr.dtype.element_ty), mask=mask_v)
    tl.store(p_h, b_h.to(ssm_states_ptr.dtype.element_ty), mask=mask_h)


def fused_recurrent_rwkv7_decode(
    r: torch.Tensor,
    w: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kk: torch.Tensor,
    a: torch.Tensor,
    ssm_states: torch.Tensor,
    state_indices: torch.Tensor,
    scale: float = 1.0,
) -> torch.Tensor:
    """Single-token in-place RWKV-7 WKV decode kernel.

    Args:
        r, w, k, kk, a: ``[N, H, K]`` contiguous
        v: ``[N, H, V]`` contiguous
        ssm_states: ``[pool_size, H, K, V]`` (MambaPool temporal cache)
        state_indices: ``[N]`` slot indices (``< 0`` treated as padding)
    Returns:
        o: ``[N, H, V]``
    """
    N, H, K = r.shape
    V = v.shape[-1]
    o = torch.empty_like(v)
    if N == 0:
        return o
    BK = triton.next_power_of_2(K)
    BV = triton.next_power_of_2(V) if (N >= 16 and V <= 64) else min(triton.next_power_of_2(V), 32)
    grid = (triton.cdiv(V, BV) * N * H,)
    _fused_recurrent_rwkv7_decode_kernel[grid](
        r,
        w,
        k,
        v,
        kk,
        a,
        o,
        ssm_states,
        state_indices,
        ssm_states.stride(0),
        scale,
        H=H,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        num_warps=2,
    )
    return o


@triton.jit
def _fused_recurrent_rwkv7_varlen_kernel(
    r_ptr,
    w_ptr,
    k_ptr,
    v_ptr,
    kk_ptr,
    a_ptr,
    o_ptr,
    ssm_states_ptr,
    state_indices_ptr,
    query_start_loc_ptr,
    has_initial_state_ptr,
    stride_state_slot,
    scale,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    NV = tl.cdiv(V, BV)
    i_v = pid % NV
    i_nh = pid // NV
    i_n = i_nh // H
    i_h = i_nh % H

    bos = tl.load(query_start_loc_ptr + i_n).to(tl.int64)
    eos = tl.load(query_start_loc_ptr + i_n + 1).to(tl.int64)
    T = eos - bos
    if T <= 0:
        return

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    state_idx = tl.load(state_indices_ptr + i_n).to(tl.int64)
    has_init = tl.load(has_initial_state_ptr + i_n).to(tl.int1)

    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if (state_idx >= 0) & has_init:
        p_h0 = (
            ssm_states_ptr
            + state_idx * stride_state_slot
            + i_h * (K * V)
            + o_k[:, None] * V
            + o_v[None, :]
        )
        b_h = tl.load(p_h0, mask=mask_h, other=0.0).to(tl.float32)

    p_r = r_ptr + (bos * H + i_h) * K + o_k
    p_w = w_ptr + (bos * H + i_h) * K + o_k
    p_k = k_ptr + (bos * H + i_h) * K + o_k
    p_v = v_ptr + (bos * H + i_h) * V + o_v
    p_kk = kk_ptr + (bos * H + i_h) * K + o_k
    p_a = a_ptr + (bos * H + i_h) * K + o_k
    p_o = o_ptr + (bos * H + i_h) * V + o_v

    for _ in range(0, T):
        b_r = tl.load(p_r, mask=mask_k, other=0.0).to(tl.float32) * scale
        b_w = tl.load(p_w, mask=mask_k, other=0.0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0.0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0.0).to(tl.float32)
        b_kk = tl.load(p_kk, mask=mask_k, other=0.0).to(tl.float32)
        b_a = tl.load(p_a, mask=mask_k, other=0.0).to(tl.float32)

        b_act_a = -b_kk
        b_b = b_kk * b_a
        b_sa = tl.sum(b_act_a[:, None] * b_h, axis=0)
        b_h = exp(b_w)[:, None] * b_h + b_b[:, None] * b_sa[None, :]
        b_h += b_k[:, None] * b_v[None, :]
        b_o = tl.sum(b_h * b_r[:, None], axis=0)

        tl.store(p_o, b_o.to(o_ptr.dtype.element_ty), mask=mask_v)

        p_r += H * K
        p_w += H * K
        p_k += H * K
        p_v += H * V
        p_kk += H * K
        p_a += H * K
        p_o += H * V

    if state_idx >= 0:
        p_ht = (
            ssm_states_ptr
            + state_idx * stride_state_slot
            + i_h * (K * V)
            + o_k[:, None] * V
            + o_v[None, :]
        )
        tl.store(p_ht, b_h.to(ssm_states_ptr.dtype.element_ty), mask=mask_h)


def fused_recurrent_rwkv7_varlen(
    r: torch.Tensor,
    w: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kk: torch.Tensor,
    a: torch.Tensor,
    ssm_states: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    has_initial_state: torch.Tensor,
    scale: float = 1.0,
) -> torch.Tensor:
    """Packed varlen recurrent RWKV-7 WKV kernel (fast for short extend sequences).

    Args:
        r, w, k, kk, a: ``[T_total, H, K]`` contiguous
        v: ``[T_total, H, V]`` contiguous
        ssm_states: ``[pool_size, H, K, V]``
        state_indices: ``[N]``
        query_start_loc: ``[N + 1]``
        has_initial_state: ``[N]`` bool
    Returns:
        o: ``[T_total, H, V]``
    """
    T_total, H, K = r.shape
    V = v.shape[-1]
    N = state_indices.shape[0]
    o = torch.empty_like(v)
    if T_total == 0 or N == 0:
        return o
    BK = triton.next_power_of_2(K)
    BV = min(triton.next_power_of_2(V), 32)
    grid = (triton.cdiv(V, BV) * N * H,)
    _fused_recurrent_rwkv7_varlen_kernel[grid](
        r,
        w,
        k,
        v,
        kk,
        a,
        o,
        ssm_states,
        state_indices,
        query_start_loc,
        has_initial_state,
        ssm_states.stride(0),
        scale,
        H=H,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        num_warps=4,
    )
    return o


# ---------------------------------------------------------------------------
# TensorCore Chunked DPLR WKV Kernels (Varlen Prefill / Extend + Radix Track)
# ---------------------------------------------------------------------------


@triton.jit
def _chunk_rwkv7_fwd_cumsum_kernel(
    s_ptr,
    oi_ptr,
    oe_ptr,
    scale,
    cu_seqlens,
    chunk_indices,
    H: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
):
    pid0 = tl.program_id(0).to(tl.int64)
    NS = tl.cdiv(S, BS)
    i_s = pid0 % NS
    i_tg = pid0 // NS
    i_h = tl.program_id(1).to(tl.int64)

    i_n = tl.load(chunk_indices + i_tg * 2).to(tl.int64)
    i_t = tl.load(chunk_indices + i_tg * 2 + 1).to(tl.int64)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    T = eos - bos

    o_i = tl.arange(0, BT)
    m_i = tl.where(o_i[:, None] >= o_i[None, :], 1.0, 0.0).to(tl.float32)
    m_e = tl.where(o_i[:, None] > o_i[None, :], 1.0, 0.0).to(tl.float32)

    o_t = i_t * BT + o_i
    o_s = i_s * BS + tl.arange(0, BS)
    m_s = (o_t[:, None] < T) & (o_s[None, :] < S)

    base = (bos * H + i_h) * S + o_t[:, None] * (H * S) + o_s[None, :]
    b_s = tl.load(s_ptr + base, mask=m_s, other=0.0).to(tl.float32)
    b_oi = tl.dot(m_i, b_s) * scale
    b_oe = tl.dot(m_e, b_s) * scale

    tl.store(oi_ptr + base, b_oi.to(oi_ptr.dtype.element_ty), mask=m_s)
    tl.store(oe_ptr + base, b_oe.to(oe_ptr.dtype.element_ty), mask=m_s)


@triton.jit
def _chunk_dplr_fwd_intra_tensorcore_kernel(
    q_ptr,
    k_ptr,
    a_ptr,
    b_ptr,
    gi_ptr,
    ge_ptr,
    qg_ptr,
    kg_ptr,
    ag_ptr,
    bg_ptr,
    Aqk_ptr,
    Aqb_ptr,
    Aab_ptr,
    Aak_ptr,
    cu_seqlens,
    chunk_indices,
    scale: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
):
    i_tg = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)

    i_n = tl.load(chunk_indices + i_tg * 2).to(tl.int64)
    i_t = tl.load(chunk_indices + i_tg * 2 + 1).to(tl.int64)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    T_len = eos - bos
    if i_t * BT >= T_len:
        return

    offset_base = (bos * H + i_h) * K
    o_t = i_t * BT + tl.arange(0, BT)
    o_b = tl.arange(0, BK)
    m_t = o_t < T_len
    m_k = o_b < K
    m_kb = m_t[:, None] & m_k[None, :]

    offs_kb = offset_base + o_t[:, None] * (H * K) + o_b[None, :]
    b_q = tl.load(q_ptr + offs_kb, mask=m_kb, other=0.0)
    b_k = tl.load(k_ptr + offs_kb, mask=m_kb, other=0.0)
    b_a = tl.load(a_ptr + offs_kb, mask=m_kb, other=0.0)
    b_b = tl.load(b_ptr + offs_kb, mask=m_kb, other=0.0)
    b_gi_val = tl.load(gi_ptr + offs_kb, mask=m_kb, other=0.0).to(tl.float32)
    b_ge_val = tl.load(ge_ptr + offs_kb, mask=m_kb, other=0.0).to(tl.float32)

    valid_len = min(T_len - i_t * BT, BT)
    mid_idx = valid_len // 2
    b_offset = tl.load(
        gi_ptr + offset_base + (i_t * BT + mid_idx) * (H * K) + o_b,
        mask=m_k,
        other=0.0,
    ).to(tl.float32)

    b_gi_val = b_gi_val - b_offset[None, :]
    b_ge_val = b_ge_val - b_offset[None, :]

    exp_gi = exp2(b_gi_val)
    inv_exp_gi = exp2(-b_gi_val)
    exp_ge = exp2(b_ge_val)

    b_q_f = (b_q * scale).to(tl.float32)
    q_ops = b_q_f * exp_gi
    k_ops = b_k.to(tl.float32) * inv_exp_gi
    b_ops = b_b.to(tl.float32) * inv_exp_gi
    a_ops = b_a.to(tl.float32) * exp_ge

    last_idx = min((i_t + 1) * BT, T_len) - 1
    b_g_last = tl.load(
        gi_ptr + offset_base + last_idx * (H * K) + o_b, mask=m_k, other=0.0
    ).to(tl.float32)

    exp_offset = exp2(b_offset)
    exp_g_centered = exp2(b_g_last - b_offset)

    tl.store(qg_ptr + offs_kb, (q_ops * exp_offset[None, :]).to(qg_ptr.dtype.element_ty), mask=m_kb)
    tl.store(ag_ptr + offs_kb, (a_ops * exp_offset[None, :]).to(ag_ptr.dtype.element_ty), mask=m_kb)
    tl.store(kg_ptr + offs_kb, (k_ops * exp_g_centered[None, :]).to(kg_ptr.dtype.element_ty), mask=m_kb)
    tl.store(bg_ptr + offs_kb, (b_ops * exp_g_centered[None, :]).to(bg_ptr.dtype.element_ty), mask=m_kb)

    k_ops_t = tl.trans(k_ops)
    b_ops_t = tl.trans(b_ops)

    b_A_qk = tl.dot(q_ops, k_ops_t)
    b_A_qb = tl.dot(q_ops, b_ops_t)
    b_A_ak = tl.dot(a_ops, k_ops_t)
    b_A_ab = tl.dot(a_ops, b_ops_t)

    offs_mn = tl.arange(0, BT)
    mask_inclusive = offs_mn[:, None] >= offs_mn[None, :]
    mask_strict = offs_mn[:, None] > offs_mn[None, :]

    b_A_qk = tl.where(mask_inclusive, b_A_qk, 0.0)
    b_A_qb = tl.where(mask_inclusive, b_A_qb, 0.0)
    b_A_ak = tl.where(mask_strict, b_A_ak, 0.0)
    b_A_ab = tl.where(mask_strict, b_A_ab, 0.0)

    offs_A = (bos * H + i_h) * BT + o_t[:, None] * (H * BT) + offs_mn[None, :]
    m_AO = m_t[:, None] & (offs_mn[None, :] < BT)
    tl.store(Aqk_ptr + offs_A, b_A_qk.to(Aqk_ptr.dtype.element_ty), mask=m_AO)
    tl.store(Aqb_ptr + offs_A, b_A_qb.to(Aqb_ptr.dtype.element_ty), mask=m_AO)
    tl.store(Aak_ptr + offs_A, b_A_ak.to(Aak_ptr.dtype.element_ty), mask=m_AO)
    tl.store(Aab_ptr + offs_A, b_A_ab.to(Aab_ptr.dtype.element_ty), mask=m_AO)


@triton.jit
def _inv_diag16(b_L):
    o_i = tl.arange(0, 16)
    b_I = (o_i[:, None] == o_i[None, :]).to(tl.float16)
    b_L2 = tl.dot(b_L, b_L).to(tl.float16)
    b_L4 = tl.dot(b_L2, b_L2).to(tl.float16)
    b_L8 = tl.dot(b_L4, b_L4).to(tl.float16)
    b_T = tl.dot(b_I + b_L, b_I + b_L2)
    b_T = tl.dot(b_T.to(tl.float16), b_I + b_L4)
    b_T = tl.dot(b_T.to(tl.float16), b_I + b_L8)
    return b_T


@triton.jit
def _prepare_wy_repr_fwd_safe_kernel(
    A_ab,
    A_ab_inv,
    cu_seqlens,
    chunk_indices,
    H: tl.constexpr,
    BT: tl.constexpr,
):
    i_tg = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)

    i_n = tl.load(chunk_indices + i_tg * 2).to(tl.int64)
    i_t = tl.load(chunk_indices + i_tg * 2 + 1).to(tl.int64)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    T = eos - bos

    NB: tl.constexpr = 16
    NS: tl.constexpr = BT // NB
    o_i = tl.arange(0, NB)
    o_c1 = NB + o_i
    m_lo = o_i[:, None] > o_i[None, :]
    b_zero = tl.zeros([NB, NB], dtype=tl.float32)

    r_0 = i_t * BT + o_i
    m_r0 = r_0 < T
    o_A0 = A_ab + (bos * H + i_h) * BT + r_0[:, None] * (H * BT)
    o_I0 = A_ab_inv + (bos * H + i_h) * BT + r_0[:, None] * (H * BT)
    b_L00 = tl.where(m_lo, tl.load(o_A0 + o_i[None, :], mask=m_r0[:, None], other=0.0), 0.0).to(tl.float16)
    b_T00 = _inv_diag16(b_L00)
    tl.store(o_I0 + o_i[None, :], b_T00, mask=m_r0[:, None])
    if NS >= 2:
        r_1 = i_t * BT + NB + o_i
        m_r1 = r_1 < T
        o_A1 = A_ab + (bos * H + i_h) * BT + r_1[:, None] * (H * BT)
        o_I1 = A_ab_inv + (bos * H + i_h) * BT + r_1[:, None] * (H * BT)
        b_L11 = tl.where(m_lo, tl.load(o_A1 + o_c1[None, :], mask=m_r1[:, None], other=0.0), 0.0).to(tl.float16)
        b_L10 = tl.load(o_A1 + o_i[None, :], mask=m_r1[:, None], other=0.0).to(tl.float16)
        b_T11 = _inv_diag16(b_L11)
        b_T10 = tl.dot(b_T11.to(tl.float16), tl.dot(b_L10, b_T00.to(tl.float16)).to(tl.float16))
        tl.store(o_I1 + o_i[None, :], b_T10, mask=m_r1[:, None])
        tl.store(o_I1 + o_c1[None, :], b_T11, mask=m_r1[:, None])
        tl.store(o_I0 + o_c1[None, :], b_zero, mask=m_r0[:, None])
        if NS == 4:
            o_c2 = 2 * NB + o_i
            o_c3 = 3 * NB + o_i
            r_2 = i_t * BT + 2 * NB + o_i
            r_3 = i_t * BT + 3 * NB + o_i
            m_r2 = r_2 < T
            m_r3 = r_3 < T
            o_A2 = A_ab + (bos * H + i_h) * BT + r_2[:, None] * (H * BT)
            o_A3 = A_ab + (bos * H + i_h) * BT + r_3[:, None] * (H * BT)
            o_I2 = A_ab_inv + (bos * H + i_h) * BT + r_2[:, None] * (H * BT)
            o_I3 = A_ab_inv + (bos * H + i_h) * BT + r_3[:, None] * (H * BT)
            b_L22 = tl.where(m_lo, tl.load(o_A2 + o_c2[None, :], mask=m_r2[:, None], other=0.0), 0.0).to(tl.float16)
            b_L33 = tl.where(m_lo, tl.load(o_A3 + o_c3[None, :], mask=m_r3[:, None], other=0.0), 0.0).to(tl.float16)
            b_L20 = tl.load(o_A2 + o_i[None, :], mask=m_r2[:, None], other=0.0).to(tl.float16)
            b_L21 = tl.load(o_A2 + o_c1[None, :], mask=m_r2[:, None], other=0.0).to(tl.float16)
            b_L30 = tl.load(o_A3 + o_i[None, :], mask=m_r3[:, None], other=0.0).to(tl.float16)
            b_L31 = tl.load(o_A3 + o_c1[None, :], mask=m_r3[:, None], other=0.0).to(tl.float16)
            b_L32 = tl.load(o_A3 + o_c2[None, :], mask=m_r3[:, None], other=0.0).to(tl.float16)

            b_T22 = _inv_diag16(b_L22)
            b_T33 = _inv_diag16(b_L33)
            b_T32 = tl.dot(b_T33.to(tl.float16), tl.dot(b_L32, b_T22.to(tl.float16)).to(tl.float16))
            b_P1 = tl.dot(b_L20, b_T00.to(tl.float16)) + tl.dot(b_L21, b_T10.to(tl.float16))
            b_P2 = tl.dot(b_L30, b_T00.to(tl.float16)) + tl.dot(b_L31, b_T10.to(tl.float16))
            b_T20 = tl.dot(b_T22.to(tl.float16), b_P1.to(tl.float16))
            b_T21 = tl.dot(b_T22.to(tl.float16), tl.dot(b_L21, b_T11.to(tl.float16)).to(tl.float16))
            b_T30 = tl.dot(b_T32.to(tl.float16), b_P1.to(tl.float16)) + tl.dot(b_T33.to(tl.float16), b_P2.to(tl.float16))
            b_T31 = (
                tl.dot(b_T32.to(tl.float16), tl.dot(b_L21, b_T11.to(tl.float16)).to(tl.float16))
                + tl.dot(b_T33.to(tl.float16), tl.dot(b_L31, b_T11.to(tl.float16)).to(tl.float16))
            )

            tl.store(o_I0 + o_c2[None, :], b_zero, mask=m_r0[:, None])
            tl.store(o_I0 + o_c3[None, :], b_zero, mask=m_r0[:, None])
            tl.store(o_I1 + o_c2[None, :], b_zero, mask=m_r1[:, None])
            tl.store(o_I1 + o_c3[None, :], b_zero, mask=m_r1[:, None])
            tl.store(o_I2 + o_i[None, :], b_T20, mask=m_r2[:, None])
            tl.store(o_I2 + o_c1[None, :], b_T21, mask=m_r2[:, None])
            tl.store(o_I2 + o_c2[None, :], b_T22, mask=m_r2[:, None])
            tl.store(o_I2 + o_c3[None, :], b_zero, mask=m_r2[:, None])
            tl.store(o_I3 + o_i[None, :], b_T30, mask=m_r3[:, None])
            tl.store(o_I3 + o_c1[None, :], b_T31, mask=m_r3[:, None])
            tl.store(o_I3 + o_c2[None, :], b_T32, mask=m_r3[:, None])
            tl.store(o_I3 + o_c3[None, :], b_T33, mask=m_r3[:, None])


@triton.jit
def _wu_fwd_kernel(
    w_ptr,
    u_ptr,
    ag_ptr,
    v_ptr,
    A_ab_inv,
    A_ak,
    cu_seqlens,
    chunk_indices,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    i_tg = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)

    i_n = tl.load(chunk_indices + i_tg * 2).to(tl.int64)
    i_t = tl.load(chunk_indices + i_tg * 2 + 1).to(tl.int64)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    T = eos - bos

    o_s = tl.arange(0, BT)
    o_t = i_t * BT + o_s
    m_t = o_t < T
    m_A = m_t[:, None] & (o_s[None, :] < BT)

    offs_A = (bos * H + i_h) * BT + o_t[:, None] * (H * BT) + o_s[None, :]
    b_Aab_inv = tl.load(A_ab_inv + offs_A, mask=m_A, other=0.0)
    b_Aak = tl.load(A_ak + offs_A, mask=m_A, other=0.0)
    b_Aab_inv = tl.where(o_s[:, None] >= o_s[None, :], b_Aab_inv, 0.0)
    b_Aak = tl.where(o_s[:, None] > o_s[None, :], b_Aak, 0.0)

    b_Aak = tl.dot(b_Aab_inv, b_Aak).to(v_ptr.dtype.element_ty, fp_downcast_rounding="rtne")
    b_Aab_inv = b_Aab_inv.to(ag_ptr.dtype.element_ty, fp_downcast_rounding="rtne")

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = m_t[:, None] & (o_k[None, :] < K)
        offs_k = (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
        b_ag = tl.load(ag_ptr + offs_k, mask=m_k, other=0.0)
        b_w = tl.dot(b_Aab_inv, b_ag)
        tl.store(w_ptr + offs_k, b_w.to(w_ptr.dtype.element_ty, fp_downcast_rounding="rtne"), mask=m_k)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = m_t[:, None] & (o_v[None, :] < V)
        offs_v = (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :]
        b_v = tl.load(v_ptr + offs_v, mask=m_v, other=0.0)
        b_u = tl.dot(b_Aak, b_v)
        tl.store(u_ptr + offs_v, b_u.to(u_ptr.dtype.element_ty, fp_downcast_rounding="rtne"), mask=m_v)


@triton.jit
def _chunk_dplr_fwd_h_inplace_kernel(
    kg_ptr,
    v_ptr,
    w_ptr,
    bg_ptr,
    u_ptr,
    v_new_ptr,
    gk_ptr,
    h_ptr,
    ssm_states_ptr,
    state_indices_ptr,
    has_initial_state_ptr,
    track_chunk_idx_ptr,
    h_track_buf_ptr,
    cu_seqlens,
    chunk_offsets,
    stride_state_slot,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    TRACK_SNAPSHOT: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    NV = tl.cdiv(V, BV)
    i_v = pid % NV
    i_nh = pid // NV
    i_n = i_nh // H
    i_h = i_nh % H

    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    T = eos - bos
    if T <= 0:
        return
    NT = tl.cdiv(T, BT)
    boh = tl.load(chunk_offsets + i_n).to(tl.int64)

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_h = (o_k[:, None] < K) & (o_v[None, :] < V)

    state_idx = tl.load(state_indices_ptr + i_n).to(tl.int64)
    has_init = tl.load(has_initial_state_ptr + i_n).to(tl.int1)

    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if (state_idx >= 0) & has_init:
        p_h0 = (
            ssm_states_ptr
            + state_idx * stride_state_slot
            + i_h * (K * V)
            + o_k[:, None] * V
            + o_v[None, :]
        )
        b_h = tl.load(p_h0, mask=m_h, other=0.0).to(tl.float32)

    track_idx = -1
    if TRACK_SNAPSHOT:
        track_idx = tl.load(track_chunk_idx_ptr + i_n).to(tl.int32)

    for i_t in range(NT):
        p_h = h_ptr + ((boh + i_t) * H + i_h) * (K * V) + o_k[:, None] * V + o_v[None, :]
        tl.store(p_h, b_h.to(h_ptr.dtype.element_ty), mask=m_h)

        if TRACK_SNAPSHOT:
            if i_t == track_idx:
                p_track = (
                    h_track_buf_ptr
                    + (i_n * H + i_h) * (K * V)
                    + o_k[:, None] * V
                    + o_v[None, :]
                )
                tl.store(p_track, b_h, mask=m_h)

        b_hc = tl.zeros([BK, BV], dtype=tl.float32)
        for i_c in range(tl.cdiv(min(BT, T - i_t * BT), BC)):
            o_c = i_t.to(tl.int64) * BT + i_c * BC + tl.arange(0, BC)
            m_c = o_c < T
            m_kc = (o_k[:, None] < K) & m_c[None, :]
            m_wc = m_c[:, None] & (o_k[None, :] < K)
            m_vc = m_c[:, None] & (o_v[None, :] < V)

            p_kg = kg_ptr + (bos * H + i_h) * K + o_k[:, None] + o_c[None, :] * (H * K)
            p_bg = bg_ptr + (bos * H + i_h) * K + o_k[:, None] + o_c[None, :] * (H * K)
            p_w = w_ptr + (bos * H + i_h) * K + o_c[:, None] * (H * K) + o_k[None, :]
            p_v = v_ptr + (bos * H + i_h) * V + o_c[:, None] * (H * V) + o_v[None, :]
            p_u = u_ptr + (bos * H + i_h) * V + o_c[:, None] * (H * V) + o_v[None, :]
            p_v_new = v_new_ptr + (bos * H + i_h) * V + o_c[:, None] * (H * V) + o_v[None, :]

            b_kg = tl.load(p_kg, mask=m_kc, other=0.0)
            b_v = tl.load(p_v, mask=m_vc, other=0.0)
            b_w = tl.load(p_w, mask=m_wc, other=0.0)
            b_bg = tl.load(p_bg, mask=m_kc, other=0.0)

            b_v2 = tl.dot(b_w, b_h.to(b_w.dtype)) + tl.load(p_u, mask=m_vc, other=0.0)
            b_hc = tl.dot(b_kg, b_v, b_hc)
            b_hc = tl.dot(b_bg.to(b_hc.dtype), b_v2, b_hc)
            tl.store(p_v_new, b_v2.to(v_new_ptr.dtype.element_ty), mask=m_vc)

        last_idx = min((i_t + 1) * BT, T) - 1
        b_g_last = tl.load(
            gk_ptr + (bos + last_idx) * (H * K) + i_h * K + o_k,
            mask=o_k < K,
            other=0.0,
        ).to(tl.float32)
        b_h *= exp2(b_g_last[:, None])
        b_h += b_hc

    if state_idx >= 0:
        p_ht = (
            ssm_states_ptr
            + state_idx * stride_state_slot
            + i_h * (K * V)
            + o_k[:, None] * V
            + o_v[None, :]
        )
        tl.store(p_ht, b_h.to(ssm_states_ptr.dtype.element_ty, fp_downcast_rounding="rtne"), mask=m_h)


@triton.jit
def _chunk_dplr_fwd_o_kernel(
    qg_ptr,
    v_ptr,
    v_new_ptr,
    A_qk_ptr,
    A_qb_ptr,
    h_ptr,
    o_ptr,
    cu_seqlens,
    chunk_indices,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    pid0 = tl.program_id(0).to(tl.int64)
    NV = tl.cdiv(V, BV)
    i_v = pid0 % NV
    i_tg = pid0 // NV
    i_h = tl.program_id(1).to(tl.int64)

    i_n = tl.load(chunk_indices + i_tg * 2).to(tl.int64)
    i_t = tl.load(chunk_indices + i_tg * 2 + 1).to(tl.int64)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    T = eos - bos

    o_t = i_t * BT + tl.arange(0, BT)
    o_v = i_v * BV + tl.arange(0, BV)
    m_t = o_t < T
    b_o = tl.zeros([BT, BV], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_qg = m_t[:, None] & (o_k[None, :] < K)
        m_h = (o_k[:, None] < K) & (o_v[None, :] < V)
        p_qg = qg_ptr + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
        p_h = h_ptr + (i_tg * H + i_h) * (K * V) + o_k[:, None] * V + o_v[None, :]
        b_qg = tl.load(p_qg, mask=m_qg, other=0.0)
        b_h = tl.load(p_h, mask=m_h, other=0.0)
        b_o = tl.dot(b_qg, b_h, b_o)

    o_A = tl.arange(0, BT)
    m_A = m_t[:, None] & (o_A[None, :] < BT)
    m_v = m_t[:, None] & (o_v[None, :] < V)
    offs_A = (bos * H + i_h) * BT + o_t[:, None] * (H * BT) + o_A[None, :]
    offs_v = (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :]

    m_s = o_A[:, None] >= o_A[None, :]
    b_Aqk = tl.where(m_s, tl.load(A_qk_ptr + offs_A, mask=m_A, other=0.0), 0.0)
    b_Aqb = tl.where(m_s, tl.load(A_qb_ptr + offs_A, mask=m_A, other=0.0), 0.0)
    b_v = tl.load(v_ptr + offs_v, mask=m_v, other=0.0)
    b_v_new = tl.load(v_new_ptr + offs_v, mask=m_v, other=0.0)

    b_o = b_o + tl.dot(b_Aqk.to(b_v.dtype), b_v) + tl.dot(b_Aqb.to(b_v_new.dtype), b_v_new)
    tl.store(o_ptr + offs_v, b_o.to(o_ptr.dtype.element_ty), mask=m_v)


def chunk_rwkv7_varlen(
    r: torch.Tensor,
    w: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kk: torch.Tensor,
    a: torch.Tensor,
    ssm_states: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    has_initial_state: torch.Tensor,
    chunk_size: int = 64,
    scale: float = 1.0,
    track_chunk_idx: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """TensorCore chunked RWKV-7 WKV forward with in-place MambaPool state I/O.

    Args:
        r, w, k, kk, a: ``[T_total, H, K]`` contiguous (bf16/fp16)
        v: ``[T_total, H, V]`` contiguous (bf16/fp16)
        ssm_states: ``[pool_size, H, K, V]`` (MambaPool temporal cache, fp32)
        state_indices: ``[N]`` slot indices
        query_start_loc: ``[N + 1]`` cumulative lengths
        has_initial_state: ``[N]`` bool mask
        chunk_size: chunk size (default 64, must be 16/32/64)
        scale: attention scale (1.0 for RWKV-7)
        track_chunk_idx: optional ``[N]`` int32 chunk index to snapshot in fp32
            for MambaRadixCache prefix caching (``-1`` means no snapshot).

    Returns:
        (o, h, h_track_buf):
          - ``o``: ``[T_total, H, V]``
          - ``h``: ``[1, NT, H, K, V]`` per-chunk states (in ``r.dtype``)
          - ``h_track_buf``: ``[N, H, K, V]`` fp32 snapshots if ``track_chunk_idx``
            is provided, else ``None``.
    """
    T_total, H, K = r.shape
    V = v.shape[-1]
    N = state_indices.shape[0]
    BT = chunk_size
    assert BT in (16, 32, 64), f"chunk_rwkv7_varlen supports chunk_size 16/32/64, got {BT}"

    if T_total == 0 or N == 0:
        empty_o = torch.empty_like(v)
        empty_h = r.new_empty(1, 0, H, K, V)
        return empty_o, empty_h, None

    cu_seqlens = query_start_loc
    chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)
    NT = len(chunk_indices)

    # 1. Cumsum of log-decay w (scaled by 1/ln2 for exp2)
    gi = torch.empty_like(w, dtype=torch.float32)
    ge = torch.empty_like(w, dtype=torch.float32)
    BS = min(triton.next_power_of_2(K), 64)
    _chunk_rwkv7_fwd_cumsum_kernel[(triton.cdiv(K, BS) * NT, H)](
        w,
        gi,
        ge,
        RCP_LN2,
        cu_seqlens,
        chunk_indices,
        H=H,
        S=K,
        BT=BT,
        BS=BS,
        num_warps=4,
    )

    # 2. Intra-chunk centered exp2 TensorCore projections & A matrices
    # RWKV-7 uses a_dplr = -kk, b_dplr = kk * a; w = -0.6065 * sigmoid(...) is always in [-0.61, 0),
    # safely within the [-5, 0) TensorCore safe-gate bound.
    a_dplr = -kk
    b_dplr = kk * a
    BK = max(triton.next_power_of_2(K), 16)
    Aqk = r.new_empty(T_total, H, BT, dtype=r.dtype)
    Aqb = r.new_empty(T_total, H, BT, dtype=r.dtype)
    Aab = r.new_empty(T_total, H, BT, dtype=torch.float32)
    Aak = r.new_empty(T_total, H, BT, dtype=torch.float32)
    qg = torch.empty_like(r)
    kg = torch.empty_like(k, dtype=r.dtype)
    ag = torch.empty_like(a_dplr, dtype=r.dtype)
    bg = torch.empty_like(b_dplr, dtype=r.dtype)

    _chunk_dplr_fwd_intra_tensorcore_kernel[(NT, H)](
        r,
        k,
        a_dplr,
        b_dplr,
        gi,
        ge,
        qg,
        kg,
        ag,
        bg,
        Aqk,
        Aqb,
        Aab,
        Aak,
        cu_seqlens,
        chunk_indices,
        scale=scale,
        H=H,
        K=K,
        BT=BT,
        BK=BK,
        num_warps=4,
    )

    # 3. WY representation: A_ab_inv = (I - A_ab)^-1, w_wy, u_wy
    A_ab_inv = torch.empty_like(Aab)
    _prepare_wy_repr_fwd_safe_kernel[(NT, H)](
        Aab,
        A_ab_inv,
        cu_seqlens,
        chunk_indices,
        H=H,
        BT=BT,
        num_warps=2,
    )
    w_wy = torch.empty_like(ag)
    u_wy = torch.empty_like(v)
    BK_wu = min(max(triton.next_power_of_2(K), 16), 64)
    BV_wu = min(max(triton.next_power_of_2(V), 16), 64)
    _wu_fwd_kernel[(NT, H)](
        w_wy,
        u_wy,
        ag,
        v,
        A_ab_inv,
        Aak,
        cu_seqlens,
        chunk_indices,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK_wu,
        BV=BV_wu,
        num_warps=4,
    )

    # 4. Inter-chunk recurrent state propagation (in-place on ssm_states)
    BV_h = min(max(triton.next_power_of_2(V), 16), 64)
    BC_h = min(BT, 64 if K <= 128 else 32)
    h = kg.new_empty(1, NT, H, K, V)
    v_new = torch.empty_like(u_wy)
    h_track_buf = (
        r.new_empty(N, H, K, V, dtype=torch.float32)
        if track_chunk_idx is not None
        else None
    )
    _chunk_dplr_fwd_h_inplace_kernel[(triton.cdiv(V, BV_h) * N * H,)](
        kg,
        v,
        w_wy,
        bg,
        u_wy,
        v_new,
        gi,
        h,
        ssm_states,
        state_indices,
        has_initial_state,
        track_chunk_idx if track_chunk_idx is not None else state_indices,
        h_track_buf if h_track_buf is not None else ssm_states,
        cu_seqlens,
        chunk_offsets,
        ssm_states.stride(0),
        H=H,
        K=K,
        V=V,
        BT=BT,
        BC=BC_h,
        BK=BK,
        BV=BV_h,
        TRACK_SNAPSHOT=track_chunk_idx is not None,
        num_warps=4,
    )

    # 5. Output projection per chunk
    o = torch.empty_like(v)
    BK_o = min(max(triton.next_power_of_2(K), 16), 64)
    BV_o = min(max(triton.next_power_of_2(V), 16), 64)
    _chunk_dplr_fwd_o_kernel[(triton.cdiv(V, BV_o) * NT, H)](
        qg,
        v,
        v_new,
        Aqk,
        Aqb,
        h,
        o,
        cu_seqlens,
        chunk_indices,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK_o,
        BV=BV_o,
        num_warps=4,
    )
    return o, h, h_track_buf


# ---------------------------------------------------------------------------
# High-performance lossless fused RWKV-7 kernels
# ---------------------------------------------------------------------------


@triton.jit
def _rwkv7_add_ln_token_shift_mix6_decode_kernel(
    res_ptr,
    prev_out_ptr,
    res_out_ptr,
    ln_w_ptr,
    ln_b_ptr,
    conv_state_ptr,
    state_indices_ptr,
    xr_w_ptr,
    xw_w_ptr,
    xk_w_ptr,
    xv_w_ptr,
    xa_w_ptr,
    xg_w_ptr,
    out_r_ptr,
    out_w_ptr,
    out_k_ptr,
    out_v_ptr,
    out_a_ptr,
    out_g_ptr,
    stride_n,
    stride_conv_slot,
    stride_conv_d,
    state_offset,
    eps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_PREV_OUT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    i_n = tl.program_id(0).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    row_off = i_n * stride_n + offs_d

    h = tl.load(res_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32)
    if HAS_PREV_OUT:
        p_out = tl.load(prev_out_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32)
        h = h + p_out
        tl.store(
            res_out_ptr + row_off,
            h.to(res_out_ptr.dtype.element_ty),
            mask=mask_d,
        )
        # Round residual to model dtype before LN to match unfused residual + ln1
        h = h.to(res_out_ptr.dtype.element_ty).to(tl.float32)

    mean = tl.sum(h, axis=0) / D
    diff = tl.where(mask_d, h - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / D
    rstd = tl.rsqrt(var + eps)

    ln_w = tl.load(ln_w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    x_norm = diff * rstd * ln_w
    if HAS_BIAS:
        ln_b = tl.load(ln_b_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        x_norm = x_norm + ln_b

    out_dtype = out_r_ptr.dtype.element_ty
    x_q = x_norm.to(out_dtype)
    x_f = x_q.to(tl.float32)

    state_idx = tl.load(state_indices_ptr + i_n).to(tl.int64)
    if state_idx >= 0:
        p_conv = (
            conv_state_ptr
            + state_idx * stride_conv_slot
            + (state_offset + offs_d) * stride_conv_d
        )
        prev = tl.load(p_conv, mask=mask_d, other=0.0).to(out_dtype).to(tl.float32)
        tl.store(p_conv, x_q.to(conv_state_ptr.dtype.element_ty), mask=mask_d)
        delta = (prev - x_f).to(out_dtype).to(tl.float32)
    else:
        delta = tl.zeros([BLOCK_D], dtype=tl.float32)

    wr = tl.load(xr_w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    ww = tl.load(xw_w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    wk = tl.load(xk_w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    wv = tl.load(xv_w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    wa = tl.load(xa_w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    wg = tl.load(xg_w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

    tl.store(out_r_ptr + row_off, tl.fma(delta, wr, x_f).to(out_dtype), mask=mask_d)
    tl.store(out_w_ptr + row_off, tl.fma(delta, ww, x_f).to(out_dtype), mask=mask_d)
    tl.store(out_k_ptr + row_off, tl.fma(delta, wk, x_f).to(out_dtype), mask=mask_d)
    tl.store(out_v_ptr + row_off, tl.fma(delta, wv, x_f).to(out_dtype), mask=mask_d)
    tl.store(out_a_ptr + row_off, tl.fma(delta, wa, x_f).to(out_dtype), mask=mask_d)
    tl.store(out_g_ptr + row_off, tl.fma(delta, wg, x_f).to(out_dtype), mask=mask_d)


def rwkv7_add_ln_token_shift_mix6_decode(
    residual: torch.Tensor,
    prev_out: Optional[torch.Tensor],
    ln_weight: torch.Tensor,
    ln_bias: Optional[torch.Tensor],
    eps: float,
    conv_state: torch.Tensor,
    state_indices: torch.Tensor,
    state_offset: int,
    x_r: torch.Tensor,
    x_w: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    x_a: torch.Tensor,
    x_g: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused ``(residual [+ prev_out]) -> LayerNorm -> decode token_shift -> 6x addcmul``.

    Returns ``(new_residual, xr, xw, xk, xv, xa, xg)``. CUDA-Graph safe.
    """
    N, D = residual.shape
    xr = torch.empty_like(residual)
    xw = torch.empty_like(residual)
    xk = torch.empty_like(residual)
    xv = torch.empty_like(residual)
    xa = torch.empty_like(residual)
    xg = torch.empty_like(residual)
    res_out = torch.empty_like(residual) if prev_out is not None else residual
    if N == 0:
        return res_out, xr, xw, xk, xv, xa, xg
    BLOCK_D = triton.next_power_of_2(D)
    _rwkv7_add_ln_token_shift_mix6_decode_kernel[(N,)](
        residual,
        prev_out if prev_out is not None else residual,
        res_out,
        ln_weight,
        ln_bias if ln_bias is not None else ln_weight,
        conv_state,
        state_indices,
        x_r,
        x_w,
        x_k,
        x_v,
        x_a,
        x_g,
        xr,
        xw,
        xk,
        xv,
        xa,
        xg,
        residual.stride(0),
        conv_state.stride(0),
        conv_state.stride(1),
        state_offset,
        eps,
        D=D,
        BLOCK_D=BLOCK_D,
        HAS_PREV_OUT=prev_out is not None,
        HAS_BIAS=ln_bias is not None,
        num_warps=8,
    )
    return res_out, xr, xw, xk, xv, xa, xg


@triton.jit
def _rwkv7_add_ln_token_shift_mix1_decode_kernel(
    res_ptr,
    attn_out_ptr,
    res_out_ptr,
    ln_w_ptr,
    ln_b_ptr,
    conv_state_ptr,
    state_indices_ptr,
    xk_w_ptr,
    out_ptr,
    stride_n,
    stride_conv_slot,
    stride_conv_d,
    state_offset,
    eps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    i_n = tl.program_id(0).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    row_off = i_n * stride_n + offs_d

    out_dtype = out_ptr.dtype.element_ty
    h = (
        tl.load(res_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32)
        + tl.load(attn_out_ptr + row_off, mask=mask_d, other=0.0).to(tl.float32)
    )
    h_q = h.to(out_dtype)
    tl.store(res_out_ptr + row_off, h_q, mask=mask_d)
    h_f = h_q.to(tl.float32)

    mean = tl.sum(h_f, axis=0) / D
    diff = tl.where(mask_d, h_f - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / D
    rstd = tl.rsqrt(var + eps)

    ln_w = tl.load(ln_w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    x_norm = diff * rstd * ln_w
    if HAS_BIAS:
        ln_b = tl.load(ln_b_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        x_norm = x_norm + ln_b

    x_q = x_norm.to(out_dtype)
    x_f = x_q.to(tl.float32)

    state_idx = tl.load(state_indices_ptr + i_n).to(tl.int64)
    if state_idx >= 0:
        p_conv = (
            conv_state_ptr
            + state_idx * stride_conv_slot
            + (state_offset + offs_d) * stride_conv_d
        )
        prev = tl.load(p_conv, mask=mask_d, other=0.0).to(out_dtype).to(tl.float32)
        tl.store(p_conv, x_q.to(conv_state_ptr.dtype.element_ty), mask=mask_d)
        delta = (prev - x_f).to(out_dtype).to(tl.float32)
    else:
        delta = tl.zeros([BLOCK_D], dtype=tl.float32)

    wk = tl.load(xk_w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    tl.store(out_ptr + row_off, tl.fma(delta, wk, x_f).to(out_dtype), mask=mask_d)


def rwkv7_add_ln_token_shift_mix1_decode(
    residual: torch.Tensor,
    attn_out: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: Optional[torch.Tensor],
    eps: float,
    conv_state: torch.Tensor,
    state_indices: torch.Tensor,
    state_offset: int,
    ffn_x_k: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused ``residual + attn_out -> LayerNorm -> FFN decode token_shift -> addcmul``.

    Returns ``(new_residual, x_shifted)``. CUDA-Graph safe.
    """
    N, D = residual.shape
    res_out = torch.empty_like(residual)
    x_shifted = torch.empty_like(residual)
    if N == 0:
        return res_out, x_shifted
    BLOCK_D = triton.next_power_of_2(D)
    _rwkv7_add_ln_token_shift_mix1_decode_kernel[(N,)](
        residual,
        attn_out,
        res_out,
        ln_weight,
        ln_bias if ln_bias is not None else ln_weight,
        conv_state,
        state_indices,
        ffn_x_k,
        x_shifted,
        residual.stride(0),
        conv_state.stride(0),
        conv_state.stride(1),
        state_offset,
        eps,
        D=D,
        BLOCK_D=BLOCK_D,
        HAS_BIAS=ln_bias is not None,
        num_warps=8,
    )
    return res_out, x_shifted


@triton.jit
def _rwkv7_fused_lora_down_4_kernel(
    xw_ptr,
    xa_ptr,
    xv_ptr,
    xg_ptr,
    W_ptr,
    out_ptr,
    N,
    D: tl.constexpr,
    R_W: tl.constexpr,
    R_A: tl.constexpr,
    R_V: tl.constexpr,
    R_G: tl.constexpr,
    R_TOT: tl.constexpr,
    HAS_V: tl.constexpr,
    BN: tl.constexpr,
    BD: tl.constexpr,
    BR: tl.constexpr,
):
    pid_r = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    bw = R_W // BR
    ba = R_A // BR
    bv = (R_V // BR) if HAS_V else 0
    if pid_r < bw:
        x_base = xw_ptr
        r_start = pid_r * BR
        act_kind = 1  # tanh
    elif pid_r < bw + ba:
        x_base = xa_ptr
        r_start = R_W + (pid_r - bw) * BR
        act_kind = 0  # none
    elif pid_r < bw + ba + bv:
        x_base = xv_ptr
        r_start = R_W + R_A + (pid_r - bw - ba) * BR
        act_kind = 0  # none
    else:
        x_base = xg_ptr
        r_start = R_W + R_A + (R_V if HAS_V else 0) + (pid_r - bw - ba - bv) * BR
        act_kind = 2  # sigmoid

    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_r = r_start + tl.arange(0, BR)
    mask_n = offs_n < N
    mask_r = offs_r < R_TOT

    acc = tl.zeros([BN, BR], dtype=tl.float32)
    for k0 in range(0, D, BD):
        offs_d = k0 + tl.arange(0, BD)
        mask_d = offs_d < D
        x = tl.load(
            x_base + offs_n[:, None] * D + offs_d[None, :],
            mask=mask_n[:, None] & mask_d[None, :],
            other=0.0,
        )
        w = tl.load(
            W_ptr + offs_r[:, None] * D + offs_d[None, :],
            mask=mask_r[:, None] & mask_d[None, :],
            other=0.0,
        )
        acc += tl.dot(x, tl.trans(w))

    if act_kind == 1:
        acc = 2.0 * tl.sigmoid(2.0 * acc) - 1.0
    elif act_kind == 2:
        acc = tl.sigmoid(acc)
    tl.store(
        out_ptr + offs_n[:, None] * R_TOT + offs_r[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=mask_n[:, None] & mask_r[None, :],
    )


@triton.jit
def _rwkv7_fused_lora_up_4_kernel(
    h_ptr,
    W_w_ptr,
    b_w_ptr,
    W_a_ptr,
    b_a_ptr,
    W_v_ptr,
    b_v_ptr,
    W_g_ptr,
    out_w_ptr,
    out_a_ptr,
    out_v_ptr,
    out_g_ptr,
    N,
    D_OUT: tl.constexpr,
    R_W: tl.constexpr,
    R_A: tl.constexpr,
    R_V: tl.constexpr,
    R_G: tl.constexpr,
    R_TOT: tl.constexpr,
    HAS_V: tl.constexpr,
    BN: tl.constexpr,
    BD: tl.constexpr,
    BR: tl.constexpr,
):
    seg = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    pid_n = tl.program_id(2).to(tl.int64)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_d = pid_d * BD + tl.arange(0, BD)
    mask_n = offs_n < N
    mask_d = offs_d < D_OUT

    if seg == 0:
        r_off = 0
        R = R_W
        W_p = W_w_ptr
        b = tl.load(b_w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        out_p = out_w_ptr
        post = 1  # -exp(-0.5) * sigmoid
    elif seg == 1:
        r_off = R_W
        R = R_A
        W_p = W_a_ptr
        b = tl.load(b_a_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        out_p = out_a_ptr
        post = 2  # sigmoid
    elif seg == 2 and HAS_V:
        r_off = R_W + R_A
        R = R_V
        W_p = W_v_ptr
        b = tl.load(b_v_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        out_p = out_v_ptr
        post = 2  # sigmoid
    else:
        r_off = R_W + R_A + (R_V if HAS_V else 0)
        R = R_G
        W_p = W_g_ptr
        b = tl.zeros([BD], dtype=tl.float32)
        out_p = out_g_ptr
        post = 0  # identity

    acc = tl.zeros([BN, BD], dtype=tl.float32)
    for r0 in range(0, R, BR):
        offs_r = r0 + tl.arange(0, BR)
        mask_r = offs_r < R
        h = tl.load(
            h_ptr + offs_n[:, None] * R_TOT + (r_off + offs_r)[None, :],
            mask=mask_n[:, None] & mask_r[None, :],
            other=0.0,
        )
        w = tl.load(
            W_p + offs_d[:, None] * R + offs_r[None, :],
            mask=mask_d[:, None] & mask_r[None, :],
            other=0.0,
        )
        acc += tl.dot(h, tl.trans(w))

    acc = acc + b[None, :]
    if post == 1:
        acc = -0.6065306597126334 * tl.sigmoid(acc)
    elif post == 2:
        acc = tl.sigmoid(acc)
    tl.store(
        out_p + offs_n[:, None] * D_OUT + offs_d[None, :],
        acc.to(out_p.dtype.element_ty),
        mask=mask_n[:, None] & mask_d[None, :],
    )


def rwkv7_fused_lora_4(
    xw: torch.Tensor,
    xa: torch.Tensor,
    xv: torch.Tensor,
    xg: torch.Tensor,
    w_down_packed: torch.Tensor,
    w_up: torch.Tensor,
    b_w: torch.Tensor,
    a_up: torch.Tensor,
    b_a: torch.Tensor,
    v_up: Optional[torch.Tensor],
    b_v: Optional[torch.Tensor],
    g_up: torch.Tensor,
    r_w: int,
    r_a: int,
    r_v: int,
    r_g: int,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Fused 4-branch RWKV-7 LoRA (down+act and up+bias+post-act) in 2 Triton kernels.

    Computes:
      - ``w = -exp(-0.5) * sigmoid(w_up(tanh(w_down(xw))) + b_w)``
      - ``a = sigmoid(a_up(a_down(xa)) + b_a)``
      - ``v_gate = sigmoid(v_up(v_down(xv)) + b_v)`` (if ``v_up is not None``)
      - ``g = g_up(sigmoid(g_down(xg)))``
    """
    N, D = xw.shape
    D_out = w_up.shape[0]
    has_v = v_up is not None
    r_tot = r_w + r_a + (r_v if has_v else 0) + r_g

    ow = xw.new_empty(N, D_out)
    oa = xw.new_empty(N, D_out)
    ov = xw.new_empty(N, D_out) if has_v else None
    og = xw.new_empty(N, D_out)
    if N == 0:
        return ow, oa, ov, og

    h_buf = xw.new_empty(N, r_tot)
    BR = 32
    BN = 16 if N <= 16 else (32 if N <= 32 else 64)
    _rwkv7_fused_lora_down_4_kernel[(r_tot // BR, triton.cdiv(N, BN))](
        xw,
        xa,
        xv,
        xg,
        w_down_packed,
        h_buf,
        N,
        D=D,
        R_W=r_w,
        R_A=r_a,
        R_V=r_v if has_v else 0,
        R_G=r_g,
        R_TOT=r_tot,
        HAS_V=has_v,
        BN=BN,
        BD=64,
        BR=BR,
        num_warps=4,
    )
    n_segs = 4 if has_v else 3
    _rwkv7_fused_lora_up_4_kernel[(n_segs, triton.cdiv(D_out, 64), triton.cdiv(N, BN))](
        h_buf,
        w_up,
        b_w,
        a_up,
        b_a,
        v_up if has_v else w_up,
        b_v if has_v else b_w,
        g_up,
        ow,
        oa,
        ov if has_v else ow,
        og,
        N,
        D_OUT=D_out,
        R_W=r_w,
        R_A=r_a,
        R_V=r_v if has_v else 0,
        R_G=r_g,
        R_TOT=r_tot,
        HAS_V=has_v,
        BN=BN,
        BD=64,
        BR=BR,
        num_warps=4,
    )
    return ow, oa, ov, og


@triton.jit
def _rwkv7_pre_wkv_prepare_kernel(
    k_ptr,
    a_ptr,
    v_ptr,
    v_first_ptr,
    v_gate_ptr,
    k_k_ptr,
    k_a_ptr,
    kk_out_ptr,
    k_out_ptr,
    v_out_ptr,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    BT: tl.constexpr,
    HAS_V_LERP: tl.constexpr,
):
    i_t_blk = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)

    offs_t = i_t_blk * BT + tl.arange(0, BT)
    mask_t = offs_t < T
    offs_k = tl.arange(0, BK)
    mask_k = offs_k < K
    mask_tk = mask_t[:, None] & mask_k[None, :]

    base_hk = i_h * K + offs_k
    base_tk = offs_t[:, None] * (H * K) + base_hk[None, :]

    k_raw = tl.load(k_ptr + base_tk, mask=mask_tk, other=0.0).to(tl.float32)
    a_val = tl.load(a_ptr + base_tk, mask=mask_tk, other=0.0).to(tl.float32)
    kk_w = tl.load(k_k_ptr + base_hk, mask=mask_k, other=0.0).to(tl.float32)
    ka_w = tl.load(k_a_ptr + base_hk, mask=mask_k, other=0.0).to(tl.float32)

    # kk = F.normalize(k * k_k, p=2.0, dim=-1, eps=1e-12)
    k_scaled = k_raw * kk_w[None, :]
    norm_sq = tl.sum(k_scaled * k_scaled, axis=1)
    denom = tl.maximum(tl.sqrt(norm_sq), 1e-12)
    kk_norm = k_scaled / denom[:, None]

    # k_out = k * (1 + (a - 1) * k_a)
    k_upd = tl.fma(k_raw * (a_val - 1.0), ka_w[None, :], k_raw)

    out_dtype = kk_out_ptr.dtype.element_ty
    tl.store(kk_out_ptr + base_tk, kk_norm.to(out_dtype), mask=mask_tk)
    tl.store(k_out_ptr + base_tk, k_upd.to(out_dtype), mask=mask_tk)

    if HAS_V_LERP:
        v_raw = tl.load(v_ptr + base_tk, mask=mask_tk, other=0.0).to(tl.float32)
        vf = tl.load(v_first_ptr + base_tk, mask=mask_tk, other=0.0).to(tl.float32)
        vg = tl.load(v_gate_ptr + base_tk, mask=mask_tk, other=0.0).to(tl.float32)
        v_lerp = tl.fma(vg, vf - v_raw, v_raw)
        tl.store(v_out_ptr + base_tk, v_lerp.to(out_dtype), mask=mask_tk)


def rwkv7_pre_wkv_prepare(
    k: torch.Tensor,
    a: torch.Tensor,
    k_k: torch.Tensor,
    k_a: torch.Tensor,
    v: Optional[torch.Tensor] = None,
    v_first: Optional[torch.Tensor] = None,
    v_gate: Optional[torch.Tensor] = None,
    head_dim: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Fused ``kk = L2Norm(k * k_k)``, ``k_out = k*(1 + (a-1)*k_a)``, optional ``v_out = lerp(v, v_first, v_gate)``."""
    T, D = k.shape
    H = D // head_dim
    has_v_lerp = v is not None and v_first is not None and v_gate is not None
    kk_out = k.new_empty(T, H, head_dim)
    k_out = k.new_empty(T, H, head_dim)
    v_out = v.new_empty(T, H, head_dim) if has_v_lerp else None
    if T == 0:
        return kk_out, k_out, v_out
    BK = triton.next_power_of_2(head_dim)
    BT = 4 if T >= 4 else 1
    _rwkv7_pre_wkv_prepare_kernel[(triton.cdiv(T, BT), H)](
        k,
        a,
        v if has_v_lerp else k,
        v_first if has_v_lerp else k,
        v_gate if has_v_lerp else k,
        k_k,
        k_a,
        kk_out,
        k_out,
        v_out if has_v_lerp else k_out,
        T,
        H=H,
        K=head_dim,
        BK=BK,
        BT=BT,
        HAS_V_LERP=has_v_lerp,
        num_warps=4,
    )
    return kk_out, k_out, v_out


@triton.jit
def _rwkv7_groupnorm_gate_output_correction_kernel(
    o_ptr,
    gn_w_ptr,
    gn_b_ptr,
    r_ptr,
    k_ptr,
    rk_ptr,
    v_ptr,
    g_ptr,
    out_ptr,
    T,
    eps,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BT: tl.constexpr,
):
    i_t_blk = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)

    offs_t = i_t_blk * BT + tl.arange(0, BT)
    mask_t = offs_t < T

    offs_k = tl.arange(0, BK)
    mask_k = offs_k < K
    mask_tk = mask_t[:, None] & mask_k[None, :]

    offs_v = tl.arange(0, BV)
    mask_v = offs_v < V
    mask_tv = mask_t[:, None] & mask_v[None, :]

    # Per-head GroupNorm (num_groups == H) in exact fp32
    base_hv = i_h * V + offs_v
    base_tv = offs_t[:, None] * (H * V) + base_hv[None, :]
    o = tl.load(o_ptr + base_tv, mask=mask_tv, other=0.0).to(tl.float32)
    mean = tl.sum(o, axis=1) / V
    diff = tl.where(mask_tv, o - mean[:, None], 0.0)
    var = tl.sum(diff * diff, axis=1) / V
    rstd = tl.rsqrt(var + eps)
    gn_w = tl.load(gn_w_ptr + base_hv, mask=mask_v, other=0.0).to(tl.float32)
    gn_b = tl.load(gn_b_ptr + base_hv, mask=mask_v, other=0.0).to(tl.float32)
    o_norm = diff * rstd[:, None] * gn_w[None, :] + gn_b[None, :]

    # Residual key-value output correction + gate
    rk = tl.load(rk_ptr + i_h * K + offs_k, mask=mask_k, other=0.0).to(tl.float32)
    base_tk = offs_t[:, None] * (H * K) + i_h * K + offs_k[None, :]
    r = tl.load(r_ptr + base_tk, mask=mask_tk, other=0.0).to(tl.float32)
    k = tl.load(k_ptr + base_tk, mask=mask_tk, other=0.0).to(tl.float32)
    corr_scalar = tl.sum(r * k * rk[None, :], axis=1)[:, None]

    v = tl.load(v_ptr + base_tv, mask=mask_tv, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + base_tv, mask=mask_tv, other=0.0).to(tl.float32)
    out = (o_norm + corr_scalar * v) * g
    tl.store(out_ptr + base_tv, out.to(out_ptr.dtype.element_ty), mask=mask_tv)


def rwkv7_groupnorm_gate_output_correction(
    o: torch.Tensor,
    gn_weight: torch.Tensor,
    gn_bias: torch.Tensor,
    eps: float,
    r: torch.Tensor,
    k: torch.Tensor,
    r_k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
) -> torch.Tensor:
    """Fused per-head GroupNorm + ``(o_norm + (r*k*r_k).sum(-1, True)*v) * g``."""
    T, H, K = r.shape
    V = v.shape[-1]
    out = o.new_empty(T, H * V)
    if T == 0:
        return out
    BK = triton.next_power_of_2(K)
    BV = triton.next_power_of_2(V)
    BT = 4 if T >= 4 else 1
    _rwkv7_groupnorm_gate_output_correction_kernel[(triton.cdiv(T, BT), H)](
        o,
        gn_weight,
        gn_bias,
        r,
        k,
        r_k,
        v,
        g,
        out,
        T,
        eps,
        H=H,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        BT=BT,
        num_warps=4,
    )
    return out
