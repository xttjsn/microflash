"""
MicroFlash — Minimal FlashAttention in pure Triton (< 1000 lines).

Implements the FlashAttention algorithm (Dao et al., 2022) with:
  - Tiled forward pass with online softmax
  - Fused backward pass computing dQ, dK, dV
  - Causal masking support
  - torch.autograd integration for drop-in usage
"""

import math
import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Forward kernel
# ---------------------------------------------------------------------------

@triton.jit
def _fwd_kernel(
    Q, K, V, Out, L, M,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    sm_scale,
    Z, H, N_CTX, D: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr, IS_CAUSAL: tl.constexpr,
):
    """Flash attention forward: tiled QK^T with online softmax, then @V."""
    pid_m = tl.program_id(0)
    pid_zh = tl.program_id(1)
    pid_z = pid_zh // H
    pid_h = pid_zh % H

    # Base pointers for this batch/head
    q_base = Q + pid_z * stride_qz + pid_h * stride_qh
    k_base = K + pid_z * stride_kz + pid_h * stride_kh
    v_base = V + pid_z * stride_vz + pid_h * stride_vh
    o_base = Out + pid_z * stride_oz + pid_h * stride_oh

    # Row indices for this block
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    # Load Q block [BLOCK_M, BLOCK_D]
    q_ptrs = q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < D), other=0.0)

    # Accumulators
    m_i = tl.full([BLOCK_M], float('-inf'), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    o_i = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    # Scale
    # Determine loop bound
    if IS_CAUSAL:
        loop_bound = tl.minimum(N_CTX, (pid_m + 1) * BLOCK_M)
    else:
        loop_bound = N_CTX

    # Iterate over K, V blocks
    for start_n in range(0, loop_bound, BLOCK_N):
        cols = start_n + offs_n
        # Load K block [BLOCK_N, BLOCK_D]
        k_ptrs = k_base + cols[:, None] * stride_kn + offs_d[None, :] * stride_kk
        k = tl.load(k_ptrs, mask=(cols[:, None] < N_CTX) & (offs_d[None, :] < D), other=0.0)
        # QK^T [BLOCK_M, BLOCK_N]
        qk = tl.dot(q, tl.trans(k)) * sm_scale
        # Causal mask
        if IS_CAUSAL:
            qk = tl.where(offs_m[:, None] >= cols[None, :], qk, float('-inf'))
        # Mask out-of-bounds
        qk = tl.where(cols[None, :] < N_CTX, qk, float('-inf'))
        # Online softmax update
        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        o_i = o_i * alpha[:, None]
        # Load V block [BLOCK_N, BLOCK_D]
        v_ptrs = v_base + cols[:, None] * stride_vn + offs_d[None, :] * stride_vk
        v = tl.load(v_ptrs, mask=(cols[:, None] < N_CTX) & (offs_d[None, :] < D), other=0.0)
        # Accumulate P @ V
        o_i += tl.dot(p.to(v.dtype), v)
        m_i = m_new

    # Normalize
    o_i = o_i / l_i[:, None]

    # Store output
    o_ptrs = o_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok
    tl.store(o_ptrs, o_i.to(Out.dtype.element_ty), mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < D))

    # Store logsumexp for backward: L = m + log(l)
    l_ptrs = L + pid_z * H * N_CTX + pid_h * N_CTX + offs_m
    m_ptrs = M + pid_z * H * N_CTX + pid_h * N_CTX + offs_m
    tl.store(l_ptrs, l_i, mask=offs_m < N_CTX)
    tl.store(m_ptrs, m_i, mask=offs_m < N_CTX)


# ---------------------------------------------------------------------------
# Backward kernel — computes dQ, dK, dV in one fused pass
# ---------------------------------------------------------------------------

@triton.jit
def _bwd_preprocess(
    Out, DO, Delta,
    stride_oz, stride_oh, stride_om, stride_ok,
    Z, H, N_CTX, D: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """Compute Delta = rowsum(Out * dO) needed by backward."""
    pid_m = tl.program_id(0)
    pid_zh = tl.program_id(1)
    pid_z = pid_zh // H
    pid_h = pid_zh % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    o_base = Out + pid_z * stride_oz + pid_h * stride_oh
    do_base = DO + pid_z * stride_oz + pid_h * stride_oh

    o_ptrs = o_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok
    do_ptrs = do_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok

    mask = (offs_m[:, None] < N_CTX) & (offs_d[None, :] < D)
    o = tl.load(o_ptrs, mask=mask, other=0.0).to(tl.float32)
    do = tl.load(do_ptrs, mask=mask, other=0.0).to(tl.float32)

    delta = tl.sum(o * do, axis=1)
    delta_ptrs = Delta + pid_z * H * N_CTX + pid_h * N_CTX + offs_m
    tl.store(delta_ptrs, delta, mask=offs_m < N_CTX)


@triton.jit
def _bwd_kernel(
    Q, K, V, Out,
    DO, DQ, DK, DV,
    L, M, Delta,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    sm_scale,
    Z, H, N_CTX, D: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr, IS_CAUSAL: tl.constexpr,
):
    """
    Backward pass: iterate over blocks of K/V (outer) and Q (inner).
    Each program computes a full dK_j, dV_j block by iterating over all Q blocks.
    """
    pid_n = tl.program_id(0)
    pid_zh = tl.program_id(1)
    pid_z = pid_zh // H
    pid_h = pid_zh % H

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    # Base pointers
    q_base = Q + pid_z * stride_qz + pid_h * stride_qh
    k_base = K + pid_z * stride_kz + pid_h * stride_kh
    v_base = V + pid_z * stride_vz + pid_h * stride_vh
    do_base = DO + pid_z * stride_oz + pid_h * stride_oh
    dq_base = DQ + pid_z * stride_qz + pid_h * stride_qh

    lse_base = L + pid_z * H * N_CTX + pid_h * N_CTX
    m_base = M + pid_z * H * N_CTX + pid_h * N_CTX
    delta_base = Delta + pid_z * H * N_CTX + pid_h * N_CTX

    # Load K, V block [BLOCK_N, BLOCK_D]
    k_ptrs = k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kk
    v_ptrs = v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vk
    k = tl.load(k_ptrs, mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < D), other=0.0)
    v = tl.load(v_ptrs, mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < D), other=0.0)

    # Accumulators for dK, dV
    dk = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)

    # Determine loop range for causal
    if IS_CAUSAL:
        loop_start = pid_n * BLOCK_N
    else:
        loop_start = 0

    num_blocks_m = tl.cdiv(N_CTX, BLOCK_M)

    for start_m in range(loop_start, N_CTX, BLOCK_M):
        rows = start_m + offs_m
        # Load Q block
        q_ptrs = q_base + rows[:, None] * stride_qm + offs_d[None, :] * stride_qk
        q = tl.load(q_ptrs, mask=(rows[:, None] < N_CTX) & (offs_d[None, :] < D), other=0.0)
        # QK^T [BLOCK_M, BLOCK_N]
        qk = tl.dot(q, tl.trans(k)) * sm_scale
        if IS_CAUSAL:
            qk = tl.where(rows[:, None] >= offs_n[None, :], qk, float('-inf'))
        qk = tl.where(offs_n[None, :] < N_CTX, qk, float('-inf'))

        # Load m, l for softmax recomputation
        m_i = tl.load(m_base + rows, mask=rows < N_CTX, other=0.0)
        l_i = tl.load(lse_base + rows, mask=rows < N_CTX, other=1.0)
        p = tl.exp(qk - m_i[:, None]) / l_i[:, None]

        # Mask out-of-bounds rows
        p = tl.where(rows[:, None] < N_CTX, p, 0.0)

        # Load dO block
        do_ptrs = do_base + rows[:, None] * stride_om + offs_d[None, :] * stride_ok
        do = tl.load(do_ptrs, mask=(rows[:, None] < N_CTX) & (offs_d[None, :] < D), other=0.0)

        # dV += P^T @ dO
        dv += tl.dot(tl.trans(p.to(do.dtype)), do)

        # dP = dO @ V^T [BLOCK_M, BLOCK_N]
        dp = tl.dot(do, tl.trans(v))

        # Load delta
        delta_i = tl.load(delta_base + rows, mask=rows < N_CTX, other=0.0)

        # dS = P * (dP - delta) * scale
        ds = p * (dp - delta_i[:, None]) * sm_scale

        # dK += dS^T @ Q
        dk += tl.dot(tl.trans(ds.to(q.dtype)), q)

        # dQ += dS @ K (atomic add since multiple blocks contribute)
        dq_contrib = tl.dot(ds.to(k.dtype), k)
        dq_ptrs = dq_base + rows[:, None] * stride_qm + offs_d[None, :] * stride_qk
        tl.atomic_add(dq_ptrs, dq_contrib, mask=(rows[:, None] < N_CTX) & (offs_d[None, :] < D))

    # Store dK, dV
    dk_base = DK + pid_z * stride_kz + pid_h * stride_kh
    dv_base = DV + pid_z * stride_vz + pid_h * stride_vh
    dk_ptrs = dk_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kk
    dv_ptrs = dv_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vk
    tl.store(dk_ptrs, dk.to(DK.dtype.element_ty), mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < D))
    tl.store(dv_ptrs, dv.to(DV.dtype.element_ty), mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < D))


# ---------------------------------------------------------------------------
# Python wrappers
# ---------------------------------------------------------------------------

def _get_block_sizes(D):
    """Choose block sizes based on head dimension."""
    if D <= 32:
        return 64, 64, 32
    elif D <= 64:
        return 64, 64, 64
    else:
        return 32, 32, 128


def flash_attn_forward(q, k, v, causal=False):
    """
    Forward pass of FlashAttention.

    Args:
        q, k, v: [B, H, N, D] tensors
        causal: whether to apply causal mask

    Returns:
        out: [B, H, N, D]
        l, m: logsumexp components for backward [B, H, N]
    """
    B, H, N, D = q.shape
    assert k.shape == v.shape == (B, H, N, D)

    BLOCK_M, BLOCK_N, BLOCK_D = _get_block_sizes(D)
    assert BLOCK_D >= D, f"BLOCK_D ({BLOCK_D}) must be >= D ({D})"

    out = torch.empty_like(q)
    l = torch.empty(B, H, N, device=q.device, dtype=torch.float32)
    m = torch.empty(B, H, N, device=q.device, dtype=torch.float32)

    grid = (triton.cdiv(N, BLOCK_M), B * H)

    _fwd_kernel[grid](
        q, k, v, out, l, m,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        1.0 / math.sqrt(D),
        B, H, N, D,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
        IS_CAUSAL=causal,
    )
    return out, l, m


def flash_attn_backward(q, k, v, out, do, l, m, causal=False):
    """
    Backward pass of FlashAttention.

    Args:
        q, k, v, out: [B, H, N, D]
        do: gradient of output [B, H, N, D]
        l, m: from forward pass [B, H, N]
        causal: whether causal mask was used

    Returns:
        dq, dk, dv: gradients [B, H, N, D]
    """
    B, H, N, D = q.shape
    BLOCK_M, BLOCK_N, BLOCK_D = _get_block_sizes(D)

    # Precompute delta = rowsum(out * do)
    delta = torch.empty(B, H, N, device=q.device, dtype=torch.float32)
    grid_pre = (triton.cdiv(N, BLOCK_M), B * H)
    _bwd_preprocess[grid_pre](
        out, do, delta,
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        B, H, N, D,
        BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D,
    )

    dq = torch.zeros_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)

    grid = (triton.cdiv(N, BLOCK_N), B * H)
    _bwd_kernel[grid](
        q, k, v, out,
        do, dq, dk, dv,
        l, m, delta,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        1.0 / math.sqrt(D),
        B, H, N, D,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
        IS_CAUSAL=causal,
    )
    return dq, dk, dv


# ---------------------------------------------------------------------------
# Autograd wrapper
# ---------------------------------------------------------------------------

class FlashAttentionFunc(torch.autograd.Function):
    """Custom autograd function wrapping FlashAttention forward/backward."""

    @staticmethod
    def forward(ctx, q, k, v, causal):
        out, l, m = flash_attn_forward(q, k, v, causal=causal)
        ctx.save_for_backward(q, k, v, out, l, m)
        ctx.causal = causal
        return out

    @staticmethod
    def backward(ctx, do):
        q, k, v, out, l, m = ctx.saved_tensors
        do = do.contiguous()
        dq, dk, dv = flash_attn_backward(q, k, v, out, do, l, m, causal=ctx.causal)
        return dq, dk, dv, None


def flash_attention(q, k, v, causal=False):
    """
    Drop-in FlashAttention.

    Args:
        q, k, v: [B, H, N, D] float16/bfloat16 tensors on CUDA
        causal: apply causal mask

    Returns:
        out: [B, H, N, D]
    """
    return FlashAttentionFunc.apply(q, k, v, causal)


# ---------------------------------------------------------------------------
# Naive attention for reference / testing
# ---------------------------------------------------------------------------

def naive_attention(q, k, v, causal=False):
    """Standard attention: softmax(QK^T / sqrt(d)) @ V."""
    D = q.shape[-1]
    scale = 1.0 / math.sqrt(D)
    attn = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    if causal:
        N = q.shape[-2]
        mask = torch.triu(torch.ones(N, N, device=q.device, dtype=torch.bool), diagonal=1)
        attn.masked_fill_(mask, float('-inf'))
    attn = torch.softmax(attn, dim=-1)
    out = torch.matmul(attn, v.float())
    return out.to(q.dtype)
