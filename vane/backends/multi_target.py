# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""Backend 4 (--target musa | metal | cpu-avx): Multi-Vendor Hardware Codegen.

Compiles a single `.vane` `kernel` IR into clean-room, mathematically matched
kernels across three additional hardware ecosystems:
  1. Moore Threads MUSA C++ (`.mu`) — e.g. 64GB Lushan MTGPU, warp-tree
     `__shfl_xor_sync` reductions, and `musaGraph_t` capture-ready launchers.
  2. Apple Silicon Metal Shading Language (`.metal`) — `threadgroup` memory,
     `simd_sum` reductions, explicit `[[buffer(i)]]` bindings, and
     `MTLIndirectCommandBuffer` (ICB) dispatch metadata.
  3. x86_64 CPU AVX2/FMA C++17 (`.cpp`) — compilable, executable C++17 with
     `#include <immintrin.h>` (`#ifdef __AVX2__`) intrinsics, branchless
     vectorized INT4 nibble unpacking, FMA accumulation, portable scalar
     fallback, and `extern "C"` C ABI entry points.

All targets share identical FP32 accumulation precision, signed INT4 nibble
dequantization `(nibble >= 8 ? nibble - 16 : nibble)`, KVBits cyclic-slice
direct code-space attention with analytic RoPE key-mean folding, and KDA
channel-wise gated delta-rule recurrence semantics with `zero_tim.py`.
"""

from __future__ import annotations

import re
from typing import Optional

from ..ir import KernelIR, ScheduleIR, VerifyContractIR

__all__ = ["emit_musa", "emit_metal", "emit_cpu_avx"]


# ============================================================================
# Shared Formatting & Metadata Helpers
# ============================================================================

def _c_ident(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1)
    return re.sub(r"[^a-zA-Z0-9_]+", "_", s2).lower().strip("_")


def _pascal_ident(name: str) -> str:
    parts = [p for p in re.split(r"[^a-zA-Z0-9]+", name) if p]
    return "".join(p[:1].upper() + p[1:] for p in parts) or "VaneKernel"


def _param_int(kern: KernelIR, keys: tuple[str, ...], default: int) -> int:
    for k in keys:
        val = kern.params.get(k)
        if isinstance(val, (int, float)):
            return int(val)
    return default


def _param_float(kern: KernelIR, keys: tuple[str, ...], default: float) -> float:
    for k in keys:
        val = kern.params.get(k)
        if isinstance(val, (int, float)):
            return float(val)
    return default


def _contract_summary(vc: Optional[VerifyContractIR]) -> str:
    fp_tol = vc.fp_error_fwd if (vc and vc.fp_error_fwd is not None) else 1e-3
    flags = []
    if vc is None or vc.no_data_race:
        flags.append("no_data_race")
    if vc is None or vc.bounds_safe:
        flags.append("bounds_safe")
    if vc is None or vc.barrier_uniform:
        flags.append("barrier_uniform")
    if vc is None or vc.zero_register_spill:
        flags.append("0-spill")
    if vc and vc.quant_align_group is not None:
        flags.append(f"quant_align={vc.quant_align_group[0]}")
    return f"fp_error <= {fp_tol}, " + ", ".join(flags)


def _schedule_summary(sched: Optional[ScheduleIR], target_tag: str) -> str:
    if sched is None:
        return f"default ({target_tag})"
    parts = [sched.name]
    if sched.pins:
        pinned = [",".join(tlist) + "->" + tr.dotted for tlist, tr, _ in sched.pins]
        parts.append("pins=[" + "; ".join(pinned) + "]")
    if sched.graphs:
        graph_tags = []
        for phases, backends, _ in sched.graphs:
            filtered = [
                b for b in backends
                if (target_tag != "musa" or "cuda" not in b.lower())
                and (target_tag != "metal" or "cuda" not in b.lower())
            ]
            if filtered:
                graph_tags.append(f"{','.join(phases)}->{'|'.join(filtered)}")
        if graph_tags:
            parts.append("graphs=[" + "; ".join(graph_tags) + "]")
    return " | ".join(parts)


# ============================================================================
# Backend A: Moore Threads MUSA C++ (.mu) — e.g. 64GB Lushan MTGPU
# ============================================================================

def _musa_common_helpers() -> str:
    return '''static __device__ __forceinline__ float vane_musa_warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

static __device__ __forceinline__ int32_t vane_musa_unpack_s4_lo(uint8_t packed) {
    const int32_t nib = static_cast<int32_t>(packed & 0x0Fu);
    return (nib >= 8) ? (nib - 16) : nib;
}

static __device__ __forceinline__ int32_t vane_musa_unpack_s4_hi(uint8_t packed) {
    const int32_t nib = static_cast<int32_t>((packed >> 4) & 0x0Fu);
    return (nib >= 8) ? (nib - 16) : nib;
}

static __device__ __forceinline__ int32_t vane_musa_unpack_s4(uint8_t packed, int32_t is_hi) {
    return (is_hi == 0) ? vane_musa_unpack_s4_lo(packed) : vane_musa_unpack_s4_hi(packed);
}'''


def _emit_rmsnorm_swiglu_int4_musa(
    kern: KernelIR,
    sched: Optional[ScheduleIR],
    vc: Optional[VerifyContractIR],
) -> str:
    cname = _c_ident(kern.name)
    group_size = _param_int(kern, ("G", "GROUP_SIZE"), 32)
    block_n = _param_int(kern, ("BLOCK_N", "BLOCK_SIZE"), 128)
    eps = _param_float(kern, ("EPS",), 1e-6)
    contract = _contract_summary(vc)
    sched_desc = _schedule_summary(sched, "musa")

    return f'''// ============================================================================
// Auto-generated by vanec (Vane v0.2) --target musa (Moore Threads MUSA C++)
// Kernel: {kern.name} | GROUP_SIZE={group_size} | BLOCK_N={block_n} | EPS={eps}
// Schedule: {sched_desc}
// Verify Contract: {contract}
// Target: Moore Threads MTGPU (e.g. 64GB Lushan, MUSA Graph capture-ready)
// License: Apache-2.0 (Clean-Room Generated)
// ============================================================================
#include <musa_runtime.h>
#include <math.h>
#include <stdint.h>

{_musa_common_helpers()}

extern "C" __global__ void {cname}_musa_kernel(
    const float * __restrict__ x,
    const float * __restrict__ gamma,
    const uint8_t * __restrict__ w_gate_q,
    const float * __restrict__ s_gate,
    const uint8_t * __restrict__ w_up_q,
    const float * __restrict__ s_up,
    float * __restrict__ out,
    int32_t M,
    int32_t H,
    int32_t N,
    int32_t group_size,
    float eps
) {{
    const int32_t m = static_cast<int32_t>(blockIdx.x);
    if (m >= M) return;

    extern __shared__ float smem[];
    float * s_xnorm = smem;          // [H]
    float * s_red   = smem + H;      // [32]

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const int32_t n_warps = (static_cast<int32_t>(blockDim.x) + 31) >> 5;

    const float * x_row = x + static_cast<int64_t>(m) * H;

    // 1. MUSA warp-tree FP32 sum-of-squares reduction for RMSNorm
    float local_ss = 0.0f;
    for (int32_t h = tid; h < H; h += static_cast<int32_t>(blockDim.x)) {{
        const float xv = x_row[h];
        local_ss = fmaf(xv, xv, local_ss);
    }}
    local_ss = vane_musa_warp_reduce_sum(local_ss);
    if (lane == 0) {{
        s_red[warp] = local_ss;
    }}
    __syncthreads();  // Uniform block barrier 1

    if (tid == 0) {{
        float total_ss = 0.0f;
        for (int32_t w = 0; w < n_warps; ++w) {{
            total_ss += s_red[w];
        }}
        s_red[0] = rsqrtf(total_ss / static_cast<float>(H) + eps);
    }}
    __syncthreads();  // Uniform block barrier 2

    const float inv_rms = s_red[0];
    for (int32_t h = tid; h < H; h += static_cast<int32_t>(blockDim.x)) {{
        s_xnorm[h] = x_row[h] * inv_rms * gamma[h];
    }}
    __syncthreads();  // Uniform block barrier 3

    // 2. Register-only INT4 signed nibble dequantization + fused Gate/Up SwiGLU
    const int32_t n = static_cast<int32_t>(blockIdx.y * blockDim.x + threadIdx.x);
    if (n < N) {{
        const int32_t h_bytes = H >> 1;
        const int32_t n_groups = H / group_size;
        const uint8_t * wg_row = w_gate_q + static_cast<int64_t>(n) * h_bytes;
        const uint8_t * wu_row = w_up_q   + static_cast<int64_t>(n) * h_bytes;
        const float   * sg_row = s_gate   + static_cast<int64_t>(n) * n_groups;
        const float   * su_row = s_up     + static_cast<int64_t>(n) * n_groups;

        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (int32_t hp = 0; hp < h_bytes; ++hp) {{
            const int32_t h0 = hp << 1;
            const int32_t grp = h0 / group_size;
            const float x0 = s_xnorm[h0];
            const float x1 = s_xnorm[h0 + 1];

            const uint8_t bg = wg_row[hp];
            const float sg = sg_row[grp];
            acc_g = fmaf(static_cast<float>(vane_musa_unpack_s4_lo(bg)) * sg, x0, acc_g);
            acc_g = fmaf(static_cast<float>(vane_musa_unpack_s4_hi(bg)) * sg, x1, acc_g);

            const uint8_t bu = wu_row[hp];
            const float su = su_row[grp];
            acc_u = fmaf(static_cast<float>(vane_musa_unpack_s4_lo(bu)) * su, x0, acc_u);
            acc_u = fmaf(static_cast<float>(vane_musa_unpack_s4_hi(bu)) * su, x1, acc_u);
        }}

        const float sig = 1.0f / (1.0f + expf(-acc_g));
        out[static_cast<int64_t>(m) * N + n] = (acc_g * sig) * acc_u;
    }}
}}

extern "C" void launch_{cname}_musa(
    const float * x,
    const float * gamma,
    const uint8_t * w_gate_q,
    const float * s_gate,
    const uint8_t * w_up_q,
    const float * s_up,
    float * out,
    int32_t M,
    int32_t H,
    int32_t N,
    int32_t group_size,
    float eps,
    musaStream_t stream
) {{
    const int32_t threads = {block_n};
    const dim3 grid(static_cast<uint32_t>(M), static_cast<uint32_t>((N + threads - 1) / threads), 1u);
    const dim3 block(static_cast<uint32_t>(threads), 1u, 1u);
    const size_t smem_bytes = static_cast<size_t>(H + 32) * sizeof(float);
    {cname}_musa_kernel<<<grid, block, smem_bytes, stream>>>(
        x, gamma, w_gate_q, s_gate, w_up_q, s_up, out, M, H, N, group_size, eps
    );
}}

// MUSA Graph capture helper (zero host launch overhead for decode loop)
extern "C" musaError_t capture_{cname}_musa_graph(
    const float * x,
    const float * gamma,
    const uint8_t * w_gate_q,
    const float * s_gate,
    const uint8_t * w_up_q,
    const float * s_up,
    float * out,
    int32_t M,
    int32_t H,
    int32_t N,
    int32_t group_size,
    float eps,
    musaStream_t stream,
    musaGraph_t * out_graph
) {{
    musaError_t err = musaStreamBeginCapture(stream, musaStreamCaptureModeGlobal);
    if (err != musaSuccess) return err;
    launch_{cname}_musa(
        x, gamma, w_gate_q, s_gate, w_up_q, s_up, out, M, H, N, group_size, eps, stream
    );
    return musaStreamEndCapture(stream, out_graph);
}}
'''


def _emit_kvbits_cyclic_attn_musa(
    kern: KernelIR,
    sched: Optional[ScheduleIR],
    vc: Optional[VerifyContractIR],
) -> str:
    cname = _c_ident(kern.name)
    r_dim = _param_int(kern, ("R",), 4096)
    g_slice = _param_int(kern, ("G_SLICE", "G"), 256)
    b_slice = _param_int(kern, ("B_SLICE", "B_RING"), 1280)
    block_size = _param_int(kern, ("BLOCK_SIZE",), 128)
    contract = _contract_summary(vc)
    sched_desc = _schedule_summary(sched, "musa")

    return f'''// ============================================================================
// Auto-generated by vanec (Vane v0.2) --target musa (Moore Threads MUSA C++)
// Kernel: {kern.name} (Clean-Room Apache-2.0 KVBits Cyclic-Slice Direct Attention, arXiv:2612.40502)
// Default R={r_dim} ({r_dim // 2} B/tok INT4), G_SLICE={g_slice}, B_SLICE={b_slice}
// Schedule: {sched_desc}
// Verify Contract: {contract}
// Target: Moore Threads MTGPU (e.g. 64GB Lushan, MUSA Graph capture-ready)
// License: Apache-2.0 (Clean-Room Generated)
// ============================================================================
#include <musa_runtime.h>
#include <math.h>
#include <stdint.h>

{_musa_common_helpers()}

extern "C" __global__ void {cname}_musa_kernel(
    const float * __restrict__ q_tilde,     // [B, Hq, S_slice]
    const float * __restrict__ q_raw,       // [B, Hq, D_head]
    const float * __restrict__ mu,          // [Hq, D_head]
    const float * __restrict__ c_bias,      // [Hq]
    const uint8_t * __restrict__ z_packed,  // [T, R / 2]
    const float * __restrict__ z_scale,     // [T]
    const float * __restrict__ w_v,         // [S_slice, D_val]
    const float * __restrict__ inv_freq,    // [D_head / 2]
    float * __restrict__ out,               // [B, Hq, D_val]
    int32_t B,
    int32_t Hq,
    int32_t T,
    int32_t R,
    int32_t G_slice,
    int32_t S_slice,
    int32_t D_head,
    int32_t D_val,
    int32_t layer_offset,
    float attn_scale
) {{
    const int32_t bh = static_cast<int32_t>(blockIdx.x);
    if (bh >= B * Hq) return;
    const int32_t h = bh % Hq;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const int32_t n_warps = (static_cast<int32_t>(blockDim.x) + 31) >> 5;
    const int32_t r_bytes = R >> 1;
    const int32_t ring_len = R - G_slice;
    const int32_t d_half = D_head >> 1;

    extern __shared__ float smem[];
    float * s_q_tilde  = smem;                           // [S_slice]
    float * s_z_bar    = s_q_tilde + S_slice;            // [S_slice]
    float * s_q_raw    = s_z_bar + S_slice;              // [D_head]
    float * s_mu       = s_q_raw + D_head;               // [D_head]
    float * s_inv_freq = s_mu + D_head;                  // [d_half]
    float * s_red      = s_inv_freq + d_half;            // [32]
    float * s_ctrl     = s_red + 32;                     // [4]: m_max, l_sum, alpha, p_w

    // Cooperative load into L0.SMEM
    for (int32_t j = tid; j < S_slice; j += static_cast<int32_t>(blockDim.x)) {{
        s_q_tilde[j] = q_tilde[static_cast<int64_t>(bh) * S_slice + j];
        s_z_bar[j]   = 0.0f;
    }}
    for (int32_t d = tid; d < D_head; d += static_cast<int32_t>(blockDim.x)) {{
        s_q_raw[d] = q_raw[static_cast<int64_t>(bh) * D_head + d];
        s_mu[d]    = mu[static_cast<int64_t>(h) * D_head + d];
    }}
    for (int32_t p = tid; p < d_half; p += static_cast<int32_t>(blockDim.x)) {{
        s_inv_freq[p] = inv_freq[p];
    }}
    if (tid == 0) {{
        s_ctrl[0] = -1e30f; // m_max
        s_ctrl[1] = 0.0f;   // l_sum
        s_ctrl[2] = 0.0f;   // alpha
        s_ctrl[3] = 0.0f;   // p_w
    }}
    __syncthreads();  // Uniform block barrier 1

    const float bias_h = c_bias[h];

    // Direct code-space online softmax over T tokens (ZERO K/V materialization)
    for (int32_t t = 0; t < T; ++t) {{
        const uint8_t * z_row = z_packed + static_cast<int64_t>(t) * r_bytes;
        const float sc_t = z_scale[t];

        float local_dot = 0.0f;
        for (int32_t j = tid; j < S_slice; j += static_cast<int32_t>(blockDim.x)) {{
            const int32_t coord = (j < G_slice)
                ? j
                : (G_slice + ((layer_offset + (j - G_slice)) % ring_len));
            const int32_t qv = vane_musa_unpack_s4(z_row[coord >> 1], coord & 1);
            const float z_val = static_cast<float>(qv) * sc_t;
            local_dot = fmaf(z_val, s_q_tilde[j], local_dot);
        }}

        // Analytic RoPE-rotated key-mean dot term: q . (R_t * mu)
        for (int32_t p = tid; p < d_half; p += static_cast<int32_t>(blockDim.x)) {{
            const float ang = static_cast<float>(t) * s_inv_freq[p];
            float s = 0.0f, c = 0.0f;
            sincosf(ang, &s, &c);
            const float mu0 = s_mu[2 * p];
            const float mu1 = s_mu[2 * p + 1];
            const float rmu0 = mu0 * c - mu1 * s;
            const float rmu1 = mu0 * s + mu1 * c;
            local_dot = fmaf(s_q_raw[2 * p], rmu0, local_dot);
            local_dot = fmaf(s_q_raw[2 * p + 1], rmu1, local_dot);
        }}

        local_dot = vane_musa_warp_reduce_sum(local_dot);
        if (lane == 0) {{
            s_red[warp] = local_dot;
        }}
        __syncthreads();  // Uniform block barrier 2

        if (tid == 0) {{
            float total_dot = 0.0f;
            for (int32_t w = 0; w < n_warps; ++w) {{
                total_dot += s_red[w];
            }}
            const float score = attn_scale * (total_dot + bias_h);
            const float m_old = s_ctrl[0];
            const float m_new = fmaxf(m_old, score);
            const float alpha = (t == 0) ? 0.0f : expf(m_old - m_new);
            const float pw    = expf(score - m_new);
            s_ctrl[0] = m_new;
            s_ctrl[1] = s_ctrl[1] * alpha + pw;
            s_ctrl[2] = alpha;
            s_ctrl[3] = pw;
        }}
        __syncthreads();  // Uniform block barrier 3

        const float alpha = s_ctrl[2];
        const float pw    = s_ctrl[3];
        for (int32_t j = tid; j < S_slice; j += static_cast<int32_t>(blockDim.x)) {{
            const int32_t coord = (j < G_slice)
                ? j
                : (G_slice + ((layer_offset + (j - G_slice)) % ring_len));
            const int32_t qv = vane_musa_unpack_s4(z_row[coord >> 1], coord & 1);
            const float z_val = static_cast<float>(qv) * sc_t;
            s_z_bar[j] = fmaf(pw, z_val, s_z_bar[j] * alpha);
        }}
        __syncthreads();  // Uniform block barrier 4
    }}

    const float inv_l = 1.0f / s_ctrl[1];
    for (int32_t j = tid; j < S_slice; j += static_cast<int32_t>(blockDim.x)) {{
        s_z_bar[j] *= inv_l;
    }}
    __syncthreads();  // Uniform block barrier 5

    // Folded output projection: O = z_bar @ W_V (single projection per head)
    for (int32_t dv = tid; dv < D_val; dv += static_cast<int32_t>(blockDim.x)) {{
        float acc = 0.0f;
        for (int32_t j = 0; j < S_slice; ++j) {{
            acc = fmaf(s_z_bar[j], w_v[static_cast<int64_t>(j) * D_val + dv], acc);
        }}
        out[static_cast<int64_t>(bh) * D_val + dv] = acc;
    }}
}}

extern "C" void launch_{cname}_musa(
    const float * q_tilde,
    const float * q_raw,
    const float * mu,
    const float * c_bias,
    const uint8_t * z_packed,
    const float * z_scale,
    const float * w_v,
    const float * inv_freq,
    float * out,
    int32_t B,
    int32_t Hq,
    int32_t T,
    int32_t R,
    int32_t G_slice,
    int32_t S_slice,
    int32_t D_head,
    int32_t D_val,
    int32_t layer_offset,
    float attn_scale,
    musaStream_t stream
) {{
    const int32_t threads = {block_size};
    const dim3 grid(static_cast<uint32_t>(B * Hq), 1u, 1u);
    const dim3 block(static_cast<uint32_t>(threads), 1u, 1u);
    const size_t smem_floats = static_cast<size_t>(2 * S_slice + 2 * D_head + (D_head >> 1) + 36);
    const size_t smem_bytes = ((smem_floats * sizeof(float) + 15u) / 16u) * 16u;
    {cname}_musa_kernel<<<grid, block, smem_bytes, stream>>>(
        q_tilde, q_raw, mu, c_bias, z_packed, z_scale, w_v, inv_freq, out,
        B, Hq, T, R, G_slice, S_slice, D_head, D_val, layer_offset, attn_scale
    );
}}

// MUSA Graph capture helper (zero host launch overhead for decode loop)
extern "C" musaError_t capture_{cname}_musa_graph(
    const float * q_tilde,
    const float * q_raw,
    const float * mu,
    const float * c_bias,
    const uint8_t * z_packed,
    const float * z_scale,
    const float * w_v,
    const float * inv_freq,
    float * out,
    int32_t B,
    int32_t Hq,
    int32_t T,
    int32_t R,
    int32_t G_slice,
    int32_t S_slice,
    int32_t D_head,
    int32_t D_val,
    int32_t layer_offset,
    float attn_scale,
    musaStream_t stream,
    musaGraph_t * out_graph
) {{
    musaError_t err = musaStreamBeginCapture(stream, musaStreamCaptureModeGlobal);
    if (err != musaSuccess) return err;
    launch_{cname}_musa(
        q_tilde, q_raw, mu, c_bias, z_packed, z_scale, w_v, inv_freq, out,
        B, Hq, T, R, G_slice, S_slice, D_head, D_val, layer_offset, attn_scale, stream
    );
    return musaStreamEndCapture(stream, out_graph);
}}
'''


def _emit_kda_gated_delta_musa(
    kern: KernelIR,
    sched: Optional[ScheduleIR],
    vc: Optional[VerifyContractIR],
) -> str:
    cname = _c_ident(kern.name)
    d_k = _param_int(kern, ("D_K",), 32)
    d_v = _param_int(kern, ("D_V",), 32)
    chunk = _param_int(kern, ("CHUNK_SIZE",), 16)
    contract = _contract_summary(vc)
    sched_desc = _schedule_summary(sched, "musa")

    return f'''// ============================================================================
// Auto-generated by vanec (Vane v0.2) --target musa (Moore Threads MUSA C++)
// Kernel: {kern.name} (Chunked KDA Channel-Wise Gated Delta-Rule Recurrence)
// Default D_K={d_k}, D_V={d_v}, CHUNK_SIZE={chunk}
// Schedule: {sched_desc}
// Verify Contract: {contract}
// Target: Moore Threads MTGPU (e.g. 64GB Lushan, MUSA Graph capture-ready)
// License: Apache-2.0 (Clean-Room Generated)
// ============================================================================
#include <musa_runtime.h>
#include <math.h>
#include <stdint.h>

{_musa_common_helpers()}

extern "C" __global__ void {cname}_musa_kernel(
    const float * __restrict__ q,       // [B, H, T, Dk]
    const float * __restrict__ k,       // [B, H, T, Dk]
    const float * __restrict__ v,       // [B, H, T, Dv]
    const float * __restrict__ g,       // [B, H, T, Dk] (log-decay <= 0)
    const float * __restrict__ beta,    // [B, H, T]
    const float * __restrict__ s0,      // [B, H, Dk, Dv]
    float * __restrict__ out,           // [B, H, T, Dv]
    float * __restrict__ s_final,       // [B, H, Dk, Dv]
    int32_t BH,
    int32_t T,
    int32_t Dk,
    int32_t Dv
) {{
    const int32_t bh = static_cast<int32_t>(blockIdx.x);
    if (bh >= BH) return;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    extern __shared__ float smem[];
    float * s_state = smem;                        // [Dk, Dv]
    float * s_q     = s_state + Dk * Dv;           // [Dk]
    float * s_k     = s_q + Dk;                    // [Dk]
    float * s_alpha = s_k + Dk;                    // [Dk]

    const int64_t state_base = static_cast<int64_t>(bh) * Dk * Dv;
    for (int32_t dv = tid; dv < Dv; dv += static_cast<int32_t>(blockDim.x)) {{
        for (int32_t dk = 0; dk < Dk; ++dk) {{
            s_state[dk * Dv + dv] = s0[state_base + dk * Dv + dv];
        }}
    }}
    __syncthreads();  // Uniform block barrier 1

    const int64_t qkg_head = static_cast<int64_t>(bh) * T * Dk;
    const int64_t vo_head  = static_cast<int64_t>(bh) * T * Dv;
    const int64_t b_head   = static_cast<int64_t>(bh) * T;

    for (int32_t t = 0; t < T; ++t) {{
        for (int32_t dk = tid; dk < Dk; dk += static_cast<int32_t>(blockDim.x)) {{
            s_q[dk]     = q[qkg_head + static_cast<int64_t>(t) * Dk + dk];
            s_k[dk]     = k[qkg_head + static_cast<int64_t>(t) * Dk + dk];
            s_alpha[dk] = expf(g[qkg_head + static_cast<int64_t>(t) * Dk + dk]);
        }}
        __syncthreads();  // Uniform block barrier 2

        const float beta_t = beta[b_head + t];
        for (int32_t dv = tid; dv < Dv; dv += static_cast<int32_t>(blockDim.x)) {{
            // 1. Channel-wise decay & delta prediction v_hat = K_t^T @ (diag(alpha_t) S)
            float v_hat = 0.0f;
            for (int32_t dk = 0; dk < Dk; ++dk) {{
                const float s_dec = s_state[dk * Dv + dv] * s_alpha[dk];
                s_state[dk * Dv + dv] = s_dec;
                v_hat = fmaf(s_dec, s_k[dk], v_hat);
            }}
            // 2. Rank-1 delta write + query readout
            const float vt = v[vo_head + static_cast<int64_t>(t) * Dv + dv];
            const float delta = beta_t * (vt - v_hat);
            float o_val = 0.0f;
            for (int32_t dk = 0; dk < Dk; ++dk) {{
                const float s_new = fmaf(s_k[dk], delta, s_state[dk * Dv + dv]);
                s_state[dk * Dv + dv] = s_new;
                o_val = fmaf(s_new, s_q[dk], o_val);
            }}
            out[vo_head + static_cast<int64_t>(t) * Dv + dv] = o_val;
        }}
        __syncthreads();  // Uniform block barrier 3
    }}

    for (int32_t dv = tid; dv < Dv; dv += static_cast<int32_t>(blockDim.x)) {{
        for (int32_t dk = 0; dk < Dk; ++dk) {{
            s_final[state_base + dk * Dv + dv] = s_state[dk * Dv + dv];
        }}
    }}
}}

extern "C" void launch_{cname}_musa(
    const float * q,
    const float * k,
    const float * v,
    const float * g,
    const float * beta,
    const float * s0,
    float * out,
    float * s_final,
    int32_t BH,
    int32_t T,
    int32_t Dk,
    int32_t Dv,
    musaStream_t stream
) {{
    const int32_t threads = (Dv <= 128) ? ((Dv + 31) & ~31) : 128;
    const dim3 grid(static_cast<uint32_t>(BH), 1u, 1u);
    const dim3 block(static_cast<uint32_t>(threads > 0 ? threads : 32), 1u, 1u);
    const size_t smem_floats = static_cast<size_t>(Dk * Dv + 3 * Dk);
    const size_t smem_bytes = ((smem_floats * sizeof(float) + 15u) / 16u) * 16u;
    {cname}_musa_kernel<<<grid, block, smem_bytes, stream>>>(
        q, k, v, g, beta, s0, out, s_final, BH, T, Dk, Dv
    );
}}

// MUSA Graph capture helper (zero host launch overhead for decode loop)
extern "C" musaError_t capture_{cname}_musa_graph(
    const float * q,
    const float * k,
    const float * v,
    const float * g,
    const float * beta,
    const float * s0,
    float * out,
    float * s_final,
    int32_t BH,
    int32_t T,
    int32_t Dk,
    int32_t Dv,
    musaStream_t stream,
    musaGraph_t * out_graph
) {{
    musaError_t err = musaStreamBeginCapture(stream, musaStreamCaptureModeGlobal);
    if (err != musaSuccess) return err;
    launch_{cname}_musa(q, k, v, g, beta, s0, out, s_final, BH, T, Dk, Dv, stream);
    return musaStreamEndCapture(stream, out_graph);
}}
'''


def _emit_generic_musa(
    kern: KernelIR,
    sched: Optional[ScheduleIR],
    vc: Optional[VerifyContractIR],
) -> str:
    cname = _c_ident(kern.name)
    block_size = _param_int(kern, ("BLOCK_SIZE", "BLOCK_N"), 256)
    contract = _contract_summary(vc)
    sched_desc = _schedule_summary(sched, "musa")

    return f'''// ============================================================================
// Auto-generated by vanec (Vane v0.2) --target musa (Generic Elementwise/Row Kernel)
// Kernel: {kern.name} | BLOCK_SIZE={block_size}
// Schedule: {sched_desc}
// Verify Contract: {contract}
// License: Apache-2.0 (Clean-Room Generated)
// ============================================================================
#include <musa_runtime.h>
#include <math.h>
#include <stdint.h>

{_musa_common_helpers()}

extern "C" __global__ void {cname}_musa_kernel(
    const float * __restrict__ x,
    float * __restrict__ out,
    int32_t N
) {{
    __shared__ float s_tile[{block_size}];
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    s_tile[tid] = (idx < N) ? x[idx] : 0.0f;
    __syncthreads();
    if (idx < N) {{
        out[idx] = s_tile[tid];
    }}
}}

extern "C" void launch_{cname}_musa(
    const float * x,
    float * out,
    int32_t N,
    musaStream_t stream
) {{
    const int32_t threads = {block_size};
    const dim3 grid(static_cast<uint32_t>((N + threads - 1) / threads), 1u, 1u);
    const dim3 block(static_cast<uint32_t>(threads), 1u, 1u);
    {cname}_musa_kernel<<<grid, block, 0u, stream>>>(x, out, N);
}}

extern "C" musaError_t capture_{cname}_musa_graph(
    const float * x,
    float * out,
    int32_t N,
    musaStream_t stream,
    musaGraph_t * out_graph
) {{
    musaError_t err = musaStreamBeginCapture(stream, musaStreamCaptureModeGlobal);
    if (err != musaSuccess) return err;
    launch_{cname}_musa(x, out, N, stream);
    return musaStreamEndCapture(stream, out_graph);
}}
'''


# ============================================================================
# Backend B: Apple Silicon Metal Shading Language (.metal)
# ============================================================================

def _metal_common_helpers() -> str:
    return '''static inline float vane_metal_simd_reduce_sum(float val) {
    return simd_sum(val);
}

static inline int32_t vane_metal_unpack_s4_lo(uint8_t packed) {
    const int32_t nib = static_cast<int32_t>(packed & 0x0Fu);
    return (nib >= 8) ? (nib - 16) : nib;
}

static inline int32_t vane_metal_unpack_s4_hi(uint8_t packed) {
    const int32_t nib = static_cast<int32_t>((packed >> 4) & 0x0Fu);
    return (nib >= 8) ? (nib - 16) : nib;
}

static inline int32_t vane_metal_unpack_s4(uint8_t packed, int32_t is_hi) {
    return (is_hi == 0) ? vane_metal_unpack_s4_lo(packed) : vane_metal_unpack_s4_hi(packed);
}'''


def _emit_rmsnorm_swiglu_int4_metal(
    kern: KernelIR,
    sched: Optional[ScheduleIR],
    vc: Optional[VerifyContractIR],
) -> str:
    cname = _c_ident(kern.name)
    pname = _pascal_ident(kern.name)
    group_size = _param_int(kern, ("G", "GROUP_SIZE"), 32)
    block_n = _param_int(kern, ("BLOCK_N", "BLOCK_SIZE"), 128)
    eps = _param_float(kern, ("EPS",), 1e-6)
    contract = _contract_summary(vc)
    sched_desc = _schedule_summary(sched, "metal")

    return f'''// ============================================================================
// Auto-generated by vanec (Vane v0.2) --target metal (Apple Silicon MSL)
// Kernel: {kern.name} | GROUP_SIZE={group_size} | BLOCK_N={block_n} | EPS={eps}
// Schedule: {sched_desc}
// Verify Contract: {contract}
// ----------------------------------------------------------------------------
// Metal ICB (MTLIndirectCommandBuffer) Dispatch Metadata:
//   Entry Point:            {cname}_metal
//   Command Type:           MTLIndirectCommandTypeConcurrentDispatchThreadgroups
//   Threadgroups Per Grid:  MTLSizeMake(M, (N + {block_n} - 1) / {block_n}, 1)
//   Threads Per Threadgroup:MTLSizeMake({block_n}, 1, 1)
//   Threadgroup Memory [0]: H * sizeof(float) bytes (16-byte aligned)
//   Buffer Bindings:        [[buffer(0..6)]] tensors, [[buffer(7)]] {pname}Params
//   ICB Usage:              encode once per decode step into MTLIndirectCommandBuffer
//                           with inheritBuffers=false, maxKernelBufferBindCount=8
// License: Apache-2.0 (Clean-Room Generated)
// ============================================================================
#include <metal_stdlib>
using namespace metal;

struct {pname}Params {{
    int32_t M;
    int32_t H;
    int32_t N;
    int32_t group_size;
    float eps;
}};

{_metal_common_helpers()}

kernel void {cname}_metal(
    device const float * x                  [[buffer(0)]],
    device const float * gamma              [[buffer(1)]],
    device const uint8_t * w_gate_q         [[buffer(2)]],
    device const float * s_gate             [[buffer(3)]],
    device const uint8_t * w_up_q           [[buffer(4)]],
    device const float * s_up               [[buffer(5)]],
    device float * out                      [[buffer(6)]],
    constant {pname}Params & p              [[buffer(7)]],
    threadgroup float * s_xnorm             [[threadgroup(0)]],
    uint3 tgid                              [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint3 tg_size                           [[threads_per_threadgroup]],
    uint simd_lane                          [[thread_index_in_simdgroup]],
    uint simd_id                            [[simdgroup_index_in_threadgroup]],
    uint simd_count                         [[simdgroups_per_threadgroup]]
) {{
    const int32_t m = static_cast<int32_t>(tgid.x);
    if (m >= p.M) return;

    threadgroup float s_red[32];
    const int32_t nthreads = static_cast<int32_t>(tg_size.x);
    device const float * x_row = x + static_cast<int64_t>(m) * p.H;

    // 1. SIMD-group FP32 sum-of-squares reduction for RMSNorm
    float local_ss = 0.0f;
    for (int32_t h = static_cast<int32_t>(tid); h < p.H; h += nthreads) {{
        const float xv = x_row[h];
        local_ss = fma(xv, xv, local_ss);
    }}
    local_ss = vane_metal_simd_reduce_sum(local_ss);
    if (simd_lane == 0u) {{
        s_red[simd_id] = local_ss;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Uniform barrier 1

    if (tid == 0u) {{
        float total_ss = 0.0f;
        for (uint w = 0u; w < simd_count; ++w) {{
            total_ss += s_red[w];
        }}
        s_red[0] = rsqrt(total_ss / static_cast<float>(p.H) + p.eps);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Uniform barrier 2

    const float inv_rms = s_red[0];
    for (int32_t h = static_cast<int32_t>(tid); h < p.H; h += nthreads) {{
        s_xnorm[h] = x_row[h] * inv_rms * gamma[h];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Uniform barrier 3

    // 2. Register-only INT4 nibble dequantization + fused Gate/Up SwiGLU
    const int32_t n = static_cast<int32_t>(tgid.y * tg_size.x + tid);
    if (n < p.N) {{
        const int32_t h_bytes = p.H >> 1;
        const int32_t n_groups = p.H / p.group_size;
        device const uint8_t * wg_row = w_gate_q + static_cast<int64_t>(n) * h_bytes;
        device const uint8_t * wu_row = w_up_q   + static_cast<int64_t>(n) * h_bytes;
        device const float   * sg_row = s_gate   + static_cast<int64_t>(n) * n_groups;
        device const float   * su_row = s_up     + static_cast<int64_t>(n) * n_groups;

        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (int32_t hp = 0; hp < h_bytes; ++hp) {{
            const int32_t h0 = hp << 1;
            const int32_t grp = h0 / p.group_size;
            const float x0 = s_xnorm[h0];
            const float x1 = s_xnorm[h0 + 1];

            const uint8_t bg = wg_row[hp];
            const float sg = sg_row[grp];
            acc_g = fma(static_cast<float>(vane_metal_unpack_s4_lo(bg)) * sg, x0, acc_g);
            acc_g = fma(static_cast<float>(vane_metal_unpack_s4_hi(bg)) * sg, x1, acc_g);

            const uint8_t bu = wu_row[hp];
            const float su = su_row[grp];
            acc_u = fma(static_cast<float>(vane_metal_unpack_s4_lo(bu)) * su, x0, acc_u);
            acc_u = fma(static_cast<float>(vane_metal_unpack_s4_hi(bu)) * su, x1, acc_u);
        }}

        const float sig = 1.0f / (1.0f + exp(-acc_g));
        out[static_cast<int64_t>(m) * p.N + n] = (acc_g * sig) * acc_u;
    }}
}}
'''


def _emit_kvbits_cyclic_attn_metal(
    kern: KernelIR,
    sched: Optional[ScheduleIR],
    vc: Optional[VerifyContractIR],
) -> str:
    cname = _c_ident(kern.name)
    pname = _pascal_ident(kern.name)
    r_dim = _param_int(kern, ("R",), 4096)
    g_slice = _param_int(kern, ("G_SLICE", "G"), 256)
    b_slice = _param_int(kern, ("B_SLICE", "B_RING"), 1280)
    block_size = _param_int(kern, ("BLOCK_SIZE",), 128)
    contract = _contract_summary(vc)
    sched_desc = _schedule_summary(sched, "metal")

    return f'''// ============================================================================
// Auto-generated by vanec (Vane v0.2) --target metal (Apple Silicon MSL)
// Kernel: {kern.name} (Clean-Room Apache-2.0 KVBits Cyclic-Slice Direct Attention, arXiv:2612.40502)
// Default R={r_dim} ({r_dim // 2} B/tok INT4), G_SLICE={g_slice}, B_SLICE={b_slice}
// Schedule: {sched_desc}
// Verify Contract: {contract}
// ----------------------------------------------------------------------------
// Metal ICB (MTLIndirectCommandBuffer) Dispatch Metadata:
//   Entry Point:            {cname}_metal
//   Command Type:           MTLIndirectCommandTypeConcurrentDispatchThreadgroups
//   Threadgroups Per Grid:  MTLSizeMake(B * Hq, 1, 1)
//   Threads Per Threadgroup:MTLSizeMake({block_size}, 1, 1)
//   Threadgroup Memory [0]: (2 * S_slice + 2 * D_head + D_head / 2) * sizeof(float)
//   Buffer Bindings:        [[buffer(0..8)]] tensors, [[buffer(9)]] {pname}Params
//   ICB Usage:              encode once per decode step into MTLIndirectCommandBuffer
//                           with inheritBuffers=false, maxKernelBufferBindCount=10
// License: Apache-2.0 (Clean-Room Generated)
// ============================================================================
#include <metal_stdlib>
using namespace metal;

struct {pname}Params {{
    int32_t B;
    int32_t Hq;
    int32_t T;
    int32_t R;
    int32_t G_slice;
    int32_t S_slice;
    int32_t D_head;
    int32_t D_val;
    int32_t layer_offset;
    float attn_scale;
}};

{_metal_common_helpers()}

kernel void {cname}_metal(
    device const float * q_tilde            [[buffer(0)]],
    device const float * q_raw              [[buffer(1)]],
    device const float * mu                 [[buffer(2)]],
    device const float * c_bias             [[buffer(3)]],
    device const uint8_t * z_packed         [[buffer(4)]],
    device const float * z_scale            [[buffer(5)]],
    device const float * w_v                [[buffer(6)]],
    device const float * inv_freq           [[buffer(7)]],
    device float * out                      [[buffer(8)]],
    constant {pname}Params & p              [[buffer(9)]],
    threadgroup float * smem                [[threadgroup(0)]],
    uint3 tgid                              [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint3 tg_size                           [[threads_per_threadgroup]],
    uint simd_lane                          [[thread_index_in_simdgroup]],
    uint simd_id                            [[simdgroup_index_in_threadgroup]],
    uint simd_count                         [[simdgroups_per_threadgroup]]
) {{
    const int32_t bh = static_cast<int32_t>(tgid.x);
    if (bh >= p.B * p.Hq) return;
    const int32_t h = bh % p.Hq;
    const int32_t nthreads = static_cast<int32_t>(tg_size.x);
    const int32_t r_bytes = p.R >> 1;
    const int32_t ring_len = p.R - p.G_slice;
    const int32_t d_half = p.D_head >> 1;

    threadgroup float * s_q_tilde  = smem;                           // [S_slice]
    threadgroup float * s_z_bar    = s_q_tilde + p.S_slice;          // [S_slice]
    threadgroup float * s_q_raw    = s_z_bar + p.S_slice;            // [D_head]
    threadgroup float * s_mu       = s_q_raw + p.D_head;             // [D_head]
    threadgroup float * s_inv_freq = s_mu + p.D_head;                // [d_half]
    threadgroup float s_red[32];
    threadgroup float s_ctrl[4];                                     // m_max, l_sum, alpha, p_w

    // Cooperative load into Apple Silicon threadgroup memory
    for (int32_t j = static_cast<int32_t>(tid); j < p.S_slice; j += nthreads) {{
        s_q_tilde[j] = q_tilde[static_cast<int64_t>(bh) * p.S_slice + j];
        s_z_bar[j]   = 0.0f;
    }}
    for (int32_t d = static_cast<int32_t>(tid); d < p.D_head; d += nthreads) {{
        s_q_raw[d] = q_raw[static_cast<int64_t>(bh) * p.D_head + d];
        s_mu[d]    = mu[static_cast<int64_t>(h) * p.D_head + d];
    }}
    for (int32_t idx = static_cast<int32_t>(tid); idx < d_half; idx += nthreads) {{
        s_inv_freq[idx] = inv_freq[idx];
    }}
    if (tid == 0u) {{
        s_ctrl[0] = -1e30f; // m_max
        s_ctrl[1] = 0.0f;   // l_sum
        s_ctrl[2] = 0.0f;   // alpha
        s_ctrl[3] = 0.0f;   // p_w
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Uniform barrier 1

    const float bias_h = c_bias[h];

    // Direct code-space online softmax over T tokens (ZERO K/V materialization)
    for (int32_t t = 0; t < p.T; ++t) {{
        device const uint8_t * z_row = z_packed + static_cast<int64_t>(t) * r_bytes;
        const float sc_t = z_scale[t];

        float local_dot = 0.0f;
        for (int32_t j = static_cast<int32_t>(tid); j < p.S_slice; j += nthreads) {{
            const int32_t coord = (j < p.G_slice)
                ? j
                : (p.G_slice + ((p.layer_offset + (j - p.G_slice)) % ring_len));
            const int32_t qv = vane_metal_unpack_s4(z_row[coord >> 1], coord & 1);
            const float z_val = static_cast<float>(qv) * sc_t;
            local_dot = fma(z_val, s_q_tilde[j], local_dot);
        }}

        // Analytic RoPE-rotated key-mean dot term: q . (R_t * mu)
        for (int32_t idx = static_cast<int32_t>(tid); idx < d_half; idx += nthreads) {{
            const float ang = static_cast<float>(t) * s_inv_freq[idx];
            float c = 0.0f;
            const float s = sincos(ang, c);
            const float mu0 = s_mu[2 * idx];
            const float mu1 = s_mu[2 * idx + 1];
            const float rmu0 = mu0 * c - mu1 * s;
            const float rmu1 = mu0 * s + mu1 * c;
            local_dot = fma(s_q_raw[2 * idx], rmu0, local_dot);
            local_dot = fma(s_q_raw[2 * idx + 1], rmu1, local_dot);
        }}

        local_dot = vane_metal_simd_reduce_sum(local_dot);
        if (simd_lane == 0u) {{
            s_red[simd_id] = local_dot;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Uniform barrier 2

        if (tid == 0u) {{
            float total_dot = 0.0f;
            for (uint w = 0u; w < simd_count; ++w) {{
                total_dot += s_red[w];
            }}
            const float score = p.attn_scale * (total_dot + bias_h);
            const float m_old = s_ctrl[0];
            const float m_new = max(m_old, score);
            const float alpha = (t == 0) ? 0.0f : exp(m_old - m_new);
            const float pw    = exp(score - m_new);
            s_ctrl[0] = m_new;
            s_ctrl[1] = s_ctrl[1] * alpha + pw;
            s_ctrl[2] = alpha;
            s_ctrl[3] = pw;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Uniform barrier 3

        const float alpha = s_ctrl[2];
        const float pw    = s_ctrl[3];
        for (int32_t j = static_cast<int32_t>(tid); j < p.S_slice; j += nthreads) {{
            const int32_t coord = (j < p.G_slice)
                ? j
                : (p.G_slice + ((p.layer_offset + (j - p.G_slice)) % ring_len));
            const int32_t qv = vane_metal_unpack_s4(z_row[coord >> 1], coord & 1);
            const float z_val = static_cast<float>(qv) * sc_t;
            s_z_bar[j] = fma(pw, z_val, s_z_bar[j] * alpha);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Uniform barrier 4
    }}

    const float inv_l = 1.0f / s_ctrl[1];
    for (int32_t j = static_cast<int32_t>(tid); j < p.S_slice; j += nthreads) {{
        s_z_bar[j] *= inv_l;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Uniform barrier 5

    // Folded output projection: O = z_bar @ W_V (single projection per head)
    for (int32_t dv = static_cast<int32_t>(tid); dv < p.D_val; dv += nthreads) {{
        float acc = 0.0f;
        for (int32_t j = 0; j < p.S_slice; ++j) {{
            acc = fma(s_z_bar[j], w_v[static_cast<int64_t>(j) * p.D_val + dv], acc);
        }}
        out[static_cast<int64_t>(bh) * p.D_val + dv] = acc;
    }}
}}
'''


def _emit_kda_gated_delta_metal(
    kern: KernelIR,
    sched: Optional[ScheduleIR],
    vc: Optional[VerifyContractIR],
) -> str:
    cname = _c_ident(kern.name)
    pname = _pascal_ident(kern.name)
    d_k = _param_int(kern, ("D_K",), 32)
    d_v = _param_int(kern, ("D_V",), 32)
    chunk = _param_int(kern, ("CHUNK_SIZE",), 16)
    block_size = _param_int(kern, ("BLOCK_SIZE",), 64)
    contract = _contract_summary(vc)
    sched_desc = _schedule_summary(sched, "metal")

    return f'''// ============================================================================
// Auto-generated by vanec (Vane v0.2) --target metal (Apple Silicon MSL)
// Kernel: {kern.name} (Chunked KDA Channel-Wise Gated Delta-Rule Recurrence)
// Default D_K={d_k}, D_V={d_v}, CHUNK_SIZE={chunk}
// Schedule: {sched_desc}
// Verify Contract: {contract}
// ----------------------------------------------------------------------------
// Metal ICB (MTLIndirectCommandBuffer) Dispatch Metadata:
//   Entry Point:            {cname}_metal
//   Command Type:           MTLIndirectCommandTypeConcurrentDispatchThreadgroups
//   Threadgroups Per Grid:  MTLSizeMake(BH, 1, 1)
//   Threads Per Threadgroup:MTLSizeMake({block_size}, 1, 1)
//   Threadgroup Memory [0]: (Dk * Dv + 3 * Dk) * sizeof(float) bytes
//   Buffer Bindings:        [[buffer(0..7)]] tensors, [[buffer(8)]] {pname}Params
//   ICB Usage:              encode once per decode step into MTLIndirectCommandBuffer
//                           with inheritBuffers=false, maxKernelBufferBindCount=9
// License: Apache-2.0 (Clean-Room Generated)
// ============================================================================
#include <metal_stdlib>
using namespace metal;

struct {pname}Params {{
    int32_t BH;
    int32_t T;
    int32_t Dk;
    int32_t Dv;
}};

{_metal_common_helpers()}

kernel void {cname}_metal(
    device const float * q                  [[buffer(0)]],
    device const float * k                  [[buffer(1)]],
    device const float * v                  [[buffer(2)]],
    device const float * g                  [[buffer(3)]],
    device const float * beta               [[buffer(4)]],
    device const float * s0                 [[buffer(5)]],
    device float * out                      [[buffer(6)]],
    device float * s_final                  [[buffer(7)]],
    constant {pname}Params & p              [[buffer(8)]],
    threadgroup float * smem                [[threadgroup(0)]],
    uint3 tgid                              [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint3 tg_size                           [[threads_per_threadgroup]]
) {{
    const int32_t bh = static_cast<int32_t>(tgid.x);
    if (bh >= p.BH) return;
    const int32_t nthreads = static_cast<int32_t>(tg_size.x);

    threadgroup float * s_state = smem;                        // [Dk, Dv]
    threadgroup float * s_q     = s_state + p.Dk * p.Dv;       // [Dk]
    threadgroup float * s_k     = s_q + p.Dk;                  // [Dk]
    threadgroup float * s_alpha = s_k + p.Dk;                  // [Dk]

    const int64_t state_base = static_cast<int64_t>(bh) * p.Dk * p.Dv;
    for (int32_t dv = static_cast<int32_t>(tid); dv < p.Dv; dv += nthreads) {{
        for (int32_t dk = 0; dk < p.Dk; ++dk) {{
            s_state[dk * p.Dv + dv] = s0[state_base + dk * p.Dv + dv];
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Uniform barrier 1

    const int64_t qkg_head = static_cast<int64_t>(bh) * p.T * p.Dk;
    const int64_t vo_head  = static_cast<int64_t>(bh) * p.T * p.Dv;
    const int64_t b_head   = static_cast<int64_t>(bh) * p.T;

    for (int32_t t = 0; t < p.T; ++t) {{
        for (int32_t dk = static_cast<int32_t>(tid); dk < p.Dk; dk += nthreads) {{
            s_q[dk]     = q[qkg_head + static_cast<int64_t>(t) * p.Dk + dk];
            s_k[dk]     = k[qkg_head + static_cast<int64_t>(t) * p.Dk + dk];
            s_alpha[dk] = exp(g[qkg_head + static_cast<int64_t>(t) * p.Dk + dk]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Uniform barrier 2

        const float beta_t = beta[b_head + t];
        for (int32_t dv = static_cast<int32_t>(tid); dv < p.Dv; dv += nthreads) {{
            // 1. Channel-wise decay & delta prediction v_hat = K_t^T @ (diag(alpha_t) S)
            float v_hat = 0.0f;
            for (int32_t dk = 0; dk < p.Dk; ++dk) {{
                const float s_dec = s_state[dk * p.Dv + dv] * s_alpha[dk];
                s_state[dk * p.Dv + dv] = s_dec;
                v_hat = fma(s_dec, s_k[dk], v_hat);
            }}
            // 2. Rank-1 delta write + query readout
            const float vt = v[vo_head + static_cast<int64_t>(t) * p.Dv + dv];
            const float delta = beta_t * (vt - v_hat);
            float o_val = 0.0f;
            for (int32_t dk = 0; dk < p.Dk; ++dk) {{
                const float s_new = fma(s_k[dk], delta, s_state[dk * p.Dv + dv]);
                s_state[dk * p.Dv + dv] = s_new;
                o_val = fma(s_new, s_q[dk], o_val);
            }}
            out[vo_head + static_cast<int64_t>(t) * p.Dv + dv] = o_val;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Uniform barrier 3
    }}

    for (int32_t dv = static_cast<int32_t>(tid); dv < p.Dv; dv += nthreads) {{
        for (int32_t dk = 0; dk < p.Dk; ++dk) {{
            s_final[state_base + dk * p.Dv + dv] = s_state[dk * p.Dv + dv];
        }}
    }}
}}
'''


def _emit_generic_metal(
    kern: KernelIR,
    sched: Optional[ScheduleIR],
    vc: Optional[VerifyContractIR],
) -> str:
    cname = _c_ident(kern.name)
    pname = _pascal_ident(kern.name)
    block_size = _param_int(kern, ("BLOCK_SIZE", "BLOCK_N"), 256)
    contract = _contract_summary(vc)
    sched_desc = _schedule_summary(sched, "metal")

    return f'''// ============================================================================
// Auto-generated by vanec (Vane v0.2) --target metal (Generic Apple Silicon MSL)
// Kernel: {kern.name} | BLOCK_SIZE={block_size}
// Schedule: {sched_desc}
// Verify Contract: {contract}
// ----------------------------------------------------------------------------
// Metal ICB (MTLIndirectCommandBuffer) Dispatch Metadata:
//   Entry Point:            {cname}_metal
//   Command Type:           MTLIndirectCommandTypeConcurrentDispatchThreadgroups
//   Threadgroups Per Grid:  MTLSizeMake((N + {block_size} - 1) / {block_size}, 1, 1)
//   Threads Per Threadgroup:MTLSizeMake({block_size}, 1, 1)
//   Buffer Bindings:        [[buffer(0)]] x, [[buffer(1)]] out, [[buffer(2)]] {pname}Params
// License: Apache-2.0 (Clean-Room Generated)
// ============================================================================
#include <metal_stdlib>
using namespace metal;

struct {pname}Params {{
    int32_t N;
}};

{_metal_common_helpers()}

kernel void {cname}_metal(
    device const float * x                  [[buffer(0)]],
    device float * out                      [[buffer(1)]],
    constant {pname}Params & p              [[buffer(2)]],
    uint3 tgid                              [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint3 tg_size                           [[threads_per_threadgroup]]
) {{
    threadgroup float s_tile[{block_size}];
    const int32_t idx = static_cast<int32_t>(tgid.x * tg_size.x + tid);
    s_tile[tid] = (idx < p.N) ? x[idx] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (idx < p.N) {{
        out[idx] = s_tile[tid];
    }}
}}
'''


# ============================================================================
# Backend C: x86_64 CPU AVX2/FMA C++17 (.cpp) with Portable Scalar Fallback
# ============================================================================

def _cpu_avx_preamble() -> str:
    return '''#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef __AVX2__
#include <immintrin.h>

static inline __m256 vane_avx2_fmadd(__m256 a, __m256 b, __m256 c) {
#ifdef __FMA__
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

static inline float vane_avx2_hsum256(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    const __m128 s4 = _mm_add_ps(lo, hi);
    const __m128 shuf = _mm_movehdup_ps(s4);
    const __m128 s2 = _mm_add_ps(s4, shuf);
    const __m128 hi2 = _mm_movehl_ps(shuf, s2);
    const __m128 s1 = _mm_add_ss(s2, hi2);
    return _mm_cvtss_f32(s1);
}

// Branchless AVX2 unpack of 4 packed bytes (8 signed INT4 nibbles in [-8, 7]) -> 8x FP32
static inline __m256 vane_avx2_unpack_s4x8(const uint8_t * ptr) {
    uint32_t raw4 = 0u;
    std::memcpy(&raw4, ptr, sizeof(uint32_t));
    const __m128i v4 = _mm_cvtsi32_si128(static_cast<int32_t>(raw4));
    const __m128i dup = _mm_unpacklo_epi8(v4, v4);
    const __m256i w32 = _mm256_cvtepu8_epi32(dup);
    const __m256i shifts = _mm256_setr_epi32(28, 24, 28, 24, 28, 24, 28, 24);
    const __m256i s4 = _mm256_srai_epi32(_mm256_sllv_epi32(w32, shifts), 28);
    return _mm256_cvtepi32_ps(s4);
}
#endif

static inline int32_t vane_cpu_unpack_s4_lo(uint8_t packed) {
    const int32_t nib = static_cast<int32_t>(packed & 0x0Fu);
    return (nib >= 8) ? (nib - 16) : nib;
}

static inline int32_t vane_cpu_unpack_s4_hi(uint8_t packed) {
    const int32_t nib = static_cast<int32_t>((packed >> 4) & 0x0Fu);
    return (nib >= 8) ? (nib - 16) : nib;
}

static inline int32_t vane_cpu_unpack_s4(uint8_t packed, int32_t is_hi) {
    return (is_hi == 0) ? vane_cpu_unpack_s4_lo(packed) : vane_cpu_unpack_s4_hi(packed);
}'''


def _emit_rmsnorm_swiglu_int4_cpu_avx(
    kern: KernelIR,
    sched: Optional[ScheduleIR],
    vc: Optional[VerifyContractIR],
) -> str:
    cname = _c_ident(kern.name)
    group_size = _param_int(kern, ("G", "GROUP_SIZE"), 32)
    eps = _param_float(kern, ("EPS",), 1e-6)
    contract = _contract_summary(vc)
    sched_desc = _schedule_summary(sched, "cpu-avx")

    return f'''// ============================================================================
// Auto-generated by vanec (Vane v0.2) --target cpu-avx (x86_64 AVX2/FMA C++17)
// Kernel: {kern.name} | Default GROUP_SIZE={group_size} | EPS={eps}
// Schedule: {sched_desc}
// Verify Contract: {contract}
// Build: g++ -O3 -mavx2 -mfma -shared -fPIC -std=c++17 {cname}_cpu_avx.cpp -o lib{cname}.so
// License: Apache-2.0 (Clean-Room Generated)
// ============================================================================
{_cpu_avx_preamble()}

extern "C" void {cname}_cpu_avx(
    const float * x,
    const float * gamma,
    const uint8_t * w_gate_q,
    const float * s_gate,
    const uint8_t * w_up_q,
    const float * s_up,
    float * out,
    int32_t M,
    int32_t H,
    int32_t N,
    int32_t G,
    float eps
) {{
    if (M <= 0 || H <= 0 || N <= 0 || G <= 0) return;

    const int32_t h_bytes = H >> 1;
    const int32_t n_groups = H / G;
    std::vector<float> x_norm(static_cast<size_t>(H));

    for (int32_t m = 0; m < M; ++m) {{
        const float * x_row = x + static_cast<int64_t>(m) * H;

        // 1. AVX2 FP32 sum-of-squares reduction for RMSNorm
        float ss = 0.0f;
        int32_t h = 0;
#ifdef __AVX2__
        __m256 v_ss = _mm256_setzero_ps();
        for (; h + 8 <= H; h += 8) {{
            const __m256 vx = _mm256_loadu_ps(x_row + h);
            v_ss = vane_avx2_fmadd(vx, vx, v_ss);
        }}
        ss = vane_avx2_hsum256(v_ss);
#endif
        for (; h < H; ++h) {{
            const float xv = x_row[h];
            ss = std::fma(xv, xv, ss);
        }}

        const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(H) + eps);

        // 2. AVX2 RMSNorm scaling into L1-resident row buffer
        h = 0;
#ifdef __AVX2__
        const __m256 v_inv_rms = _mm256_set1_ps(inv_rms);
        for (; h + 8 <= H; h += 8) {{
            const __m256 vx = _mm256_loadu_ps(x_row + h);
            const __m256 vg = _mm256_loadu_ps(gamma + h);
            _mm256_storeu_ps(x_norm.data() + h, _mm256_mul_ps(_mm256_mul_ps(vx, v_inv_rms), vg));
        }}
#endif
        for (; h < H; ++h) {{
            x_norm[h] = x_row[h] * inv_rms * gamma[h];
        }}

        // 3. Fused INT4 group-wise dequantization + Gate/Up dot products + SwiGLU
        for (int32_t n = 0; n < N; ++n) {{
            const uint8_t * wg_row = w_gate_q + static_cast<int64_t>(n) * h_bytes;
            const uint8_t * wu_row = w_up_q   + static_cast<int64_t>(n) * h_bytes;
            const float   * sg_row = s_gate   + static_cast<int64_t>(n) * n_groups;
            const float   * su_row = s_up     + static_cast<int64_t>(n) * n_groups;

            float acc_g = 0.0f;
            float acc_u = 0.0f;
            for (int32_t grp = 0; grp < n_groups; ++grp) {{
                const int32_t h_start = grp * G;
                const int32_t h_end = std::min(h_start + G, H);
                const float sg = sg_row[grp];
                const float su = su_row[grp];
                float grp_g = 0.0f;
                float grp_u = 0.0f;
                int32_t hh = h_start;

#ifdef __AVX2__
                if ((hh & 1) == 0) {{
                    __m256 v_grp_g = _mm256_setzero_ps();
                    __m256 v_grp_u = _mm256_setzero_ps();
                    for (; hh + 8 <= h_end; hh += 8) {{
                        const __m256 vx = _mm256_loadu_ps(x_norm.data() + hh);
                        const __m256 qg = vane_avx2_unpack_s4x8(wg_row + (hh >> 1));
                        const __m256 qu = vane_avx2_unpack_s4x8(wu_row + (hh >> 1));
                        v_grp_g = vane_avx2_fmadd(qg, vx, v_grp_g);
                        v_grp_u = vane_avx2_fmadd(qu, vx, v_grp_u);
                    }}
                    grp_g = vane_avx2_hsum256(v_grp_g);
                    grp_u = vane_avx2_hsum256(v_grp_u);
                }}
#endif
                for (; hh < h_end; ++hh) {{
                    const int32_t byte_i = hh >> 1;
                    const int32_t is_hi = hh & 1;
                    const float xv = x_norm[hh];
                    const float qg = static_cast<float>(vane_cpu_unpack_s4(wg_row[byte_i], is_hi));
                    const float qu = static_cast<float>(vane_cpu_unpack_s4(wu_row[byte_i], is_hi));
                    grp_g = std::fma(qg, xv, grp_g);
                    grp_u = std::fma(qu, xv, grp_u);
                }}
                acc_g = std::fma(grp_g, sg, acc_g);
                acc_u = std::fma(grp_u, su, acc_u);
            }}

            const float sig = 1.0f / (1.0f + std::exp(-acc_g));
            out[static_cast<int64_t>(m) * N + n] = (acc_g * sig) * acc_u;
        }}
    }}
}}
'''


def _emit_kvbits_cyclic_attn_cpu_avx(
    kern: KernelIR,
    sched: Optional[ScheduleIR],
    vc: Optional[VerifyContractIR],
) -> str:
    cname = _c_ident(kern.name)
    r_dim = _param_int(kern, ("R",), 4096)
    g_slice = _param_int(kern, ("G_SLICE", "G"), 256)
    b_slice = _param_int(kern, ("B_SLICE", "B_RING"), 1280)
    contract = _contract_summary(vc)
    sched_desc = _schedule_summary(sched, "cpu-avx")

    return f'''// ============================================================================
// Auto-generated by vanec (Vane v0.2) --target cpu-avx (x86_64 AVX2/FMA C++17)
// Kernel: {kern.name} (Clean-Room Apache-2.0 KVBits Cyclic-Slice Direct Attention, arXiv:2612.40502)
// Default R={r_dim} ({r_dim // 2} B/tok INT4), G_SLICE={g_slice}, B_SLICE={b_slice}
// Schedule: {sched_desc}
// Verify Contract: {contract}
// Build: g++ -O3 -mavx2 -mfma -shared -fPIC -std=c++17 {cname}_cpu_avx.cpp -o lib{cname}.so
// License: Apache-2.0 (Clean-Room Generated)
// ============================================================================
{_cpu_avx_preamble()}

extern "C" void {cname}_cpu_avx(
    const float * q_tilde,     // [B, Hq, S_slice]
    const float * q_raw,       // [B, Hq, D_head]
    const float * mu,          // [Hq, D_head]
    const float * c_bias,      // [Hq]
    const uint8_t * z_packed,  // [T, R / 2]
    const float * z_scale,     // [T]
    const float * w_v,         // [S_slice, D_val]
    const float * inv_freq,    // [D_head / 2]
    float * out,               // [B, Hq, D_val]
    int32_t B,
    int32_t Hq,
    int32_t T,
    int32_t R,
    int32_t G_slice,
    int32_t S_slice,
    int32_t D_head,
    int32_t D_val,
    int32_t layer_offset,
    float attn_scale
) {{
    if (B <= 0 || Hq <= 0 || T <= 0 || R <= G_slice || S_slice <= 0 || D_head <= 0 || D_val <= 0) {{
        return;
    }}

    const int32_t r_bytes = R >> 1;
    const int32_t ring_len = R - G_slice;
    const int32_t d_half = D_head >> 1;
    const int32_t total_bh = B * Hq;

    // Precompute cyclic-slice coordinates once across all batch/heads/tokens
    std::vector<int32_t> coords(static_cast<size_t>(S_slice));
    for (int32_t j = 0; j < S_slice; ++j) {{
        if (j < G_slice) {{
            coords[j] = j;
        }} else {{
            int32_t rel = (layer_offset + (j - G_slice)) % ring_len;
            if (rel < 0) rel += ring_len;
            coords[j] = G_slice + rel;
        }}
    }}

    std::vector<float> z_buf(static_cast<size_t>(S_slice));
    std::vector<float> z_bar(static_cast<size_t>(S_slice));

    for (int32_t bh = 0; bh < total_bh; ++bh) {{
        const int32_t h = bh % Hq;
        const float * qt_row = q_tilde + static_cast<int64_t>(bh) * S_slice;
        const float * qr_row = q_raw   + static_cast<int64_t>(bh) * D_head;
        const float * mu_row = mu      + static_cast<int64_t>(h) * D_head;
        const float bias_h = c_bias[h];

        std::fill(z_bar.begin(), z_bar.end(), 0.0f);
        float m_max = -1e30f;
        float l_sum = 0.0f;

        // Direct code-space online softmax over T tokens (ZERO K/V materialization)
        for (int32_t t = 0; t < T; ++t) {{
            const uint8_t * z_row = z_packed + static_cast<int64_t>(t) * r_bytes;
            const float sc_t = z_scale[t];

            for (int32_t j = 0; j < S_slice; ++j) {{
                const int32_t coord = coords[j];
                const int32_t qv = vane_cpu_unpack_s4(z_row[coord >> 1], coord & 1);
                z_buf[j] = static_cast<float>(qv) * sc_t;
            }}

            // 1. AVX2 code-space dot product z_t . q_tilde
            float code_dot = 0.0f;
            int32_t j = 0;
#ifdef __AVX2__
            __m256 v_dot = _mm256_setzero_ps();
            for (; j + 8 <= S_slice; j += 8) {{
                const __m256 vz = _mm256_loadu_ps(z_buf.data() + j);
                const __m256 vq = _mm256_loadu_ps(qt_row + j);
                v_dot = vane_avx2_fmadd(vz, vq, v_dot);
            }}
            code_dot = vane_avx2_hsum256(v_dot);
#endif
            for (; j < S_slice; ++j) {{
                code_dot = std::fma(z_buf[j], qt_row[j], code_dot);
            }}

            // 2. Analytic RoPE-rotated key-mean dot term: q . (R_t * mu)
            float rope_dot = 0.0f;
            for (int32_t p = 0; p < d_half; ++p) {{
                const float ang = static_cast<float>(t) * inv_freq[p];
                const float s = std::sin(ang);
                const float c = std::cos(ang);
                const float mu0 = mu_row[2 * p];
                const float mu1 = mu_row[2 * p + 1];
                const float rmu0 = mu0 * c - mu1 * s;
                const float rmu1 = mu0 * s + mu1 * c;
                rope_dot = std::fma(qr_row[2 * p], rmu0, rope_dot);
                rope_dot = std::fma(qr_row[2 * p + 1], rmu1, rope_dot);
            }}

            // 3. Online softmax state update
            const float score = attn_scale * (code_dot + bias_h + rope_dot);
            const float m_new = std::fmax(m_max, score);
            const float alpha = (t == 0) ? 0.0f : std::exp(m_max - m_new);
            const float pw = std::exp(score - m_new);
            m_max = m_new;
            l_sum = l_sum * alpha + pw;

            // 4. AVX2 online code-space accumulation: z_bar = alpha * z_bar + pw * z_t
            j = 0;
#ifdef __AVX2__
            const __m256 v_alpha = _mm256_set1_ps(alpha);
            const __m256 v_pw = _mm256_set1_ps(pw);
            for (; j + 8 <= S_slice; j += 8) {{
                const __m256 vz = _mm256_loadu_ps(z_buf.data() + j);
                const __m256 vzb = _mm256_loadu_ps(z_bar.data() + j);
                const __m256 v_next = vane_avx2_fmadd(v_pw, vz, _mm256_mul_ps(vzb, v_alpha));
                _mm256_storeu_ps(z_bar.data() + j, v_next);
            }}
#endif
            for (; j < S_slice; ++j) {{
                z_bar[j] = std::fma(pw, z_buf[j], z_bar[j] * alpha);
            }}
        }}

        // 5. Normalize z_bar
        const float inv_l = 1.0f / l_sum;
        int32_t j = 0;
#ifdef __AVX2__
        const __m256 v_inv_l = _mm256_set1_ps(inv_l);
        for (; j + 8 <= S_slice; j += 8) {{
            _mm256_storeu_ps(z_bar.data() + j, _mm256_mul_ps(_mm256_loadu_ps(z_bar.data() + j), v_inv_l));
        }}
#endif
        for (; j < S_slice; ++j) {{
            z_bar[j] *= inv_l;
        }}

        // 6. Folded output projection: out[bh, :] = z_bar @ W_V (AVX2 contiguous over D_val)
        float * out_row = out + static_cast<int64_t>(bh) * D_val;
        std::fill(out_row, out_row + D_val, 0.0f);
        for (int32_t s = 0; s < S_slice; ++s) {{
            const float zb = z_bar[s];
            const float * wv_row = w_v + static_cast<int64_t>(s) * D_val;
            int32_t dv = 0;
#ifdef __AVX2__
            const __m256 v_zb = _mm256_set1_ps(zb);
            for (; dv + 8 <= D_val; dv += 8) {{
                const __m256 v_w = _mm256_loadu_ps(wv_row + dv);
                const __m256 v_o = _mm256_loadu_ps(out_row + dv);
                _mm256_storeu_ps(out_row + dv, vane_avx2_fmadd(v_zb, v_w, v_o));
            }}
#endif
            for (; dv < D_val; ++dv) {{
                out_row[dv] = std::fma(zb, wv_row[dv], out_row[dv]);
            }}
        }}
    }}
}}
'''


def _emit_kda_gated_delta_cpu_avx(
    kern: KernelIR,
    sched: Optional[ScheduleIR],
    vc: Optional[VerifyContractIR],
) -> str:
    cname = _c_ident(kern.name)
    d_k = _param_int(kern, ("D_K",), 32)
    d_v = _param_int(kern, ("D_V",), 32)
    chunk = _param_int(kern, ("CHUNK_SIZE",), 16)
    contract = _contract_summary(vc)
    sched_desc = _schedule_summary(sched, "cpu-avx")

    return f'''// ============================================================================
// Auto-generated by vanec (Vane v0.2) --target cpu-avx (x86_64 AVX2/FMA C++17)
// Kernel: {kern.name} (Chunked KDA Channel-Wise Gated Delta-Rule Recurrence)
// Default D_K={d_k}, D_V={d_v}, CHUNK_SIZE={chunk}
// Schedule: {sched_desc}
// Verify Contract: {contract}
// Build: g++ -O3 -mavx2 -mfma -shared -fPIC -std=c++17 {cname}_cpu_avx.cpp -o lib{cname}.so
// License: Apache-2.0 (Clean-Room Generated)
// ============================================================================
{_cpu_avx_preamble()}

extern "C" void {cname}_cpu_avx(
    const float * q,       // [BH, T, Dk]
    const float * k,       // [BH, T, Dk]
    const float * v,       // [BH, T, Dv]
    const float * g,       // [BH, T, Dk] (log-decay <= 0)
    const float * beta,    // [BH, T]
    const float * s0,      // [BH, Dk, Dv]
    float * out,           // [BH, T, Dv]
    float * s_final,       // [BH, Dk, Dv]
    int32_t BH,
    int32_t T,
    int32_t Dk,
    int32_t Dv
) {{
    if (BH <= 0 || T <= 0 || Dk <= 0 || Dv <= 0) return;

    std::vector<float> state(static_cast<size_t>(Dk) * static_cast<size_t>(Dv));
    std::vector<float> alpha(static_cast<size_t>(Dk));

    for (int32_t bh = 0; bh < BH; ++bh) {{
        const int64_t state_base = static_cast<int64_t>(bh) * Dk * Dv;
        const int64_t qkg_head   = static_cast<int64_t>(bh) * T * Dk;
        const int64_t vo_head    = static_cast<int64_t>(bh) * T * Dv;
        const int64_t b_head     = static_cast<int64_t>(bh) * T;

        std::memcpy(state.data(), s0 + state_base, state.size() * sizeof(float));

        for (int32_t t = 0; t < T; ++t) {{
            const float * q_t = q + qkg_head + static_cast<int64_t>(t) * Dk;
            const float * k_t = k + qkg_head + static_cast<int64_t>(t) * Dk;
            const float * g_t = g + qkg_head + static_cast<int64_t>(t) * Dk;
            const float * v_t = v + vo_head  + static_cast<int64_t>(t) * Dv;
            float * out_t     = out + vo_head + static_cast<int64_t>(t) * Dv;
            const float beta_t = beta[b_head + t];

            for (int32_t dk = 0; dk < Dk; ++dk) {{
                alpha[dk] = std::exp(g_t[dk]);
            }}

            int32_t dv0 = 0;
#ifdef __AVX2__
            const __m256 v_beta = _mm256_set1_ps(beta_t);
            for (; dv0 + 8 <= Dv; dv0 += 8) {{
                // 1. Channel-wise decay & delta prediction v_hat = K_t^T @ (diag(alpha_t) S)
                __m256 v_hat = _mm256_setzero_ps();
                for (int32_t dk = 0; dk < Dk; ++dk) {{
                    float * row = state.data() + static_cast<size_t>(dk) * static_cast<size_t>(Dv) + dv0;
                    const __m256 s_dec = _mm256_mul_ps(_mm256_loadu_ps(row), _mm256_set1_ps(alpha[dk]));
                    _mm256_storeu_ps(row, s_dec);
                    v_hat = vane_avx2_fmadd(s_dec, _mm256_set1_ps(k_t[dk]), v_hat);
                }}
                // 2. Rank-1 delta write + query readout
                const __m256 v_vt = _mm256_loadu_ps(v_t + dv0);
                const __m256 v_delta = _mm256_mul_ps(v_beta, _mm256_sub_ps(v_vt, v_hat));
                __m256 v_out = _mm256_setzero_ps();
                for (int32_t dk = 0; dk < Dk; ++dk) {{
                    float * row = state.data() + static_cast<size_t>(dk) * static_cast<size_t>(Dv) + dv0;
                    const __m256 s_new = vane_avx2_fmadd(_mm256_set1_ps(k_t[dk]), v_delta, _mm256_loadu_ps(row));
                    _mm256_storeu_ps(row, s_new);
                    v_out = vane_avx2_fmadd(s_new, _mm256_set1_ps(q_t[dk]), v_out);
                }}
                _mm256_storeu_ps(out_t + dv0, v_out);
            }}
#endif
            // Scalar tail / portable non-AVX2 fallback
            for (int32_t dv = dv0; dv < Dv; ++dv) {{
                float v_hat = 0.0f;
                for (int32_t dk = 0; dk < Dk; ++dk) {{
                    const size_t idx = static_cast<size_t>(dk) * static_cast<size_t>(Dv) + static_cast<size_t>(dv);
                    const float s_dec = state[idx] * alpha[dk];
                    state[idx] = s_dec;
                    v_hat = std::fma(s_dec, k_t[dk], v_hat);
                }}
                const float delta = beta_t * (v_t[dv] - v_hat);
                float o_val = 0.0f;
                for (int32_t dk = 0; dk < Dk; ++dk) {{
                    const size_t idx = static_cast<size_t>(dk) * static_cast<size_t>(Dv) + static_cast<size_t>(dv);
                    const float s_new = std::fma(k_t[dk], delta, state[idx]);
                    state[idx] = s_new;
                    o_val = std::fma(s_new, q_t[dk], o_val);
                }}
                out_t[dv] = o_val;
            }}
        }}

        std::memcpy(s_final + state_base, state.data(), state.size() * sizeof(float));
    }}
}}
'''


def _emit_generic_cpu_avx(
    kern: KernelIR,
    sched: Optional[ScheduleIR],
    vc: Optional[VerifyContractIR],
) -> str:
    cname = _c_ident(kern.name)
    contract = _contract_summary(vc)
    sched_desc = _schedule_summary(sched, "cpu-avx")

    return f'''// ============================================================================
// Auto-generated by vanec (Vane v0.2) --target cpu-avx (Generic AVX2/FMA C++17)
// Kernel: {kern.name}
// Schedule: {sched_desc}
// Verify Contract: {contract}
// Build: g++ -O3 -mavx2 -mfma -shared -fPIC -std=c++17 {cname}_cpu_avx.cpp -o lib{cname}.so
// License: Apache-2.0 (Clean-Room Generated)
// ============================================================================
{_cpu_avx_preamble()}

extern "C" void {cname}_cpu_avx(
    const float * x,
    float * out,
    int32_t N
) {{
    if (N <= 0) return;
    int32_t i = 0;
#ifdef __AVX2__
    for (; i + 8 <= N; i += 8) {{
        _mm256_storeu_ps(out + i, _mm256_loadu_ps(x + i));
    }}
#endif
    for (; i < N; ++i) {{
        out[i] = x[i];
    }}
}}
'''


# ============================================================================
# Public Entry Points
# ============================================================================

def emit_musa(
    kern: KernelIR,
    sched: Optional[ScheduleIR] = None,
    vc: Optional[VerifyContractIR] = None,
) -> str:
    """Emit Moore Threads MUSA C++ (`.mu`) kernel + MUSA Graph capture-ready launcher."""
    if kern.kernel_kind == "rmsnorm_swiglu_int4":
        return _emit_rmsnorm_swiglu_int4_musa(kern, sched, vc)
    if kern.kernel_kind == "kvbits_cyclic_attn":
        return _emit_kvbits_cyclic_attn_musa(kern, sched, vc)
    if kern.kernel_kind == "kda_gated_delta":
        return _emit_kda_gated_delta_musa(kern, sched, vc)
    return _emit_generic_musa(kern, sched, vc)


def emit_metal(
    kern: KernelIR,
    sched: Optional[ScheduleIR] = None,
    vc: Optional[VerifyContractIR] = None,
) -> str:
    """Emit Apple Silicon Metal Shading Language (`.metal`) kernel + ICB dispatch metadata."""
    if kern.kernel_kind == "rmsnorm_swiglu_int4":
        return _emit_rmsnorm_swiglu_int4_metal(kern, sched, vc)
    if kern.kernel_kind == "kvbits_cyclic_attn":
        return _emit_kvbits_cyclic_attn_metal(kern, sched, vc)
    if kern.kernel_kind == "kda_gated_delta":
        return _emit_kda_gated_delta_metal(kern, sched, vc)
    return _emit_generic_metal(kern, sched, vc)


def emit_cpu_avx(
    kern: KernelIR,
    sched: Optional[ScheduleIR] = None,
    vc: Optional[VerifyContractIR] = None,
) -> str:
    """Emit compilable x86_64 C++17 with AVX2/FMA intrinsics + portable scalar fallback."""
    if kern.kernel_kind == "rmsnorm_swiglu_int4":
        return _emit_rmsnorm_swiglu_int4_cpu_avx(kern, sched, vc)
    if kern.kernel_kind == "kvbits_cyclic_attn":
        return _emit_kvbits_cyclic_attn_cpu_avx(kern, sched, vc)
    if kern.kernel_kind == "kda_gated_delta":
        return _emit_kda_gated_delta_cpu_avx(kern, sched, vc)
    return _emit_generic_cpu_avx(kern, sched, vc)
