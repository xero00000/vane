# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for Backend 4 (--target musa | metal | cpu-avx): Multi-Vendor Hardware Codegen.

Validates:
  1. Moore Threads MUSA (.mu) emission for all 3 flagship kernels + generic kernel.
  2. Apple Silicon Metal (.metal) MSL emission for all 3 flagship kernels + generic kernel.
  3. LIVE compile (`g++ -O3 -mavx2 -mfma -shared -fPIC -std=c++17`), ctypes execution,
     and FP32 PyTorch numerical parity (< 1e-4 max abs error) for all 3 flagship kernels
     + portable scalar fallback (`-mno-avx2`) + generic custom kernel + live CUDA parity.
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
import shutil
import subprocess
import time
import pytest
import torch

from vane.backends.multi_target import emit_cpu_avx, emit_metal, emit_musa
from vane.backends.zero_tim import emit_cuda
from vane.ir import lower_to_ir
from vane.parser import parse_file, parse_source
from vane.ptx_audit import find_nvcc
from vane.verify import verify_module

ROOT = Path(__file__).resolve().parent.parent
KERN_DIR = ROOT / "examples" / "kernels"

FLAGSHIP_KERNELS = [
    ("rmsnorm_swiglu_int4.vane", "rmsnorm_swiglu_int4"),
    ("kvbits_cyclic_attn.vane", "kvbits_cyclic_attn"),
    ("kda_gated_delta.vane", "kda_gated_delta"),
]


def _load_flagship(filename: str, kern_name: str):
    mod = lower_to_ir(parse_file(KERN_DIR / filename))
    rep = verify_module(mod)
    assert rep.ok, f"Verification failed for {filename}: {rep.errors}"
    kern = mod.kernels[kern_name]
    sched = mod.schedule_for(kern_name)
    vc = mod.verify_for(kern_name)
    return kern, sched, vc


def _pack_signed_int4(q_int8: torch.Tensor) -> torch.Tensor:
    """Pack signed INT4 values in [-8, 7] along last dim (even) into uint8 (lo nibble, hi nibble)."""
    assert q_int8.shape[-1] % 2 == 0
    lo = (q_int8[..., 0::2].to(torch.int32) & 0xF).to(torch.uint8)
    hi = (q_int8[..., 1::2].to(torch.int32) & 0xF).to(torch.uint8)
    return (lo | (hi << 4)).contiguous()


def _err_stats(actual: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    diff = (actual - ref).abs()
    max_abs = float(diff.max().item())
    rel = float(diff.max().item() / max(1e-6, float(ref.abs().max().item())))
    return max_abs, rel


def _compile_cpu_so(
    cpp_source: str,
    name: str,
    tmp_path: Path,
    extra_flags: list[str] | None = None,
) -> ctypes.CDLL:
    gxx = shutil.which("g++")
    assert gxx is not None, "g++ compiler is required for live CPU-AVX tests"
    cpp_path = tmp_path / f"{name}.cpp"
    so_path = tmp_path / f"lib{name}.so"
    cpp_path.write_text(cpp_source, encoding="utf-8")
    flags = extra_flags if extra_flags is not None else ["-mavx2", "-mfma"]
    cmd = [
        gxx,
        "-O3",
        *flags,
        "-shared",
        "-fPIC",
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-Werror",
        str(cpp_path),
        "-o",
        str(so_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
    assert proc.returncode == 0, f"g++ build failed for {name}:\nCMD: {' '.join(cmd)}\nSTDERR:\n{proc.stderr}"
    return ctypes.CDLL(str(so_path))


def _compile_cuda_so(cuda_source: str, name: str, tmp_path: Path) -> ctypes.CDLL | None:
    nvcc = find_nvcc()
    if nvcc is None or not torch.cuda.is_available():
        return None
    cu_path = tmp_path / f"{name}.cu"
    so_path = tmp_path / f"lib{name}_cuda.so"
    cu_path.write_text(cuda_source, encoding="utf-8")
    proc = subprocess.run(
        [nvcc, "-arch=sm_86", "-O3", "--shared", "-Xcompiler", "-fPIC", str(cu_path), "-o", str(so_path)],
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert proc.returncode == 0, f"nvcc shared build failed for {name}:\n{proc.stderr}"
    return ctypes.CDLL(str(so_path))


# ============================================================================
# 1. Moore Threads MUSA (.mu) Emission Tests
# ============================================================================

@pytest.mark.parametrize("filename,kern_name", FLAGSHIP_KERNELS, ids=lambda x: x)
def test_musa_emission_flagship(filename: str, kern_name: str):
    kern, sched, vc = _load_flagship(filename, kern_name)
    src = emit_musa(kern, sched=sched, vc=vc)

    assert "#include <musa_runtime.h>" in src
    assert "__global__" in src
    assert "__shared__" in src
    assert "__syncthreads()" in src
    assert "__shfl_xor_sync" in src
    assert "musaStream_t" in src
    assert "musaGraph_t" in src
    assert "musaStreamBeginCapture" in src
    assert "musaStreamEndCapture" in src
    assert f'extern "C" void launch_{kern_name}_musa(' in src
    assert f'extern "C" __global__ void {kern_name}_musa_kernel(' in src

    # Must NOT contain raw CUDA-only headers, CUDA runtime symbols, or inline PTX
    for forbidden in (
        "cuda_runtime.h",
        "cuda.h",
        "cuda_fp16.h",
        "cudaStream_t",
        "cudaGetLastError",
        "cudaGraph_t",
        'asm("bfe.s32',
        'asm("rsqrt.approx.f32',
    ):
        assert forbidden not in src, f"Forbidden CUDA-only construct `{forbidden}` found in MUSA codegen for {kern_name}"

    assert src.count("{") == src.count("}")
    assert src.count("(") == src.count(")")


def test_musa_emission_generic_kernel():
    generic_src = """
kernel custom_copy<BLOCK_SIZE=128>(x: f32[N]) -> f32[N] {
  shared s_buf: f32[128]
  sync()
  return x
}
"""
    mod = lower_to_ir(parse_source(generic_src, "<generic>"))
    kern = mod.kernels["custom_copy"]
    assert kern.kernel_kind == "generic"
    src = emit_musa(kern)
    assert "#include <musa_runtime.h>" in src
    assert "__global__" in src
    assert "__shared__" in src
    assert "__syncthreads()" in src
    assert 'extern "C" void launch_custom_copy_musa(' in src
    assert "musaGraph_t" in src
    assert "cuda_runtime.h" not in src


# ============================================================================
# 2. Apple Silicon Metal (.metal) MSL Emission Tests
# ============================================================================

@pytest.mark.parametrize("filename,kern_name", FLAGSHIP_KERNELS, ids=lambda x: x)
def test_metal_emission_flagship(filename: str, kern_name: str):
    kern, sched, vc = _load_flagship(filename, kern_name)
    src = emit_metal(kern, sched=sched, vc=vc)

    assert "#include <metal_stdlib>" in src
    assert "using namespace metal;" in src
    assert f"kernel void {kern_name}_metal(" in src
    assert "threadgroup float" in src
    assert "threadgroup_barrier(mem_flags::mem_threadgroup)" in src
    assert "simd_sum(" in src
    assert "[[buffer(0)]]" in src
    assert "[[buffer(1)]]" in src
    assert "MTLIndirectCommandBuffer" in src

    # Must NOT contain CUDA or MUSA runtime headers
    assert "cuda_runtime.h" not in src
    assert "musa_runtime.h" not in src
    assert src.count("{") == src.count("}")
    assert src.count("(") == src.count(")")


def test_metal_emission_generic_kernel():
    generic_src = """
kernel custom_copy<BLOCK_SIZE=128>(x: f32[N]) -> f32[N] {
  shared s_buf: f32[128]
  sync()
  return x
}
"""
    mod = lower_to_ir(parse_source(generic_src, "<generic>"))
    kern = mod.kernels["custom_copy"]
    src = emit_metal(kern)
    assert "#include <metal_stdlib>" in src
    assert "using namespace metal;" in src
    assert "kernel void custom_copy_metal(" in src
    assert "threadgroup float" in src
    assert "threadgroup_barrier(mem_flags::mem_threadgroup)" in src
    assert "[[buffer(0)]]" in src
    assert "MTLIndirectCommandBuffer" in src


# ============================================================================
# 3. Live Compile + Execute + Numerical Parity for --target cpu-avx
# ============================================================================

def test_cpu_avx_rmsnorm_swiglu_int4_live_parity(tmp_path: Path):
    torch.manual_seed(42)
    kern, sched, vc = _load_flagship("rmsnorm_swiglu_int4.vane", "rmsnorm_swiglu_int4")
    cpp_src = emit_cpu_avx(kern, sched=sched, vc=vc)

    assert "#include <immintrin.h>" in cpp_src
    assert "#ifdef __AVX2__" in cpp_src
    assert 'extern "C" void rmsnorm_swiglu_int4_cpu_avx(' in cpp_src

    avx_lib = _compile_cpu_so(cpp_src, "rmsnorm_swiglu_int4_avx2", tmp_path, ["-mavx2", "-mfma"])
    scalar_lib = _compile_cpu_so(cpp_src, "rmsnorm_swiglu_int4_scalar", tmp_path, ["-mno-avx2"])

    argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
    ]
    fn_avx = avx_lib.rmsnorm_swiglu_int4_cpu_avx
    fn_avx.argtypes = argtypes
    fn_avx.restype = None

    fn_scalar = scalar_lib.rmsnorm_swiglu_int4_cpu_avx
    fn_scalar.argtypes = argtypes
    fn_scalar.restype = None

    # Test both exact zero_tim_gpu.py dimensions (16, 256, 128, 32) and non-multiple-of-8 tail (7, 108, 53, 12)
    for M, H, N, G in [(16, 256, 128, 32), (7, 108, 53, 12)]:
        eps = 1e-6
        x = (torch.randn(M, H, dtype=torch.float32) * 0.5).contiguous()
        gamma = (torch.randn(H, dtype=torch.float32) * 0.5 + 1.0).contiguous()
        wg_int = torch.randint(-8, 8, (N, H), dtype=torch.int8)
        wu_int = torch.randint(-8, 8, (N, H), dtype=torch.int8)
        s_gate = (torch.rand(N, H // G, dtype=torch.float32) * 0.05 + 0.015).contiguous()
        s_up = (torch.rand(N, H // G, dtype=torch.float32) * 0.05 + 0.015).contiguous()
        wg_q = _pack_signed_int4(wg_int)
        wu_q = _pack_signed_int4(wu_int)

        # Exact PyTorch FP32 reference (identical math to tests/test_zero_tim_gpu.py)
        wg_fp = wg_int.to(torch.float32) * s_gate.repeat_interleave(G, dim=1)
        wu_fp = wu_int.to(torch.float32) * s_up.repeat_interleave(G, dim=1)
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        x_norm = x * inv_rms * gamma
        y_ref = torch.nn.functional.silu(x_norm @ wg_fp.t()) * (x_norm @ wu_fp.t())

        y_avx = torch.empty((M, N), dtype=torch.float32)
        t0 = time.perf_counter()
        fn_avx(
            x.data_ptr(), gamma.data_ptr(), wg_q.data_ptr(), s_gate.data_ptr(),
            wu_q.data_ptr(), s_up.data_ptr(), y_avx.data_ptr(),
            M, H, N, G, eps,
        )
        avx_ms = (time.perf_counter() - t0) * 1e3

        y_scalar = torch.empty((M, N), dtype=torch.float32)
        fn_scalar(
            x.data_ptr(), gamma.data_ptr(), wg_q.data_ptr(), s_gate.data_ptr(),
            wu_q.data_ptr(), s_up.data_ptr(), y_scalar.data_ptr(),
            M, H, N, G, eps,
        )

        avx_abs, avx_rel = _err_stats(y_avx, y_ref)
        sca_abs, _ = _err_stats(y_scalar, y_ref)
        avx_vs_sca, avx_vs_sca_rel = _err_stats(y_avx, y_scalar)
        assert avx_abs < 1e-4, f"CPU-AVX rmsnorm_swiglu_int4 ({M},{H},{N},{G}) err too large: {avx_abs}"
        assert sca_abs < 1e-4, f"CPU-scalar rmsnorm_swiglu_int4 err too large: {sca_abs}"
        assert avx_vs_sca < 1e-4 and avx_vs_sca_rel < 1e-5, (
            f"AVX2 vs scalar drift too large: abs={avx_vs_sca}, rel={avx_vs_sca_rel}"
        )

        if (M, H, N, G) == (16, 256, 128, 32):
            cuda_msg = "CUDA skipped"
            cuda_lib = _compile_cuda_so(emit_cuda(kern, vc), "rmsnorm_swiglu_int4", tmp_path)
            if cuda_lib is not None:
                launch = cuda_lib.launch_rmsnorm_swiglu_int4
                launch.argtypes = argtypes + [ctypes.c_void_p]
                launch.restype = ctypes.c_int
                y_cu = torch.empty((M, N), device="cuda", dtype=torch.float32)
                x_g, gamma_g, wg_g, sg_g, wu_g, su_g = (
                    x.cuda(), gamma.cuda(), wg_q.cuda(), s_gate.cuda(), wu_q.cuda(), s_up.cuda(),
                )
                rc = launch(
                    x_g.data_ptr(), gamma_g.data_ptr(), wg_g.data_ptr(),
                    sg_g.data_ptr(), wu_g.data_ptr(), su_g.data_ptr(),
                    y_cu.data_ptr(), M, H, N, G, eps, torch.cuda.current_stream().cuda_stream,
                )
                assert rc == 0
                torch.cuda.synchronize()
                avx_vs_cu, avx_vs_cu_rel = _err_stats(y_avx, y_cu.cpu())
                assert avx_vs_cu < 1e-4 and avx_vs_cu_rel < 1e-5
                cuda_msg = f"vs CUDA max_abs={avx_vs_cu:.2e} (rel={avx_vs_cu_rel:.2e})"
            print(
                f"\n  [CPU-AVX:rmsnorm_swiglu_int4] max_abs={avx_abs:.2e} (rel={avx_rel:.2e}), "
                f"vs scalar={avx_vs_sca:.2e}, {cuda_msg} ({avx_ms:.3f} ms)"
            )


def test_cpu_avx_kvbits_cyclic_attn_live_parity(tmp_path: Path):
    torch.manual_seed(123)
    kern, sched, vc = _load_flagship("kvbits_cyclic_attn.vane", "kvbits_cyclic_attn")
    cpp_src = emit_cpu_avx(kern, sched=sched, vc=vc)

    assert "#include <immintrin.h>" in cpp_src
    assert "#ifdef __AVX2__" in cpp_src
    assert 'extern "C" void kvbits_cyclic_attn_cpu_avx(' in cpp_src

    avx_lib = _compile_cpu_so(cpp_src, "kvbits_cyclic_attn_avx2", tmp_path, ["-mavx2", "-mfma"])
    scalar_lib = _compile_cpu_so(cpp_src, "kvbits_cyclic_attn_scalar", tmp_path, ["-mno-avx2"])

    argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_float,
    ]
    fn_avx = avx_lib.kvbits_cyclic_attn_cpu_avx
    fn_avx.argtypes = argtypes
    fn_avx.restype = None

    fn_scalar = scalar_lib.kvbits_cyclic_attn_cpu_avx
    fn_scalar.argtypes = argtypes
    fn_scalar.restype = None

    # Test both exact zero_tim_gpu.py config (with cyclic wraparound) and odd-tail dims
    configs = [
        (2, 4, 48, 256, 32, 96, 64, 64, 180),
        (1, 3, 25, 192, 20, 71, 36, 45, 140),
    ]
    for B, Hq, T, R, G_slice, B_slice, D_head, D_val, layer_offset in configs:
        S = G_slice + B_slice
        attn_scale = 1.0 / math.sqrt(float(D_head))

        qt = (torch.randn(B, Hq, S, dtype=torch.float32) * 0.2).contiguous()
        qr = (torch.randn(B, Hq, D_head, dtype=torch.float32) * 0.3).contiguous()
        mu = (torch.randn(Hq, D_head, dtype=torch.float32) * 0.3).contiguous()
        cb = (torch.randn(Hq, dtype=torch.float32) * 0.1).contiguous()
        z_int = torch.randint(-8, 8, (T, R), dtype=torch.int8)
        z_packed = _pack_signed_int4(z_int)
        z_scale = (torch.rand(T, dtype=torch.float32) * 0.1 + 0.05).contiguous()
        wv = (torch.randn(S, D_val, dtype=torch.float32) * 0.15).contiguous()
        inv_freq = (1.0 / (10000.0 ** (torch.arange(0, D_head, 2, dtype=torch.float32) / D_head))).contiguous()

        # Clean-room FP32 PyTorch reference (identical to tests/test_zero_tim_gpu.py)
        ring_len = R - G_slice
        j = torch.arange(S)
        coords = torch.where(j < G_slice, j, G_slice + ((layer_offset + (j - G_slice)) % ring_len))
        z_slice_fp = z_int[:, coords].to(torch.float32) * z_scale[:, None]  # [T, S]

        code_dot = torch.einsum("bhs,ts->bht", qt, z_slice_fp)
        pos = torch.arange(T, dtype=torch.float32)[:, None]
        angles = pos * inv_freq[None, :]
        c_ang, s_ang = torch.cos(angles), torch.sin(angles)
        mu0, mu1 = mu[:, 0::2], mu[:, 1::2]
        rmu0 = mu0[:, None, :] * c_ang[None, :, :] - mu1[:, None, :] * s_ang[None, :, :]
        rmu1 = mu0[:, None, :] * s_ang[None, :, :] + mu1[:, None, :] * c_ang[None, :, :]
        rope_dot = (
            torch.einsum("bhp,htp->bht", qr[:, :, 0::2], rmu0)
            + torch.einsum("bhp,htp->bht", qr[:, :, 1::2], rmu1)
        )
        scores = attn_scale * (code_dot + cb[None, :, None] + rope_dot)
        probs = torch.softmax(scores, dim=-1)
        z_bar_ref = torch.einsum("bht,ts->bhs", probs, z_slice_fp)
        out_ref = torch.matmul(z_bar_ref, wv)

        out_avx = torch.empty((B, Hq, D_val), dtype=torch.float32)
        t0 = time.perf_counter()
        fn_avx(
            qt.data_ptr(), qr.data_ptr(), mu.data_ptr(), cb.data_ptr(),
            z_packed.data_ptr(), z_scale.data_ptr(), wv.data_ptr(), inv_freq.data_ptr(),
            out_avx.data_ptr(),
            B, Hq, T, R, G_slice, S, D_head, D_val, layer_offset, attn_scale,
        )
        avx_ms = (time.perf_counter() - t0) * 1e3

        out_scalar = torch.empty((B, Hq, D_val), dtype=torch.float32)
        fn_scalar(
            qt.data_ptr(), qr.data_ptr(), mu.data_ptr(), cb.data_ptr(),
            z_packed.data_ptr(), z_scale.data_ptr(), wv.data_ptr(), inv_freq.data_ptr(),
            out_scalar.data_ptr(),
            B, Hq, T, R, G_slice, S, D_head, D_val, layer_offset, attn_scale,
        )

        avx_abs, avx_rel = _err_stats(out_avx, out_ref)
        sca_abs, _ = _err_stats(out_scalar, out_ref)
        avx_vs_sca, _ = _err_stats(out_avx, out_scalar)
        assert avx_abs < 1e-4, f"CPU-AVX kvbits_cyclic_attn err too large: {avx_abs}"
        assert sca_abs < 1e-4, f"CPU-scalar kvbits_cyclic_attn err too large: {sca_abs}"
        assert avx_vs_sca < 1e-5, f"AVX2 vs scalar drift too large: {avx_vs_sca}"

        if (B, Hq, T) == (2, 4, 48):
            cuda_msg = "CUDA skipped"
            cuda_lib = _compile_cuda_so(emit_cuda(kern, vc), "kvbits_cyclic_attn", tmp_path)
            if cuda_lib is not None:
                launch = cuda_lib.launch_kvbits_cyclic_attn
                launch.argtypes = argtypes + [ctypes.c_void_p]
                launch.restype = ctypes.c_int
                out_cu = torch.empty((B, Hq, D_val), device="cuda", dtype=torch.float32)
                qt_g, qr_g, mu_g, cb_g, zp_g, zs_g, wv_g, if_g = (
                    qt.cuda(), qr.cuda(), mu.cuda(), cb.cuda(),
                    z_packed.cuda(), z_scale.cuda(), wv.cuda(), inv_freq.cuda(),
                )
                rc = launch(
                    qt_g.data_ptr(), qr_g.data_ptr(), mu_g.data_ptr(),
                    cb_g.data_ptr(), zp_g.data_ptr(), zs_g.data_ptr(),
                    wv_g.data_ptr(), if_g.data_ptr(), out_cu.data_ptr(),
                    B, Hq, T, R, G_slice, S, D_head, D_val, layer_offset, attn_scale,
                    torch.cuda.current_stream().cuda_stream,
                )
                assert rc == 0
                torch.cuda.synchronize()
                avx_vs_cu, _ = _err_stats(out_avx, out_cu.cpu())
                assert avx_vs_cu < 1e-4
                cuda_msg = f"vs CUDA max_abs={avx_vs_cu:.2e}"
            print(
                f"\n  [CPU-AVX:kvbits_cyclic_attn] max_abs={avx_abs:.2e} (rel={avx_rel:.2e}), "
                f"vs scalar={avx_vs_sca:.2e}, {cuda_msg} ({avx_ms:.3f} ms)"
            )


def test_cpu_avx_kda_gated_delta_live_parity(tmp_path: Path):
    torch.manual_seed(777)
    kern, sched, vc = _load_flagship("kda_gated_delta.vane", "kda_gated_delta")
    cpp_src = emit_cpu_avx(kern, sched=sched, vc=vc)

    assert "#include <immintrin.h>" in cpp_src
    assert "#ifdef __AVX2__" in cpp_src
    assert 'extern "C" void kda_gated_delta_cpu_avx(' in cpp_src

    avx_lib = _compile_cpu_so(cpp_src, "kda_gated_delta_avx2", tmp_path, ["-mavx2", "-mfma"])
    scalar_lib = _compile_cpu_so(cpp_src, "kda_gated_delta_scalar", tmp_path, ["-mno-avx2"])

    argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    fn_avx = avx_lib.kda_gated_delta_cpu_avx
    fn_avx.argtypes = argtypes
    fn_avx.restype = None

    fn_scalar = scalar_lib.kda_gated_delta_cpu_avx
    fn_scalar.argtypes = argtypes
    fn_scalar.restype = None

    # Test both exact zero_tim_gpu.py config and non-multiple-of-8 Dv tail
    for B, H, T, Dk, Dv in [(2, 4, 36, 32, 32), (1, 3, 21, 19, 29)]:
        q = (torch.randn(B, H, T, Dk, dtype=torch.float32) * 0.25).contiguous()
        k = (torch.nn.functional.normalize(torch.randn(B, H, T, Dk, dtype=torch.float32), dim=-1) * 0.7).contiguous()
        v = (torch.randn(B, H, T, Dv, dtype=torch.float32) * 0.4).contiguous()
        g = (-torch.rand(B, H, T, Dk, dtype=torch.float32) * 0.35).contiguous()
        beta = (torch.sigmoid(torch.randn(B, H, T, dtype=torch.float32)) * 0.8).contiguous()
        s0 = (torch.randn(B, H, Dk, Dv, dtype=torch.float32) * 0.1).contiguous()

        # Exact FP32 PyTorch reference (identical to tests/test_zero_tim_gpu.py)
        S = s0.clone()
        outs = []
        for t in range(T):
            S = S * torch.exp(g[:, :, t, :]).unsqueeze(-1)
            v_hat = torch.einsum("bhkv,bhk->bhv", S, k[:, :, t, :])
            delta = beta[:, :, t].unsqueeze(-1) * (v[:, :, t, :] - v_hat)
            S = S + torch.einsum("bhk,bhv->bhkv", k[:, :, t, :], delta)
            o_t = torch.einsum("bhkv,bhk->bhv", S, q[:, :, t, :])
            outs.append(o_t)
        out_ref = torch.stack(outs, dim=2)
        sf_ref = S

        out_avx = torch.empty((B, H, T, Dv), dtype=torch.float32)
        sf_avx = torch.empty((B, H, Dk, Dv), dtype=torch.float32)
        t0 = time.perf_counter()
        fn_avx(
            q.data_ptr(), k.data_ptr(), v.data_ptr(), g.data_ptr(),
            beta.data_ptr(), s0.data_ptr(), out_avx.data_ptr(), sf_avx.data_ptr(),
            B * H, T, Dk, Dv,
        )
        avx_ms = (time.perf_counter() - t0) * 1e3

        out_scalar = torch.empty((B, H, T, Dv), dtype=torch.float32)
        sf_scalar = torch.empty((B, H, Dk, Dv), dtype=torch.float32)
        fn_scalar(
            q.data_ptr(), k.data_ptr(), v.data_ptr(), g.data_ptr(),
            beta.data_ptr(), s0.data_ptr(), out_scalar.data_ptr(), sf_scalar.data_ptr(),
            B * H, T, Dk, Dv,
        )

        out_abs, out_rel = _err_stats(out_avx, out_ref)
        sf_abs, _ = _err_stats(sf_avx, sf_ref)
        sca_abs, _ = _err_stats(out_scalar, out_ref)
        avx_vs_sca, _ = _err_stats(out_avx, out_scalar)
        assert out_abs < 1e-4, f"CPU-AVX kda_gated_delta out err too large: {out_abs}"
        assert sf_abs < 1e-4, f"CPU-AVX kda_gated_delta s_final err too large: {sf_abs}"
        assert sca_abs < 1e-4, f"CPU-scalar kda_gated_delta out err too large: {sca_abs}"
        assert avx_vs_sca < 1e-5, f"AVX2 vs scalar drift too large: {avx_vs_sca}"

        if (B, H, T, Dk, Dv) == (2, 4, 36, 32, 32):
            cuda_msg = "CUDA skipped"
            cuda_lib = _compile_cuda_so(emit_cuda(kern, vc), "kda_gated_delta", tmp_path)
            if cuda_lib is not None:
                launch = cuda_lib.launch_kda_gated_delta
                launch.argtypes = argtypes + [ctypes.c_void_p]
                launch.restype = ctypes.c_int
                out_cu = torch.empty((B, H, T, Dv), device="cuda", dtype=torch.float32)
                sf_cu = torch.empty((B, H, Dk, Dv), device="cuda", dtype=torch.float32)
                q_g, k_g, v_g, g_g, b_g, s0_g = (
                    q.cuda(), k.cuda(), v.cuda(), g.cuda(), beta.cuda(), s0.cuda(),
                )
                rc = launch(
                    q_g.data_ptr(), k_g.data_ptr(), v_g.data_ptr(),
                    g_g.data_ptr(), b_g.data_ptr(), s0_g.data_ptr(),
                    out_cu.data_ptr(), sf_cu.data_ptr(),
                    B * H, T, Dk, Dv, torch.cuda.current_stream().cuda_stream,
                )
                assert rc == 0
                torch.cuda.synchronize()
                avx_vs_cu, _ = _err_stats(out_avx, out_cu.cpu())
                sf_vs_cu, _ = _err_stats(sf_avx, sf_cu.cpu())
                assert avx_vs_cu < 1e-4 and sf_vs_cu < 1e-4
                cuda_msg = f"vs CUDA max_abs={avx_vs_cu:.2e} (s_final={sf_vs_cu:.2e})"
            print(
                f"\n  [CPU-AVX:kda_gated_delta] out max_abs={out_abs:.2e} (rel={out_rel:.2e}, s_final={sf_abs:.2e}), "
                f"vs scalar={avx_vs_sca:.2e}, {cuda_msg} ({avx_ms:.3f} ms)"
            )


def test_cpu_avx_generic_kernel_live(tmp_path: Path):
    generic_src = """
kernel custom_copy<BLOCK_SIZE=128>(x: f32[N]) -> f32[N] {
  shared s_buf: f32[128]
  sync()
  return x
}
"""
    mod = lower_to_ir(parse_source(generic_src, "<generic>"))
    kern = mod.kernels["custom_copy"]
    cpp_src = emit_cpu_avx(kern)
    lib = _compile_cpu_so(cpp_src, "custom_copy_avx2", tmp_path, ["-mavx2", "-mfma"])
    fn = lib.custom_copy_cpu_avx
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32]
    fn.restype = None

    x = torch.randn(101, dtype=torch.float32).contiguous()  # 12*8 + 5 tail
    out = torch.empty_like(x)
    fn(x.data_ptr(), out.data_ptr(), x.numel())
    max_abs, _ = _err_stats(out, x)
    assert max_abs == 0.0
    print(f"\n  [CPU-AVX:generic custom_copy] max_abs={max_abs:.2e} (N={x.numel()})")
