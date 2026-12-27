# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for Backend 2 (--target dual): Live GPU Zero-TIM numerical parity (CUDA vs Triton fwd+bwd vs PyTorch FP32)."""

from __future__ import annotations

import ctypes
import importlib.util
import math
from pathlib import Path
import subprocess
import time
import pytest
import torch

from vane.backends.zero_tim import emit_dual
from vane.ir import lower_to_ir
from vane.parser import parse_file
from vane.ptx_audit import find_nvcc
from vane.verify import verify_module

ROOT = Path(__file__).resolve().parent.parent
KERN_DIR = ROOT / "examples" / "kernels"

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for live Zero-TIM tests")


def _load_module_from_source(source: str, mod_name: str, tmp_path: Path):
    py_path = tmp_path / f"{mod_name}.py"
    py_path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(mod_name, py_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _compile_cuda_so(cuda_source: str, name: str, tmp_path: Path) -> ctypes.CDLL | None:
    nvcc = find_nvcc()
    if nvcc is None:
        return None
    cu_path = tmp_path / f"{name}.cu"
    so_path = tmp_path / f"lib{name}.so"
    cu_path.write_text(cuda_source, encoding="utf-8")
    proc = subprocess.run(
        [nvcc, "-arch=sm_86", "-O3", "--shared", "-Xcompiler", "-fPIC", str(cu_path), "-o", str(so_path)],
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert proc.returncode == 0, f"nvcc shared build failed for {name}:\n{proc.stderr}"
    return ctypes.CDLL(str(so_path))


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


def test_zero_tim_rmsnorm_swiglu_int4_live_gpu(tmp_path: Path):
    torch.manual_seed(42)
    mod_ir = lower_to_ir(parse_file(KERN_DIR / "rmsnorm_swiglu_int4.vane"))
    assert verify_module(mod_ir).ok
    kern = mod_ir.kernels["rmsnorm_swiglu_int4"]
    dual = emit_dual(kern, mod_ir.verify_for(kern.name))

    tri_mod = _load_module_from_source(dual.triton_source, "vane_rmsnorm_swiglu_int4", tmp_path)
    cuda_lib = _compile_cuda_so(dual.cuda_source, "rmsnorm_swiglu_int4", tmp_path)

    M, H, N, G = 16, 256, 128, 32
    eps = 1e-6
    device = torch.device("cuda")

    x_base = torch.randn(M, H, device=device, dtype=torch.float32) * 0.5
    gamma_base = torch.randn(H, device=device, dtype=torch.float32) * 0.5 + 1.0
    wg_int = torch.randint(-8, 8, (N, H), device=device, dtype=torch.int8)
    wu_int = torch.randint(-8, 8, (N, H), device=device, dtype=torch.int8)
    s_gate = (torch.rand(N, H // G, device=device, dtype=torch.float32) * 0.08 + 0.02)
    s_up = (torch.rand(N, H // G, device=device, dtype=torch.float32) * 0.08 + 0.02)
    wg_q = _pack_signed_int4(wg_int)
    wu_q = _pack_signed_int4(wu_int)
    grad_out = torch.randn(M, N, device=device, dtype=torch.float32)

    # PyTorch FP32 reference (fwd + bwd)
    x_ref = x_base.clone().detach().requires_grad_(True)
    g_ref = gamma_base.clone().detach().requires_grad_(True)
    wg_fp = wg_int.to(torch.float32) * s_gate.repeat_interleave(G, dim=1)
    wu_fp = wu_int.to(torch.float32) * s_up.repeat_interleave(G, dim=1)
    inv_rms = torch.rsqrt(x_ref.pow(2).mean(dim=-1, keepdim=True) + eps)
    x_norm = x_ref * inv_rms * g_ref
    y_ref = torch.nn.functional.silu(x_norm @ wg_fp.t()) * (x_norm @ wu_fp.t())
    y_ref.backward(grad_out)

    # Warmup both forward and backward Triton JIT kernels before timing
    x_w = x_base.clone().detach().requires_grad_(True)
    g_w = gamma_base.clone().detach().requires_grad_(True)
    tri_mod.rmsnorm_swiglu_int4(x_w, g_w, wg_q, s_gate, wu_q, s_up, group_size=G, eps=eps).backward(grad_out)
    torch.cuda.synchronize()
    x_tri = x_base.clone().detach().requires_grad_(True)
    g_tri = gamma_base.clone().detach().requires_grad_(True)
    t0 = time.perf_counter()
    y_tri = tri_mod.rmsnorm_swiglu_int4(x_tri, g_tri, wg_q, s_gate, wu_q, s_up, group_size=G, eps=eps)
    y_tri.backward(grad_out)
    torch.cuda.synchronize()
    tri_ms = (time.perf_counter() - t0) * 1e3

    fwd_abs, fwd_rel = _err_stats(y_tri.detach(), y_ref.detach())
    dx_abs, dx_rel = _err_stats(x_tri.grad, x_ref.grad)
    dg_abs, dg_rel = _err_stats(g_tri.grad, g_ref.grad)

    assert fwd_abs < 1e-4, f"Triton fwd error too large: {fwd_abs}"
    assert dx_abs < 1e-4, f"Triton bwd dX error too large: {dx_abs}"
    assert dg_abs < 1e-4, f"Triton bwd dGamma error too large: {dg_abs}"

    # Emitted CUDA C++ / inline PTX live execution
    cuda_msg = "nvcc unavailable"
    if cuda_lib is not None:
        launch = cuda_lib.launch_rmsnorm_swiglu_int4
        launch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_float, ctypes.c_void_p,
        ]
        launch.restype = ctypes.c_int
        y_cuda = torch.empty((M, N), device=device, dtype=torch.float32)
        stream_ptr = torch.cuda.current_stream().cuda_stream
        rc = launch(
            x_base.data_ptr(), gamma_base.data_ptr(), wg_q.data_ptr(), s_gate.data_ptr(),
            wu_q.data_ptr(), s_up.data_ptr(), y_cuda.data_ptr(),
            M, H, N, G, eps, stream_ptr,
        )
        assert rc == 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        rc = launch(
            x_base.data_ptr(), gamma_base.data_ptr(), wg_q.data_ptr(), s_gate.data_ptr(),
            wu_q.data_ptr(), s_up.data_ptr(), y_cuda.data_ptr(),
            M, H, N, G, eps, stream_ptr,
        )
        torch.cuda.synchronize()
        cuda_ms = (time.perf_counter() - t0) * 1e3
        assert rc == 0
        cu_ref_abs, cu_ref_rel = _err_stats(y_cuda, y_ref.detach())
        cu_tri_abs, _ = _err_stats(y_cuda, y_tri.detach())
        assert cu_ref_abs < 1e-4, f"CUDA fwd error too large: {cu_ref_abs}"
        assert cu_tri_abs < 1e-4, f"CUDA vs Triton TIM drift too large: {cu_tri_abs}"
        cuda_msg = f"CUDA fwd vs ref max_abs={cu_ref_abs:.2e}, CUDA vs Triton TIM={cu_tri_abs:.2e} ({cuda_ms:.3f} ms)"

    print(
        f"\n  [GPU:rmsnorm_swiglu_int4] Triton fwd max_abs={fwd_abs:.2e} (rel={fwd_rel:.2e}), "
        f"bwd dX={dx_abs:.2e}, dGamma={dg_abs:.2e} ({tri_ms:.3f} ms) | {cuda_msg}"
    )


def test_zero_tim_kvbits_cyclic_attn_live_gpu(tmp_path: Path):
    torch.manual_seed(123)
    mod_ir = lower_to_ir(parse_file(KERN_DIR / "kvbits_cyclic_attn.vane"))
    assert verify_module(mod_ir).ok
    kern = mod_ir.kernels["kvbits_cyclic_attn"]
    dual = emit_dual(kern, mod_ir.verify_for(kern.name))

    tri_mod = _load_module_from_source(dual.triton_source, "vane_kvbits_cyclic_attn", tmp_path)
    cuda_lib = _compile_cuda_so(dual.cuda_source, "kvbits_cyclic_attn", tmp_path)

    # Compact test dimensions exercising cyclic ring wraparound (layer_offset forces wrap modulo R-G!)
    B, Hq, T = 2, 4, 48
    R, G_slice, B_slice = 256, 32, 96  # S = 128, ring_len = 224
    S = G_slice + B_slice
    D_head, D_val = 64, 64
    layer_offset = 180  # wraps around ring_len=224!
    attn_scale = 1.0 / math.sqrt(float(D_head))
    device = torch.device("cuda")

    qt_base = torch.randn(B, Hq, S, device=device, dtype=torch.float32) * 0.2
    qr_base = torch.randn(B, Hq, D_head, device=device, dtype=torch.float32) * 0.3
    mu_base = torch.randn(Hq, D_head, device=device, dtype=torch.float32) * 0.3
    cb_base = torch.randn(Hq, device=device, dtype=torch.float32) * 0.1
    z_int = torch.randint(-8, 8, (T, R), device=device, dtype=torch.int8)
    z_packed = _pack_signed_int4(z_int)
    z_scale = torch.rand(T, device=device, dtype=torch.float32) * 0.1 + 0.05
    wv_base = torch.randn(S, D_val, device=device, dtype=torch.float32) * 0.15
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, D_head, 2, device=device, dtype=torch.float32) / D_head))
    grad_out = torch.randn(B, Hq, D_val, device=device, dtype=torch.float32)

    # Clean-room FP32 PyTorch reference (arXiv:2612.40502 equations)
    ring_len = R - G_slice
    j = torch.arange(S, device=device)
    coords = torch.where(j < G_slice, j, G_slice + ((layer_offset + (j - G_slice)) % ring_len))
    z_slice_fp = z_int[:, coords].to(torch.float32) * z_scale[:, None]  # [T, S]

    qt_ref = qt_base.clone().detach().requires_grad_(True)
    qr_ref = qr_base.clone().detach().requires_grad_(True)
    mu_ref = mu_base.clone().detach().requires_grad_(True)
    cb_ref = cb_base.clone().detach().requires_grad_(True)
    wv_ref = wv_base.clone().detach().requires_grad_(True)

    # Code-space dot: [B, Hq, T]
    code_dot = torch.einsum("bhs,ts->bht", qt_ref, z_slice_fp)
    # Analytic RoPE-rotated key mean dot: q . (R_t * mu)
    pos = torch.arange(T, device=device, dtype=torch.float32)[:, None]
    angles = pos * inv_freq[None, :]  # [T, D/2]
    c_ang, s_ang = torch.cos(angles), torch.sin(angles)
    mu0, mu1 = mu_ref[:, 0::2], mu_ref[:, 1::2]  # [Hq, D/2]
    rmu0 = mu0[:, None, :] * c_ang[None, :, :] - mu1[:, None, :] * s_ang[None, :, :]
    rmu1 = mu0[:, None, :] * s_ang[None, :, :] + mu1[:, None, :] * c_ang[None, :, :]
    rope_dot = (
        torch.einsum("bhp,htp->bht", qr_ref[:, :, 0::2], rmu0)
        + torch.einsum("bhp,htp->bht", qr_ref[:, :, 1::2], rmu1)
    )
    scores = attn_scale * (code_dot + cb_ref[None, :, None] + rope_dot)
    probs = torch.softmax(scores, dim=-1)
    z_bar_ref = torch.einsum("bht,ts->bhs", probs, z_slice_fp)
    out_ref = torch.matmul(z_bar_ref, wv_ref)
    out_ref.backward(grad_out)

    # Warmup both forward and backward Triton JIT kernels before timing
    tri_mod.kvbits_cyclic_attn(
        qt_base.clone().requires_grad_(True), qr_base.clone().requires_grad_(True),
        mu_base.clone().requires_grad_(True), cb_base.clone().requires_grad_(True),
        z_packed, z_scale, wv_base.clone().requires_grad_(True), inv_freq,
        g_slice=G_slice, layer_offset=layer_offset, attn_scale=attn_scale,
    ).backward(grad_out)
    torch.cuda.synchronize()

    qt_tri = qt_base.clone().detach().requires_grad_(True)
    qr_tri = qr_base.clone().detach().requires_grad_(True)
    mu_tri = mu_base.clone().detach().requires_grad_(True)
    cb_tri = cb_base.clone().detach().requires_grad_(True)
    wv_tri = wv_base.clone().detach().requires_grad_(True)
    t0 = time.perf_counter()
    out_tri = tri_mod.kvbits_cyclic_attn(
        qt_tri, qr_tri, mu_tri, cb_tri, z_packed, z_scale, wv_tri, inv_freq,
        g_slice=G_slice, layer_offset=layer_offset, attn_scale=attn_scale,
    )
    out_tri.backward(grad_out)
    torch.cuda.synchronize()
    tri_ms = (time.perf_counter() - t0) * 1e3

    fwd_abs, fwd_rel = _err_stats(out_tri.detach(), out_ref.detach())
    dqt_abs, _ = _err_stats(qt_tri.grad, qt_ref.grad)
    dqr_abs, _ = _err_stats(qr_tri.grad, qr_ref.grad)
    dmu_abs, _ = _err_stats(mu_tri.grad, mu_ref.grad)
    dcb_abs, _ = _err_stats(cb_tri.grad, cb_ref.grad)
    dwv_abs, _ = _err_stats(wv_tri.grad, wv_ref.grad)

    assert fwd_abs < 1e-4, f"KVBits Triton fwd err: {fwd_abs}"
    assert max(dqt_abs, dqr_abs, dmu_abs, dcb_abs, dwv_abs) < 1e-4

    # Emitted CUDA C++ live execution
    cuda_msg = "nvcc unavailable"
    if cuda_lib is not None:
        launch = cuda_lib.launch_kvbits_cyclic_attn
        launch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_float, ctypes.c_void_p,
        ]
        launch.restype = ctypes.c_int
        out_cuda = torch.empty((B, Hq, D_val), device=device, dtype=torch.float32)
        stream_ptr = torch.cuda.current_stream().cuda_stream
        rc = launch(
            qt_base.data_ptr(), qr_base.data_ptr(), mu_base.data_ptr(), cb_base.data_ptr(),
            z_packed.data_ptr(), z_scale.data_ptr(), wv_base.data_ptr(), inv_freq.data_ptr(),
            out_cuda.data_ptr(),
            B, Hq, T, R, G_slice, S, D_head, D_val, layer_offset, attn_scale, stream_ptr,
        )
        assert rc == 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        rc = launch(
            qt_base.data_ptr(), qr_base.data_ptr(), mu_base.data_ptr(), cb_base.data_ptr(),
            z_packed.data_ptr(), z_scale.data_ptr(), wv_base.data_ptr(), inv_freq.data_ptr(),
            out_cuda.data_ptr(),
            B, Hq, T, R, G_slice, S, D_head, D_val, layer_offset, attn_scale, stream_ptr,
        )
        torch.cuda.synchronize()
        cuda_ms = (time.perf_counter() - t0) * 1e3
        assert rc == 0
        cu_abs, _ = _err_stats(out_cuda, out_ref.detach())
        cu_tri_abs, _ = _err_stats(out_cuda, out_tri.detach())
        assert cu_abs < 1e-4 and cu_tri_abs < 1e-4
        cuda_msg = f"CUDA fwd vs ref max_abs={cu_abs:.2e}, CUDA vs Triton TIM={cu_tri_abs:.2e} ({cuda_ms:.3f} ms)"

    print(
        f"\n  [GPU:kvbits_cyclic_attn] Triton fwd max_abs={fwd_abs:.2e} (rel={fwd_rel:.2e}), "
        f"bwd max(d_qt={dqt_abs:.2e}, d_q={dqr_abs:.2e}, d_mu={dmu_abs:.2e}, d_wv={dwv_abs:.2e}) ({tri_ms:.3f} ms) | {cuda_msg}"
    )


def test_zero_tim_kda_gated_delta_live_gpu(tmp_path: Path):
    torch.manual_seed(777)
    mod_ir = lower_to_ir(parse_file(KERN_DIR / "kda_gated_delta.vane"))
    assert verify_module(mod_ir).ok
    kern = mod_ir.kernels["kda_gated_delta"]
    dual = emit_dual(kern, mod_ir.verify_for(kern.name))

    tri_mod = _load_module_from_source(dual.triton_source, "vane_kda_gated_delta", tmp_path)
    cuda_lib = _compile_cuda_so(dual.cuda_source, "kda_gated_delta", tmp_path)

    B, H, T, Dk, Dv = 2, 4, 36, 32, 32  # T=36 crosses 3 chunks of CHUNK_SIZE=16 (16+16+4)
    chunk_size = 16
    device = torch.device("cuda")

    q_base = torch.randn(B, H, T, Dk, device=device, dtype=torch.float32) * 0.25
    k_base = torch.nn.functional.normalize(torch.randn(B, H, T, Dk, device=device, dtype=torch.float32), dim=-1) * 0.7
    v_base = torch.randn(B, H, T, Dv, device=device, dtype=torch.float32) * 0.4
    g_base = -torch.rand(B, H, T, Dk, device=device, dtype=torch.float32) * 0.35  # log-decay in [-0.35, 0]
    b_base = torch.sigmoid(torch.randn(B, H, T, device=device, dtype=torch.float32)) * 0.8
    s0_base = torch.randn(B, H, Dk, Dv, device=device, dtype=torch.float32) * 0.1
    grad_out = torch.randn(B, H, T, Dv, device=device, dtype=torch.float32)
    grad_sf = torch.randn(B, H, Dk, Dv, device=device, dtype=torch.float32) * 0.2

    # FP32 PyTorch reference
    q_ref = q_base.clone().detach().requires_grad_(True)
    k_ref = k_base.clone().detach().requires_grad_(True)
    v_ref = v_base.clone().detach().requires_grad_(True)
    g_ref = g_base.clone().detach().requires_grad_(True)
    b_ref = b_base.clone().detach().requires_grad_(True)
    s0_ref = s0_base.clone().detach().requires_grad_(True)

    S = s0_ref
    outs = []
    for t in range(T):
        S = S * torch.exp(g_ref[:, :, t, :]).unsqueeze(-1)
        v_hat = torch.einsum("bhkv,bhk->bhv", S, k_ref[:, :, t, :])
        delta = b_ref[:, :, t].unsqueeze(-1) * (v_ref[:, :, t, :] - v_hat)
        S = S + torch.einsum("bhk,bhv->bhkv", k_ref[:, :, t, :], delta)
        o_t = torch.einsum("bhkv,bhk->bhv", S, q_ref[:, :, t, :])
        outs.append(o_t)
    out_ref = torch.stack(outs, dim=2)
    sf_ref = S
    (out_ref * grad_out).sum().add((sf_ref * grad_sf).sum()).backward()

    # Warmup both forward and backward Triton JIT kernels before timing
    ow, sfw = tri_mod.kda_gated_delta(
        q_base.clone().requires_grad_(True), k_base.clone().requires_grad_(True),
        v_base.clone().requires_grad_(True), g_base.clone().requires_grad_(True),
        b_base.clone().requires_grad_(True), s0_base.clone().requires_grad_(True),
        chunk_size=chunk_size,
    )
    (ow * grad_out).sum().add((sfw * grad_sf).sum()).backward()
    torch.cuda.synchronize()

    q_tri = q_base.clone().detach().requires_grad_(True)
    k_tri = k_base.clone().detach().requires_grad_(True)
    v_tri = v_base.clone().detach().requires_grad_(True)
    g_tri = g_base.clone().detach().requires_grad_(True)
    b_tri = b_base.clone().detach().requires_grad_(True)
    s0_tri = s0_base.clone().detach().requires_grad_(True)
    t0 = time.perf_counter()
    out_tri, sf_tri = tri_mod.kda_gated_delta(q_tri, k_tri, v_tri, g_tri, b_tri, s0_tri, chunk_size=chunk_size)
    (out_tri * grad_out).sum().add((sf_tri * grad_sf).sum()).backward()
    torch.cuda.synchronize()
    tri_ms = (time.perf_counter() - t0) * 1e3

    fwd_abs, fwd_rel = _err_stats(out_tri.detach(), out_ref.detach())
    sf_abs, _ = _err_stats(sf_tri.detach(), sf_ref.detach())
    dq_abs, _ = _err_stats(q_tri.grad, q_ref.grad)
    dk_abs, _ = _err_stats(k_tri.grad, k_ref.grad)
    dv_abs, _ = _err_stats(v_tri.grad, v_ref.grad)
    dg_abs, _ = _err_stats(g_tri.grad, g_ref.grad)
    db_abs, _ = _err_stats(b_tri.grad, b_ref.grad)
    ds0_abs, _ = _err_stats(s0_tri.grad, s0_ref.grad)

    assert fwd_abs < 1e-4 and sf_abs < 1e-4
    assert max(dq_abs, dk_abs, dv_abs, dg_abs, db_abs, ds0_abs) < 1e-4

    # Emitted CUDA C++ live execution
    cuda_msg = "nvcc unavailable"
    if cuda_lib is not None:
        launch = cuda_lib.launch_kda_gated_delta
        launch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p,
        ]
        launch.restype = ctypes.c_int
        out_cuda = torch.empty((B, H, T, Dv), device=device, dtype=torch.float32)
        sf_cuda = torch.empty((B, H, Dk, Dv), device=device, dtype=torch.float32)
        stream_ptr = torch.cuda.current_stream().cuda_stream
        rc = launch(
            q_base.data_ptr(), k_base.data_ptr(), v_base.data_ptr(), g_base.data_ptr(),
            b_base.data_ptr(), s0_base.data_ptr(), out_cuda.data_ptr(), sf_cuda.data_ptr(),
            B * H, T, Dk, Dv, stream_ptr,
        )
        assert rc == 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        rc = launch(
            q_base.data_ptr(), k_base.data_ptr(), v_base.data_ptr(), g_base.data_ptr(),
            b_base.data_ptr(), s0_base.data_ptr(), out_cuda.data_ptr(), sf_cuda.data_ptr(),
            B * H, T, Dk, Dv, stream_ptr,
        )
        torch.cuda.synchronize()
        cuda_ms = (time.perf_counter() - t0) * 1e3
        assert rc == 0
        cu_abs, _ = _err_stats(out_cuda, out_ref.detach())
        cu_tri_abs, _ = _err_stats(out_cuda, out_tri.detach())
        assert cu_abs < 1e-4 and cu_tri_abs < 1e-4
        cuda_msg = f"CUDA fwd vs ref max_abs={cu_abs:.2e}, CUDA vs Triton TIM={cu_tri_abs:.2e} ({cuda_ms:.3f} ms)"

    print(
        f"\n  [GPU:kda_gated_delta] Triton fwd max_abs={fwd_abs:.2e} (rel={fwd_rel:.2e}, s_final={sf_abs:.2e}), "
        f"bwd max(dQ={dq_abs:.2e}, dK={dk_abs:.2e}, dV={dv_abs:.2e}, dG={dg_abs:.2e}, dBeta={db_abs:.2e}, dS0={ds0_abs:.2e}) "
        f"({tri_ms:.3f} ms) | {cuda_msg}"
    )
