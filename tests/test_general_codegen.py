# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for General AST -> SSA / Halide-Tiled IR -> Reverse-Mode AD -> Dual GPU Codegen."""

from __future__ import annotations

import ctypes
import importlib.util
from pathlib import Path
import subprocess
import sys
import time
import pytest
import torch

from vane.backends.general_codegen import emit_general_cuda, emit_general_dual, emit_general_triton
from vane.backends.lachesis_lean import emit_lachesis_lean
from vane.ir import lower_to_ir
from vane.parser import parse_file, parse_source
from vane.ptx_audit import audit_cuda_and_ptx, find_nvcc
from vane.ssa import build_reverse_mode_ad, lower_kernel_to_ssa
from vane.verify import verify_module

ROOT = Path(__file__).resolve().parent.parent
KERN_DIR = ROOT / "examples" / "kernels"

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for live general codegen tests")


def _load_module_from_source(source: str, mod_name: str, tmp_path: Path):
    py_path = tmp_path / f"{mod_name}.py"
    py_path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(mod_name, py_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _compile_cuda_so(cuda_source: str, name: str, tmp_path: Path) -> ctypes.CDLL:
    nvcc = find_nvcc()
    assert nvcc is not None, "nvcc not found (checked PATH and /usr/local/cuda/bin/nvcc)"
    cu_path = tmp_path / f"{name}.cu"
    so_path = tmp_path / f"lib{name}.so"
    cu_path.write_text(cuda_source, encoding="utf-8")
    proc = subprocess.run(
        [nvcc, "-arch=sm_86", "-O3", "--shared", "-Xcompiler", "-fPIC", str(cu_path), "-o", str(so_path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"nvcc shared build failed for {name}:\n{proc.stderr}\n--- SOURCE ---\n{cuda_source}"
    return ctypes.CDLL(str(so_path))


def _err_stats(actual: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    diff = (actual.to(torch.float64) - ref.to(torch.float64)).abs()
    max_abs = float(diff.max().item())
    rel = float(max_abs / max(1e-6, float(ref.to(torch.float64).abs().max().item())))
    return max_abs, rel


def _pack_signed_int4(q_int8: torch.Tensor) -> torch.Tensor:
    assert q_int8.shape[-1] % 2 == 0
    lo = (q_int8[..., 0::2].to(torch.int32) & 0xF).to(torch.uint8)
    hi = (q_int8[..., 1::2].to(torch.int32) & 0xF).to(torch.uint8)
    return (lo | (hi << 4)).contiguous()


# ---------------------------------------------------------------------------
# 1. Custom Kernel Example 1: geglu_rmsnorm_residual.vane
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("M,H", [(16, 256), (12, 192)])
def test_geglu_rmsnorm_residual_end_to_end_gpu(tmp_path: Path, M: int, H: int):
    vane_path = KERN_DIR / "geglu_rmsnorm_residual.vane"

    # (a) ./vanec check passes
    chk = subprocess.run(
        [sys.executable, "-m", "vane", "check", str(vane_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert chk.returncode == 0, f"vanec check failed:\n{chk.stderr}"
    assert "OK:" in chk.stdout

    # (b) SSA lowering + Reverse-Mode AD graph
    mod_ir = lower_to_ir(parse_file(vane_path))
    assert verify_module(mod_ir).ok
    kern = mod_ir.kernels["geglu_rmsnorm_residual"]
    sched = mod_ir.schedule_for(kern.name)
    vc = mod_ir.verify_for(kern.name)

    ssa_fn = lower_kernel_to_ssa(kern, sched)
    bwd_graph = build_reverse_mode_ad(ssa_fn)
    assert len(ssa_fn.ops) >= 8
    assert len(bwd_graph.backward_ops) >= 15
    assert ssa_fn.schedule.block_size == 128
    assert ssa_fn.schedule.use_smem is True
    assert ssa_fn.schedule.match_reduction == "tree_fp32"
    assert all(bwd_graph.input_grads[k] is not None for k in ("x", "gate", "residual", "gamma"))
    assert bwd_graph.needs_batch_reduce["gamma"] is True
    assert bwd_graph.needs_batch_reduce["x"] is False

    # (c) Dual codegen + nvcc PTX 0-spill audit + .so compilation
    cuda_src, triton_src = emit_general_dual(kern, sched=sched, vc=vc)
    assert "geglu_rmsnorm_residual_cuda_kernel" in cuda_src
    assert "launch_geglu_rmsnorm_residual_cuda" in cuda_src

    audit = audit_cuda_and_ptx(kern, cuda_src, vc=vc, arch="sm_86", run_nvcc=True)
    assert audit.passed, f"PTX audit failed: {audit.findings}"
    assert audit.ptx_compiled, "Expected real nvcc PTX compilation"
    assert audit.local_spill_bytes == 0, f"Register spill detected: {audit.local_spill_bytes} B"
    assert audit.predicated_barriers == 0, f"Predicated bar.sync detected: {audit.predicated_barriers}"
    assert audit.barrier_count >= 2

    # Also verify Lachesis Lean 4 emission stays clean
    lean_art = emit_lachesis_lean(kern, vc, audit, standalone=True)
    assert f"theorem {kern.name}_zero_register_spill" in lean_art.lean_source

    cuda_lib = _compile_cuda_so(cuda_src, f"geglu_rmsnorm_residual_{H}", tmp_path)
    tri_mod = _load_module_from_source(triton_src, f"vane_geglu_rmsnorm_residual_{H}", tmp_path)

    # (d) Live GPU Forward: CUDA vs Triton vs PyTorch FP32/FP64 reference
    torch.manual_seed(42 + H)
    device = torch.device("cuda")
    eps = 1e-6

    x_base = torch.randn(M, H, device=device, dtype=torch.float32) * 0.6
    gate_base = torch.randn(M, H, device=device, dtype=torch.float32) * 0.8
    res_base = torch.randn(M, H, device=device, dtype=torch.float32) * 0.5
    gamma_base = torch.randn(H, device=device, dtype=torch.float32) * 0.4 + 1.0
    grad_out = torch.randn(M, H, device=device, dtype=torch.float32)

    # PyTorch FP64 gold reference (also check against FP32)
    x_ref64 = x_base.to(torch.float64).detach().requires_grad_(True)
    g_ref64 = gate_base.to(torch.float64).detach().requires_grad_(True)
    r_ref64 = res_base.to(torch.float64).detach().requires_grad_(True)
    gm_ref64 = gamma_base.to(torch.float64).detach().requires_grad_(True)

    h_ref = x_ref64 + r_ref64
    inv_rms_ref = torch.rsqrt(h_ref.pow(2).mean(dim=-1, keepdim=True) + eps)
    xn_ref = h_ref * inv_rms_ref * gm_ref64
    y_ref64 = torch.nn.functional.gelu(g_ref64, approximate="tanh") * xn_ref
    dx_ref, dg_ref, dr_ref, dgm_ref = torch.autograd.grad(
        y_ref64, (x_ref64, g_ref64, r_ref64, gm_ref64), grad_out.to(torch.float64)
    )

    # Triton Forward + Backward on live GPU
    x_tri = x_base.clone().detach().requires_grad_(True)
    g_tri = gate_base.clone().detach().requires_grad_(True)
    r_tri = res_base.clone().detach().requires_grad_(True)
    gm_tri = gamma_base.clone().detach().requires_grad_(True)

    # Warmup
    tri_mod.geglu_rmsnorm_residual(
        x_base.clone().requires_grad_(True),
        gate_base.clone().requires_grad_(True),
        res_base.clone().requires_grad_(True),
        gamma_base.clone().requires_grad_(True),
    ).backward(grad_out)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    y_tri = tri_mod.geglu_rmsnorm_residual(x_tri, g_tri, r_tri, gm_tri)
    y_tri.backward(grad_out)
    torch.cuda.synchronize()
    tri_ms = (time.perf_counter() - t0) * 1e3

    # CUDA .so Forward on live GPU
    launch = cuda_lib.launch_geglu_rmsnorm_residual_cuda
    launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    launch.restype = None
    y_cuda = torch.empty((M, H), device=device, dtype=torch.float32)
    stream_ptr = torch.cuda.current_stream().cuda_stream

    launch(
        x_base.data_ptr(), gate_base.data_ptr(), res_base.data_ptr(), gamma_base.data_ptr(),
        y_cuda.data_ptr(), M, H, stream_ptr,
    )
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    launch(
        x_base.data_ptr(), gate_base.data_ptr(), res_base.data_ptr(), gamma_base.data_ptr(),
        y_cuda.data_ptr(), M, H, stream_ptr,
    )
    torch.cuda.synchronize()
    cuda_ms = (time.perf_counter() - t0) * 1e3

    # Verify numerical accuracy (< 1e-4)
    tri_fwd_abs, _ = _err_stats(y_tri.detach(), y_ref64.detach())
    cu_fwd_abs, _ = _err_stats(y_cuda, y_ref64.detach())
    cu_tri_abs, _ = _err_stats(y_cuda, y_tri.detach())

    dx_abs, _ = _err_stats(x_tri.grad, dx_ref)
    dg_abs, _ = _err_stats(g_tri.grad, dg_ref)
    dr_abs, _ = _err_stats(r_tri.grad, dr_ref)
    dgm_abs, _ = _err_stats(gm_tri.grad, dgm_ref)

    assert tri_fwd_abs < 1e-4, f"Triton fwd error too large: {tri_fwd_abs}"
    assert cu_fwd_abs < 1e-4, f"CUDA fwd error too large: {cu_fwd_abs}"
    assert cu_tri_abs < 1e-4, f"CUDA vs Triton drift too large: {cu_tri_abs}"
    assert max(dx_abs, dg_abs, dr_abs, dgm_abs) < 1e-4, (
        f"Backward grad errors too large: dX={dx_abs}, dGate={dg_abs}, dRes={dr_abs}, dGamma={dgm_abs}"
    )

    print(
        f"\n  [GEN-GPU:geglu_rmsnorm_residual ({M}x{H})] .local_spill={audit.local_spill_bytes}B, "
        f"barriers={audit.barrier_count} (pred={audit.predicated_barriers}) | "
        f"fwd CUDA_vs_ref={cu_fwd_abs:.2e}, Tri_vs_ref={tri_fwd_abs:.2e}, CUDA_vs_Tri={cu_tri_abs:.2e} "
        f"(CUDA {cuda_ms:.3f}ms, Tri {tri_ms:.3f}ms) | "
        f"bwd dX={dx_abs:.2e}, dGate={dg_abs:.2e}, dRes={dr_abs:.2e}, dGamma={dgm_abs:.2e}"
    )


# ---------------------------------------------------------------------------
# 2. Custom Kernel Example 2: scaled_silu_gate_norm.vane
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("M,H", [(16, 256), (12, 192)])
def test_scaled_silu_gate_norm_end_to_end_gpu(tmp_path: Path, M: int, H: int):
    vane_path = KERN_DIR / "scaled_silu_gate_norm.vane"

    # (a) ./vanec check passes
    chk = subprocess.run(
        [sys.executable, "-m", "vane", "check", str(vane_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert chk.returncode == 0, f"vanec check failed:\n{chk.stderr}"
    assert "OK:" in chk.stdout

    # (b) SSA lowering + Reverse-Mode AD graph
    mod_ir = lower_to_ir(parse_file(vane_path))
    assert verify_module(mod_ir).ok
    kern = mod_ir.kernels["scaled_silu_gate_norm"]
    sched = mod_ir.schedule_for(kern.name)
    vc = mod_ir.verify_for(kern.name)

    assert kern.kernel_kind == "generic"
    ssa_fn = lower_kernel_to_ssa(kern, sched)
    bwd_graph = build_reverse_mode_ad(ssa_fn)
    assert len(ssa_fn.ops) >= 6
    assert len(bwd_graph.backward_ops) >= 10
    assert all(bwd_graph.input_grads[k] is not None for k in ("x", "gate", "bias"))
    assert bwd_graph.needs_batch_reduce["bias"] is True

    # (c) Dual codegen + nvcc PTX 0-spill audit + .so compilation
    cuda_src, triton_src = emit_general_dual(kern, sched=sched, vc=vc)
    assert "scaled_silu_gate_norm_cuda_kernel" in cuda_src
    assert "launch_scaled_silu_gate_norm_cuda" in cuda_src

    audit = audit_cuda_and_ptx(kern, cuda_src, vc=vc, arch="sm_86", run_nvcc=True)
    assert audit.passed, f"PTX audit failed: {audit.findings}"
    assert audit.ptx_compiled
    assert audit.local_spill_bytes == 0, f"Register spill detected: {audit.local_spill_bytes} B"
    assert audit.predicated_barriers == 0
    assert audit.barrier_count >= 4

    cuda_lib = _compile_cuda_so(cuda_src, f"scaled_silu_gate_norm_{H}", tmp_path)
    tri_mod = _load_module_from_source(triton_src, f"vane_scaled_silu_gate_norm_{H}", tmp_path)

    # (d) Live GPU Forward & Backward parity vs PyTorch FP64 reference
    torch.manual_seed(1337 + H)
    device = torch.device("cuda")
    scale = 0.5
    inv_temp = 1.25

    x_base = torch.randn(M, H, device=device, dtype=torch.float32) * 0.7
    gate_base = torch.randn(M, H, device=device, dtype=torch.float32) * 0.9
    bias_base = torch.randn(H, device=device, dtype=torch.float32) * 0.3
    grad_out = torch.randn(M, H, device=device, dtype=torch.float32)

    x_ref64 = x_base.to(torch.float64).detach().requires_grad_(True)
    g_ref64 = gate_base.to(torch.float64).detach().requires_grad_(True)
    b_ref64 = bias_base.to(torch.float64).detach().requires_grad_(True)

    logits_ref = (scale * x_ref64 * torch.nn.functional.silu(g_ref64)) * inv_temp
    y_ref64 = torch.softmax(logits_ref, dim=-1) + b_ref64
    dx_ref, dg_ref, db_ref = torch.autograd.grad(
        y_ref64, (x_ref64, g_ref64, b_ref64), grad_out.to(torch.float64)
    )

    # Triton fwd + bwd
    tri_mod.scaled_silu_gate_norm(
        x_base.clone().requires_grad_(True),
        gate_base.clone().requires_grad_(True),
        bias_base.clone().requires_grad_(True),
    ).backward(grad_out)
    torch.cuda.synchronize()

    x_tri = x_base.clone().detach().requires_grad_(True)
    g_tri = gate_base.clone().detach().requires_grad_(True)
    b_tri = bias_base.clone().detach().requires_grad_(True)
    t0 = time.perf_counter()
    y_tri = tri_mod.scaled_silu_gate_norm(x_tri, g_tri, b_tri)
    y_tri.backward(grad_out)
    torch.cuda.synchronize()
    tri_ms = (time.perf_counter() - t0) * 1e3

    # CUDA .so fwd
    launch = cuda_lib.launch_scaled_silu_gate_norm_cuda
    launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    launch.restype = None
    y_cuda = torch.empty((M, H), device=device, dtype=torch.float32)
    stream_ptr = torch.cuda.current_stream().cuda_stream

    launch(x_base.data_ptr(), gate_base.data_ptr(), bias_base.data_ptr(), y_cuda.data_ptr(), M, H, stream_ptr)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    launch(x_base.data_ptr(), gate_base.data_ptr(), bias_base.data_ptr(), y_cuda.data_ptr(), M, H, stream_ptr)
    torch.cuda.synchronize()
    cuda_ms = (time.perf_counter() - t0) * 1e3

    tri_fwd_abs, _ = _err_stats(y_tri.detach(), y_ref64.detach())
    cu_fwd_abs, _ = _err_stats(y_cuda, y_ref64.detach())
    cu_tri_abs, _ = _err_stats(y_cuda, y_tri.detach())

    dx_abs, _ = _err_stats(x_tri.grad, dx_ref)
    dg_abs, _ = _err_stats(g_tri.grad, dg_ref)
    db_abs, _ = _err_stats(b_tri.grad, db_ref)

    assert tri_fwd_abs < 1e-4
    assert cu_fwd_abs < 1e-4
    assert cu_tri_abs < 1e-4
    assert max(dx_abs, dg_abs, db_abs) < 1e-4

    print(
        f"\n  [GEN-GPU:scaled_silu_gate_norm ({M}x{H})] .local_spill={audit.local_spill_bytes}B, "
        f"barriers={audit.barrier_count} (pred={audit.predicated_barriers}) | "
        f"fwd CUDA_vs_ref={cu_fwd_abs:.2e}, Tri_vs_ref={tri_fwd_abs:.2e}, CUDA_vs_Tri={cu_tri_abs:.2e} "
        f"(CUDA {cuda_ms:.3f}ms, Tri {tri_ms:.3f}ms) | "
        f"bwd dX={dx_abs:.2e}, dGate={dg_abs:.2e}, dBias={db_abs:.2e}"
    )


# ---------------------------------------------------------------------------
# 3. Extended General Op Coverage: layernorm + geglu + tanh + clamp + relu +
#    abs + log + pow + max + min + reduce(sum|max|mean) + ternary on live GPU
# ---------------------------------------------------------------------------

def test_general_rich_ops_layernorm_geglu_reductions_gpu(tmp_path: Path):
    src = """
kernel custom_layernorm_geglu_mix<H=128, BLOCK_SIZE=128, EPS=1e-5>(
  x: f32[M, H],
  gate: f32[M, H],
  w: f32[H],
  b: f32[H]
) -> f32[M, H] {
  let ln = layernorm(x, w, b, eps=EPS)
  let act = geglu(clamp(gate, -3.0, 3.0), ln)
  let row_m = reduce(mean, act, axis=1)
  let row_mx = reduce(max, x, axis=1)
  let pos = log(abs(x) + 1.0)
  let blended = tanh(act - row_m) + 0.1 * relu(pos) + 0.05 * max(x, gate) - 0.05 * min(x, gate) + 0.02 * row_mx
  return blended
}
"""
    mod_ir = lower_to_ir(parse_source(src))
    kern = mod_ir.kernels["custom_layernorm_geglu_mix"]
    cuda_src, triton_src = emit_general_dual(kern)

    audit = audit_cuda_and_ptx(kern, cuda_src, arch="sm_86", run_nvcc=True)
    assert audit.passed
    assert audit.local_spill_bytes == 0, f"Spill detected: {audit.local_spill_bytes} B"
    assert audit.predicated_barriers == 0

    cuda_lib = _compile_cuda_so(cuda_src, "custom_layernorm_geglu_mix", tmp_path)
    tri_mod = _load_module_from_source(triton_src, "vane_custom_layernorm_geglu_mix", tmp_path)

    torch.manual_seed(99)
    M, H = 8, 128
    device = torch.device("cuda")
    x_b = torch.randn(M, H, device=device, dtype=torch.float32) * 0.8
    g_b = torch.randn(M, H, device=device, dtype=torch.float32) * 0.8
    w_b = torch.randn(H, device=device, dtype=torch.float32) * 0.3 + 1.0
    b_b = torch.randn(H, device=device, dtype=torch.float32) * 0.2
    go = torch.randn(M, H, device=device, dtype=torch.float32)

    # PyTorch FP64 reference
    xr = x_b.to(torch.float64).detach().requires_grad_(True)
    gr = g_b.to(torch.float64).detach().requires_grad_(True)
    wr = w_b.to(torch.float64).detach().requires_grad_(True)
    br = b_b.to(torch.float64).detach().requires_grad_(True)
    mu = xr.mean(dim=-1, keepdim=True)
    inv_std = torch.rsqrt((xr - mu).pow(2).mean(dim=-1, keepdim=True) + 1e-5)
    ln = (xr - mu) * inv_std * wr + br
    act = torch.nn.functional.gelu(torch.clamp(gr, -3.0, 3.0), approximate="tanh") * ln
    row_m = act.mean(dim=-1, keepdim=True)
    row_mx = xr.max(dim=-1, keepdim=True).values
    pos = torch.log(torch.abs(xr) + 1.0)
    y_ref = torch.tanh(act - row_m) + 0.1 * torch.relu(pos) + 0.05 * torch.maximum(xr, gr) - 0.05 * torch.minimum(xr, gr) + 0.02 * row_mx
    dx_r, dg_r, dw_r, db_r = torch.autograd.grad(y_ref, (xr, gr, wr, br), go.to(torch.float64))

    # Triton fwd + bwd
    xt = x_b.clone().detach().requires_grad_(True)
    gt = g_b.clone().detach().requires_grad_(True)
    wt = w_b.clone().detach().requires_grad_(True)
    bt = b_b.clone().detach().requires_grad_(True)
    y_tri = tri_mod.custom_layernorm_geglu_mix(xt, gt, wt, bt)
    y_tri.backward(go)

    # CUDA fwd
    launch = cuda_lib.launch_custom_layernorm_geglu_mix_cuda
    launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    launch.restype = None
    y_cu = torch.empty((M, H), device=device, dtype=torch.float32)
    launch(x_b.data_ptr(), g_b.data_ptr(), w_b.data_ptr(), b_b.data_ptr(), y_cu.data_ptr(), M, H, torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    cu_err, _ = _err_stats(y_cu, y_ref.detach())
    tri_err, _ = _err_stats(y_tri.detach(), y_ref.detach())
    cu_tri, _ = _err_stats(y_cu, y_tri.detach())
    dx_e, _ = _err_stats(xt.grad, dx_r)
    dg_e, _ = _err_stats(gt.grad, dg_r)
    dw_e, _ = _err_stats(wt.grad, dw_r)
    db_e, _ = _err_stats(bt.grad, db_r)

    assert max(cu_err, tri_err, cu_tri) < 1e-4
    assert max(dx_e, dg_e, dw_e, db_e) < 1e-4

    print(
        f"\n  [GEN-GPU:custom_layernorm_geglu_mix] .local_spill={audit.local_spill_bytes}B | "
        f"fwd CUDA={cu_err:.2e}, Tri={tri_err:.2e}, diff={cu_tri:.2e} | "
        f"bwd dX={dx_e:.2e}, dGate={dg_e:.2e}, dW={dw_e:.2e}, dB={db_e:.2e}"
    )


# ---------------------------------------------------------------------------
# 4. 1D [N] Elementwise Kernel (CUDA + Triton fwd + bwd + pow + swiglu + if)
# ---------------------------------------------------------------------------

def test_general_1d_elementwise_swiglu_pow_gpu(tmp_path: Path):
    src = """
kernel vec1d_swiglu_pow<BLOCK_SIZE=128>(
  a: f32[N],
  b: f32[N]
) -> f32[N] {
  let base = abs(a) + 0.5
  let p = pow(base, 1.5)
  let g = swiglu(a, b)
  let out = (a > 0.0) ? (g + 0.2 * p) : (g - 0.1 * sqrt(base))
  return out
}
"""
    mod_ir = lower_to_ir(parse_source(src))
    kern = mod_ir.kernels["vec1d_swiglu_pow"]
    cuda_src, triton_src = emit_general_dual(kern)

    audit = audit_cuda_and_ptx(kern, cuda_src, arch="sm_86", run_nvcc=True)
    assert audit.passed
    assert audit.local_spill_bytes == 0

    cuda_lib = _compile_cuda_so(cuda_src, "vec1d_swiglu_pow", tmp_path)
    tri_mod = _load_module_from_source(triton_src, "vane_vec1d_swiglu_pow", tmp_path)

    torch.manual_seed(2026)
    N = 1000
    device = torch.device("cuda")
    # Avoid exact 0.0 so subgradient is unambiguous
    a_b = torch.randn(N, device=device, dtype=torch.float32) * 0.9
    a_b = torch.where(a_b.abs() < 0.05, a_b + 0.2, a_b)
    b_b = torch.randn(N, device=device, dtype=torch.float32) * 0.7
    go = torch.randn(N, device=device, dtype=torch.float32)

    ar = a_b.to(torch.float64).detach().requires_grad_(True)
    br = b_b.to(torch.float64).detach().requires_grad_(True)
    base_r = torch.abs(ar) + 0.5
    p_r = torch.pow(base_r, 1.5)
    g_r = torch.nn.functional.silu(ar) * br
    y_ref = torch.where(ar > 0.0, g_r + 0.2 * p_r, g_r - 0.1 * torch.sqrt(base_r))
    da_r, db_r = torch.autograd.grad(y_ref, (ar, br), go.to(torch.float64))

    at = a_b.clone().detach().requires_grad_(True)
    bt = b_b.clone().detach().requires_grad_(True)
    y_tri = tri_mod.vec1d_swiglu_pow(at, bt)
    y_tri.backward(go)

    launch = cuda_lib.launch_vec1d_swiglu_pow_cuda
    launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
    launch.restype = None
    y_cu = torch.empty((N,), device=device, dtype=torch.float32)
    launch(a_b.data_ptr(), b_b.data_ptr(), y_cu.data_ptr(), N, torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    cu_err, _ = _err_stats(y_cu, y_ref.detach())
    tri_err, _ = _err_stats(y_tri.detach(), y_ref.detach())
    da_e, _ = _err_stats(at.grad, da_r)
    db_e, _ = _err_stats(bt.grad, db_r)

    assert max(cu_err, tri_err) < 1e-4
    assert max(da_e, db_e) < 1e-4

    print(
        f"\n  [GEN-GPU:vec1d_swiglu_pow (N={N})] .local_spill={audit.local_spill_bytes}B | "
        f"fwd CUDA={cu_err:.2e}, Tri={tri_err:.2e} | bwd dA={da_e:.2e}, dB={db_e:.2e}"
    )


# ---------------------------------------------------------------------------
# 5. General Quantized INT4 dequant + dot + RMSNorm + GeGLU Kernel on live GPU
# ---------------------------------------------------------------------------

def test_general_quant_dequant_dot_geglu_gpu(tmp_path: Path):
    src = """
kernel custom_qint4_geglu_proj<H=128, N=64, G=32, BLOCK_SIZE=64, EPS=1e-6>(
  x: f32[M, H],
  gamma: f32[H],
  wg_q: int4[N, H / 2],
  sg: f32[N, H / G],
  wu_q: int4[N, H / 2],
  su: f32[N, H / G]
) -> f32[M, N] {
  let xn = rmsnorm(x, gamma, eps=EPS)
  tile k in 0..H step G {
    let wg = dequant(wg_q, sg, group=G, codec=int4)
    let wu = dequant(wu_q, su, group=G, codec=int4)
    let g = dot(xn, wg)
    let u = dot(xn, wu)
    let y = geglu(g, u)
  }
  return y
}
"""
    mod_ir = lower_to_ir(parse_source(src))
    kern = mod_ir.kernels["custom_qint4_geglu_proj"]
    cuda_src, triton_src = emit_general_dual(kern)

    audit = audit_cuda_and_ptx(kern, cuda_src, arch="sm_86", run_nvcc=True)
    assert audit.passed
    assert audit.local_spill_bytes == 0

    cuda_lib = _compile_cuda_so(cuda_src, "custom_qint4_geglu_proj", tmp_path)
    tri_mod = _load_module_from_source(triton_src, "vane_custom_qint4_geglu_proj", tmp_path)

    torch.manual_seed(314)
    M, H, N, G = 8, 128, 64, 32
    device = torch.device("cuda")
    x_b = torch.randn(M, H, device=device, dtype=torch.float32) * 0.5
    gm_b = torch.randn(H, device=device, dtype=torch.float32) * 0.4 + 1.0
    wg_i = torch.randint(-8, 8, (N, H), device=device, dtype=torch.int8)
    wu_i = torch.randint(-8, 8, (N, H), device=device, dtype=torch.int8)
    sg = torch.rand(N, H // G, device=device, dtype=torch.float32) * 0.08 + 0.02
    su = torch.rand(N, H // G, device=device, dtype=torch.float32) * 0.08 + 0.02
    wg_q = _pack_signed_int4(wg_i)
    wu_q = _pack_signed_int4(wu_i)
    go = torch.randn(M, N, device=device, dtype=torch.float32)

    wg_fp = wg_i.to(torch.float64) * sg.to(torch.float64).repeat_interleave(G, dim=1)
    wu_fp = wu_i.to(torch.float64) * su.to(torch.float64).repeat_interleave(G, dim=1)
    xr = x_b.to(torch.float64).detach().requires_grad_(True)
    gmr = gm_b.to(torch.float64).detach().requires_grad_(True)
    xn_r = xr * torch.rsqrt(xr.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * gmr
    y_ref = torch.nn.functional.gelu(xn_r @ wg_fp.t(), approximate="tanh") * (xn_r @ wu_fp.t())
    dx_r, dgm_r = torch.autograd.grad(y_ref, (xr, gmr), go.to(torch.float64))

    xt = x_b.clone().detach().requires_grad_(True)
    gmt = gm_b.clone().detach().requires_grad_(True)
    y_tri = tri_mod.custom_qint4_geglu_proj(xt, gmt, wg_q, sg, wu_q, su)
    y_tri.backward(go)

    launch = cuda_lib.launch_custom_qint4_geglu_proj_cuda
    launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    launch.restype = None
    y_cu = torch.empty((M, N), device=device, dtype=torch.float32)
    launch(
        x_b.data_ptr(), gm_b.data_ptr(), wg_q.data_ptr(), sg.data_ptr(), wu_q.data_ptr(), su.data_ptr(),
        y_cu.data_ptr(), M, H, N, torch.cuda.current_stream().cuda_stream,
    )
    torch.cuda.synchronize()

    cu_err, _ = _err_stats(y_cu, y_ref.detach())
    tri_err, _ = _err_stats(y_tri.detach(), y_ref.detach())
    cu_tri, _ = _err_stats(y_cu, y_tri.detach())
    dx_e, _ = _err_stats(xt.grad, dx_r)
    dgm_e, _ = _err_stats(gmt.grad, dgm_r)

    assert max(cu_err, tri_err, cu_tri) < 1e-4
    assert max(dx_e, dgm_e) < 1e-4

    print(
        f"\n  [GEN-GPU:custom_qint4_geglu_proj ({M}x{H}->{N})] .local_spill={audit.local_spill_bytes}B | "
        f"fwd CUDA={cu_err:.2e}, Tri={tri_err:.2e}, diff={cu_tri:.2e} | "
        f"bwd dX={dx_e:.2e}, dGamma={dgm_e:.2e}"
    )


# ---------------------------------------------------------------------------
# 6. 1D [N] Kernel With Reductions + IfStmt + Scalar Runtime Arg + IR Dump
# ---------------------------------------------------------------------------

def test_general_1d_reduction_if_and_scalar_arg_gpu(tmp_path: Path):
    src = """
kernel vec1d_norm_shift<BLOCK_SIZE=128, EPS=1e-6>(
  x: f32[N],
  w: f32[N],
  alpha: f32
) -> f32[N] {
  let xn = rmsnorm(x, w, eps=EPS)
  let p = softmax(xn * alpha)
  let acc = p
  if x > 0.0 {
    acc += 0.25 * xn
  } else {
    acc -= 0.1 * xn
  }
  return acc
}
"""
    mod_ir = lower_to_ir(parse_source(src))
    kern = mod_ir.kernels["vec1d_norm_shift"]
    ssa_fn = lower_kernel_to_ssa(kern)
    bwd = build_reverse_mode_ad(ssa_fn)
    assert "ssa.kernel @vec1d_norm_shift" in ssa_fn.format_ir()
    assert "ssa.backward @vec1d_norm_shift" in bwd.format_ir()

    cuda_src, triton_src = emit_general_dual(kern)
    audit = audit_cuda_and_ptx(kern, cuda_src, arch="sm_86", run_nvcc=True)
    assert audit.passed
    assert audit.local_spill_bytes == 0
    assert audit.predicated_barriers == 0

    cuda_lib = _compile_cuda_so(cuda_src, "vec1d_norm_shift", tmp_path)
    tri_mod = _load_module_from_source(triton_src, "vane_vec1d_norm_shift", tmp_path)

    torch.manual_seed(77)
    N = 192
    alpha = 1.4
    device = torch.device("cuda")
    x_b = torch.randn(N, device=device, dtype=torch.float32) * 0.8
    x_b = torch.where(x_b.abs() < 0.05, x_b + 0.2, x_b)
    w_b = torch.randn(N, device=device, dtype=torch.float32) * 0.3 + 1.0
    go = torch.randn(N, device=device, dtype=torch.float32)

    xr = x_b.to(torch.float64).detach().requires_grad_(True)
    wr = w_b.to(torch.float64).detach().requires_grad_(True)
    xn_r = xr * torch.rsqrt(xr.pow(2).mean() + 1e-6) * wr
    p_r = torch.softmax(xn_r * alpha, dim=0)
    y_ref = torch.where(xr > 0.0, p_r + 0.25 * xn_r, p_r - 0.1 * xn_r)
    dx_r, dw_r = torch.autograd.grad(y_ref, (xr, wr), go.to(torch.float64))

    xt = x_b.clone().detach().requires_grad_(True)
    wt = w_b.clone().detach().requires_grad_(True)
    y_tri = tri_mod.vec1d_norm_shift(xt, wt, alpha)
    y_tri.backward(go)

    launch = cuda_lib.launch_vec1d_norm_shift_cuda
    launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p,
    ]
    launch.restype = None
    y_cu = torch.empty((N,), device=device, dtype=torch.float32)
    launch(x_b.data_ptr(), w_b.data_ptr(), alpha, y_cu.data_ptr(), N, torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    cu_err, _ = _err_stats(y_cu, y_ref.detach())
    tri_err, _ = _err_stats(y_tri.detach(), y_ref.detach())
    cu_tri, _ = _err_stats(y_cu, y_tri.detach())
    dx_e, _ = _err_stats(xt.grad, dx_r)
    dw_e, _ = _err_stats(wt.grad, dw_r)

    assert max(cu_err, tri_err, cu_tri) < 1e-4
    assert max(dx_e, dw_e) < 1e-4

    print(
        f"\n  [GEN-GPU:vec1d_norm_shift (N={N})] .local_spill={audit.local_spill_bytes}B, "
        f"barriers={audit.barrier_count} (pred={audit.predicated_barriers}) | "
        f"fwd CUDA={cu_err:.2e}, Tri={tri_err:.2e}, diff={cu_tri:.2e} | bwd dX={dx_e:.2e}, dW={dw_e:.2e}"
    )

