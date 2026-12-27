# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""Live numerical parity & latency benchmark engine for `vanec parity <file.vane>`.

Supports:
  - All 3 flagship Vane kernels:
      * `rmsnorm_swiglu_int4`
      * `kvbits_cyclic_attn`
      * `kda_gated_delta`
  - Arbitrary general `.vane` kernels (e.g. `geglu_rmsnorm_residual.vane`,
    `scaled_silu_gate_norm.vane`, custom 1D/2D/quantized dot kernels) via
    `lower_kernel_to_ssa` + dynamic PyTorch FP64 SSA reference interpretation,
    live CUDA `.so` compilation via `nvcc`, Triton + PyTorch autograd execution,
    PTX 0-spill safety auditing, and optional x86_64 AVX2/FMA C++17 CPU parity.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import importlib.util
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

from .backends.multi_target import emit_cpu_avx
from .backends.zero_tim import emit_dual
from .ir import KernelIR, ScheduleIR, VerifyContractIR, eval_const_expr, lower_to_ir
from .parser import parse_file
from .ptx_audit import PTXAuditReport, audit_cuda_and_ptx, find_nvcc
from .ssa import SSAFunction, SSAOp, lower_kernel_to_ssa
from .verify import verify_module


@dataclass
class ParityResult:
    """Numerical accuracy, PTX 0-spill audit, and latency summary for a Vane kernel."""

    kernel_name: str
    passed: bool
    fwd_cuda_vs_ref: Optional[float] = None
    fwd_triton_vs_ref: Optional[float] = None
    fwd_cuda_vs_triton: Optional[float] = None
    bwd_max_err: Optional[float] = None
    cpu_avx_max_err: Optional[float] = None
    cuda_ms: Optional[float] = None
    triton_ms: Optional[float] = None
    cpu_avx_ms: Optional[float] = None
    ptx_spill_bytes: int = 0
    details: str = ""


def _c_ident(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1)
    return re.sub(r"[^a-zA-Z0-9_]+", "_", s2).lower().strip("_")


def _load_python_module(source: str, mod_name: str, work_dir: Path) -> Any:
    py_path = work_dir / f"{mod_name}.py"
    py_path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(mod_name, py_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load generated Triton module `{mod_name}` from {py_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _compile_cuda_so(cuda_source: str, name: str, sm: str, work_dir: Path) -> Tuple[Optional[ctypes.CDLL], Optional[str]]:
    nvcc = find_nvcc()
    if nvcc is None:
        return None, "nvcc not found"
    cu_path = work_dir / f"{name}.cu"
    so_path = work_dir / f"lib{name}.so"
    cu_path.write_text(cuda_source, encoding="utf-8")
    proc = subprocess.run(
        [nvcc, f"-arch={sm}", "-O3", "--shared", "-Xcompiler", "-fPIC", str(cu_path), "-o", str(so_path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0 or not so_path.is_file():
        err = (proc.stderr or proc.stdout).strip()
        return None, f"nvcc shared build failed (rc={proc.returncode}): {err}"
    return ctypes.CDLL(str(so_path)), None


def _compile_cpu_avx_so(cpp_source: str, name: str, work_dir: Path) -> Tuple[Optional[ctypes.CDLL], Optional[str]]:
    gxx = shutil.which("g++")
    if gxx is None:
        return None, "g++ compiler not found"
    cpp_path = work_dir / f"{name}_cpu_avx.cpp"
    so_path = work_dir / f"lib{name}_cpu_avx.so"
    cpp_path.write_text(cpp_source, encoding="utf-8")
    proc = subprocess.run(
        [gxx, "-O3", "-mavx2", "-mfma", "-shared", "-fPIC", "-std=c++17", str(cpp_path), "-o", str(so_path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0 or not so_path.is_file():
        err = (proc.stderr or proc.stdout).strip()
        return None, f"g++ AVX2 shared build failed (rc={proc.returncode}): {err}"
    return ctypes.CDLL(str(so_path)), None


def _pack_signed_int4(torch_mod: Any, q_int8: Any) -> Any:
    """Pack signed INT4 values in [-8, 7] along last even dim into uint8 (lo nibble, hi nibble)."""
    assert q_int8.shape[-1] % 2 == 0
    lo = (q_int8[..., 0::2].to(torch_mod.int32) & 0xF).to(torch_mod.uint8)
    hi = (q_int8[..., 1::2].to(torch_mod.int32) & 0xF).to(torch_mod.uint8)
    return (lo | (hi << 4)).contiguous()


def _unpack_signed_int4_f64(torch_mod: Any, packed: Any) -> Any:
    """Unpack uint8 packed signed INT4 nibbles back into float64 values in [-8, 7]."""
    lo = (packed & 0xF).to(torch_mod.int32)
    lo = torch_mod.where(lo >= 8, lo - 16, lo)
    hi = ((packed >> 4) & 0xF).to(torch_mod.int32)
    hi = torch_mod.where(hi >= 8, hi - 16, hi)
    return torch_mod.stack([lo, hi], dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2).to(torch_mod.float64)


def _max_abs_err(torch_mod: Any, actual: Any, ref: Any) -> float:
    diff = (actual.detach().to(torch_mod.float64) - ref.detach().to(torch_mod.float64)).abs()
    return float(diff.max().item())


def _within_tol(val: Optional[float], tol: float) -> bool:
    if val is None:
        return True
    return math.isfinite(val) and val <= tol


def _bench_cuda(torch_mod: Any, fn, iters: int) -> float:
    fn()
    torch_mod.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch_mod.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3 / float(iters)


def _bench_cpu(fn, iters: int) -> float:
    fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1e3 / float(iters)


# ---------------------------------------------------------------------------
# Flagship Kernel 1: rmsnorm_swiglu_int4
# ---------------------------------------------------------------------------

def _run_rmsnorm_swiglu_int4(
    torch_mod: Any,
    kern: KernelIR,
    sched: Optional[ScheduleIR],
    vc: Optional[VerifyContractIR],
    dual_cuda_src: str,
    dual_triton_src: str,
    audit: PTXAuditReport,
    sm: str,
    iters: int,
    run_cpu_avx: bool,
    fp_tol_fwd: float,
    fp_tol_bwd: float,
    work_dir: Path,
) -> ParityResult:
    cname = _c_ident(kern.name)
    M = 16
    H = int(kern.params.get("H", 256))
    N = int(kern.params.get("N", 128))
    G = int(kern.params.get("G", kern.params.get("GROUP_SIZE", 32)))
    eps = float(kern.params.get("EPS", 1e-6))
    if H <= 0 or G <= 0 or H % G != 0 or H % 2 != 0:
        H, N, G = 256, 128, 32

    torch_mod.manual_seed(42)
    x_cpu = (torch_mod.randn(M, H, dtype=torch_mod.float32) * 0.5).contiguous()
    gamma_cpu = (torch_mod.randn(H, dtype=torch_mod.float32) * 0.5 + 1.0).contiguous()
    wg_int_cpu = torch_mod.randint(-8, 8, (N, H), dtype=torch_mod.int8)
    wu_int_cpu = torch_mod.randint(-8, 8, (N, H), dtype=torch_mod.int8)
    s_gate_cpu = (torch_mod.rand(N, H // G, dtype=torch_mod.float32) * 0.08 + 0.02).contiguous()
    s_up_cpu = (torch_mod.rand(N, H // G, dtype=torch_mod.float32) * 0.08 + 0.02).contiguous()
    wg_q_cpu = _pack_signed_int4(torch_mod, wg_int_cpu)
    wu_q_cpu = _pack_signed_int4(torch_mod, wu_int_cpu)
    grad_out_cpu = torch_mod.randn(M, N, dtype=torch_mod.float32).contiguous()

    # FP64 gold reference (fwd + bwd)
    x_ref = x_cpu.to(torch_mod.float64).detach().requires_grad_(True)
    g_ref = gamma_cpu.to(torch_mod.float64).detach().requires_grad_(True)
    wg_fp = wg_int_cpu.to(torch_mod.float64) * s_gate_cpu.to(torch_mod.float64).repeat_interleave(G, dim=1)
    wu_fp = wu_int_cpu.to(torch_mod.float64) * s_up_cpu.to(torch_mod.float64).repeat_interleave(G, dim=1)
    inv_rms = torch_mod.rsqrt(x_ref.pow(2).mean(dim=-1, keepdim=True) + eps)
    x_norm = x_ref * inv_rms * g_ref
    y_ref = torch_mod.nn.functional.silu(x_norm @ wg_fp.t()) * (x_norm @ wu_fp.t())
    dx_ref, dg_ref = torch_mod.autograd.grad(y_ref, (x_ref, g_ref), grad_out_cpu.to(torch_mod.float64))

    fwd_cuda_vs_ref: Optional[float] = None
    fwd_triton_vs_ref: Optional[float] = None
    fwd_cuda_vs_triton: Optional[float] = None
    bwd_max_err: Optional[float] = None
    cpu_avx_max_err: Optional[float] = None
    cuda_ms: Optional[float] = None
    triton_ms: Optional[float] = None
    cpu_avx_ms: Optional[float] = None
    notes: List[str] = [f"shape=({M}x{H}->{N}, G={G})", f"tol_fwd={fp_tol_fwd:.1e}", f"tol_bwd={fp_tol_bwd:.1e}"]
    errors: List[str] = []

    if torch_mod.cuda.is_available():
        device = torch_mod.device("cuda")
        x_g = x_cpu.to(device)
        gamma_g = gamma_cpu.to(device)
        wg_q_g = wg_q_cpu.to(device)
        s_gate_g = s_gate_cpu.to(device)
        wu_q_g = wu_q_cpu.to(device)
        s_up_g = s_up_cpu.to(device)
        go_g = grad_out_cpu.to(device)
        y_ref_g = y_ref.detach().to(device)

        # Triton forward + backward
        tri_mod = _load_python_module(dual_triton_src, f"vane_parity_{cname}", work_dir)
        tri_fn = getattr(tri_mod, cname)

        x_tri = x_g.clone().detach().requires_grad_(True)
        g_tri = gamma_g.clone().detach().requires_grad_(True)
        y_tri = tri_fn(x_tri, g_tri, wg_q_g, s_gate_g, wu_q_g, s_up_g, group_size=G, eps=eps)
        y_tri.backward(go_g)
        torch_mod.cuda.synchronize()

        fwd_triton_vs_ref = _max_abs_err(torch_mod, y_tri, y_ref_g)
        dx_err = _max_abs_err(torch_mod, x_tri.grad, dx_ref.to(device))
        dg_err = _max_abs_err(torch_mod, g_tri.grad, dg_ref.to(device))
        bwd_max_err = max(dx_err, dg_err)
        triton_ms = _bench_cuda(
            torch_mod,
            lambda: tri_fn(x_g, gamma_g, wg_q_g, s_gate_g, wu_q_g, s_up_g, group_size=G, eps=eps),
            iters,
        )

        # CUDA .so forward
        cuda_lib, cuda_err = _compile_cuda_so(dual_cuda_src, cname, sm, work_dir)
        if cuda_lib is None:
            errors.append(f"CUDA build skipped/failed: {cuda_err}")
        else:
            launch = getattr(cuda_lib, f"launch_{cname}")
            launch.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                ctypes.c_float, ctypes.c_void_p,
            ]
            launch.restype = ctypes.c_int
            y_cuda = torch_mod.empty((M, N), device=device, dtype=torch_mod.float32)
            stream_ptr = torch_mod.cuda.current_stream().cuda_stream

            def _run_cu() -> None:
                rc = launch(
                    x_g.data_ptr(), gamma_g.data_ptr(), wg_q_g.data_ptr(), s_gate_g.data_ptr(),
                    wu_q_g.data_ptr(), s_up_g.data_ptr(), y_cuda.data_ptr(),
                    M, H, N, G, eps, stream_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"CUDA launch_{cname} returned error code {rc}")

            cuda_ms = _bench_cuda(torch_mod, _run_cu, iters)
            fwd_cuda_vs_ref = _max_abs_err(torch_mod, y_cuda, y_ref_g)
            fwd_cuda_vs_triton = _max_abs_err(torch_mod, y_cuda, y_tri)
    else:
        notes.append("CUDA GPU unavailable")

    if run_cpu_avx:
        cpp_src = emit_cpu_avx(kern, sched=sched, vc=vc)
        cpu_lib, cpu_err = _compile_cpu_avx_so(cpp_src, cname, work_dir)
        if cpu_lib is None:
            errors.append(f"CPU-AVX build failed: {cpu_err}")
        else:
            fn_avx = getattr(cpu_lib, f"{cname}_cpu_avx")
            fn_avx.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
            ]
            fn_avx.restype = None
            y_avx = torch_mod.empty((M, N), dtype=torch_mod.float32)
            cpu_avx_ms = _bench_cpu(
                lambda: fn_avx(
                    x_cpu.data_ptr(), gamma_cpu.data_ptr(), wg_q_cpu.data_ptr(), s_gate_cpu.data_ptr(),
                    wu_q_cpu.data_ptr(), s_up_cpu.data_ptr(), y_avx.data_ptr(),
                    M, H, N, G, eps,
                ),
                iters,
            )
            cpu_avx_max_err = _max_abs_err(torch_mod, y_avx, y_ref.detach())

    return _finalize_result(
        kern=kern,
        vc=vc,
        audit=audit,
        fp_tol_fwd=fp_tol_fwd,
        fp_tol_bwd=fp_tol_bwd,
        fwd_cuda_vs_ref=fwd_cuda_vs_ref,
        fwd_triton_vs_ref=fwd_triton_vs_ref,
        fwd_cuda_vs_triton=fwd_cuda_vs_triton,
        bwd_max_err=bwd_max_err,
        cpu_avx_max_err=cpu_avx_max_err,
        cuda_ms=cuda_ms,
        triton_ms=triton_ms,
        cpu_avx_ms=cpu_avx_ms,
        notes=notes,
        errors=errors,
        gpu_required=not run_cpu_avx,
    )


# ---------------------------------------------------------------------------
# Flagship Kernel 2: kvbits_cyclic_attn
# ---------------------------------------------------------------------------

def _run_kvbits_cyclic_attn(
    torch_mod: Any,
    kern: KernelIR,
    sched: Optional[ScheduleIR],
    vc: Optional[VerifyContractIR],
    dual_cuda_src: str,
    dual_triton_src: str,
    audit: PTXAuditReport,
    sm: str,
    iters: int,
    run_cpu_avx: bool,
    fp_tol_fwd: float,
    fp_tol_bwd: float,
    work_dir: Path,
) -> ParityResult:
    cname = _c_ident(kern.name)
    B, Hq, T = 2, 4, 48
    R, G_slice, B_slice = 256, 32, 96
    S = G_slice + B_slice
    D_head, D_val = 64, 64
    layer_offset = 180
    attn_scale = 1.0 / math.sqrt(float(D_head))

    torch_mod.manual_seed(123)
    qt_cpu = (torch_mod.randn(B, Hq, S, dtype=torch_mod.float32) * 0.2).contiguous()
    qr_cpu = (torch_mod.randn(B, Hq, D_head, dtype=torch_mod.float32) * 0.3).contiguous()
    mu_cpu = (torch_mod.randn(Hq, D_head, dtype=torch_mod.float32) * 0.3).contiguous()
    cb_cpu = (torch_mod.randn(Hq, dtype=torch_mod.float32) * 0.1).contiguous()
    z_int_cpu = torch_mod.randint(-8, 8, (T, R), dtype=torch_mod.int8)
    z_packed_cpu = _pack_signed_int4(torch_mod, z_int_cpu)
    z_scale_cpu = (torch_mod.rand(T, dtype=torch_mod.float32) * 0.1 + 0.05).contiguous()
    wv_cpu = (torch_mod.randn(S, D_val, dtype=torch_mod.float32) * 0.15).contiguous()
    inv_freq_cpu = (1.0 / (10000.0 ** (torch_mod.arange(0, D_head, 2, dtype=torch_mod.float32) / D_head))).contiguous()
    grad_out_cpu = torch_mod.randn(B, Hq, D_val, dtype=torch_mod.float32).contiguous()

    # FP64 gold reference (arXiv:2612.40502 equations)
    ring_len = R - G_slice
    j = torch_mod.arange(S)
    coords = torch_mod.where(j < G_slice, j, G_slice + ((layer_offset + (j - G_slice)) % ring_len))
    z_slice_fp = z_int_cpu[:, coords].to(torch_mod.float64) * z_scale_cpu.to(torch_mod.float64)[:, None]

    qt_ref = qt_cpu.to(torch_mod.float64).detach().requires_grad_(True)
    qr_ref = qr_cpu.to(torch_mod.float64).detach().requires_grad_(True)
    mu_ref = mu_cpu.to(torch_mod.float64).detach().requires_grad_(True)
    cb_ref = cb_cpu.to(torch_mod.float64).detach().requires_grad_(True)
    wv_ref = wv_cpu.to(torch_mod.float64).detach().requires_grad_(True)

    code_dot = torch_mod.einsum("bhs,ts->bht", qt_ref, z_slice_fp)
    pos = torch_mod.arange(T, dtype=torch_mod.float64)[:, None]
    angles = pos * inv_freq_cpu.to(torch_mod.float64)[None, :]
    c_ang, s_ang = torch_mod.cos(angles), torch_mod.sin(angles)
    mu0, mu1 = mu_ref[:, 0::2], mu_ref[:, 1::2]
    rmu0 = mu0[:, None, :] * c_ang[None, :, :] - mu1[:, None, :] * s_ang[None, :, :]
    rmu1 = mu0[:, None, :] * s_ang[None, :, :] + mu1[:, None, :] * c_ang[None, :, :]
    rope_dot = (
        torch_mod.einsum("bhp,htp->bht", qr_ref[:, :, 0::2], rmu0)
        + torch_mod.einsum("bhp,htp->bht", qr_ref[:, :, 1::2], rmu1)
    )
    scores = attn_scale * (code_dot + cb_ref[None, :, None] + rope_dot)
    probs = torch_mod.softmax(scores, dim=-1)
    z_bar_ref = torch_mod.einsum("bht,ts->bhs", probs, z_slice_fp)
    out_ref = torch_mod.matmul(z_bar_ref, wv_ref)
    dqt_ref, dqr_ref, dmu_ref, dcb_ref, dwv_ref = torch_mod.autograd.grad(
        out_ref, (qt_ref, qr_ref, mu_ref, cb_ref, wv_ref), grad_out_cpu.to(torch_mod.float64)
    )

    fwd_cuda_vs_ref: Optional[float] = None
    fwd_triton_vs_ref: Optional[float] = None
    fwd_cuda_vs_triton: Optional[float] = None
    bwd_max_err: Optional[float] = None
    cpu_avx_max_err: Optional[float] = None
    cuda_ms: Optional[float] = None
    triton_ms: Optional[float] = None
    cpu_avx_ms: Optional[float] = None
    notes: List[str] = [f"shape=(B={B},Hq={Hq},T={T},R={R},S={S},D={D_head})", f"tol_fwd={fp_tol_fwd:.1e}", f"tol_bwd={fp_tol_bwd:.1e}"]
    errors: List[str] = []

    if torch_mod.cuda.is_available():
        device = torch_mod.device("cuda")
        qt_g, qr_g, mu_g, cb_g = qt_cpu.to(device), qr_cpu.to(device), mu_cpu.to(device), cb_cpu.to(device)
        zp_g, zs_g, wv_g, if_g = z_packed_cpu.to(device), z_scale_cpu.to(device), wv_cpu.to(device), inv_freq_cpu.to(device)
        go_g = grad_out_cpu.to(device)
        out_ref_g = out_ref.detach().to(device)

        tri_mod = _load_python_module(dual_triton_src, f"vane_parity_{cname}", work_dir)
        tri_fn = getattr(tri_mod, cname)

        qt_t = qt_g.clone().detach().requires_grad_(True)
        qr_t = qr_g.clone().detach().requires_grad_(True)
        mu_t = mu_g.clone().detach().requires_grad_(True)
        cb_t = cb_g.clone().detach().requires_grad_(True)
        wv_t = wv_g.clone().detach().requires_grad_(True)
        out_tri = tri_fn(
            qt_t, qr_t, mu_t, cb_t, zp_g, zs_g, wv_t, if_g,
            g_slice=G_slice, layer_offset=layer_offset, attn_scale=attn_scale,
        )
        out_tri.backward(go_g)
        torch_mod.cuda.synchronize()

        fwd_triton_vs_ref = _max_abs_err(torch_mod, out_tri, out_ref_g)
        bwd_max_err = max(
            _max_abs_err(torch_mod, qt_t.grad, dqt_ref.to(device)),
            _max_abs_err(torch_mod, qr_t.grad, dqr_ref.to(device)),
            _max_abs_err(torch_mod, mu_t.grad, dmu_ref.to(device)),
            _max_abs_err(torch_mod, cb_t.grad, dcb_ref.to(device)),
            _max_abs_err(torch_mod, wv_t.grad, dwv_ref.to(device)),
        )
        triton_ms = _bench_cuda(
            torch_mod,
            lambda: tri_fn(
                qt_g, qr_g, mu_g, cb_g, zp_g, zs_g, wv_g, if_g,
                g_slice=G_slice, layer_offset=layer_offset, attn_scale=attn_scale,
            ),
            iters,
        )

        cuda_lib, cuda_err = _compile_cuda_so(dual_cuda_src, cname, sm, work_dir)
        if cuda_lib is None:
            errors.append(f"CUDA build skipped/failed: {cuda_err}")
        else:
            launch = getattr(cuda_lib, f"launch_{cname}")
            launch.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_float, ctypes.c_void_p,
            ]
            launch.restype = ctypes.c_int
            out_cuda = torch_mod.empty((B, Hq, D_val), device=device, dtype=torch_mod.float32)
            stream_ptr = torch_mod.cuda.current_stream().cuda_stream

            def _run_cu() -> None:
                rc = launch(
                    qt_g.data_ptr(), qr_g.data_ptr(), mu_g.data_ptr(), cb_g.data_ptr(),
                    zp_g.data_ptr(), zs_g.data_ptr(), wv_g.data_ptr(), if_g.data_ptr(),
                    out_cuda.data_ptr(),
                    B, Hq, T, R, G_slice, S, D_head, D_val, layer_offset, attn_scale, stream_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"CUDA launch_{cname} returned error code {rc}")

            cuda_ms = _bench_cuda(torch_mod, _run_cu, iters)
            fwd_cuda_vs_ref = _max_abs_err(torch_mod, out_cuda, out_ref_g)
            fwd_cuda_vs_triton = _max_abs_err(torch_mod, out_cuda, out_tri)
    else:
        notes.append("CUDA GPU unavailable")

    if run_cpu_avx:
        cpp_src = emit_cpu_avx(kern, sched=sched, vc=vc)
        cpu_lib, cpu_err = _compile_cpu_avx_so(cpp_src, cname, work_dir)
        if cpu_lib is None:
            errors.append(f"CPU-AVX build failed: {cpu_err}")
        else:
            fn_avx = getattr(cpu_lib, f"{cname}_cpu_avx")
            fn_avx.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_float,
            ]
            fn_avx.restype = None
            out_avx = torch_mod.empty((B, Hq, D_val), dtype=torch_mod.float32)
            cpu_avx_ms = _bench_cpu(
                lambda: fn_avx(
                    qt_cpu.data_ptr(), qr_cpu.data_ptr(), mu_cpu.data_ptr(), cb_cpu.data_ptr(),
                    z_packed_cpu.data_ptr(), z_scale_cpu.data_ptr(), wv_cpu.data_ptr(), inv_freq_cpu.data_ptr(),
                    out_avx.data_ptr(),
                    B, Hq, T, R, G_slice, S, D_head, D_val, layer_offset, attn_scale,
                ),
                iters,
            )
            cpu_avx_max_err = _max_abs_err(torch_mod, out_avx, out_ref.detach())

    return _finalize_result(
        kern=kern,
        vc=vc,
        audit=audit,
        fp_tol_fwd=fp_tol_fwd,
        fp_tol_bwd=fp_tol_bwd,
        fwd_cuda_vs_ref=fwd_cuda_vs_ref,
        fwd_triton_vs_ref=fwd_triton_vs_ref,
        fwd_cuda_vs_triton=fwd_cuda_vs_triton,
        bwd_max_err=bwd_max_err,
        cpu_avx_max_err=cpu_avx_max_err,
        cuda_ms=cuda_ms,
        triton_ms=triton_ms,
        cpu_avx_ms=cpu_avx_ms,
        notes=notes,
        errors=errors,
        gpu_required=not run_cpu_avx,
    )


# ---------------------------------------------------------------------------
# Flagship Kernel 3: kda_gated_delta
# ---------------------------------------------------------------------------

def _run_kda_gated_delta(
    torch_mod: Any,
    kern: KernelIR,
    sched: Optional[ScheduleIR],
    vc: Optional[VerifyContractIR],
    dual_cuda_src: str,
    dual_triton_src: str,
    audit: PTXAuditReport,
    sm: str,
    iters: int,
    run_cpu_avx: bool,
    fp_tol_fwd: float,
    fp_tol_bwd: float,
    work_dir: Path,
) -> ParityResult:
    cname = _c_ident(kern.name)
    B, H, T = 2, 4, 36
    Dk = int(kern.params.get("D_K", 32))
    Dv = int(kern.params.get("D_V", 32))
    chunk_size = int(kern.params.get("CHUNK_SIZE", 16))

    torch_mod.manual_seed(777)
    q_cpu = (torch_mod.randn(B, H, T, Dk, dtype=torch_mod.float32) * 0.25).contiguous()
    k_cpu = (torch_mod.nn.functional.normalize(torch_mod.randn(B, H, T, Dk, dtype=torch_mod.float32), dim=-1) * 0.7).contiguous()
    v_cpu = (torch_mod.randn(B, H, T, Dv, dtype=torch_mod.float32) * 0.4).contiguous()
    g_cpu = (-torch_mod.rand(B, H, T, Dk, dtype=torch_mod.float32) * 0.35).contiguous()
    b_cpu = (torch_mod.sigmoid(torch_mod.randn(B, H, T, dtype=torch_mod.float32)) * 0.8).contiguous()
    s0_cpu = (torch_mod.randn(B, H, Dk, Dv, dtype=torch_mod.float32) * 0.1).contiguous()
    grad_out_cpu = torch_mod.randn(B, H, T, Dv, dtype=torch_mod.float32).contiguous()
    grad_sf_cpu = (torch_mod.randn(B, H, Dk, Dv, dtype=torch_mod.float32) * 0.2).contiguous()

    # FP64 gold reference
    q_ref = q_cpu.to(torch_mod.float64).detach().requires_grad_(True)
    k_ref = k_cpu.to(torch_mod.float64).detach().requires_grad_(True)
    v_ref = v_cpu.to(torch_mod.float64).detach().requires_grad_(True)
    g_ref = g_cpu.to(torch_mod.float64).detach().requires_grad_(True)
    b_ref = b_cpu.to(torch_mod.float64).detach().requires_grad_(True)
    s0_ref = s0_cpu.to(torch_mod.float64).detach().requires_grad_(True)

    S = s0_ref
    outs = []
    for t in range(T):
        S = S * torch_mod.exp(g_ref[:, :, t, :]).unsqueeze(-1)
        v_hat = torch_mod.einsum("bhkv,bhk->bhv", S, k_ref[:, :, t, :])
        delta = b_ref[:, :, t].unsqueeze(-1) * (v_ref[:, :, t, :] - v_hat)
        S = S + torch_mod.einsum("bhk,bhv->bhkv", k_ref[:, :, t, :], delta)
        o_t = torch_mod.einsum("bhkv,bhk->bhv", S, q_ref[:, :, t, :])
        outs.append(o_t)
    out_ref = torch_mod.stack(outs, dim=2)
    sf_ref = S
    loss_ref = (out_ref * grad_out_cpu.to(torch_mod.float64)).sum() + (sf_ref * grad_sf_cpu.to(torch_mod.float64)).sum()
    dq_ref, dk_ref, dv_ref, dg_ref, db_ref, ds0_ref = torch_mod.autograd.grad(
        loss_ref, (q_ref, k_ref, v_ref, g_ref, b_ref, s0_ref)
    )

    fwd_cuda_vs_ref: Optional[float] = None
    fwd_triton_vs_ref: Optional[float] = None
    fwd_cuda_vs_triton: Optional[float] = None
    bwd_max_err: Optional[float] = None
    cpu_avx_max_err: Optional[float] = None
    cuda_ms: Optional[float] = None
    triton_ms: Optional[float] = None
    cpu_avx_ms: Optional[float] = None
    notes: List[str] = [f"shape=(B={B},H={H},T={T},Dk={Dk},Dv={Dv},chunk={chunk_size})", f"tol_fwd={fp_tol_fwd:.1e}", f"tol_bwd={fp_tol_bwd:.1e}"]
    errors: List[str] = []

    if torch_mod.cuda.is_available():
        device = torch_mod.device("cuda")
        q_g, k_g, v_g = q_cpu.to(device), k_cpu.to(device), v_cpu.to(device)
        g_g, b_g, s0_g = g_cpu.to(device), b_cpu.to(device), s0_cpu.to(device)
        go_g, gsf_g = grad_out_cpu.to(device), grad_sf_cpu.to(device)
        out_ref_g, sf_ref_g = out_ref.detach().to(device), sf_ref.detach().to(device)

        tri_mod = _load_python_module(dual_triton_src, f"vane_parity_{cname}", work_dir)
        tri_fn = getattr(tri_mod, cname)

        q_t = q_g.clone().detach().requires_grad_(True)
        k_t = k_g.clone().detach().requires_grad_(True)
        v_t = v_g.clone().detach().requires_grad_(True)
        g_t = g_g.clone().detach().requires_grad_(True)
        b_t = b_g.clone().detach().requires_grad_(True)
        s0_t = s0_g.clone().detach().requires_grad_(True)
        out_tri, sf_tri = tri_fn(q_t, k_t, v_t, g_t, b_t, s0_t, chunk_size=chunk_size)
        ((out_tri * go_g).sum() + (sf_tri * gsf_g).sum()).backward()
        torch_mod.cuda.synchronize()

        fwd_triton_vs_ref = max(
            _max_abs_err(torch_mod, out_tri, out_ref_g),
            _max_abs_err(torch_mod, sf_tri, sf_ref_g),
        )
        bwd_max_err = max(
            _max_abs_err(torch_mod, q_t.grad, dq_ref.to(device)),
            _max_abs_err(torch_mod, k_t.grad, dk_ref.to(device)),
            _max_abs_err(torch_mod, v_t.grad, dv_ref.to(device)),
            _max_abs_err(torch_mod, g_t.grad, dg_ref.to(device)),
            _max_abs_err(torch_mod, b_t.grad, db_ref.to(device)),
            _max_abs_err(torch_mod, s0_t.grad, ds0_ref.to(device)),
        )
        triton_ms = _bench_cuda(
            torch_mod,
            lambda: tri_fn(q_g, k_g, v_g, g_g, b_g, s0_g, chunk_size=chunk_size),
            iters,
        )

        cuda_lib, cuda_err = _compile_cuda_so(dual_cuda_src, cname, sm, work_dir)
        if cuda_lib is None:
            errors.append(f"CUDA build skipped/failed: {cuda_err}")
        else:
            launch = getattr(cuda_lib, f"launch_{cname}")
            launch.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                ctypes.c_void_p,
            ]
            launch.restype = ctypes.c_int
            out_cuda = torch_mod.empty((B, H, T, Dv), device=device, dtype=torch_mod.float32)
            sf_cuda = torch_mod.empty((B, H, Dk, Dv), device=device, dtype=torch_mod.float32)
            stream_ptr = torch_mod.cuda.current_stream().cuda_stream

            def _run_cu() -> None:
                rc = launch(
                    q_g.data_ptr(), k_g.data_ptr(), v_g.data_ptr(), g_g.data_ptr(),
                    b_g.data_ptr(), s0_g.data_ptr(), out_cuda.data_ptr(), sf_cuda.data_ptr(),
                    B * H, T, Dk, Dv, stream_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"CUDA launch_{cname} returned error code {rc}")

            cuda_ms = _bench_cuda(torch_mod, _run_cu, iters)
            fwd_cuda_vs_ref = max(
                _max_abs_err(torch_mod, out_cuda, out_ref_g),
                _max_abs_err(torch_mod, sf_cuda, sf_ref_g),
            )
            fwd_cuda_vs_triton = max(
                _max_abs_err(torch_mod, out_cuda, out_tri),
                _max_abs_err(torch_mod, sf_cuda, sf_tri),
            )
    else:
        notes.append("CUDA GPU unavailable")

    if run_cpu_avx:
        cpp_src = emit_cpu_avx(kern, sched=sched, vc=vc)
        cpu_lib, cpu_err = _compile_cpu_avx_so(cpp_src, cname, work_dir)
        if cpu_lib is None:
            errors.append(f"CPU-AVX build failed: {cpu_err}")
        else:
            fn_avx = getattr(cpu_lib, f"{cname}_cpu_avx")
            fn_avx.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ]
            fn_avx.restype = None
            out_avx = torch_mod.empty((B, H, T, Dv), dtype=torch_mod.float32)
            sf_avx = torch_mod.empty((B, H, Dk, Dv), dtype=torch_mod.float32)
            cpu_avx_ms = _bench_cpu(
                lambda: fn_avx(
                    q_cpu.data_ptr(), k_cpu.data_ptr(), v_cpu.data_ptr(), g_cpu.data_ptr(),
                    b_cpu.data_ptr(), s0_cpu.data_ptr(), out_avx.data_ptr(), sf_avx.data_ptr(),
                    B * H, T, Dk, Dv,
                ),
                iters,
            )
            cpu_avx_max_err = max(
                _max_abs_err(torch_mod, out_avx, out_ref.detach()),
                _max_abs_err(torch_mod, sf_avx, sf_ref.detach()),
            )

    return _finalize_result(
        kern=kern,
        vc=vc,
        audit=audit,
        fp_tol_fwd=fp_tol_fwd,
        fp_tol_bwd=fp_tol_bwd,
        fwd_cuda_vs_ref=fwd_cuda_vs_ref,
        fwd_triton_vs_ref=fwd_triton_vs_ref,
        fwd_cuda_vs_triton=fwd_cuda_vs_triton,
        bwd_max_err=bwd_max_err,
        cpu_avx_max_err=cpu_avx_max_err,
        cuda_ms=cuda_ms,
        triton_ms=triton_ms,
        cpu_avx_ms=cpu_avx_ms,
        notes=notes,
        errors=errors,
        gpu_required=not run_cpu_avx,
    )


# ---------------------------------------------------------------------------
# General Arbitrary .vane Kernel Parity (SSA -> PyTorch FP64 Ref + Dual GPU)
# ---------------------------------------------------------------------------

def _resolve_general_dims(kern: KernelIR, ssa_fn: SSAFunction) -> Dict[str, int]:
    """Resolve symbolic dimensions for an arbitrary general `.vane` kernel."""
    dim_env: Dict[str, int] = {}
    for k, v in kern.params.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            dim_env[k] = int(v) if isinstance(v, int) else v  # type: ignore[assignment]

    def _int_param(keys: Tuple[str, ...], default: int) -> int:
        for k in keys:
            v = kern.params.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and int(v) > 0:
                return int(v)
        return default

    M = _int_param(("M", "B", "BATCH"), 16)
    G = _int_param(("G", "GROUP_SIZE", "TILE_K"), ssa_fn.schedule.tile_k or 32)
    H = _int_param(("H", "D", "K"), 256)
    N = _int_param(("N",), 128 if ssa_fn.has_matmul_dot else 256)

    if ssa_fn.has_quant_ops:
        if H % G != 0:
            H = max(G, ((H + G - 1) // G) * G)
        if H % 2 != 0:
            H += 1

    dim_env.setdefault("M", M)
    dim_env.setdefault("H", H)
    dim_env.setdefault("N", N)
    dim_env.setdefault("G", G)
    dim_env.setdefault("GROUP_SIZE", G)

    for sym in ssa_fn.dim_params:
        if sym not in dim_env:
            if ssa_fn.output_rank == 1 and sym == str(ssa_fn.output_shape[0]):
                dim_env[sym] = N
            elif ssa_fn.output_rank == 2 and sym == str(ssa_fn.output_shape[0]):
                dim_env[sym] = M
            elif ssa_fn.output_rank == 2 and sym == str(ssa_fn.output_shape[1]):
                dim_env[sym] = N if ssa_fn.has_matmul_dot else H
            else:
                dim_env[sym] = H
    return dim_env


def _eval_ssa_pytorch_ref(
    torch_mod: Any,
    ssa_fn: SSAFunction,
    arg_vals: Dict[str, Any],
    dim_env: Dict[str, int],
) -> Any:
    """Differentiable PyTorch FP64 reference interpreter over `SSAFunction`."""
    env: Dict[str, Any] = {}

    def _to_f64(val: Any) -> Any:
        if isinstance(val, torch_mod.Tensor):
            return val.to(torch_mod.float64) if val.dtype != torch_mod.float64 else val
        return float(val)

    def _exec_ops(ops: List[SSAOp]) -> None:
        for op in ops:
            k = op.op
            if k in ("shared_alloc", "sync", "return"):
                continue
            if k == "input":
                assert op.result is not None
                env[op.result.id] = arg_vals[op.attrs["arg_name"]]
                continue
            if k == "const":
                assert op.result is not None
                v = op.attrs["value"]
                env[op.result.id] = bool(v) if op.result.dtype == "bool" else (int(v) if op.result.dtype == "i32" else float(v))
                continue
            if k == "param":
                assert op.result is not None
                v = op.attrs["default"]
                env[op.result.id] = int(v) if op.result.dtype == "i32" else float(v)
                continue
            if k == "dim_size":
                assert op.result is not None
                dname = op.attrs["dim"]
                env[op.result.id] = float(dim_env.get(dname, dim_env.get("H", 256)))
                continue

            if op.result is None:
                continue
            rid = op.result.id

            if k in ("shared_store", "copy", "broadcast_row"):
                env[rid] = env[op.inputs[0]]
            elif k == "neg":
                env[rid] = -env[op.inputs[0]]
            elif k == "not":
                v = env[op.inputs[0]]
                env[rid] = torch_mod.logical_not(v) if isinstance(v, torch_mod.Tensor) else (not v)
            elif k == "add":
                env[rid] = _to_f64(env[op.inputs[0]]) + _to_f64(env[op.inputs[1]])
            elif k == "sub":
                env[rid] = _to_f64(env[op.inputs[0]]) - _to_f64(env[op.inputs[1]])
            elif k == "mul":
                env[rid] = _to_f64(env[op.inputs[0]]) * _to_f64(env[op.inputs[1]])
            elif k == "div":
                env[rid] = _to_f64(env[op.inputs[0]]) / _to_f64(env[op.inputs[1]])
            elif k == "mod":
                env[rid] = env[op.inputs[0]] % env[op.inputs[1]]
            elif k == "pow":
                env[rid] = torch_mod.pow(_to_f64(env[op.inputs[0]]), _to_f64(env[op.inputs[1]]))
            elif k == "lt":
                env[rid] = env[op.inputs[0]] < env[op.inputs[1]]
            elif k == "le":
                env[rid] = env[op.inputs[0]] <= env[op.inputs[1]]
            elif k == "gt":
                env[rid] = env[op.inputs[0]] > env[op.inputs[1]]
            elif k == "ge":
                env[rid] = env[op.inputs[0]] >= env[op.inputs[1]]
            elif k == "eq":
                env[rid] = env[op.inputs[0]] == env[op.inputs[1]]
            elif k == "ne":
                env[rid] = env[op.inputs[0]] != env[op.inputs[1]]
            elif k == "and":
                env[rid] = env[op.inputs[0]] & env[op.inputs[1]]
            elif k == "or":
                env[rid] = env[op.inputs[0]] | env[op.inputs[1]]
            elif k == "exp":
                env[rid] = torch_mod.exp(_to_f64(env[op.inputs[0]]))
            elif k == "log":
                env[rid] = torch_mod.log(_to_f64(env[op.inputs[0]]))
            elif k == "sqrt":
                env[rid] = torch_mod.sqrt(_to_f64(env[op.inputs[0]]))
            elif k == "rsqrt":
                env[rid] = torch_mod.rsqrt(_to_f64(env[op.inputs[0]]))
            elif k == "abs":
                env[rid] = torch_mod.abs(_to_f64(env[op.inputs[0]]))
            elif k == "tanh":
                env[rid] = torch_mod.tanh(_to_f64(env[op.inputs[0]]))
            elif k == "sigmoid":
                env[rid] = torch_mod.sigmoid(_to_f64(env[op.inputs[0]]))
            elif k == "silu":
                env[rid] = torch_mod.nn.functional.silu(_to_f64(env[op.inputs[0]]))
            elif k == "gelu":
                env[rid] = torch_mod.nn.functional.gelu(_to_f64(env[op.inputs[0]]), approximate="tanh")
            elif k == "relu":
                env[rid] = torch_mod.relu(_to_f64(env[op.inputs[0]]))
            elif k == "cos":
                env[rid] = torch_mod.cos(_to_f64(env[op.inputs[0]]))
            elif k == "sin":
                env[rid] = torch_mod.sin(_to_f64(env[op.inputs[0]]))
            elif k == "swiglu":
                env[rid] = torch_mod.nn.functional.silu(_to_f64(env[op.inputs[0]])) * _to_f64(env[op.inputs[1]])
            elif k == "geglu":
                env[rid] = torch_mod.nn.functional.gelu(_to_f64(env[op.inputs[0]]), approximate="tanh") * _to_f64(env[op.inputs[1]])
            elif k == "clamp":
                env[rid] = torch_mod.clamp(
                    _to_f64(env[op.inputs[0]]),
                    min=float(env[op.inputs[1]]),
                    max=float(env[op.inputs[2]]),
                )
            elif k == "max":
                a, b = _to_f64(env[op.inputs[0]]), _to_f64(env[op.inputs[1]])
                env[rid] = torch_mod.maximum(a, b) if (isinstance(a, torch_mod.Tensor) and isinstance(b, torch_mod.Tensor)) else max(a, b)
            elif k == "min":
                a, b = _to_f64(env[op.inputs[0]]), _to_f64(env[op.inputs[1]])
                env[rid] = torch_mod.minimum(a, b) if (isinstance(a, torch_mod.Tensor) and isinstance(b, torch_mod.Tensor)) else min(a, b)
            elif k == "where":
                cond = env[op.inputs[0]]
                tval = _to_f64(env[op.inputs[1]])
                eval_ = _to_f64(env[op.inputs[2]])
                if not isinstance(tval, torch_mod.Tensor) and isinstance(cond, torch_mod.Tensor):
                    tval = torch_mod.full_like(cond, tval, dtype=torch_mod.float64)
                if not isinstance(eval_, torch_mod.Tensor) and isinstance(cond, torch_mod.Tensor):
                    eval_ = torch_mod.full_like(cond, eval_, dtype=torch_mod.float64)
                env[rid] = torch_mod.where(cond, tval, eval_)
            elif k == "reduce_sum":
                x = _to_f64(env[op.inputs[0]])
                env[rid] = x.sum(dim=-1, keepdim=True)
            elif k == "reduce_mean":
                x = _to_f64(env[op.inputs[0]])
                env[rid] = x.mean(dim=-1, keepdim=True)
            elif k == "reduce_max":
                x = _to_f64(env[op.inputs[0]])
                env[rid] = x.max(dim=-1, keepdim=True).values
            elif k == "reduce_min":
                x = _to_f64(env[op.inputs[0]])
                env[rid] = x.min(dim=-1, keepdim=True).values
            elif k == "rmsnorm":
                has_w = bool(op.attrs.get("has_weight", False))
                x = _to_f64(env[op.inputs[0]])
                eps = float(env[op.inputs[2 if has_w else 1]])
                inv_r = torch_mod.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
                res = x * inv_r
                if has_w:
                    res = res * _to_f64(env[op.inputs[1]])
                env[rid] = res
            elif k == "layernorm":
                has_w = bool(op.attrs.get("has_weight", False))
                has_b = bool(op.attrs.get("has_bias", False))
                x = _to_f64(env[op.inputs[0]])
                idx = 1
                w = _to_f64(env[op.inputs[idx]]) if has_w else None
                if has_w:
                    idx += 1
                b = _to_f64(env[op.inputs[idx]]) if has_b else None
                if has_b:
                    idx += 1
                eps = float(env[op.inputs[idx]])
                mu = x.mean(dim=-1, keepdim=True)
                inv_std = torch_mod.rsqrt((x - mu).pow(2).mean(dim=-1, keepdim=True) + eps)
                res = (x - mu) * inv_std
                if w is not None:
                    res = res * w
                if b is not None:
                    res = res + b
                env[rid] = res
            elif k == "softmax":
                x = _to_f64(env[op.inputs[0]])
                env[rid] = torch_mod.softmax(x, dim=-1)
            elif k == "dequant":
                q_packed = env[op.inputs[0]]
                sc = _to_f64(env[op.inputs[1]])
                grp = int(op.attrs.get("group", 32))
                q_fp = _unpack_signed_int4_f64(torch_mod, q_packed)
                env[rid] = q_fp * sc.repeat_interleave(grp, dim=-1)
            elif k == "dot":
                a = _to_f64(env[op.inputs[0]])
                b = _to_f64(env[op.inputs[1]])
                if op.attrs.get("mode") == "matmul":
                    env[rid] = torch_mod.matmul(a, b.transpose(-1, -2))
                else:
                    env[rid] = (a * b).sum(dim=-1, keepdim=True)
            else:
                raise NotImplementedError(f"Unsupported SSA op `{k}` in PyTorch parity reference")

    _exec_ops(ssa_fn.ops)
    assert ssa_fn.return_val is not None, f"Kernel `{ssa_fn.name}` has no return value"
    out = env[ssa_fn.return_val]
    ret_val = ssa_fn.values[ssa_fn.return_val]
    if ret_val.layout == "row_scalar" and isinstance(out, torch_mod.Tensor) and out.ndim >= 2:
        out = out.squeeze(-1)
    return out


def _run_general_kernel(
    torch_mod: Any,
    kern: KernelIR,
    sched: Optional[ScheduleIR],
    vc: Optional[VerifyContractIR],
    dual_cuda_src: str,
    dual_triton_src: str,
    audit: PTXAuditReport,
    sm: str,
    iters: int,
    run_cpu_avx: bool,
    fp_tol_fwd: float,
    fp_tol_bwd: float,
    work_dir: Path,
) -> ParityResult:
    cname = _c_ident(kern.name)
    ssa_fn = lower_kernel_to_ssa(kern, sched)
    dim_env = _resolve_general_dims(kern, ssa_fn)

    # Identify scale args fed into `dequant` so they get positive values
    dequant_scale_ids = {op.inputs[1] for op in ssa_fn.ops if op.op == "dequant" and len(op.inputs) >= 2}
    raw_arg_map = {a.name: a for a in kern.args}

    torch_mod.manual_seed(42)
    cpu_args: Dict[str, Any] = {}
    for a in ssa_fn.args:
        if not a.is_tensor:
            if a.dtype in ("i32", "u32"):
                cpu_args[a.name] = 2
            elif a.dtype == "bool":
                cpu_args[a.name] = True
            else:
                cpu_args[a.name] = 1.25
            continue

        raw_tp = raw_arg_map[a.name]
        concrete_shape: List[int] = []
        for expr in raw_tp.raw_shape:
            val = eval_const_expr(expr, dim_env)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                concrete_shape.append(max(1, int(round(val))))
            else:
                concrete_shape.append(dim_env.get("H", 256))

        if a.dtype in ("int4", "kvbits_int4"):
            unpacked_shape = list(concrete_shape)
            unpacked_shape[-1] *= 2
            q_int = torch_mod.randint(-8, 8, tuple(unpacked_shape), dtype=torch_mod.int8)
            cpu_args[a.name] = _pack_signed_int4(torch_mod, q_int)
        elif a.dtype == "u8":
            cpu_args[a.name] = torch_mod.randint(0, 255, tuple(concrete_shape), dtype=torch_mod.uint8).contiguous()
        elif a.dtype == "i32":
            cpu_args[a.name] = torch_mod.randint(0, 16, tuple(concrete_shape), dtype=torch_mod.int32).contiguous()
        elif a.value.id in dequant_scale_ids:
            cpu_args[a.name] = (torch_mod.rand(*concrete_shape, dtype=torch_mod.float32) * 0.08 + 0.02).contiguous()
        elif a.value.layout == "col_vec" and any(k in a.name.lower() for k in ("gamma", "weight", "w")):
            cpu_args[a.name] = (torch_mod.randn(*concrete_shape, dtype=torch_mod.float32) * 0.4 + 1.0).contiguous()
        else:
            t = torch_mod.randn(*concrete_shape, dtype=torch_mod.float32) * 0.6
            # Keep values strictly away from 0.0 so subgradients of abs/relu/comparisons stay well-defined
            t = torch_mod.where(t.abs() < 0.05, t + 0.2, t).contiguous()
            cpu_args[a.name] = t

    # Build FP64 differentiable reference inputs
    ref_arg_vals: Dict[str, Any] = {}
    diff_arg_names: List[str] = []
    for a in ssa_fn.args:
        v = cpu_args[a.name]
        if a.is_tensor and a.differentiable:
            ref_arg_vals[a.name] = v.to(torch_mod.float64).detach().requires_grad_(True)
            diff_arg_names.append(a.name)
        else:
            ref_arg_vals[a.name] = v

    y_ref = _eval_ssa_pytorch_ref(torch_mod, ssa_fn, ref_arg_vals, dim_env)
    grad_out_cpu = torch_mod.randn(y_ref.shape, dtype=torch_mod.float32).contiguous()
    ref_grads: Dict[str, Any] = {}
    if diff_arg_names:
        diff_tensors = tuple(ref_arg_vals[n] for n in diff_arg_names)
        grads = torch_mod.autograd.grad(y_ref, diff_tensors, grad_out_cpu.to(torch_mod.float64), allow_unused=True)
        for n, g in zip(diff_arg_names, grads):
            if g is not None:
                ref_grads[n] = g

    fwd_cuda_vs_ref: Optional[float] = None
    fwd_triton_vs_ref: Optional[float] = None
    fwd_cuda_vs_triton: Optional[float] = None
    bwd_max_err: Optional[float] = None
    cpu_avx_max_err: Optional[float] = None
    cuda_ms: Optional[float] = None
    triton_ms: Optional[float] = None
    cpu_avx_ms: Optional[float] = None
    notes: List[str] = [f"out_shape={tuple(y_ref.shape)}", f"tol_fwd={fp_tol_fwd:.1e}", f"tol_bwd={fp_tol_bwd:.1e}"]
    errors: List[str] = []

    if torch_mod.cuda.is_available():
        device = torch_mod.device("cuda")
        gpu_args: Dict[str, Any] = {
            a.name: (cpu_args[a.name].to(device) if a.is_tensor else cpu_args[a.name])
            for a in ssa_fn.args
        }
        go_g = grad_out_cpu.to(device)
        y_ref_g = y_ref.detach().to(device)

        # Triton forward + backward
        tri_mod = _load_python_module(dual_triton_src, f"vane_parity_{cname}", work_dir)
        tri_fn = getattr(tri_mod, cname)

        tri_inputs: List[Any] = []
        tri_diff_map: Dict[str, Any] = {}
        for a in ssa_fn.args:
            val = gpu_args[a.name]
            if a.is_tensor and a.differentiable:
                t = val.clone().detach().requires_grad_(True)
                tri_inputs.append(t)
                tri_diff_map[a.name] = t
            else:
                tri_inputs.append(val)

        y_tri = tri_fn(*tri_inputs)
        if ref_grads:
            y_tri.backward(go_g)
        torch_mod.cuda.synchronize()

        fwd_triton_vs_ref = _max_abs_err(torch_mod, y_tri, y_ref_g)
        if ref_grads:
            grad_errs: List[float] = []
            for n, rg in ref_grads.items():
                tg = tri_diff_map[n].grad
                if tg is None:
                    errors.append(f"Missing Triton backward gradient for input `{n}`")
                else:
                    grad_errs.append(_max_abs_err(torch_mod, tg, rg.to(device)))
            if grad_errs:
                bwd_max_err = max(grad_errs)

        fwd_call_args = [gpu_args[a.name] for a in ssa_fn.args]
        triton_ms = _bench_cuda(torch_mod, lambda: tri_fn(*fwd_call_args), iters)

        # CUDA .so forward via general launcher ABI
        cuda_lib, cuda_err = _compile_cuda_so(dual_cuda_src, cname, sm, work_dir)
        if cuda_lib is None:
            errors.append(f"CUDA build skipped/failed: {cuda_err}")
        else:
            launch = getattr(cuda_lib, f"launch_{cname}_cuda")
            argtypes: List[Any] = []
            call_vals: List[Any] = []
            for a in ssa_fn.args:
                if a.is_tensor:
                    argtypes.append(ctypes.c_void_p)
                    call_vals.append(gpu_args[a.name].data_ptr())
                elif a.dtype == "i32":
                    argtypes.append(ctypes.c_int32)
                    call_vals.append(int(gpu_args[a.name]))
                elif a.dtype == "u32":
                    argtypes.append(ctypes.c_uint32)
                    call_vals.append(int(gpu_args[a.name]))
                elif a.dtype == "bool":
                    argtypes.append(ctypes.c_bool)
                    call_vals.append(bool(gpu_args[a.name]))
                else:
                    argtypes.append(ctypes.c_float)
                    call_vals.append(float(gpu_args[a.name]))

            y_cuda = torch_mod.empty(y_ref.shape, device=device, dtype=torch_mod.float32)
            argtypes.append(ctypes.c_void_p)
            call_vals.append(y_cuda.data_ptr())

            # Append runtime dimensions matching general_codegen.py launcher ABI
            if ssa_fn.has_matmul_dot:
                M_dim, H_dim, N_dim = int(dim_env["M"]), int(dim_env["H"]), int(dim_env["N"])
                argtypes.extend([ctypes.c_int32, ctypes.c_int32, ctypes.c_int32])
                call_vals.extend([M_dim, H_dim, N_dim])
            elif ssa_fn.output_rank == 1:
                first_t = next((gpu_args[a.name] for a in ssa_fn.args if a.is_tensor), None)
                N_dim = int(first_t.shape[0]) if first_t is not None else int(dim_env.get("N", 256))
                argtypes.append(ctypes.c_int32)
                call_vals.append(N_dim)
            else:
                primary_2d = next(
                    (gpu_args[a.name] for a in ssa_fn.args if a.is_tensor and gpu_args[a.name].ndim == 2),
                    None,
                )
                if primary_2d is not None:
                    M_dim, H_dim = int(primary_2d.shape[0]), int(primary_2d.shape[1])
                else:
                    M_dim, H_dim = int(dim_env["M"]), int(dim_env["H"])
                argtypes.extend([ctypes.c_int32, ctypes.c_int32])
                call_vals.extend([M_dim, H_dim])

            stream_ptr = torch_mod.cuda.current_stream().cuda_stream
            argtypes.append(ctypes.c_void_p)
            call_vals.append(stream_ptr)

            launch.argtypes = argtypes
            launch.restype = None

            cuda_ms = _bench_cuda(torch_mod, lambda: launch(*call_vals), iters)
            fwd_cuda_vs_ref = _max_abs_err(torch_mod, y_cuda, y_ref_g)
            fwd_cuda_vs_triton = _max_abs_err(torch_mod, y_cuda, y_tri)
    else:
        notes.append("CUDA GPU unavailable")

    if run_cpu_avx:
        notes.append("cpu-avx parity skipped for generic SSA kernel (supported on flagship kernels)")

    return _finalize_result(
        kern=kern,
        vc=vc,
        audit=audit,
        fp_tol_fwd=fp_tol_fwd,
        fp_tol_bwd=fp_tol_bwd,
        fwd_cuda_vs_ref=fwd_cuda_vs_ref,
        fwd_triton_vs_ref=fwd_triton_vs_ref,
        fwd_cuda_vs_triton=fwd_cuda_vs_triton,
        bwd_max_err=bwd_max_err,
        cpu_avx_max_err=cpu_avx_max_err,
        cuda_ms=cuda_ms,
        triton_ms=triton_ms,
        cpu_avx_ms=cpu_avx_ms,
        notes=notes,
        errors=errors,
        gpu_required=True,
    )


# ---------------------------------------------------------------------------
# Final Pass/Fail Verifier & Public Entry Point
# ---------------------------------------------------------------------------

def _finalize_result(
    *,
    kern: KernelIR,
    vc: Optional[VerifyContractIR],
    audit: PTXAuditReport,
    fp_tol_fwd: float,
    fp_tol_bwd: float,
    fwd_cuda_vs_ref: Optional[float],
    fwd_triton_vs_ref: Optional[float],
    fwd_cuda_vs_triton: Optional[float],
    bwd_max_err: Optional[float],
    cpu_avx_max_err: Optional[float],
    cuda_ms: Optional[float],
    triton_ms: Optional[float],
    cpu_avx_ms: Optional[float],
    notes: List[str],
    errors: List[str],
    gpu_required: bool,
) -> ParityResult:
    require_zero_spill = bool(vc.zero_register_spill) if vc is not None else True

    if not audit.passed:
        failed = ", ".join(f.check for f in audit.findings if not f.passed)
        errors.append(f"PTX safety audit failed ({failed})")
    if audit.ptx_compiled and require_zero_spill and audit.local_spill_bytes != 0:
        errors.append(f"PTX register spill {audit.local_spill_bytes} B != 0")

    if not _within_tol(fwd_cuda_vs_ref, fp_tol_fwd):
        errors.append(f"CUDA fwd err {fwd_cuda_vs_ref:.2e} > {fp_tol_fwd:.1e}")
    if not _within_tol(fwd_triton_vs_ref, fp_tol_fwd):
        errors.append(f"Triton fwd err {fwd_triton_vs_ref:.2e} > {fp_tol_fwd:.1e}")
    if not _within_tol(fwd_cuda_vs_triton, fp_tol_fwd):
        errors.append(f"CUDA vs Triton TIM drift {fwd_cuda_vs_triton:.2e} > {fp_tol_fwd:.1e}")
    if not _within_tol(bwd_max_err, fp_tol_bwd):
        errors.append(f"Backward err {bwd_max_err:.2e} > {fp_tol_bwd:.1e}")
    if not _within_tol(cpu_avx_max_err, fp_tol_fwd):
        errors.append(f"CPU-AVX fwd err {cpu_avx_max_err:.2e} > {fp_tol_fwd:.1e}")

    any_backend_ran = any(x is not None for x in (fwd_cuda_vs_ref, fwd_triton_vs_ref, cpu_avx_max_err))
    if not any_backend_ran and gpu_required:
        errors.append("No live backend executed (CUDA GPU unavailable)")

    passed = len(errors) == 0
    detail_parts = list(notes)
    if audit.ptx_compiled:
        detail_parts.append(f"ptx={audit.arch},spill={audit.local_spill_bytes}B,barriers={audit.barrier_count}")
    if errors:
        detail_parts.append("ERRORS: " + "; ".join(errors))

    return ParityResult(
        kernel_name=kern.name,
        passed=passed,
        fwd_cuda_vs_ref=fwd_cuda_vs_ref,
        fwd_triton_vs_ref=fwd_triton_vs_ref,
        fwd_cuda_vs_triton=fwd_cuda_vs_triton,
        bwd_max_err=bwd_max_err,
        cpu_avx_max_err=cpu_avx_max_err,
        cuda_ms=cuda_ms,
        triton_ms=triton_ms,
        cpu_avx_ms=cpu_avx_ms,
        ptx_spill_bytes=audit.local_spill_bytes,
        details=" | ".join(detail_parts),
    )


def run_kernel_parity(
    vane_path: Path,
    sm: str = "sm_86",
    iters: int = 10,
    run_cpu_avx: bool = False,
) -> ParityResult:
    """Compile and execute a `.vane` kernel across CUDA, Triton (+autograd), and optionally CPU-AVX."""
    vpath = Path(vane_path).resolve()
    iters = max(1, int(iters))

    prog = parse_file(vpath)
    mod = lower_to_ir(prog)
    rep = verify_module(mod)
    if not mod.kernels:
        raise ValueError(f"No `kernel` block found in {vpath}")
    kern = next(iter(mod.kernels.values()))
    if not rep.ok:
        err_msg = "; ".join(str(e) for e in rep.errors)
        return ParityResult(
            kernel_name=kern.name,
            passed=False,
            details=f"Static verification failed: {err_msg}",
        )

    sched = mod.schedule_for(kern.name)
    vc = mod.verify_for(kern.name)
    fp_tol_fwd = vc.fp_error_fwd if (vc and vc.fp_error_fwd is not None) else 1e-3
    fp_tol_bwd = vc.fp_error_bwd if (vc and vc.fp_error_bwd is not None) else 1e-2

    dual = emit_dual(kern, vc=vc, sched=sched)
    audit = audit_cuda_and_ptx(kern, dual.cuda_source, vc=vc, arch=sm, run_nvcc=True)

    try:
        import torch  # type: ignore[import-untyped]
    except ImportError as exc:
        return ParityResult(
            kernel_name=kern.name,
            passed=False,
            ptx_spill_bytes=audit.local_spill_bytes,
            details=f"PyTorch is required for live numerical parity: {exc}",
        )

    with tempfile.TemporaryDirectory(prefix=f"vane_parity_{_c_ident(kern.name)}_") as td:
        work_dir = Path(td)
        if kern.kernel_kind == "rmsnorm_swiglu_int4":
            return _run_rmsnorm_swiglu_int4(
                torch, kern, sched, vc, dual.cuda_source, dual.triton_source,
                audit, sm, iters, run_cpu_avx, fp_tol_fwd, fp_tol_bwd, work_dir,
            )
        if kern.kernel_kind == "kvbits_cyclic_attn":
            return _run_kvbits_cyclic_attn(
                torch, kern, sched, vc, dual.cuda_source, dual.triton_source,
                audit, sm, iters, run_cpu_avx, fp_tol_fwd, fp_tol_bwd, work_dir,
            )
        if kern.kernel_kind == "kda_gated_delta":
            return _run_kda_gated_delta(
                torch, kern, sched, vc, dual.cuda_source, dual.triton_source,
                audit, sm, iters, run_cpu_avx, fp_tol_fwd, fp_tol_bwd, work_dir,
            )
        return _run_general_kernel(
            torch, kern, sched, vc, dual.cuda_source, dual.triton_source,
            audit, sm, iters, run_cpu_avx, fp_tol_fwd, fp_tol_bwd, work_dir,
        )


def format_parity_table(res: ParityResult) -> str:
    """Format a `ParityResult` as a clean CLI summary table."""
    def _fmt_err(v: Optional[float]) -> str:
        return "N/A" if v is None else f"{v:.3e}"

    def _fmt_ms(v: Optional[float]) -> str:
        return "N/A" if v is None else f"{v:.3f} ms"

    status = "PASS" if res.passed else "FAIL"
    rows = [
        ("Kernel", res.kernel_name),
        ("Status", status),
        ("PTX .local spill", f"{res.ptx_spill_bytes} B"),
        ("Fwd CUDA vs Ref", _fmt_err(res.fwd_cuda_vs_ref)),
        ("Fwd Triton vs Ref", _fmt_err(res.fwd_triton_vs_ref)),
        ("Fwd CUDA vs Triton", _fmt_err(res.fwd_cuda_vs_triton)),
        ("Bwd Max Abs Err", _fmt_err(res.bwd_max_err)),
        ("CPU-AVX Max Abs Err", _fmt_err(res.cpu_avx_max_err)),
        ("CUDA Latency", _fmt_ms(res.cuda_ms)),
        ("Triton Latency", _fmt_ms(res.triton_ms)),
        ("CPU-AVX Latency", _fmt_ms(res.cpu_avx_ms)),
        ("Details", res.details),
    ]
    w = max(len(k) for k, _ in rows)
    vw = max(24, max(len(v) for _, v in rows))
    border = "+" + "-" * (w + 2) + "+" + "-" * (vw + 2) + "+"
    lines = [border]
    for k, v in rows:
        lines.append(f"| {k:<{w}} | {v:<{vw}} |")
    lines.append(border)
    return "\n".join(lines)
