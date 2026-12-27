# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only verification suite for Vane Tiled Tensor-Core Register-Only INT4 Triton Codegen.

Verifies (100% CPU-only, zero GPU invocations):
  1. `vanec compile examples/kernels/rmsnorm_swiglu_int4.vane --target triton` (and `emit_triton`
     / `emit_dual` / `emit_general_triton`) emits valid Triton Python containing:
       - Tiled Tensor-Core `tl.dot(` kernels for `M >= 16` (`BLOCK_M >= 16, BLOCK_N >= 16, BLOCK_K >= 32`)
       - Register-only signed INT4 nibble unpacking (`& 0xF`, `>> 4`, two's complement sign extension,
         `tl.interleave`, `tl.trans`) with ZERO global HBM transient weight dequantization buffers
       - FP16 (`tl.float16`) and BF16 (`tl.bfloat16`) Tensor-Core tile casts + FP32 accumulation
       - Automatic small-`M < 16` decode fallback and full 2D boundary masking for non-power-of-2 shapes
  2. Generated Triton Python parses cleanly (`ast.parse`), bytecode-compiles (`py_compile`),
     imports cleanly on CPU, and satisfies static autograd arity & Triton mask invariants.
  3. General INT4-weight fused `.vane` kernels compile through `emit_general_triton` with
     `_vane_dequant_dot_tiled_fwd_kernel` and `_vane_dequant_dot_tiled_bwd_a_kernel`.
  4. Exact CPU mathematical equivalence (pure PyTorch FP32 vs FP64 reference) of the tiled register-only
     INT4 unpack + `tl.dot` forward and frozen-base QLoRA backward across power-of-2,
     non-power-of-2, decode `M < 16`, varying `GROUP_SIZE` vs `BLOCK_K`, and INT4 extreme values.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import py_compile
import subprocess
import sys
import types
from typing import Any

import pytest
import torch

from vane.backends.general_codegen import emit_general_triton, emit_tiled_rmsnorm_swiglu_int4_triton
from vane.backends.zero_tim import emit_dual, emit_triton
from vane.ir import lower_to_ir
from vane.parser import parse_file, parse_source
from vane.verify import verify_module

ROOT = Path(__file__).resolve().parent.parent
VANEC = ROOT / "vanec"
KERN_DIR = ROOT / "examples" / "kernels"


# ---------------------------------------------------------------------------
# AST & Static Inspection Helpers
# ---------------------------------------------------------------------------

def _parse_and_compile_python(source: str, filename: str, tmp_path: Path) -> tuple[ast.Module, Path]:
    tree = ast.parse(source, filename=filename)
    py_path = tmp_path / filename
    py_path.write_text(source, encoding="utf-8")
    py_compile.compile(str(py_path), doraise=True)
    return tree, py_path


def _make_triton_cpu_stubs() -> tuple[types.ModuleType, types.ModuleType]:
    triton_stub = types.ModuleType("triton")
    tl_stub = types.ModuleType("triton.language")
    tl_stub.constexpr = Any  # type: ignore[attr-defined]
    triton_stub.language = tl_stub  # type: ignore[attr-defined]
    triton_stub.jit = lambda fn=None, **_kw: (fn if fn is not None else (lambda f: f))  # type: ignore[attr-defined]
    triton_stub.next_power_of_2 = lambda n: 1 if n <= 1 else 1 << (int(n) - 1).bit_length()  # type: ignore[attr-defined]
    triton_stub.cdiv = lambda a, b: (int(a) + int(b) - 1) // int(b)  # type: ignore[attr-defined]
    return triton_stub, tl_stub


def _load_cpu_module(py_path: Path, mod_name: str) -> Any:
    injected = False
    if importlib.util.find_spec("triton") is None and "triton" not in sys.modules:
        triton_stub, tl_stub = _make_triton_cpu_stubs()
        sys.modules["triton"] = triton_stub
        sys.modules["triton.language"] = tl_stub
        injected = True
    try:
        spec = importlib.util.spec_from_file_location(mod_name, py_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if injected:
            sys.modules.pop("triton.language", None)
            sys.modules.pop("triton", None)


def _iter_triton_jit_functions(tree: ast.Module) -> list[ast.FunctionDef]:
    out: list[ast.FunctionDef] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                dec_src = ast.unparse(dec)
                if "triton.jit" in dec_src:
                    out.append(node)
                    break
    return out


def _assert_zero_global_weight_dequant_alloc(tree: ast.Module) -> None:
    """Prove statically that NO `torch.empty/zeros/ones/full` allocates an `(N, H)` or `(H, N)` weight matrix."""
    alloc_fns = {"empty", "zeros", "ones", "full", "empty_like", "zeros_like"}
    forbidden_shapes = {("N", "H"), ("H", "N"), ("N", "H_half"), ("H_half", "N")}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in alloc_fns and isinstance(node.func.value, ast.Name) and node.func.value.id == "torch":
                if node.args and isinstance(node.args[0], (ast.Tuple, ast.List)):
                    dims = tuple(
                        el.id if isinstance(el, ast.Name) else ast.unparse(el)
                        for el in node.args[0].elts
                    )
                    assert dims not in forbidden_shapes, (
                        f"Forbidden global weight dequant buffer allocation detected: torch.{node.func.attr}({dims})"
                    )


def _assert_autograd_arity_matches(tree: ast.Module) -> None:
    """Verify every `torch.autograd.Function` subclass has backward return arity == forward arg count (minus ctx)."""
    found = False
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            bases = [ast.unparse(b) for b in node.bases]
            if any("torch.autograd.Function" in b for b in bases):
                found = True
                fwd_fn = next(
                    (m for m in node.body if isinstance(m, ast.FunctionDef) and m.name == "forward"),
                    None,
                )
                bwd_fn = next(
                    (m for m in node.body if isinstance(m, ast.FunctionDef) and m.name == "backward"),
                    None,
                )
                assert fwd_fn is not None and bwd_fn is not None
                n_fwd_inputs = len(fwd_fn.args.args) - 1  # exclude ctx
                returns = [n for n in ast.walk(bwd_fn) if isinstance(n, ast.Return) and n.value is not None]
                assert returns, "backward() must return gradients"
                for ret in returns:
                    if isinstance(ret.value, ast.Tuple):
                        assert len(ret.value.elts) == n_fwd_inputs, (
                            f"{node.name}.backward returns {len(ret.value.elts)} items, "
                            f"expected {n_fwd_inputs} to match forward(ctx, ...)"
                        )
    assert found, "Expected a torch.autograd.Function subclass in emitted Triton module"


def _assert_tiled_tl_dot_and_register_unpack(source: str, tree: ast.Module, *, min_dot_calls: int = 2) -> None:
    jit_fns = _iter_triton_jit_functions(tree)
    tiled_fns = [fn for fn in jit_fns if "tiled" in fn.name]
    assert tiled_fns, "Expected at least one tiled `@triton.jit` kernel"

    total_dot_calls = 0
    saw_fp16_cast = False
    saw_bf16_cast = False
    saw_interleave = False
    saw_mask_load = False
    saw_mask_store = False

    for fn in tiled_fns:
        fn_src = ast.unparse(fn)
        assert "& 15" in fn_src or "& 0xF" in source, f"Missing low-nibble mask in {fn.name}"
        assert ">> 4" in fn_src, f"Missing high-nibble shift in {fn.name}"
        assert "tl.float32" in fn_src, f"Missing FP32 accumulator in {fn.name}"
        if "tl.float16" in fn_src:
            saw_fp16_cast = True
        if "tl.bfloat16" in fn_src:
            saw_bf16_cast = True
        if "tl.interleave(" in fn_src:
            saw_interleave = True

        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "dot" and isinstance(node.func.value, ast.Name) and node.func.value.id == "tl":
                    total_dot_calls += 1
                    kw_names = {kw.arg for kw in node.keywords}
                    assert "acc" in kw_names, f"tl.dot in {fn.name} must accumulate in FP32 via acc=..."
                elif node.func.attr == "load" and isinstance(node.func.value, ast.Name) and node.func.value.id == "tl":
                    kw_names = {kw.arg for kw in node.keywords}
                    assert "mask" in kw_names, f"Every tl.load in tiled kernel {fn.name} must be masked!"
                    saw_mask_load = True
                elif node.func.attr == "store" and isinstance(node.func.value, ast.Name) and node.func.value.id == "tl":
                    kw_names = {kw.arg for kw in node.keywords}
                    assert "mask" in kw_names, f"Every tl.store in tiled kernel {fn.name} must be masked!"
                    saw_mask_store = True

    assert total_dot_calls >= min_dot_calls, f"Expected >= {min_dot_calls} tl.dot calls, got {total_dot_calls}"
    assert saw_fp16_cast and saw_bf16_cast, "Expected both tl.float16 and tl.bfloat16 Tensor-Core tile paths"
    assert saw_interleave, "Expected register-only tl.interleave nibble reconstruction"
    assert saw_mask_load and saw_mask_store


# ---------------------------------------------------------------------------
# 1. CLI `vanec compile` & Direct API Tests on `rmsnorm_swiglu_int4.vane`
# ---------------------------------------------------------------------------

def test_vanec_cli_compiles_rmsnorm_swiglu_int4_to_tiled_tl_dot(tmp_path: Path) -> None:
    vane_file = KERN_DIR / "rmsnorm_swiglu_int4.vane"
    out_py = tmp_path / "rmsnorm_swiglu_int4_triton.py"
    proc = subprocess.run(
        [sys.executable, str(VANEC), "compile", str(vane_file), "--target", "triton", "-o", str(out_py)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"vanec compile failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert out_py.is_file()
    src = out_py.read_text(encoding="utf-8")

    # Parse, bytecode-compile, and load on CPU
    tree, _ = _parse_and_compile_python(src, out_py.name, tmp_path)
    _assert_zero_global_weight_dequant_alloc(tree)
    _assert_autograd_arity_matches(tree)
    _assert_tiled_tl_dot_and_register_unpack(src, tree, min_dot_calls=4)

    # Verify both tiled M >= 16 AND small-M < 16 decode fallback paths exist
    assert "_rmsnorm_swiglu_int4_tiled_fwd_kernel" in src
    assert "_rmsnorm_swiglu_int4_tiled_bwd_dxnorm_kernel" in src
    assert "_rmsnorm_swiglu_int4_fwd_kernel" in src
    assert "_rmsnorm_swiglu_int4_bwd_dxnorm_kernel" in src
    assert "M >= 16" in src
    assert "dequant_wg_tile" in src and "dequant_wu_tile" in src
    assert "tl.dot(" in src

    # Import generated module cleanly on CPU and verify dispatch helpers
    mod = _load_cpu_module(out_py, "vane_cpu_rmsnorm_swiglu_int4")
    assert mod.VANE_KERNEL_NAME == "rmsnorm_swiglu_int4"
    assert mod.VANE_TILED_INT4_ENABLED is True
    assert callable(mod.rmsnorm_swiglu_int4)
    assert mod._vane_resolve_dot_dtype_code(torch.float16, None) == 1
    assert mod._vane_resolve_dot_dtype_code(torch.bfloat16, None) == 2
    assert mod._vane_resolve_dot_dtype_code(torch.float32, None) == 0
    assert mod._vane_resolve_dot_dtype_code(torch.float32, "fp16") == 1
    assert mod._vane_resolve_dot_dtype_code(torch.float32, "bf16") == 2

    bm16, bn16, bk32 = mod._vane_select_tiled_blocks(16, 32, 32, 32)
    assert (bm16, bn16, bk32) == (16, 32, 32)
    bm32, bn64, bk64 = mod._vane_select_tiled_blocks(128, 32, 64, 64)
    assert (bm32, bn64, bk64) == (32, 64, 64)


def test_emit_dual_and_general_codegen_rmsnorm_swiglu_int4(tmp_path: Path) -> None:
    mod_ir = lower_to_ir(parse_file(KERN_DIR / "rmsnorm_swiglu_int4.vane"))
    assert verify_module(mod_ir).ok
    kern = mod_ir.kernels["rmsnorm_swiglu_int4"]
    sched = mod_ir.schedule_for(kern.name)
    vc = mod_ir.verify_for(kern.name)

    # Path A: emit_triton / emit_dual / emit_tiled_rmsnorm_swiglu_int4_triton
    tri_direct = emit_tiled_rmsnorm_swiglu_int4_triton(kern, vc=vc)
    tri_zero_tim = emit_triton(kern, vc=vc, sched=sched)
    dual = emit_dual(kern, vc=vc, sched=sched)
    assert tri_direct == tri_zero_tim == dual.triton_source
    t_a, _ = _parse_and_compile_python(tri_direct, "rmsnorm_swiglu_int4_direct.py", tmp_path)
    _assert_zero_global_weight_dequant_alloc(t_a)
    _assert_tiled_tl_dot_and_register_unpack(tri_direct, t_a, min_dot_calls=4)

    # Path B: general SSA codegen path (`emit_general_triton`) on the exact same IR
    tri_gen = emit_general_triton(kern, sched=sched, vc=vc)
    t_b, py_b = _parse_and_compile_python(tri_gen, "rmsnorm_swiglu_int4_general.py", tmp_path)
    _assert_zero_global_weight_dequant_alloc(t_b)
    _assert_autograd_arity_matches(t_b)
    _assert_tiled_tl_dot_and_register_unpack(tri_gen, t_b, min_dot_calls=2)
    assert "_vane_dequant_dot_tiled_fwd_kernel" in tri_gen
    assert "_vane_dequant_dot_tiled_bwd_a_kernel" in tri_gen
    assert "_vane_dequant_dot_fwd_kernel" in tri_gen
    _load_cpu_module(py_b, "vane_cpu_rmsnorm_swiglu_int4_gen")


def test_general_custom_int4_geglu_kernel_emits_tiled_tl_dot(tmp_path: Path) -> None:
    src_vane = """
kernel custom_qint4_geglu_fused<H=256, N=128, G=32, BLOCK_SIZE=64, EPS=1e-6>(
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
    mod_ir = lower_to_ir(parse_source(src_vane))
    assert verify_module(mod_ir).ok
    kern = mod_ir.kernels["custom_qint4_geglu_fused"]
    assert kern.kernel_kind == "generic"

    tri_src = emit_triton(kern)
    tree, py_path = _parse_and_compile_python(tri_src, "custom_qint4_geglu_fused.py", tmp_path)
    _assert_zero_global_weight_dequant_alloc(tree)
    _assert_autograd_arity_matches(tree)
    _assert_tiled_tl_dot_and_register_unpack(tri_src, tree, min_dot_calls=2)
    assert "dequant_w_tile" in tri_src
    assert "dequant_w_nk" in tri_src
    assert "M >= 16" in tri_src

    mod = _load_cpu_module(py_path, "vane_cpu_custom_qint4_geglu_fused")
    assert callable(mod.custom_qint4_geglu_fused)


# ---------------------------------------------------------------------------
# 2. CPU Mathematical Equivalence of Tiled Register-Only INT4 Unpack + tl.dot
# ---------------------------------------------------------------------------

def _pack_signed_int4_torch(w_int8: torch.Tensor) -> torch.Tensor:
    """Pack signed INT4 values in [-8, 7] along even last dim into uint8 (lo nibble, hi nibble)."""
    assert w_int8.shape[-1] % 2 == 0
    lo = (w_int8[..., 0::2].to(torch.int32) & 0xF).to(torch.uint8)
    hi = (w_int8[..., 1::2].to(torch.int32) & 0xF).to(torch.uint8)
    return (lo | (hi << 4)).contiguous()


def _cpu_simulate_tiled_int4_dot_fwd(
    a: torch.Tensor,           # [M, H] float32
    w_q: torch.Tensor,         # [N, H // 2] uint8
    scales: torch.Tensor,      # [N, H // G] float32
    *,
    group_size: int,
    block_m: int,
    block_n: int,
    block_k: int,
    dot_dtype: str = "fp32",
) -> torch.Tensor:
    """Line-by-line CPU mirror of `_vane_dequant_dot_tiled_fwd_kernel` (including 2D masking)."""
    M, H = a.shape
    N, h_bytes = w_q.shape
    assert h_bytes * 2 == H
    out = torch.zeros((M, N), dtype=torch.float32)

    for m0 in range(0, M, block_m):
        offs_m = m0 + torch.arange(block_m, dtype=torch.long)
        mask_m = offs_m < M
        m_safe = torch.clamp(offs_m, max=M - 1)

        for n0 in range(0, N, block_n):
            offs_n = n0 + torch.arange(block_n, dtype=torch.long)
            mask_n = offs_n < N
            n_safe = torch.clamp(offs_n, max=N - 1)

            acc = torch.zeros((block_m, block_n), dtype=torch.float32)
            for k0 in range(0, H, block_k):
                offs_k = k0 + torch.arange(block_k, dtype=torch.long)
                mask_k = offs_k < H
                k_safe = torch.clamp(offs_k, max=H - 1)

                a_tile = torch.where(
                    mask_m[:, None] & mask_k[None, :],
                    a[m_safe[:, None], k_safe[None, :]],
                    torch.tensor(0.0, dtype=torch.float32),
                )

                kb_offs = (k0 >> 1) + torch.arange(block_k // 2, dtype=torch.long)
                kb_mask = kb_offs < h_bytes
                kb_safe = torch.clamp(kb_offs, max=h_bytes - 1)
                w_mask = mask_n[:, None] & kb_mask[None, :]

                bq = torch.where(
                    w_mask,
                    w_q[n_safe[:, None], kb_safe[None, :]],
                    torch.tensor(0, dtype=torch.uint8),
                ).to(torch.int32)
                lo_u = bq & 0xF
                hi_u = (bq >> 4) & 0xF
                lo_q = torch.where(lo_u >= 8, lo_u - 16, lo_u).to(torch.float32)
                hi_q = torch.where(hi_u >= 8, hi_u - 16, hi_u).to(torch.float32)

                if (group_size >= block_k) and ((group_size % block_k) == 0):
                    grp_idx = k0 // group_size
                    sv = torch.where(
                        mask_n[:, None],
                        scales[n_safe, grp_idx][:, None],
                        torch.tensor(0.0, dtype=torch.float32),
                    )
                else:
                    grp_offs = torch.clamp((kb_offs << 1) // group_size, max=scales.shape[1] - 1)
                    sv = torch.where(
                        w_mask,
                        scales[n_safe[:, None], grp_offs[None, :]],
                        torch.tensor(0.0, dtype=torch.float32),
                    )

                # Register-only interleave + transpose -> dequant_w_tile [BLOCK_K, BLOCK_N]
                w_nk = torch.empty((block_n, block_k), dtype=torch.float32)
                w_nk[:, 0::2] = lo_q * sv
                w_nk[:, 1::2] = hi_q * sv
                dequant_w_tile = w_nk.t()  # [BLOCK_K, BLOCK_N]

                if dot_dtype == "fp16":
                    a_tc = a_tile.to(torch.float16).float()
                    w_tc = dequant_w_tile.to(torch.float16).float()
                    acc += a_tc @ w_tc
                elif dot_dtype == "bf16":
                    a_tc = a_tile.to(torch.bfloat16).float()
                    w_tc = dequant_w_tile.to(torch.bfloat16).float()
                    acc += a_tc @ w_tc
                else:
                    acc += a_tile @ dequant_w_tile

            m_valid = min(block_m, M - m0)
            n_valid = min(block_n, N - n0)
            out[m0 : m0 + m_valid, n0 : n0 + n_valid] = acc[:m_valid, :n_valid]
    return out


def _cpu_simulate_tiled_int4_dot_bwd_a(
    go: torch.Tensor,          # [M, N] float32
    w_q: torch.Tensor,         # [N, H // 2] uint8
    scales: torch.Tensor,      # [N, H // G] float32
    *,
    group_size: int,
    block_m: int,
    block_n: int,
    block_k: int,
) -> torch.Tensor:
    """Line-by-line CPU mirror of `_vane_dequant_dot_tiled_bwd_a_kernel` (dA = dOut @ W_deq)."""
    M, N = go.shape
    N_w, h_bytes = w_q.shape
    assert N_w == N
    H = h_bytes * 2
    da = torch.zeros((M, H), dtype=torch.float32)

    for m0 in range(0, M, block_m):
        offs_m = m0 + torch.arange(block_m, dtype=torch.long)
        mask_m = offs_m < M
        m_safe = torch.clamp(offs_m, max=M - 1)

        for k0 in range(0, H, block_k):
            kb_offs = (k0 >> 1) + torch.arange(block_k // 2, dtype=torch.long)
            kb_mask = kb_offs < h_bytes
            kb_safe = torch.clamp(kb_offs, max=h_bytes - 1)

            acc = torch.zeros((block_m, block_k), dtype=torch.float32)
            for n0 in range(0, N, block_n):
                offs_n = n0 + torch.arange(block_n, dtype=torch.long)
                mask_n = offs_n < N
                n_safe = torch.clamp(offs_n, max=N - 1)
                w_mask = mask_n[:, None] & kb_mask[None, :]

                go_tile = torch.where(
                    mask_m[:, None] & mask_n[None, :],
                    go[m_safe[:, None], n_safe[None, :]],
                    torch.tensor(0.0, dtype=torch.float32),
                )

                bq = torch.where(
                    w_mask,
                    w_q[n_safe[:, None], kb_safe[None, :]],
                    torch.tensor(0, dtype=torch.uint8),
                ).to(torch.int32)
                lo_u = bq & 0xF
                hi_u = (bq >> 4) & 0xF
                lo_q = torch.where(lo_u >= 8, lo_u - 16, lo_u).to(torch.float32)
                hi_q = torch.where(hi_u >= 8, hi_u - 16, hi_u).to(torch.float32)

                if (group_size >= block_k) and ((group_size % block_k) == 0):
                    grp_idx = k0 // group_size
                    sv = torch.where(
                        mask_n[:, None],
                        scales[n_safe, grp_idx][:, None],
                        torch.tensor(0.0, dtype=torch.float32),
                    )
                else:
                    grp_offs = torch.clamp((kb_offs << 1) // group_size, max=scales.shape[1] - 1)
                    sv = torch.where(
                        w_mask,
                        scales[n_safe[:, None], grp_offs[None, :]],
                        torch.tensor(0.0, dtype=torch.float32),
                    )

                w_nk = torch.empty((block_n, block_k), dtype=torch.float32)
                w_nk[:, 0::2] = lo_q * sv
                w_nk[:, 1::2] = hi_q * sv
                acc += go_tile @ w_nk

            m_valid = min(block_m, M - m0)
            k_valid = min(block_k, H - k0)
            da[m0 : m0 + m_valid, k0 : k0 + k_valid] = acc[:m_valid, :k_valid]
    return da


@pytest.mark.parametrize(
    "M,H,N,G,bm,bn,bk",
    [
        # Standard power-of-2 shapes
        (32, 256, 128, 32, 32, 32, 32),
        # Non-power-of-2 M, H, N exercising full 2D boundary masking
        (19, 96, 50, 32, 32, 32, 32),
        (17, 160, 37, 32, 16, 16, 64),
        # Group size smaller than BLOCK_K (G=16 < BK=32) & larger (G=64 > BK=32) & non-power-of-2 G=48
        (24, 128, 48, 16, 16, 32, 32),
        (24, 128, 48, 64, 16, 32, 32),
        (20, 96, 40, 48, 16, 32, 32),
        # Small M < 16 shapes (still algebraically exact even under tiled masking)
        (1, 64, 32, 32, 16, 16, 32),
        (7, 96, 29, 32, 16, 16, 32),
    ],
)
def test_tiled_int4_unpack_and_dot_cpu_mathematical_equivalence(
    M: int, H: int, N: int, G: int, bm: int, bn: int, bk: int
) -> None:
    gen = torch.Generator().manual_seed(1000 + M * 13 + H * 7 + N * 3 + G)
    x = torch.randn((M, H), generator=gen, dtype=torch.float32) * 0.5
    gamma = torch.randn((H,), generator=gen, dtype=torch.float32) * 0.3 + 1.0
    wg_i = torch.randint(-8, 8, (N, H), generator=gen, dtype=torch.int8)
    wu_i = torch.randint(-8, 8, (N, H), generator=gen, dtype=torch.int8)
    # Explicitly stamp signed INT4 extremes (-8 and +7) into both lo and hi nibble positions
    wg_i[0, 0], wg_i[0, 1] = -8, 7
    wg_i[-1, -2], wg_i[-1, -1] = 7, -8
    wu_i[0, 0], wu_i[0, 1] = 7, -8

    sg = torch.rand((N, H // G), generator=gen, dtype=torch.float32) * 0.08 + 0.02
    su = torch.rand((N, H // G), generator=gen, dtype=torch.float32) * 0.08 + 0.02
    wg_q = _pack_signed_int4_torch(wg_i)
    wu_q = _pack_signed_int4_torch(wu_i)
    grad_out = torch.randn((M, N), generator=gen, dtype=torch.float32)
    eps = 1e-6

    # PyTorch FP64 gold reference (forward + backward wrt x and gamma)
    x_t = x.to(torch.float64).requires_grad_(True)
    g_t = gamma.to(torch.float64).requires_grad_(True)
    wg_fp64 = wg_i.to(torch.float64) * sg.to(torch.float64).repeat_interleave(G, dim=1)
    wu_fp64 = wu_i.to(torch.float64) * su.to(torch.float64).repeat_interleave(G, dim=1)
    inv_rms_ref = torch.rsqrt(x_t.pow(2).mean(dim=-1, keepdim=True) + eps)
    xn_ref = x_t * inv_rms_ref * g_t
    y_ref = torch.nn.functional.silu(xn_ref @ wg_fp64.t()) * (xn_ref @ wu_fp64.t())
    dx_ref, dgamma_ref = torch.autograd.grad(y_ref, (x_t, g_t), grad_out.to(torch.float64))

    # Tiled register-only FP32 forward
    inv_rms = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)
    x_norm = x * inv_rms * gamma[None, :]
    gate_pre = _cpu_simulate_tiled_int4_dot_fwd(x_norm, wg_q, sg, group_size=G, block_m=bm, block_n=bn, block_k=bk, dot_dtype="fp32")
    up_pre = _cpu_simulate_tiled_int4_dot_fwd(x_norm, wu_q, su, group_size=G, block_m=bm, block_n=bn, block_k=bk, dot_dtype="fp32")
    sig = torch.sigmoid(gate_pre)
    y_tiled = (gate_pre * sig) * up_pre

    # Tiled register-only FP32 backward (exact frozen-base QLoRA)
    d_u = grad_out * (gate_pre * sig)
    d_g = grad_out * up_pre * sig * (1.0 + gate_pre * (1.0 - sig))
    d_xnorm = (
        _cpu_simulate_tiled_int4_dot_bwd_a(d_g, wg_q, sg, group_size=G, block_m=bm, block_n=bn, block_k=bk)
        + _cpu_simulate_tiled_int4_dot_bwd_a(d_u, wu_q, su, group_size=G, block_m=bm, block_n=bn, block_k=bk)
    )
    d_gamma = (d_xnorm * (x * inv_rms)).sum(dim=0)
    a_bwd = d_xnorm * gamma[None, :]
    dot_ax = (a_bwd * x).sum(dim=1, keepdim=True)
    d_x = inv_rms * a_bwd - (inv_rms.pow(3) / float(H)) * dot_ax * x

    fwd_err = float((y_tiled.to(torch.float64) - y_ref.detach()).abs().max().item())
    dx_err = float((d_x.to(torch.float64) - dx_ref).abs().max().item())
    dg_err = float((d_gamma.to(torch.float64) - dgamma_ref).abs().max().item())

    assert fwd_err < 1e-4, f"Tiled FP32 forward err too high vs FP64: {fwd_err}"
    assert dx_err < 1e-4, f"Tiled FP32 backward d_x err too high vs FP64: {dx_err}"
    assert dg_err < 1e-4, f"Tiled FP32 backward d_gamma err too high vs FP64: {dg_err}"

    # Also verify exact < 1e-5 parity of raw tiled matmul against dense FP32 matmul
    wg_f32 = wg_fp64.float()
    raw_dot_err = float((gate_pre - (x_norm @ wg_f32.t())).abs().max().item())
    assert raw_dot_err < 1e-5, f"Tiled FP32 matmul drift vs dense FP32 matmul: {raw_dot_err}"

    # Verify FP16 & BF16 Tensor-Core tile paths match exact cast-then-FP32-accum reference!
    for tc_mode, cast_fn in [
        ("fp16", lambda arr: arr.to(torch.float16).float()),
        ("bf16", lambda arr: arr.to(torch.bfloat16).float()),
    ]:
        g_tc = _cpu_simulate_tiled_int4_dot_fwd(
            x_norm, wg_q, sg, group_size=G, block_m=bm, block_n=bn, block_k=bk, dot_dtype=tc_mode
        )
        g_tc_ref = cast_fn(x_norm) @ cast_fn(wg_f32).t()
        tc_err = float((g_tc - g_tc_ref).abs().max().item())
        assert tc_err < 1e-5, f"Tiled {tc_mode} Tensor-Core dot mismatch vs reference: {tc_err}"
