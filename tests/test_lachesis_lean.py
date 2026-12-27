# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for Backend 3 (--verify-lean): Lean 4 / Lachesis emission + real nvcc PTX 0-spill safety audit + CLI."""

from pathlib import Path
import subprocess
import sys
import pytest

from vane.backends.lachesis_lean import emit_lachesis_lean
from vane.backends.zero_tim import emit_cuda
from vane.ir import lower_to_ir
from vane.parser import parse_file
from vane.ptx_audit import audit_cuda_and_ptx, find_nvcc
from vane.verify import verify_module

ROOT = Path(__file__).resolve().parent.parent
KERN_FILES = sorted((ROOT / "examples" / "kernels").glob("*.vane"))


@pytest.mark.parametrize("kern_path", KERN_FILES, ids=lambda p: p.name)
def test_lachesis_lean_and_ptx_zero_spill_audit(kern_path: Path):
    mod = lower_to_ir(parse_file(kern_path))
    rep = verify_module(mod)
    assert rep.ok, f"Verify failed: {rep.errors}"

    kern = next(iter(mod.kernels.values()))
    vc = mod.verify_for(kern.name)
    cuda_src = emit_cuda(kern, vc)
    audit = audit_cuda_and_ptx(kern, cuda_src, vc=vc, arch="sm_86", run_nvcc=True)

    assert audit.passed, f"PTX audit failed for {kern.name}: {audit.findings}"
    if find_nvcc() is not None:
        assert audit.ptx_compiled, f"Expected real nvcc PTX compilation for {kern.name}"
        assert audit.local_spill_bytes == 0, f"Register spill detected: {audit.local_spill_bytes} B"
        assert audit.predicated_barriers == 0, f"Predicated bar.sync detected: {audit.predicated_barriers}"
        assert audit.barrier_count >= 1

    art = emit_lachesis_lean(kern, vc, audit, standalone=True)
    lean = art.lean_source
    assert f"namespace Vane.Lachesis.{kern.name}" in lean
    assert f"theorem {kern.name}_smem_aligned" in lean
    assert f"theorem {kern.name}_zero_register_spill" in lean
    assert f"theorem {kern.name}_barrier_uniform" in lean
    assert f"theorem {kern.name}_bounds_safe" in lean
    assert f"theorem {kern.name}_no_data_race" in lean
    assert f"theorem {kern.name}_fp_error_within_contract" in lean
    assert lean.count("{") == lean.count("}")
    assert lean.count("(") == lean.count(")")

    # Also verify non-standalone Lachesis import mode
    art_imp = emit_lachesis_lean(kern, vc, audit, standalone=False)
    assert "import Lachesis.PTX.Semantics" in art_imp.lean_source

    print(
        f"\n  [LACHESIS:{kern.name}] nvcc_ptx={audit.ptx_compiled}, "
        f".local_spill={audit.local_spill_bytes}B, barriers={audit.barrier_count} "
        f"(predicated={audit.predicated_barriers}), insts={audit.detected_instructions}"
    )


def test_vanec_cli_end_to_end(tmp_path: Path):
    # 1. check arch
    r1 = subprocess.run(
        [sys.executable, "-m", "vane", "check", str(ROOT / "examples" / "arch" / "qwen4_exp.vane")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r1.returncode == 0, r1.stderr
    assert "OK:" in r1.stdout

    # 2. compile --target ese-cpp
    cpp_out = tmp_path / "build_hy_v4_flash.cpp"
    r2 = subprocess.run(
        [
            sys.executable, "-m", "vane", "compile",
            str(ROOT / "examples" / "arch" / "hy_v4_flash.vane"),
            "--target", "ese-cpp", "-o", str(cpp_out),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r2.returncode == 0, r2.stderr
    assert cpp_out.is_file()

    # 3. compile --target dual --verify-lean
    out_dir = tmp_path / "dual_out"
    r3 = subprocess.run(
        [
            sys.executable, "-m", "vane", "compile",
            str(ROOT / "examples" / "kernels" / "kvbits_cyclic_attn.vane"),
            "--target", "dual", "--verify-lean", "-o", str(out_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert r3.returncode == 0, r3.stderr
    assert (out_dir / "kvbits_cyclic_attn.cu").is_file()
    assert (out_dir / "kvbits_cyclic_attn_triton.py").is_file()
    assert (out_dir / "kvbits_cyclic_attn_lachesis.lean").is_file()
