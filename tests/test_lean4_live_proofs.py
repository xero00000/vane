# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""Live Lean 4 + Lake machine-checked formal verification tests for Vane flagship kernels."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import pytest

from vane.backends.lachesis_lean import LeanVerifyArtifact, emit_lachesis_lean
from vane.backends.lean_runner import (
    LACHESIS_GIT_URL,
    check_lean_source,
    detect_lean_version,
    emit_lake_workspace,
    find_lean_toolchain,
    run_lake_build,
    source_contains_native_decide,
    source_contains_sorry,
)
from vane.backends.zero_tim import emit_cuda
from vane.ir import lower_to_ir
from vane.parser import parse_file
from vane.ptx_audit import audit_cuda_and_ptx
from vane.verify import verify_module

ROOT = Path(__file__).resolve().parent.parent
FLAGSHIP_KERNELS = [
    ROOT / "examples" / "kernels" / "rmsnorm_swiglu_int4.vane",
    ROOT / "examples" / "kernels" / "kvbits_cyclic_attn.vane",
    ROOT / "examples" / "kernels" / "kda_gated_delta.vane",
]

LEAN_BIN, LAKE_BIN = find_lean_toolchain()


def _emit_flagship_artifact(kern_path: Path, *, standalone: bool) -> LeanVerifyArtifact:
    mod = lower_to_ir(parse_file(kern_path))
    rep = verify_module(mod)
    assert rep.ok, f"Static verify failed for {kern_path.name}: {rep.errors}"

    kern = next(iter(mod.kernels.values()))
    vc = mod.verify_for(kern.name)
    cuda_src = emit_cuda(kern, vc)
    audit = audit_cuda_and_ptx(kern, cuda_src, vc=vc, arch="sm_86", run_nvcc=True)
    assert audit.passed, f"PTX audit failed for {kern.name}: {audit.findings}"
    return emit_lachesis_lean(kern, vc, audit, standalone=standalone)


@pytest.mark.skipif(LEAN_BIN is None or LAKE_BIN is None, reason="Lean 4 + Lake toolchain not installed")
def test_lean4_toolchain_discovery():
    lean_bin, lake_bin = find_lean_toolchain()
    assert lean_bin is not None and Path(lean_bin).is_file()
    assert lake_bin is not None and Path(lake_bin).is_file()

    raw_ver, tc_spec = detect_lean_version(lean_bin)
    assert "Lean (version 4." in raw_ver, f"Unexpected Lean version string: {raw_ver}"
    assert tc_spec.startswith("leanprover/lean4:v4."), f"Unexpected toolchain spec: {tc_spec}"
    print(f"\n  [TOOLCHAIN] lean={lean_bin} | lake={lake_bin} | {raw_ver} ({tc_spec})")


@pytest.mark.skipif(LEAN_BIN is None, reason="Lean 4 compiler not installed")
@pytest.mark.parametrize("kern_path", FLAGSHIP_KERNELS, ids=lambda p: p.name)
def test_flagship_kernels_live_lean4_standalone(kern_path: Path):
    art = _emit_flagship_artifact(kern_path, standalone=True)
    src = art.lean_source

    # Zero sorry, zero native_decide, balanced delimiters
    assert not source_contains_sorry(src), f"{art.kernel_name} contains sorry/admit"
    assert not source_contains_native_decide(src), f"{art.kernel_name} uses native_decide"
    assert not art.has_sorry
    assert src.count("{") == src.count("}")
    assert src.count("(") == src.count(")")

    # Every theorem obligation present
    kname = art.kernel_name
    for thm in (
        f"theorem {kname}_smem_aligned",
        f"theorem {kname}_zero_register_spill",
        f"theorem {kname}_barrier_uniform",
        f"theorem {kname}_bounds_safe",
        f"theorem {kname}_smem_disjoint",
        f"theorem {kname}_smem_within_budget",
        f"theorem {kname}_no_data_race",
        f"theorem {kname}_fp_error_within_contract",
        f"theorem {kname}_fp_error_bwd_within_contract",
    ):
        assert thm in src, f"Missing expected theorem `{thm}`"

    # Real Lean 4 compiler machine-checked with -DwarningAsError=true
    assert art.lean_installed is True
    assert art.lean_checked is True, f"Lean 4 failed for {kname}:\n{art.lean_output}"

    direct = check_lean_source(src, module_name=kname, warning_as_error=True)
    assert direct.ok is True, f"Direct check_lean_source failed:\n{direct.output}"
    assert direct.exit_code == 0
    assert direct.has_sorry is False
    assert direct.has_native_decide is False
    assert direct.elapsed_sec >= 0.0

    print(
        f"\n  [LEAN4:standalone:{kname}] checked=True exit=0 "
        f"sorry=False native_decide=False elapsed={direct.elapsed_sec:.2f}s"
    )


@pytest.mark.skipif(LEAN_BIN is None, reason="Lean 4 compiler not installed")
@pytest.mark.parametrize("kern_path", FLAGSHIP_KERNELS, ids=lambda p: p.name)
def test_flagship_kernels_live_lean4_lachesis_import_mode(kern_path: Path):
    art = _emit_flagship_artifact(kern_path, standalone=False)
    src = art.lean_source

    assert "import Lachesis.PTX.Semantics" in src
    assert "import Lachesis.PTX.MemoryModel" in src
    assert "import Lachesis.PTX.Barrier" in src
    assert "open Lachesis.PTX" in src
    assert not source_contains_sorry(src)
    assert not source_contains_native_decide(src)

    assert art.lean_installed is True
    assert art.lean_checked is True, f"Lean 4 (Lachesis import mode) failed for {art.kernel_name}:\n{art.lean_output}"

    print(
        f"\n  [LEAN4:lachesis-import:{art.kernel_name}] checked=True exit=0 "
        f"sorry=False native_decide=False elapsed={art.elapsed_sec:.2f}s"
    )


@pytest.mark.skipif(LEAN_BIN is None or LAKE_BIN is None, reason="Lean 4 + Lake toolchain not installed")
def test_lake_workspace_full_suite_build_lachesis_mode(tmp_path: Path):
    artifacts = [_emit_flagship_artifact(p, standalone=False) for p in FLAGSHIP_KERNELS]
    assert all(a.lean_checked and not a.has_sorry for a in artifacts)

    ws_dir = emit_lake_workspace(artifacts, tmp_path / "lake_lachesis", use_remote_lachesis=False)

    assert (ws_dir / "lean-toolchain").is_file()
    lakefile_text = (ws_dir / "lakefile.toml").read_text(encoding="utf-8")
    assert f'require lachesis from git "{LACHESIS_GIT_URL}"' in lakefile_text
    assert 'name = "Lachesis"' in lakefile_text
    assert 'name = "VaneLachesis"' in lakefile_text
    assert (ws_dir / "VaneLachesis.lean").is_file()
    assert (ws_dir / "Lachesis.lean").is_file()
    assert (ws_dir / "Lachesis" / "PTX" / "Semantics.lean").is_file()
    assert (ws_dir / "Lachesis" / "PTX" / "MemoryModel.lean").is_file()
    assert (ws_dir / "Lachesis" / "PTX" / "Barrier.lean").is_file()

    # Every flagship kernel module emitted under VaneLachesis/
    emitted_mods = sorted(p.name for p in (ws_dir / "VaneLachesis").glob("*.lean"))
    assert emitted_mods == [
        "KdaGatedDelta.lean",
        "KvbitsCyclicAttn.lean",
        "RmsnormSwigluInt4.lean",
    ]

    res = run_lake_build(ws_dir, timeout=120)
    assert res.ok is True, f"lake build failed (rc={res.exit_code}):\n{res.output}"
    assert res.exit_code == 0
    assert res.has_sorry is False
    assert res.has_native_decide is False
    print(f"\n  [LAKE:lachesis-import] ok=True exit=0 modules={len(emitted_mods)} elapsed={res.elapsed_sec:.2f}s")


@pytest.mark.skipif(LEAN_BIN is None or LAKE_BIN is None, reason="Lean 4 + Lake toolchain not installed")
def test_lake_workspace_full_suite_build_standalone_and_remote_config(tmp_path: Path):
    artifacts = [_emit_flagship_artifact(p, standalone=True) for p in FLAGSHIP_KERNELS]
    ws_dir = emit_lake_workspace(artifacts, tmp_path / "lake_standalone", use_remote_lachesis=False)

    res = run_lake_build(ws_dir, timeout=120)
    assert res.ok is True, f"lake build (standalone) failed (rc={res.exit_code}):\n{res.output}"
    assert res.exit_code == 0
    assert res.has_sorry is False
    assert res.has_native_decide is False

    # Verify remote builtin-pb/Lachesis lakefile generation (config only, no network fetch)
    remote_dir = emit_lake_workspace(artifacts, tmp_path / "lake_remote", use_remote_lachesis=True)
    remote_toml = (remote_dir / "lakefile.toml").read_text(encoding="utf-8")
    assert "[[require]]" in remote_toml
    assert f'git = "{LACHESIS_GIT_URL}"' in remote_toml
    assert not (remote_dir / "Lachesis").exists()
    print(f"\n  [LAKE:standalone] ok=True exit=0 elapsed={res.elapsed_sec:.2f}s")


@pytest.mark.skipif(LEAN_BIN is None, reason="Lean 4 compiler not installed")
def test_lean4_soundness_rejects_sorry_and_violated_contracts():
    # 1. Comment mentioning sorry is allowed; actual sorry in proof is rejected
    clean_with_comment = (
        "/- zero sorry in this proof -/\n"
        "-- no sorry used\n"
        "theorem ok_proof : 2 + 2 = 4 := rfl\n"
    )
    assert not source_contains_sorry(clean_with_comment)
    ok_res = check_lean_source(clean_with_comment, "clean_comment_test")
    assert ok_res.ok is True

    cheating_proof = "theorem fake_proof : 2 + 2 = 5 := by sorry\n"
    assert source_contains_sorry(cheating_proof)
    bad_res = check_lean_source(cheating_proof, "cheating_proof_test")
    assert bad_res.ok is False
    assert bad_res.has_sorry is True

    # 2. Violated PTX register-spill contract MUST be rejected by Lean 4
    kern_path = FLAGSHIP_KERNELS[0]
    mod = lower_to_ir(parse_file(kern_path))
    kern = next(iter(mod.kernels.values()))
    vc = mod.verify_for(kern.name)
    cuda_src = emit_cuda(kern, vc)
    audit = audit_cuda_and_ptx(kern, cuda_src, vc=vc, arch="sm_86", run_nvcc=True)

    spilled_audit = replace(audit, local_spill_bytes=16)
    art_spill = emit_lachesis_lean(kern, vc, spilled_audit, standalone=True)
    assert art_spill.lean_installed is True
    assert art_spill.lean_checked is False, "Expected Lean 4 to reject non-zero register spill!"

    # 3. Violated Higham FP32 bound (eps = 1e-9 < gamma_256 ~= 1.53e-5) MUST be rejected by Lean 4
    assert vc is not None
    tight_vc = replace(vc, fp_error_fwd=1e-9)
    art_fp = emit_lachesis_lean(kern, tight_vc, audit, standalone=True)
    assert art_fp.lean_installed is True
    assert art_fp.lean_checked is False, "Expected Lean 4 to reject impossible Higham FP32 error bound!"
