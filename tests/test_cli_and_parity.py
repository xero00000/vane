# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for upgraded `vanec` CLI, live parity engine, packaging, CI, and VS Code grammar."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tomllib
from typing import Any, Optional

import pytest

from vane.backends.ese_builder import discover_ese_build_layout
from vane.backends.lean_runner import find_lean_toolchain
from vane.parity import ParityResult, run_kernel_parity

ROOT = Path(__file__).resolve().parent.parent
VANEC = ROOT / "vanec"
ARCH_DIR = ROOT / "examples" / "arch"
KERN_DIR = ROOT / "examples" / "kernels"


def _has_cuda() -> bool:
    try:
        import torch  # type: ignore[import-untyped]

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _resolve_ese_root() -> Optional[Path]:
    env_val = os.environ.get("ESE_ROOT")
    if env_val is not None:
        if not env_val.strip():
            return None
        p = Path(env_val)
        return p if p.is_dir() else None
    sibling = Path(__file__).resolve().parents[2] / "expert-streaming-engine"
    return sibling if sibling.is_dir() else None


def _run_vanec(args: list[str], env: Optional[dict[str, str]] = None, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, str(VANEC), *args]
    return subprocess.run(
        cmd,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


# ---------------------------------------------------------------------------
# 1. `./vanec compile` across multi-target backends, Lean 4, Lake & --target all
# ---------------------------------------------------------------------------

def test_cli_compile_musa_metal_cpu_avx(tmp_path: Path) -> None:
    kern = KERN_DIR / "rmsnorm_swiglu_int4.vane"

    # --target musa
    musa_dir = tmp_path / "musa"
    r_musa = _run_vanec(["compile", str(kern), "--target", "musa", "-o", f"{musa_dir}/"])
    assert r_musa.returncode == 0, f"musa compile failed:\n{r_musa.stderr}"
    mu_file = musa_dir / "rmsnorm_swiglu_int4.mu"
    assert mu_file.is_file()
    mu_text = mu_file.read_text(encoding="utf-8")
    assert "#include <musa_runtime.h>" in mu_text
    assert "musaGraph_t" in mu_text
    assert "cuda_runtime.h" not in mu_text

    # --target metal
    metal_dir = tmp_path / "metal"
    r_metal = _run_vanec(["compile", str(kern), "--target", "metal", "-o", f"{metal_dir}/"])
    assert r_metal.returncode == 0, f"metal compile failed:\n{r_metal.stderr}"
    metal_file = metal_dir / "rmsnorm_swiglu_int4.metal"
    assert metal_file.is_file()
    metal_text = metal_file.read_text(encoding="utf-8")
    assert "#include <metal_stdlib>" in metal_text
    assert "MTLIndirectCommandBuffer" in metal_text

    # --target cpu-avx
    cpu_dir = tmp_path / "cpu"
    r_cpu = _run_vanec(["compile", str(kern), "--target", "cpu-avx", "-o", f"{cpu_dir}/"])
    assert r_cpu.returncode == 0, f"cpu-avx compile failed:\n{r_cpu.stderr}"
    cpu_file = cpu_dir / "rmsnorm_swiglu_int4_cpu_avx.cpp"
    assert cpu_file.is_file()
    cpu_text = cpu_file.read_text(encoding="utf-8")
    assert "#include <immintrin.h>" in cpu_text
    assert 'extern "C" void rmsnorm_swiglu_int4_cpu_avx(' in cpu_text


def test_cli_compile_dual_verify_lean_and_lake_workspace(tmp_path: Path) -> None:
    kern = KERN_DIR / "kvbits_cyclic_attn.vane"
    out_dir = tmp_path / "dual_lean"
    lean_bin, lake_bin = find_lean_toolchain()

    cmd = ["compile", str(kern), "--target", "dual", "--verify-lean", "-o", str(out_dir)]
    if lake_bin is not None:
        cmd.append("--lake-workspace")

    res = _run_vanec(cmd, timeout=180)
    assert res.returncode == 0, f"dual --verify-lean failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert (out_dir / "kvbits_cyclic_attn.cu").is_file()
    assert (out_dir / "kvbits_cyclic_attn_triton.py").is_file()
    assert (out_dir / "kvbits_cyclic_attn_lachesis.lean").is_file()
    assert "[vanec:lean4]" in res.stdout

    if lean_bin is not None:
        assert "lean_checked=True" in res.stdout
    if lake_bin is not None:
        assert (out_dir / "lake_workspace" / "lakefile.toml").is_file()
        assert "[vanec:lake]" in res.stdout
        assert "ok=True" in res.stdout


def test_cli_compile_verify_lean_fails_on_impossible_fp_contract(tmp_path: Path) -> None:
    lean_bin, _ = find_lean_toolchain()
    if lean_bin is None:
        pytest.skip("Lean 4 compiler not installed")

    bad_vane = tmp_path / "impossible_fp.vane"
    bad_vane.write_text(
        """
kernel tight_fp_fail<H=256, BLOCK_SIZE=128, EPS=1e-6>(
  x: f32[M, H],
  gamma: f32[H]
) -> f32[M, H] {
  shared s_tmp: f32[H]
  s_tmp = rmsnorm(x, gamma, eps=EPS)
  sync()
  return s_tmp
}

verify TightFPVerify for tight_fp_fail {
  no_data_race
  bounds_safe
  barrier_uniform
  zero_register_spill
  fp_error(fwd) <= 1e-9
  fp_error(bwd) <= 1e-9
}
""".strip()
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "bad_out"
    res = _run_vanec(["compile", str(bad_vane), "--target", "cuda", "--verify-lean", "-o", str(out_dir)])
    assert res.returncode == 1, f"Expected exit code 1 when Lean 4 proof fails, got {res.returncode}:\n{res.stdout}"
    assert "lean_checked=False" in res.stdout
    assert "FAILED machine-checking" in res.stderr


def test_cli_compile_target_all(tmp_path: Path) -> None:
    kern = KERN_DIR / "kda_gated_delta.vane"
    out_dir = tmp_path / "all_kern"
    res = _run_vanec(["compile", str(kern), "--target", "all", "-o", str(out_dir)])
    assert res.returncode == 0, f"--target all failed:\n{res.stderr}"

    expected = [
        "kda_gated_delta.cu",
        "kda_gated_delta_triton.py",
        "kda_gated_delta.mu",
        "kda_gated_delta.metal",
        "kda_gated_delta_cpu_avx.cpp",
    ]
    for fname in expected:
        fp = out_dir / fname
        assert fp.is_file() and fp.stat().st_size > 100, f"Missing or empty target output: {fname}"


# ---------------------------------------------------------------------------
# 2. `./vanec build` (staging + live ESE link/run + kernel staging)
# ---------------------------------------------------------------------------

def test_cli_build_stage_arch_and_kernel(tmp_path: Path) -> None:
    # Unset ESE_ROOT explicitly to verify pure staging mode
    clean_env = os.environ.copy()
    clean_env.pop("ESE_ROOT", None)

    arch_out = tmp_path / "stage_arch"
    r_arch = _run_vanec(["build", str(ARCH_DIR / "kvbits_native_moe.vane"), "-o", str(arch_out)], env=clean_env)
    assert r_arch.returncode == 0, f"vanec build (stage arch) failed:\n{r_arch.stderr}"
    assert (arch_out / "build_kvbits_native_moe.cpp").is_file()
    assert (arch_out / "vane_ese_kvbits_native_moe.cmake").is_file()
    assert (arch_out / "verify_kvbits_native_moe.cpp").is_file()
    assert "staged arch=KVBitsNativeMoE" in r_arch.stdout

    kern_out = tmp_path / "stage_kern"
    r_kern = _run_vanec(["build", str(KERN_DIR / "rmsnorm_swiglu_int4.vane"), "-o", str(kern_out)], env=clean_env)
    assert r_kern.returncode == 0, f"vanec build (stage kernel) failed:\n{r_kern.stderr}"
    assert (kern_out / "rmsnorm_swiglu_int4.cu").is_file()
    assert (kern_out / "vane_cuda_rmsnorm_swiglu_int4.cmake").is_file()
    assert "staged kernel=rmsnorm_swiglu_int4" in r_kern.stdout


def test_cli_build_live_link_and_run_ese_arch(tmp_path: Path) -> None:
    ese_root = _resolve_ese_root()
    if ese_root is None:
        pytest.skip("ESE_ROOT not set and no local ESE checkout found")
    if shutil.which("g++") is None:
        pytest.skip("g++ not available")
    layout = discover_ese_build_layout(ese_root)
    if layout.libllama_path is None or layout.libggml_path is None:
        pytest.skip(f"Built libllama.so / libggml.so not found under {ese_root}")

    out_dir = tmp_path / "live_ese_build"
    res = _run_vanec(
        [
            "build",
            str(ARCH_DIR / "qwen4_exp.vane"),
            "--ese-root",
            str(ese_root),
            "-o",
            str(out_dir),
            "--run",
        ]
    )
    assert res.returncode == 0, f"vanec build live link failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "compiled=True linked=True harness_ran=True" in res.stdout
    assert (out_dir / "build_qwen4_exp.o").is_file()
    assert (out_dir / "verify_qwen4_exp").is_file()
    assert '"arch": "Qwen4Exp"' in res.stdout
    print(f"\n  [CLI:build:live] {res.stdout.strip().splitlines()[0]}")


# ---------------------------------------------------------------------------
# 3. `./vanec parity` + `run_kernel_parity` Live GPU & CPU-AVX Verification
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU required for live parity CLI test")
def test_cli_parity_flagship_rmsnorm_swiglu_int4_with_cpu_avx_gpu() -> None:
    res = _run_vanec(
        [
            "parity",
            str(KERN_DIR / "rmsnorm_swiglu_int4.vane"),
            "--sm",
            "sm_86",
            "--iters",
            "5",
            "--cpu-avx",
        ],
        timeout=120,
    )
    assert res.returncode == 0, f"vanec parity flagship failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "rmsnorm_swiglu_int4" in res.stdout
    assert "PASS" in res.stdout
    assert "0 B" in res.stdout
    assert "CPU-AVX Max Abs Err" in res.stdout
    assert "N/A" not in res.stdout
    print(f"\n{res.stdout}")


@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU required for live general parity CLI test")
def test_cli_parity_general_geglu_rmsnorm_residual_gpu() -> None:
    res = _run_vanec(
        [
            "parity",
            str(KERN_DIR / "geglu_rmsnorm_residual.vane"),
            "--sm",
            "sm_86",
            "--iters",
            "5",
        ],
        timeout=120,
    )
    assert res.returncode == 0, f"vanec parity general kernel failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "geglu_rmsnorm_residual" in res.stdout
    assert "PASS" in res.stdout
    assert "0 B" in res.stdout
    print(f"\n{res.stdout}")


@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU required for live multi-kernel parity API test")
@pytest.mark.parametrize(
    "filename,run_avx",
    [
        ("kvbits_cyclic_attn.vane", True),
        ("kda_gated_delta.vane", True),
        ("scaled_silu_gate_norm.vane", False),
    ],
    ids=lambda x: str(x),
)
def test_parity_api_remaining_flagship_and_general_gpu(filename: str, run_avx: bool) -> None:
    pr: ParityResult = run_kernel_parity(KERN_DIR / filename, sm="sm_86", iters=5, run_cpu_avx=run_avx)
    assert pr.passed, f"Parity failed for {filename}: {pr.details}"
    assert pr.ptx_spill_bytes == 0
    assert pr.fwd_cuda_vs_ref is not None and pr.fwd_cuda_vs_ref < 1e-4
    assert pr.fwd_triton_vs_ref is not None and pr.fwd_triton_vs_ref < 1e-4
    assert pr.fwd_cuda_vs_triton is not None and pr.fwd_cuda_vs_triton < 1e-4
    assert pr.bwd_max_err is not None and pr.bwd_max_err < 1e-4
    assert pr.cuda_ms is not None and pr.cuda_ms > 0.0
    assert pr.triton_ms is not None and pr.triton_ms > 0.0
    if run_avx:
        assert pr.cpu_avx_max_err is not None and pr.cpu_avx_max_err < 1e-4
        assert pr.cpu_avx_ms is not None and pr.cpu_avx_ms > 0.0
    print(
        f"\n  [PARITY:{pr.kernel_name}] spill={pr.ptx_spill_bytes}B | "
        f"cuda={pr.fwd_cuda_vs_ref:.2e} ({pr.cuda_ms:.3f}ms) | "
        f"triton={pr.fwd_triton_vs_ref:.2e} ({pr.triton_ms:.3f}ms) | "
        f"bwd={pr.bwd_max_err:.2e} | avx={pr.cpu_avx_max_err}"
    )


# ---------------------------------------------------------------------------
# 4. Packaging (`pyproject.toml`), CI Workflow (`ci.yml`), & VS Code Extension
# ---------------------------------------------------------------------------

def test_pyproject_toml_schema() -> None:
    pyproject_path = ROOT / "pyproject.toml"
    assert pyproject_path.is_file()
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

    assert data["build-system"]["build-backend"] == "setuptools.build_meta"
    assert any("setuptools" in req for req in data["build-system"]["requires"])
    assert data["project"]["name"] == "vane-dsl"
    assert data["project"]["scripts"]["vanec"] == "vane.cli:main"
    lic = data["project"]["license"]
    assert lic == "Apache-2.0" or (isinstance(lic, dict) and lic.get("text") == "Apache-2.0")


def test_github_actions_ci_workflow_schema() -> None:
    ci_path = ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file()
    raw = ci_path.read_text(encoding="utf-8")

    # Validate YAML syntax when PyYAML is available
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        yaml = None

    if yaml is not None:
        doc = yaml.safe_load(raw)
        assert isinstance(doc, dict)
        # Note: YAML 1.1 parses bare `on:` as boolean True
        triggers = doc.get("on", doc.get(True))
        assert isinstance(triggers, dict)
        assert "push" in triggers and "pull_request" in triggers
        jobs = doc["jobs"]
        assert "test-and-cli" in jobs
        assert "lean4-proofs" in jobs
        t_steps = "\n".join(str(s.get("run", "")) for s in jobs["test-and-cli"]["steps"])
        l_steps = "\n".join(str(s.get("run", "")) for s in jobs["lean4-proofs"]["steps"])
        assert "vanec check" in t_steps
        assert "--target ese-cpp" in t_steps
        assert "--target musa" in t_steps
        assert "--target metal" in t_steps
        assert "--target cpu-avx" in t_steps
        assert 'pytest -k "not gpu"' in t_steps
        assert "elan-init.sh" in l_steps
        assert "leanprover/lean4:stable" in l_steps
        assert "test_lachesis_lean.py" in l_steps
        assert "test_lean4_live_proofs.py" in l_steps
    else:
        for expected_tok in (
            "test-and-cli:",
            "lean4-proofs:",
            'python-version: "3.12"',
            "vanec check",
            'pytest -k "not gpu"',
            "leanprover/lean4:stable",
            "test_lean4_live_proofs.py",
        ):
            assert expected_tok in raw


def test_vscode_vane_extension_schemas() -> None:
    ext_dir = ROOT / "editors" / "vscode-vane"
    pkg_path = ext_dir / "package.json"
    lang_cfg_path = ext_dir / "language-configuration.json"
    grammar_path = ext_dir / "syntaxes" / "vane.tmLanguage.json"
    readme_path = ext_dir / "README.md"

    for p in (pkg_path, lang_cfg_path, grammar_path, readme_path):
        assert p.is_file(), f"Missing VS Code extension file: {p}"

    pkg: dict[str, Any] = json.loads(pkg_path.read_text(encoding="utf-8"))
    assert pkg["license"] == "Apache-2.0"
    assert pkg["contributes"]["languages"][0]["id"] == "vane"
    assert ".vane" in pkg["contributes"]["languages"][0]["extensions"]
    assert pkg["contributes"]["grammars"][0]["scopeName"] == "source.vane"
    assert pkg["contributes"]["grammars"][0]["path"] == "./syntaxes/vane.tmLanguage.json"

    lang_cfg: dict[str, Any] = json.loads(lang_cfg_path.read_text(encoding="utf-8"))
    assert lang_cfg["comments"]["lineComment"] == "//"
    assert lang_cfg["comments"]["blockComment"] == ["/*", "*/"]
    assert ["{", "}"] in lang_cfg["brackets"]

    grammar: dict[str, Any] = json.loads(grammar_path.read_text(encoding="utf-8"))
    assert grammar["scopeName"] == "source.vane"
    assert "vane" in grammar["fileTypes"]
    repo = grammar["repository"]

    # Validate every regex in the TextMate grammar compiles cleanly
    all_patterns: list[re.Pattern[str]] = []
    for section in repo.values():
        for rule in section.get("patterns", []):
            for key in ("match", "begin", "end"):
                if key in rule:
                    all_patterns.append(re.compile(rule[key]))
    assert len(all_patterns) >= 12

    # Verify representative Vane constructs match the grammar rules
    def _matches_section(sec_name: str, sample: str) -> bool:
        for rule in repo[sec_name]["patterns"]:
            if "match" in rule and re.search(rule["match"], sample):
                return True
        return False

    for kw in (
        "arch", "kernel", "schedule", "verify", "layer", "tile", "shared", "let",
        "in", "step", "if", "else", "return", "sync", "backward", "pin", "stream",
        "prefetch", "graph", "tier_budget",
    ):
        assert _matches_section("keywords", kw), f"Keyword `{kw}` not matched by VS Code grammar"

    for tier in ("L0.REG", "L0.SMEM", "L1.VRAM", "L2.PINNED_RAM", "L3.NVME_DIRECT"):
        assert _matches_section("memory-tiers", tier), f"Memory tier `{tier}` not matched"

    for codec in ("iq4_xs", "kvbits_int4", "turbo3_tcq", "int4", "f32", "bf16", "f16"):
        assert _matches_section("codecs-and-types", codec), f"Codec `{codec}` not matched"

    for unit in ("8GiB", "2KB", "5120B", "1.5GiB"):
        assert _matches_section("byte-literals", unit), f"Byte literal `{unit}` not matched"

    for op in ("rmsnorm(x)", "dequant(w, s)", "swiglu(a, b)", "geglu(g, u)", "moe_ffn(x)"):
        assert _matches_section("builtin-ops", op), f"Built-in op `{op}` not matched"
