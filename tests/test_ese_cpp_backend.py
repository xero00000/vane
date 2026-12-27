# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for Backend 1 (--target ese-cpp): emits compilable ESE C++ and validates with g++ against real ESE headers."""

import os
from pathlib import Path
import shutil
import subprocess
import pytest

from vane.backends.ese_cpp import emit_ese_cpp
from vane.ir import lower_to_ir
from vane.parser import parse_file
from vane.verify import verify_module

ROOT = Path(__file__).resolve().parent.parent
ARCH_DIR = ROOT / "examples" / "arch"
ESE_ROOT = Path(os.environ["ESE_ROOT"]) if os.environ.get("ESE_ROOT") else None

ARCH_EXPECTATIONS = [
    (
        "qwen4_exp.vane",
        [
            "vane_schedule_qwen4_exp_desc",
            "llm_build_context::build_qwen4_exp()",
            "qwen4exp_build_gated_residual",
            "qwen4exp_build_ple_gate",
            "delta.build_qwen4exp_attn_linear",
            "llm_lora_touches_any",
            "llm_build_std_moe_ffn",
            "lctx.gpu_expert_cache.handle",
            "llama_mhc_loop_build_bridge",
            "llama_mhc_loop_build_benefit_gate",
            "GGML_GPU_EXPERT_POLICY_SLRU",
        ],
    ),
    (
        "hy_v4_flash.vane",
        [
            "vane_schedule_hy_v4_flash_desc",
            "llm_build_context::build_hy_v4_flash()",
            "build_mla_expanded_pp",
            "dsa_last_full_sorted",
            "layer.ffn_latent_down",
            "layer.ffn_latent_up",
            "llm_build_lora_mm",
            "llm_build_moe_ffn",
            "llm_lora_touches_any",
            "qwen4exp_build_ple_gate",
            "lctx.gpu_expert_cache.handle",
        ],
    ),
    (
        "kvbits_native_moe.vane",
        [
            "vane_schedule_kvbits_native_moe_desc",
            "llm_build_context::build_kvbits_native_moe()",
            "kv_bytes_per_token = 2048",
            "delta.build_qwen4exp_attn_linear",
            "llm_build_std_moe_ffn",
            "llm_lora_touches_any",
            "llama_mhc_loop_build_bridge",
            "lctx.gpu_expert_cache.handle",
        ],
    ),
]


@pytest.mark.parametrize("filename,expected_symbols", ARCH_EXPECTATIONS, ids=lambda x: x if isinstance(x, str) else "")
def test_ese_cpp_emission_and_gxx_syntax_check(filename: str, expected_symbols: list[str], tmp_path: Path):
    vane_path = ARCH_DIR / filename
    mod = lower_to_ir(parse_file(vane_path))
    rep = verify_module(mod)
    assert rep.ok, f"Verification failed: {rep.errors}"

    arch = next(iter(mod.archs.values()))
    cpp = emit_ese_cpp(
        arch,
        sched=mod.schedule_for(arch.name),
        vc=mod.verify_for(arch.name),
        mem_est=rep.memory_estimates.get(arch.name),
    )

    for sym in expected_symbols:
        assert sym in cpp, f"Expected ESE C++ symbol `{sym}` missing in emitted output for {filename}"

    out_cpp = tmp_path / f"build_{arch.name.lower()}.cpp"
    out_cpp.write_text(cpp, encoding="utf-8")

    # Real g++ -std=c++17 -fsyntax-only check against actual ESE headers when ESE_ROOT is set
    gxx = shutil.which("g++")
    if gxx and ESE_ROOT and ESE_ROOT.is_dir():
        proc = subprocess.run(
            [
                gxx,
                "-std=c++17",
                "-fsyntax-only",
                "-Wall",
                "-Wextra",
                "-Wno-unused-parameter",
                f"-I{ESE_ROOT / 'src'}",
                f"-I{ESE_ROOT / 'include'}",
                f"-I{ESE_ROOT / 'ggml' / 'include'}",
                f"-I{ESE_ROOT / 'common'}",
                str(out_cpp),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, f"g++ -fsyntax-only failed on emitted {filename}:\n{proc.stderr}"
        print(f"\n  [ESE-CPP] g++ -std=c++17 -fsyntax-only PASS (0 errors) for {filename} ({len(cpp.splitlines())} LOC)")
