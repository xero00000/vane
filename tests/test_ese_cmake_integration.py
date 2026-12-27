# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end ESE CMake & C++ build integration tests for `vane.backends.ese_builder`."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, Optional

import pytest

from vane.backends.ese_builder import (
    ESEBuildConfig,
    compile_and_link_ese_arch,
    discover_ese_build_layout,
    stage_ese_arch,
    stage_ese_kernel,
)

ROOT = Path(__file__).resolve().parent.parent
ARCH_DIR = ROOT / "examples" / "arch"
KERNEL_DIR = ROOT / "examples" / "kernels"

FLAGSHIP_ARCHS = [
    (
        "qwen4_exp.vane",
        "Qwen4Exp",
        "qwen4_exp",
        {
            "n_layer": 40,
            "n_embd": 4096,
            "hc_streams": 4,
            "n_expert": 256,
            "n_expert_used": 8,
            "latent_dim": 0,
            "lora_rank": 32,
            "expert_policy": "GGML_GPU_EXPERT_POLICY_SLRU",
            "stream_l3_nvme": True,
            "stream_l2_ram": True,
            "async_prefetch": True,
        },
    ),
    (
        "hy_v4_flash.vane",
        "HyV4Flash",
        "hy_v4_flash",
        {
            "n_layer": 48,
            "n_embd": 4096,
            "hc_streams": 4,
            "n_expert": 512,
            "n_expert_used": 8,
            "latent_dim": 1024,
            "lora_rank": 32,
            "expert_policy": "GGML_GPU_EXPERT_POLICY_SLRU",
            "stream_l3_nvme": True,
            "stream_l2_ram": True,
            "async_prefetch": True,
        },
    ),
    (
        "kvbits_native_moe.vane",
        "KVBitsNativeMoE",
        "kvbits_native_moe",
        {
            "n_layer": 24,
            "n_embd": 2048,
            "hc_streams": 2,
            "n_expert": 64,
            "n_expert_used": 4,
            "latent_dim": 0,
            "lora_rank": 32,
            "kv_bytes_per_token": 2048,
            "expert_policy": "GGML_GPU_EXPERT_POLICY_SLRU",
            "stream_l3_nvme": True,
            "stream_l2_ram": True,
            "async_prefetch": True,
        },
    ),
]

FLAGSHIP_KERNELS = [
    ("kvbits_cyclic_attn.vane", "kvbits_cyclic_attn", "kvbits_cyclic_attn"),
    ("rmsnorm_swiglu_int4.vane", "rmsnorm_swiglu_int4", "rmsnorm_swiglu_int4"),
    ("kda_gated_delta.vane", "kda_gated_delta", "kda_gated_delta"),
]


def _resolve_ese_root() -> Optional[Path]:
    """Return ESE checkout path if configured via ESE_ROOT or locally available; None otherwise."""
    env_val = os.environ.get("ESE_ROOT")
    if env_val is not None:
        if not env_val.strip():
            return None
        p = Path(env_val)
        return p if p.is_dir() else None
    sibling = Path(__file__).resolve().parents[2] / "expert-streaming-engine"
    return sibling if sibling.is_dir() else None


@pytest.mark.parametrize(
    "filename,arch_name,snake,expected_fields",
    FLAGSHIP_ARCHS,
    ids=[row[0] for row in FLAGSHIP_ARCHS],
)
def test_stage_ese_arch_fragments_and_harness(
    filename: str,
    arch_name: str,
    snake: str,
    expected_fields: Dict[str, Any],
    tmp_path: Path,
) -> None:
    res = stage_ese_arch(ARCH_DIR / filename, tmp_path / snake)

    assert res.ok, f"stage_ese_arch failed: {res.errors}"
    assert res.kind == "arch"
    assert res.name == arch_name
    assert res.snake_name == snake

    assert res.source_path == (tmp_path / snake / f"build_{snake}.cpp").resolve()
    assert res.cmake_path == (tmp_path / snake / f"vane_ese_{snake}.cmake").resolve()
    assert res.harness_source_path == (tmp_path / snake / f"verify_{snake}.cpp").resolve()
    assert res.source_path.is_file()
    assert res.cmake_path.is_file()
    assert res.harness_source_path.is_file()

    # Validate CMake integration fragment
    cmake_text = res.cmake_path.read_text(encoding="utf-8")
    assert "target_sources(llama PRIVATE" in cmake_text
    assert f"build_{snake}.cpp" in cmake_text
    assert "target_compile_definitions(llama PRIVATE" in cmake_text
    assert "VANE_ESE_MEMBER_METHOD=1" in cmake_text
    assert "target_sources(ggml PRIVATE" in cmake_text

    cmake_bin = shutil.which("cmake")
    if cmake_bin is not None:
        cmake_proc = subprocess.run(
            [cmake_bin, "-P", str(res.cmake_path)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert cmake_proc.returncode == 0, f"cmake -P failed on {res.cmake_path}:\n{cmake_proc.stderr}"

    # Validate C++ verification harness structure
    harness_text = res.harness_source_path.read_text(encoding="utf-8")
    assert f'#include "build_{snake}.cpp"' in harness_text
    assert f"sizeof(vane_{snake}_builder) > 0" in harness_text
    assert f"&vane_{snake}_builder::build_{snake}" in harness_text
    assert "ggml_time_init()" in harness_text
    assert "llama_max_devices()" in harness_text

    desc_name = f"vane_schedule_{snake}_desc"
    for field_name in (
        "n_layer",
        "n_embd",
        "n_expert",
        "n_expert_used",
        "kv_bytes_per_token",
        "vram_budget_bytes",
        "ram_budget_bytes",
        "expert_policy",
        "pin_plan",
        "graph_backends",
    ):
        assert f"{desc_name}::{field_name}" in harness_text

    for k, v in expected_fields.items():
        assert res.expected_metadata[k] == v, (
            f"Metadata mismatch for {filename}.{k}: expected {v!r}, got {res.expected_metadata[k]!r}"
        )


def test_stage_ese_arch_with_optional_cuda_kernel_in_cmake(tmp_path: Path) -> None:
    kern_res = stage_ese_kernel(KERNEL_DIR / "kvbits_cyclic_attn.vane", tmp_path / "kernel")
    assert kern_res.ok and kern_res.source_path is not None

    cfg = ESEBuildConfig(cuda_kernel_sources=[kern_res.source_path])
    arch_res = stage_ese_arch(ARCH_DIR / "kvbits_native_moe.vane", tmp_path / "arch", config=cfg)
    assert arch_res.ok and arch_res.cmake_path is not None

    cmake_text = arch_res.cmake_path.read_text(encoding="utf-8")
    assert "kvbits_cyclic_attn.cu" in cmake_text
    assert "target_sources(ggml PRIVATE" in cmake_text
    assert "target_sources(llama PRIVATE" in cmake_text
    assert "VANE_ESE_MEMBER_METHOD=1" in cmake_text


@pytest.mark.parametrize(
    "filename,kernel_name,kernel_snake",
    FLAGSHIP_KERNELS,
    ids=[row[0] for row in FLAGSHIP_KERNELS],
)
def test_stage_ese_kernel_cuda_and_cmake(
    filename: str,
    kernel_name: str,
    kernel_snake: str,
    tmp_path: Path,
) -> None:
    res = stage_ese_kernel(KERNEL_DIR / filename, tmp_path / kernel_snake)

    assert res.ok, f"stage_ese_kernel failed: {res.errors}"
    assert res.kind == "kernel"
    assert res.name == kernel_name
    assert res.snake_name == kernel_snake

    assert res.source_path == (tmp_path / kernel_snake / f"{kernel_snake}.cu").resolve()
    assert res.cmake_path == (tmp_path / kernel_snake / f"vane_cuda_{kernel_snake}.cmake").resolve()
    assert res.source_path.is_file()
    assert res.cmake_path.is_file()

    cu_text = res.source_path.read_text(encoding="utf-8")
    assert f'extern "C" __global__ void {kernel_snake}_cuda_kernel' in cu_text

    cmake_text = res.cmake_path.read_text(encoding="utf-8")
    assert "ggml/src/ggml-cuda/" in cmake_text
    assert "LANGUAGE CUDA" in cmake_text
    assert "target_sources(ggml PRIVATE" in cmake_text
    assert f"{kernel_snake}.cu" in cmake_text

    cmake_bin = shutil.which("cmake")
    if cmake_bin is not None:
        cmake_proc = subprocess.run(
            [cmake_bin, "-P", str(res.cmake_path)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert cmake_proc.returncode == 0, f"cmake -P failed on {res.cmake_path}:\n{cmake_proc.stderr}"


@pytest.mark.parametrize(
    "filename,arch_name,snake,expected_fields",
    FLAGSHIP_ARCHS,
    ids=[row[0] for row in FLAGSHIP_ARCHS],
)
def test_compile_link_and_run_ese_arch_live(
    filename: str,
    arch_name: str,
    snake: str,
    expected_fields: Dict[str, Any],
    tmp_path: Path,
) -> None:
    ese_root = _resolve_ese_root()
    if ese_root is None:
        pytest.skip("ESE_ROOT not set and no local ESE checkout found")

    if shutil.which("g++") is None:
        pytest.skip("g++ compiler not available in PATH")

    layout = discover_ese_build_layout(ese_root)
    if layout.libllama_path is None or layout.libggml_path is None:
        pytest.skip(f"Built libllama.so / libggml.so not found under ESE_ROOT={ese_root}")

    res = compile_and_link_ese_arch(
        ARCH_DIR / filename,
        tmp_path / snake,
        ese_root=ese_root,
        run_harness=True,
    )

    assert res.ok, (
        f"compile_and_link_ese_arch failed for {filename}:\n"
        f"errors={res.errors}\n"
        f"compiler_stderr={res.compiler_stderr}\n"
        f"harness_stderr={res.harness_stderr}"
    )
    assert res.compiled and res.object_path is not None and res.object_path.is_file()
    assert res.object_path.stat().st_size > 0
    assert res.linked and res.binary_path is not None and res.binary_path.is_file()
    assert res.binary_path.stat().st_size > 0
    assert res.libllama_path is not None and res.libllama_path.name == "libllama.so"
    assert res.libggml_path is not None and res.libggml_path.name == "libggml.so"
    assert res.harness_ran and res.harness_json is not None

    payload = res.harness_json
    assert payload["arch"] == arch_name
    assert payload["snake_name"] == snake
    assert payload["builder_sizeof"] > 0
    assert payload["builder_method_bound"] is True
    assert payload["ggml_time_initialized"] is True
    assert payload["llama_max_devices"] >= 1

    for k, v in expected_fields.items():
        assert payload[k] == v, f"Live harness mismatch for {filename}.{k}: {payload[k]!r} != {v!r}"

    # Verify dynamic linkage to real libllama.so + libggml.so when ldd is available
    ldd = shutil.which("ldd")
    if ldd is not None:
        ldd_proc = subprocess.run([ldd, str(res.binary_path)], capture_output=True, text=True, timeout=15)
        assert ldd_proc.returncode == 0
        assert "libllama.so" in ldd_proc.stdout
        assert "libggml.so" in ldd_proc.stdout

    print(
        f"\n  [ESE-BUILD] {filename} -> {res.object_path.name} ({res.object_path.stat().st_size} B) "
        f"+ {res.binary_path.name} linked(libllama.so, libggml.so) "
        f"| max_dev={payload['llama_max_devices']} "
        f"| L={payload['n_layer']} H={payload['n_embd']} E={payload['n_expert']} K={payload['n_expert_used']} "
        f"| kv={payload['kv_bytes_per_token']} B/tok | policy={payload['expert_policy']}"
    )


def test_compile_and_link_skip_run_harness(tmp_path: Path) -> None:
    ese_root = _resolve_ese_root()
    if ese_root is None:
        pytest.skip("ESE_ROOT not set and no local ESE checkout found")

    if shutil.which("g++") is None:
        pytest.skip("g++ compiler not available in PATH")

    layout = discover_ese_build_layout(ese_root)
    if layout.libllama_path is None or layout.libggml_path is None:
        pytest.skip(f"Built libllama.so / libggml.so not found under ESE_ROOT={ese_root}")

    res = compile_and_link_ese_arch(
        ARCH_DIR / "kvbits_native_moe.vane",
        tmp_path / "no_run",
        ese_root=ese_root,
        run_harness=False,
    )
    assert res.ok, f"Unexpected build failure: {res.errors}"
    assert res.compiled is True
    assert res.linked is True
    assert res.harness_ran is False
    assert res.harness_json is None
    assert res.binary_path is not None and res.binary_path.is_file()
