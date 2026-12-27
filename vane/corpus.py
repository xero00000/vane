# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""Execution-Verified Vane (.vane / vanec) SFT & RLVR Training Corpus Generator.

Synthesizes diverse `.vane` architectures, 5-tier async streaming schedules,
custom fused GPU kernels (2D & 1D general SSA/AD kernels + flagship family
variations), and compiler-guided repair examples where 100% of accepted records
pass real Vane compiler + backend verification gates:

  - Static parser + IR lowering + semantic/budget verifier (`vanec check`)
  - Canonical AST pretty-printer round-trip (`format_ast` -> `parse_source` -> `verify_module`)
  - ESE C++ graph builder emission (`emit_ese_cpp`) + live `g++ -fsyntax-only` check
  - General SSA lowering (`lower_kernel_to_ssa`) + Reverse-Mode AD (`build_reverse_mode_ad`)
  - Zero-TIM Dual GPU emission (`emit_dual`: CUDA C++ + Python-valid Triton/Autograd)
  - Multi-target emission (`emit_musa`, `emit_metal`, `emit_cpu_avx`)
  - Static CUDA/PTX safety audit (100%) + live `nvcc --ptx` 0-spill audit (sampled/all)
  - Lean 4 / Lachesis proof emission with zero `sorry` / `native_decide` (100%)
    + live `lean -DwarningAsError=true` machine-checking (sampled/all)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, field
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

from .backends import lachesis_lean as _lachesis_mod
from .backends.ese_cpp import _to_snake, emit_ese_cpp
from .backends.lachesis_lean import LeanVerifyArtifact, emit_lachesis_lean
from .backends.lean_runner import (
    LeanCheckResult,
    detect_lean_version,
    find_lean_toolchain,
    source_contains_native_decide,
    source_contains_sorry,
)
from .backends.multi_target import emit_cpu_avx, emit_metal, emit_musa
from .backends.zero_tim import emit_dual
from .ir import ArchIR, KernelIR, ModuleIR, ScheduleIR, VerifyContractIR, lower_to_ir
from .parser import format_ast, parse_source
from .ptx_audit import PTXAuditReport, audit_cuda_and_ptx, find_nvcc
from .ssa import build_reverse_mode_ad, lower_kernel_to_ssa
from .types import CODEC_REGISTRY, format_bytes
from .verify import ArchMemoryEstimate, VerificationReport, estimate_arch_memory, verify_module


# ============================================================================
# Data Models & Manifest Statistics
# ============================================================================

@dataclass
class CorpusStats:
    """Comprehensive verification & coverage statistics for a generated Vane corpus."""

    output_path: str
    manifest_path: str
    seed: int
    total_requested: int
    total_generated: int
    unique_sha256: int
    attempts: int
    rejected_duplicates: int
    rejected_verification: int
    task_counts: Dict[str, int] = field(default_factory=dict)
    task_shares: Dict[str, float] = field(default_factory=dict)
    vanec_check_passed: int = 0
    vanec_check_total: int = 0
    roundtrip_fmt_passed: int = 0
    ese_cpp_emitted: int = 0
    ese_cpp_gpp_checked: int = 0
    ese_cpp_gpp_passed: int = 0
    ese_cpp_gpp_failed: int = 0
    ssa_ad_verified: int = 0
    cuda_triton_emitted: int = 0
    multi_target_emitted: int = 0
    static_ptx_audited: int = 0
    nvcc_ptx_checked: int = 0
    nvcc_ptx_passed: int = 0
    nvcc_ptx_failed: int = 0
    lean4_zero_sorry_passed: int = 0
    lean4_checked: int = 0
    lean4_passed: int = 0
    lean4_failed: int = 0
    kernel_kind_counts: Dict[str, int] = field(default_factory=dict)
    kernel_archetype_counts: Dict[str, int] = field(default_factory=dict)
    arch_topology_counts: Dict[str, int] = field(default_factory=dict)
    repair_bug_counts: Dict[str, int] = field(default_factory=dict)
    toolchains: Dict[str, Any] = field(default_factory=dict)
    elapsed_sec: float = 0.0
    file_size_bytes: int = 0
    corpus_sha256: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": "vane_verified_corpus_v1",
            "license": "Apache-2.0",
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "output_path": self.output_path,
            "manifest_path": self.manifest_path,
            "seed": self.seed,
            "total_requested": self.total_requested,
            "total_generated": self.total_generated,
            "unique_sha256": self.unique_sha256,
            "attempts": self.attempts,
            "rejected_duplicates": self.rejected_duplicates,
            "rejected_verification": self.rejected_verification,
            "task_counts": dict(self.task_counts),
            "task_shares": dict(self.task_shares),
            "verification_summary": {
                "vanec_check": {
                    "passed": self.vanec_check_passed,
                    "total": self.vanec_check_total,
                    "pass_rate": round(100.0 * self.vanec_check_passed / max(1, self.vanec_check_total), 2),
                },
                "roundtrip_fmt": {
                    "passed": self.roundtrip_fmt_passed,
                    "total": self.total_generated,
                    "pass_rate": round(100.0 * self.roundtrip_fmt_passed / max(1, self.total_generated), 2),
                },
                "ese_cpp_emitted": self.ese_cpp_emitted,
                "ese_cpp_gpp_syntax": {
                    "checked": self.ese_cpp_gpp_checked,
                    "passed": self.ese_cpp_gpp_passed,
                    "failed": self.ese_cpp_gpp_failed,
                    "pass_rate": round(100.0 * self.ese_cpp_gpp_passed / max(1, self.ese_cpp_gpp_checked), 2)
                    if self.ese_cpp_gpp_checked > 0
                    else None,
                },
                "ssa_ad_verified": self.ssa_ad_verified,
                "cuda_triton_emitted": self.cuda_triton_emitted,
                "multi_target_emitted": self.multi_target_emitted,
                "static_ptx_audited": self.static_ptx_audited,
                "nvcc_ptx_zero_spill": {
                    "checked": self.nvcc_ptx_checked,
                    "passed": self.nvcc_ptx_passed,
                    "failed": self.nvcc_ptx_failed,
                    "pass_rate": round(100.0 * self.nvcc_ptx_passed / max(1, self.nvcc_ptx_checked), 2)
                    if self.nvcc_ptx_checked > 0
                    else None,
                },
                "lean4_zero_sorry": self.lean4_zero_sorry_passed,
                "lean4_machine_checked": {
                    "checked": self.lean4_checked,
                    "passed": self.lean4_passed,
                    "failed": self.lean4_failed,
                    "pass_rate": round(100.0 * self.lean4_passed / max(1, self.lean4_checked), 2)
                    if self.lean4_checked > 0
                    else None,
                },
            },
            "verification_legend": {
                "true": "Executed and passed verification gate",
                "null": "Not applicable to this task family or outside live external-compiler sample",
            },
            "coverage": {
                "kernel_kinds": dict(self.kernel_kind_counts),
                "kernel_archetypes": dict(self.kernel_archetype_counts),
                "arch_topologies": dict(self.arch_topology_counts),
                "repair_bugs": dict(self.repair_bug_counts),
            },
            "toolchains": dict(self.toolchains),
            "elapsed_sec": round(self.elapsed_sec, 3),
            "file_size_bytes": self.file_size_bytes,
            "corpus_sha256": self.corpus_sha256,
        }


@dataclass
class _GeneratedCandidate:
    """Internal pre-serialization record carrying IR/backend objects for Phase 2 live checks."""

    task: str
    prompt: str
    response: str
    vane_source: str
    canonical_sha256: str
    raw_sha256: str
    verification: Dict[str, Optional[bool]]
    metadata: Dict[str, Any]
    # Non-serialized live-verification handles
    arch_ir: Optional[ArchIR] = None
    kernel_ir: Optional[KernelIR] = None
    sched_ir: Optional[ScheduleIR] = None
    verify_ir: Optional[VerifyContractIR] = None
    ese_cpp_source: Optional[str] = None
    cuda_source: Optional[str] = None
    static_audit: Optional[PTXAuditReport] = None
    strat_key: str = ""


# ============================================================================
# Shared Helpers & External Toolchain Discovery
# ============================================================================

def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _resolve_ese_root(ese_root: Optional[Path]) -> Optional[Path]:
    if ese_root is not None:
        p = Path(ese_root)
        return p if p.is_dir() else None
    env_val = os.environ.get("ESE_ROOT")
    if env_val is not None:
        if not env_val.strip():
            return None
        p = Path(env_val)
        return p if p.is_dir() else None
    sibling = Path(__file__).resolve().parents[2] / "expert-streaming-engine"
    return sibling if sibling.is_dir() else None


def _detect_nvcc_version(nvcc_bin: Optional[str]) -> str:
    if not nvcc_bin:
        return ""
    try:
        proc = subprocess.run([nvcc_bin, "--version"], capture_output=True, text=True, timeout=15)
        for line in (proc.stdout or proc.stderr).splitlines():
            if "release" in line.lower():
                return line.strip()
        return (proc.stdout or proc.stderr).strip().splitlines()[-1] if proc.stdout.strip() else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _detect_gpp_version(gpp_bin: Optional[str]) -> str:
    if not gpp_bin:
        return ""
    try:
        proc = subprocess.run([gpp_bin, "--version"], capture_output=True, text=True, timeout=15)
        return (proc.stdout or proc.stderr).strip().splitlines()[0] if (proc.stdout or proc.stderr).strip() else ""
    except (OSError, subprocess.SubprocessError):
        return ""


@contextmanager
def _static_only_lean_checker() -> Iterator[None]:
    """Single-threaded context manager that inspects Lean 4 proofs statically without spawning `lean`.

    Used ONLY during Phase 1 bulk emission of non-sampled records to guarantee zero `sorry`
    and zero `native_decide` across 100% of kernels. Restored cleanly before Phase 2 invokes
    the real unmodified `lean -DwarningAsError=true` compiler on all sampled records.
    """
    orig = _lachesis_mod.check_lean_source

    def _static_check(
        lean_source: str,
        module_name: str,
        timeout: int = 60,
        *,
        warning_as_error: bool = True,
        with_lachesis_shim: Optional[bool] = None,
    ) -> LeanCheckResult:
        has_sorry = source_contains_sorry(lean_source)
        has_nd = source_contains_native_decide(lean_source)
        return LeanCheckResult(
            ok=False,
            lean_installed=False,
            lean_path=None,
            lake_path=None,
            lean_version="",
            exit_code=-1,
            stdout="",
            stderr="",
            output="static lean proof audit only (live lean runs in Phase 2)",
            has_sorry=has_sorry,
            has_native_decide=has_nd,
            elapsed_sec=0.0,
            command=[],
        )

    _lachesis_mod.check_lean_source = _static_check  # type: ignore[assignment]
    try:
        yield
    finally:
        _lachesis_mod.check_lean_source = orig  # type: ignore[assignment]


def _format_gib_literal(n_bytes: int, min_gib: int = 1) -> Tuple[str, int]:
    """Return a clean GiB byte literal string (e.g. '16GiB') and exact byte count >= n_bytes."""
    gib = 1024 ** 3
    val = max(min_gib, int(math.ceil(n_bytes / gib)))
    # Round up cleanly to friendly hardware boundaries when > 8 GiB
    friendly = [1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 26, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]
    for b in friendly:
        if b >= val:
            if b == 1024:
                return "1TiB", 1024 * gib
            return f"{b}GiB", b * gib
    return f"{val}GiB", val * gib


def _format_kv_ceil_literal(kv_bpt: int) -> Tuple[str, int]:
    """Round KV bytes/token up to a clean verify contract ceiling."""
    if kv_bpt <= 2048:
        return "2048B", 2048
    if kv_bpt <= 3072:
        return "3072B", 3072
    if kv_bpt <= 4096:
        return "4096B", 4096
    step = 1024 if kv_bpt <= 16384 else 4096
    rounded = int(math.ceil(kv_bpt / step)) * step
    return f"{rounded}B", rounded


def _pascal_from_snake(name: str) -> str:
    return "".join(p[:1].upper() + p[1:] for p in name.split("_") if p) or "VaneKernel"


def _fmt_float(val: float) -> str:
    if val in (1e-6, 1e-5, 1e-4, 1e-3, 2e-3, 5e-3, 1e-2):
        mapping = {
            1e-6: "1e-6",
            1e-5: "1e-5",
            1e-4: "1e-4",
            1e-3: "1e-3",
            2e-3: "2e-3",
            5e-3: "5e-3",
            1e-2: "1e-2",
        }
        return mapping[val]
    s = f"{val:.6g}"
    if "." not in s and "e" not in s:
        s += ".0"
    return s


# ============================================================================
# Hardware Rig Profiles & Naming Vocabularies
# ============================================================================

@dataclass(frozen=True)
class _HardwareRig:
    key: str
    schedule_suffix: str
    description: str
    vram_gib: int
    ram_gib: int
    nvme_gib: int
    graph_backends: str

    @property
    def vram_bytes(self) -> int:
        return self.vram_gib * (1024 ** 3)

    @property
    def ram_bytes(self) -> int:
        return self.ram_gib * (1024 ** 3)

    @property
    def nvme_bytes(self) -> int:
        return self.nvme_gib * (1024 ** 3)

    @property
    def vram_lit(self) -> str:
        return f"{self.vram_gib}GiB"

    @property
    def ram_lit(self) -> str:
        return f"{self.ram_gib}GiB"

    @property
    def nvme_lit(self) -> str:
        return "1TiB" if self.nvme_gib == 1024 else f"{self.nvme_gib}GiB"


_HARDWARE_RIGS: Tuple[_HardwareRig, ...] = (
    _HardwareRig(
        key="rig_8gb",
        schedule_suffix="Consumer8GB",
        description="8 GiB consumer GPU (e.g. RTX 4060 / 3070) + 32 GiB DDR5 RAM + PCIe Gen4 NVMe",
        vram_gib=8,
        ram_gib=32,
        nvme_gib=128,
        graph_backends="cuda_graph | metal_icb | musa_graph",
    ),
    _HardwareRig(
        key="rig_16gb",
        schedule_suffix="Consumer16GB",
        description="16 GiB midrange desktop GPU (e.g. RTX 4080 / 5060 Ti 16GB) + 64 GiB DDR5 RAM + NVMe",
        vram_gib=16,
        ram_gib=64,
        nvme_gib=256,
        graph_backends="cuda_graph | metal_icb | musa_graph",
    ),
    _HardwareRig(
        key="rig_24gb",
        schedule_suffix="Prosumer24GB",
        description="24 GiB workstation GPU (e.g. RTX 3090 / 4090) + 64 GiB pinned host RAM + PCIe Gen4 NVMe",
        vram_gib=24,
        ram_gib=64,
        nvme_gib=256,
        graph_backends="cuda_graph | metal_icb | musa_graph",
    ),
    _HardwareRig(
        key="rig_26gb",
        schedule_suffix="DualConsumer26GB",
        description="26 GiB heterogeneous consumer multi-GPU rig (16GB + 10GB VRAM) + 128 GiB RAM + NVMe",
        vram_gib=26,
        ram_gib=128,
        nvme_gib=512,
        graph_backends="cuda_graph | metal_icb | musa_graph",
    ),
    _HardwareRig(
        key="rig_64gb",
        schedule_suffix="Workstation64GB",
        description="64 GiB high-VRAM workstation GPU / 64GB MTGPU / unified workstation + 256 GiB RAM + 1 TiB NVMe",
        vram_gib=64,
        ram_gib=256,
        nvme_gib=1024,
        graph_backends="cuda_graph | metal_icb | musa_graph",
    ),
)

_ARCH_PREFIXES: Tuple[str, ...] = (
    "Vane", "Apex", "Astra", "Kestrel", "Nova", "Prism", "Helios", "Vector",
    "Pulse", "Orion", "Stratos", "Solis", "Meridian", "Cinder", "Zephyr",
    "Quartz", "Flux", "Aegis", "Nimbus", "Sable", "Cobalt", "Boreal",
    "Zenith", "Argon", "Lyra", "Vega", "Talon", "Cortex", "Cygnus", "Vertex",
)

_ARCH_FLAVORS: Tuple[str, ...] = (
    "MoE", "Hybrid", "Latent", "Flash", "Delta", "Stream", "Core", "Sparse",
    "Loop", "Edge", "Omni", "Wave", "Scale", "Grid", "Mesh", "Pulse",
)

_KERNEL_PREFIXES: Tuple[str, ...] = (
    "fused", "fast", "stream", "tile", "vec", "block", "warp", "row",
    "sparse", "dense", "gated", "scaled", "norm", "act", "hybrid", "ese",
)

_KVBITS_CONFIGS: Tuple[Tuple[str, int, int, int], ...] = (
    ("2KB", 4096, 256, 1280),
    ("2KB", 4096, 512, 1024),
    ("2KB", 4096, 128, 1408),
    ("3KB", 6144, 256, 1536),
    ("3KB", 6144, 512, 1280),
    ("4KB", 8192, 512, 2048),
)


# ============================================================================
# Full Verification Pipelines (Arch & Kernel)
# ============================================================================

def _verify_arch_program(
    vane_source: str,
) -> Optional[Tuple[ModuleIR, ArchIR, Optional[ScheduleIR], Optional[VerifyContractIR], ArchMemoryEstimate, str, str]]:
    """Run full static verification + AST round-trip + ESE C++ emission on an arch program."""
    try:
        prog = parse_source(vane_source)
        mod = lower_to_ir(prog)
        rep = verify_module(mod)
        if not rep.ok or not mod.archs:
            return None
        arch = next(iter(mod.archs.values()))
        sched = mod.schedule_for(arch.name)
        vc = mod.verify_for(arch.name)
        est = rep.memory_estimates.get(arch.name)
        if est is None or est.total_vram_required <= 0 or est.kv_bytes_per_token <= 0:
            return None

        # Round-trip AST pretty-print verification
        canonical = format_ast(prog)
        prog_rt = parse_source(canonical)
        rep_rt = verify_module(lower_to_ir(prog_rt))
        if not rep_rt.ok:
            return None

        # Backend 1: ESE C++ graph builder emission
        ese_cpp = emit_ese_cpp(arch, sched=sched, vc=vc, mem_est=est)
        snake = _to_snake(arch.name)
        if f"vane_schedule_{snake}_desc" not in ese_cpp:
            return None
        if f"llm_build_context::build_{snake}()" not in ese_cpp:
            return None

        return mod, arch, sched, vc, est, ese_cpp, canonical
    except Exception:
        return None


def _verify_kernel_program_static(
    vane_source: str,
) -> Optional[Tuple[ModuleIR, KernelIR, Optional[ScheduleIR], Optional[VerifyContractIR], str, str, PTXAuditReport, bool, Dict[str, Any]]]:
    """Run full Phase 1 verification on a kernel program (parse, verify, roundtrip, SSA/AD, dual+multi-target, static PTX, zero-sorry Lean)."""
    try:
        prog = parse_source(vane_source)
        mod = lower_to_ir(prog)
        rep = verify_module(mod)
        if not rep.ok or not mod.kernels:
            return None

        kern = next(iter(mod.kernels.values()))
        sched = mod.schedule_for(kern.name)
        vc = mod.verify_for(kern.name)

        # Round-trip AST pretty-print verification
        canonical = format_ast(prog)
        prog_rt = parse_source(canonical)
        rep_rt = verify_module(lower_to_ir(prog_rt))
        if not rep_rt.ok:
            return None

        # SSA + Reverse-Mode AD for general kernels
        ssa_ad_ok = False
        ssa_ops_count = 0
        bwd_ops_count = 0
        diff_inputs: List[str] = []
        if kern.kernel_kind == "generic":
            ssa_fn = lower_kernel_to_ssa(kern, sched)
            bwd_graph = build_reverse_mode_ad(ssa_fn)
            if not ssa_fn.ops or not bwd_graph.backward_ops:
                return None
            ssa_ad_ok = True
            ssa_ops_count = len(ssa_fn.ops)
            bwd_ops_count = len(bwd_graph.backward_ops)
            diff_inputs = sorted(k for k, v in bwd_graph.input_grads.items() if v is not None)

        # Zero-TIM Dual GPU emission (CUDA + Triton/Autograd)
        dual = emit_dual(kern, vc=vc, sched=sched)
        if not dual.cuda_source.strip() or not dual.triton_source.strip():
            return None
        # Validate Triton Python syntax via Python bytecode compiler
        compile(dual.triton_source, f"<{kern.name}_triton.py>", "exec")

        # Multi-target backends (MUSA + Metal + CPU AVX2/FMA)
        musa_src = emit_musa(kern, sched=sched, vc=vc)
        metal_src = emit_metal(kern, sched=sched, vc=vc)
        cpu_avx_src = emit_cpu_avx(kern, sched=sched, vc=vc)
        if not (musa_src.strip() and metal_src.strip() and cpu_avx_src.strip()):
            return None

        # Static CUDA/PTX safety audit (100% of kernels)
        static_audit = audit_cuda_and_ptx(kern, dual.cuda_source, vc=vc, arch="sm_86", run_nvcc=False)
        if not static_audit.passed:
            return None

        # Lean 4 proof emission with static zero-sorry / zero-native_decide gate (100% of kernels)
        with _static_only_lean_checker():
            lean_art = emit_lachesis_lean(kern, vc, static_audit, standalone=True)
        lean_src = lean_art.lean_source
        if source_contains_sorry(lean_src) or source_contains_native_decide(lean_src):
            return None
        if lean_src.count("{") != lean_src.count("}") or lean_src.count("(") != lean_src.count(")"):
            return None
        if f"theorem {kern.name}_zero_register_spill" not in lean_src:
            return None

        info = {
            "kernel_name": kern.name,
            "kernel_kind": kern.kernel_kind,
            "ssa_ops": ssa_ops_count,
            "bwd_ops": bwd_ops_count,
            "diff_inputs": diff_inputs,
            "cuda_loc": len(dual.cuda_source.splitlines()),
            "triton_loc": len(dual.triton_source.splitlines()),
            "musa_loc": len(musa_src.splitlines()),
            "metal_loc": len(metal_src.splitlines()),
            "cpu_avx_loc": len(cpu_avx_src.splitlines()),
            "lean_loc": len(lean_src.splitlines()),
            "lean_theorems": lean_src.count("\ntheorem "),
        }
        return mod, kern, sched, vc, dual.cuda_source, canonical, static_audit, ssa_ad_ok, info
    except Exception:
        return None


# ============================================================================
# Task 1: Architecture Synthesis (~40%)
# ============================================================================

@dataclass
class _ArchSpec:
    name: str
    H: int
    L: int
    E: int
    K: int
    INTER: int
    LATENT: Optional[int]
    Q: str
    V: int
    streams: int
    shared_expert: int
    gating: str
    topology: str
    heads: int
    kv_heads: int
    head_dim: int
    mla_kv_rank: int
    mla_q_rank: int
    mla_dsa: bool
    swa_window: int
    hybrid_period: int
    kv_codec: str
    kv_budget_str: str
    kv_r: int
    kv_g: int
    kv_b: int
    has_ple: bool
    ple_rank: int
    has_loop: bool
    loop_start: int
    loop_end: int
    loop_max: int
    lora_rank: int
    lora_targets: List[str]


_ARCH_TOPOLOGIES: Tuple[str, ...] = (
    "gqa_only",
    "mla_dsa",
    "mla_dense",
    "swa_only",
    "hybrid_kda_gqa",
    "hybrid_kda_mla",
    "hybrid_swa_gqa",
)


def _sample_arch_spec(
    rng: random.Random,
    idx: int,
    target_rig: Optional[_HardwareRig] = None,
    forced_topology: Optional[str] = None,
) -> _ArchSpec:
    rig = target_rig or _HARDWARE_RIGS[(idx - 1) % len(_HARDWARE_RIGS)]

    # Bias scale to the target hardware rig while preserving full range [H=1024..8192, L=12..80, E=16..512]
    if rig.vram_gib <= 8:
        H = rng.choice([1024, 1536, 2048, 3072])
        L = rng.choice([12, 16, 20, 24, 28, 32])
        E = rng.choice([16, 32, 48, 64, 96, 128])
        INTER = rng.choice([512, 768, 1024])
    elif rig.vram_gib <= 16:
        H = rng.choice([1536, 2048, 3072, 4096])
        L = rng.choice([16, 20, 24, 28, 32, 40, 48])
        E = rng.choice([32, 64, 96, 128, 192, 256])
        INTER = rng.choice([512, 768, 1024, 1536])
    elif rig.vram_gib <= 26:
        H = rng.choice([2048, 3072, 4096, 5120])
        L = rng.choice([24, 28, 32, 36, 40, 48, 56, 64])
        E = rng.choice([64, 96, 128, 192, 256, 384, 512])
        INTER = rng.choice([768, 1024, 1536, 2048])
    else:
        H = rng.choice([3072, 4096, 5120, 6144, 8192])
        L = rng.choice([32, 40, 48, 56, 64, 72, 80])
        E = rng.choice([64, 128, 192, 256, 384, 512])
        INTER = rng.choice([1024, 1536, 2048, 3072, 4096])

    valid_k = [k for k in (2, 4, 6, 8, 12, 16) if k <= max(2, E // 4)]
    if rig.vram_gib <= 8:
        valid_k = [k for k in valid_k if k <= 4] or [2]
    elif rig.vram_gib <= 16:
        valid_k = [k for k in valid_k if k <= 8] or [4]
    K = rng.choice(valid_k)

    use_latent = rng.random() < 0.45 and H >= 1536
    LATENT: Optional[int] = None
    if use_latent:
        latent_choices = [d for d in (512, 768, 1024, 1536, 2048) if d < H]
        LATENT = rng.choice(latent_choices)

    Q = rng.choice(["iq4_xs", "iq3_s", "int4", "cptc3_s4"])
    V = rng.choice([32768, 65536, 100352, 128000, 151936, 200000])
    streams = rng.choice([1, 2, 4])
    shared_expert = rng.choice([0, 1, 1, 2])
    gating = rng.choice(["softmax", "sigmoid"])

    head_dim = 128
    heads = max(8, H // head_dim)
    valid_kv = [kv for kv in (2, 4, 8, 16) if kv <= heads and heads % kv == 0]
    kv_heads = rng.choice(valid_kv or [2])

    topology = forced_topology or _ARCH_TOPOLOGIES[(idx - 1) % len(_ARCH_TOPOLOGIES)]

    mla_kv_rank = rng.choice([256, 512, 768])
    mla_q_rank = rng.choice([d for d in (512, 768, 1024, 1536, 2048) if d <= H] or [512])
    mla_dsa = (topology == "mla_dsa") or (topology == "hybrid_kda_mla" and rng.random() < 0.5)
    swa_window = rng.choice([2048, 4096, 8192, 16384])
    hybrid_period = rng.choice([2, 4, 6, 8])

    kv_codec = rng.choice(["kvbits_int4", "turbo3_tcq", "f16"])
    kv_budget_str, kv_r, kv_g, kv_b = rng.choice(_KVBITS_CONFIGS)

    has_ple = rng.random() < 0.45
    ple_rank = rng.choice([128, 256])

    has_loop = rng.random() < 0.48 and L >= 12
    loop_span = rng.choice([2, 4, 6])
    loop_span = min(loop_span, max(2, L // 4))
    loop_start = max(2, min(L - loop_span - 1, (L * 2) // 3))
    loop_end = min(L, loop_start + loop_span)
    loop_max = rng.choice([2, 3, 4])

    lora_rank = rng.choice([0, 16, 32, 32, 64])
    lora_targets = rng.choice([
        ["attn_q", "attn_k", "attn_v", "attn_o", "ffn_shexp"],
        ["attn_q", "attn_o", "ffn_shexp"],
        ["attn_q", "attn_v", "attn_o"],
    ])

    prefix = rng.choice(_ARCH_PREFIXES)
    flavor = rng.choice(_ARCH_FLAVORS)
    tag = rng.choice(["V1", "V2", "V3", "V4", "S", "M", "L", "X", "Pro", "Mini", "Max"])
    name = f"{prefix}{flavor}{tag}{idx % 97}"

    return _ArchSpec(
        name=name,
        H=H,
        L=L,
        E=E,
        K=K,
        INTER=INTER,
        LATENT=LATENT,
        Q=Q,
        V=V,
        streams=streams,
        shared_expert=shared_expert,
        gating=gating,
        topology=topology,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        mla_kv_rank=mla_kv_rank,
        mla_q_rank=mla_q_rank,
        mla_dsa=mla_dsa,
        swa_window=swa_window,
        hybrid_period=hybrid_period,
        kv_codec=kv_codec,
        kv_budget_str=kv_budget_str,
        kv_r=kv_r,
        kv_g=kv_g,
        kv_b=kv_b,
        has_ple=has_ple,
        ple_rank=ple_rank,
        has_loop=has_loop,
        loop_start=loop_start,
        loop_end=loop_end,
        loop_max=loop_max,
        lora_rank=lora_rank,
        lora_targets=list(lora_targets),
    )


def _render_kv_expr(spec: _ArchSpec) -> str:
    if spec.kv_codec == "kvbits_int4":
        return f"kvbits_int4(budget={spec.kv_budget_str}, r={spec.kv_r}, g={spec.kv_g}, b={spec.kv_b})"
    if spec.kv_codec == "turbo3_tcq":
        return "turbo3_tcq(bpc=3)"
    return "f16()"


def _render_arch_block(spec: _ArchSpec) -> str:
    kv_expr = _render_kv_expr(spec)
    param_parts = [f"H={spec.H}", f"L={spec.L}", f"E={spec.E}", f"K={spec.K}"]
    if spec.LATENT is not None:
        param_parts.append(f"LATENT={spec.LATENT}")
    param_parts.extend([f"INTER={spec.INTER}", f"Q={spec.Q}", f"V={spec.V}"])

    lines: List[str] = [f"arch {spec.name}<{', '.join(param_parts)}> {{"]
    lines.append(f"  streams = {spec.streams}")
    lines.append(f"  kv_cache = {kv_expr}")
    if spec.has_ple:
        lines.append(f"  ple(layers=all, rank={spec.ple_rank})")
    if spec.lora_rank > 0:
        targets_s = ", ".join(spec.lora_targets)
        lines.append(f"  lora(rank={spec.lora_rank}, targets=[{targets_s}])")
    lines.append("")
    lines.append("  layer l in 0..L {")
    if spec.has_ple:
        lines.append("    x = ple_inject(x, dim=H)")
    lines.append("    x = rmsnorm(x, eps=1e-6)")

    gqa_call = f"gqa(x, heads={spec.heads}, kv_heads={spec.kv_heads}, head_dim={spec.head_dim}, kv={kv_expr})"
    mla_dsa_s = "true" if spec.mla_dsa else "false"
    mla_call = (
        f"mla(x, heads={spec.heads}, kv_lora_rank={spec.mla_kv_rank}, "
        f"q_lora_rank={spec.mla_q_rank}, head_dim={spec.head_dim}, dsa={mla_dsa_s}, kv={kv_expr})"
    )
    swa_call = (
        f"swa(x, heads={spec.heads}, kv_heads={spec.kv_heads}, head_dim={spec.head_dim}, "
        f"window={spec.swa_window}, kv={kv_expr})"
    )
    kda_call = f"kda_recurrent(x, heads={spec.heads}, head_dim={spec.head_dim}, quant=cptc3_s4)"

    if spec.topology == "gqa_only":
        lines.append(f"    x += {gqa_call}")
    elif spec.topology in ("mla_dsa", "mla_dense"):
        lines.append(f"    x += {mla_call}")
    elif spec.topology == "swa_only":
        lines.append(f"    x += {swa_call}")
    elif spec.topology == "hybrid_kda_gqa":
        rem = spec.hybrid_period - 1
        lines.append(f"    x += (l % {spec.hybrid_period} == {rem})")
        lines.append(f"      ? {gqa_call}")
        lines.append(f"      : {kda_call}")
    elif spec.topology == "hybrid_kda_mla":
        rem = spec.hybrid_period - 1
        lines.append(f"    x += (l % {spec.hybrid_period} == {rem})")
        lines.append(f"      ? {mla_call}")
        lines.append(f"      : {kda_call}")
    elif spec.topology == "hybrid_swa_gqa":
        rem = spec.hybrid_period - 1
        lines.append(f"    x += (l % {spec.hybrid_period} == {rem})")
        lines.append(f"      ? {gqa_call}")
        lines.append(f"      : {swa_call}")

    if spec.LATENT is not None:
        moe_call = (
            f"latent_moe(rmsnorm(x), experts=E, topk=K, latent_dim=LATENT, inter=INTER, "
            f"quant=Q, shared_expert={spec.shared_expert}, gating={spec.gating})"
        )
    else:
        moe_call = (
            f"moe_ffn(rmsnorm(x), experts=E, topk=K, inter=INTER, "
            f"quant=Q, shared_expert={spec.shared_expert}, gating={spec.gating})"
        )

    if spec.lora_rank > 0:
        lines.append(f"    x += {moe_call}")
        lines.append(f"       + lora(rank={spec.lora_rank})")
    else:
        lines.append(f"    x += {moe_call}")
    lines.append("  }")
    lines.append("")
    if spec.has_loop:
        lines.append(
            f"  loop_core(start={spec.loop_start}, end={spec.loop_end}, "
            f"max_loops={spec.loop_max}, gate=auto, bridge=mhc)"
        )
    lines.append("  output = lm_head(rmsnorm(x), vocab=V)")
    lines.append("}")
    return "\n".join(lines)


def _render_schedule_and_verify(
    spec: _ArchSpec,
    rig: _HardwareRig,
    *,
    policy: str,
    stream_mode: str,
    prefetch_lead: int,
    cpu_split_toks: Optional[int],
    kv_ceil_lit: str,
    sched_name: Optional[str] = None,
    verify_name: Optional[str] = None,
) -> str:
    moe_target = "latent_moe.experts" if spec.LATENT is not None else "moe_ffn.experts"
    s_name = sched_name or f"{spec.name}{rig.schedule_suffix}Sched"
    v_name = verify_name or f"{spec.name}Contract"
    qc = CODEC_REGISTRY[spec.Q]

    pin_items = ["attention", "router", "norm"]
    if spec.lora_rank > 0:
        pin_items.append("lora")
    if spec.shared_expert > 0:
        pin_items.append("shared_expert")
    pin_items.append("kv_cache")

    if stream_mode == "three_tier":
        budget_parts = [
            f"L1.VRAM <= {rig.vram_lit}",
            f"L2.PINNED_RAM <= {rig.ram_lit}",
            f"L3.NVME_DIRECT <= {rig.nvme_lit}",
        ]
        stream_chain = "L3.NVME_DIRECT -> L2.PINNED_RAM -> L1.VRAM"
        io_arg = ", io=io_uring_odirect"
    else:
        budget_parts = [
            f"L1.VRAM <= {rig.vram_lit}",
            f"L2.PINNED_RAM <= {rig.ram_lit}",
        ]
        stream_chain = "L2.PINNED_RAM -> L1.VRAM"
        io_arg = ""

    sched_lines = [
        f"schedule {s_name} for {spec.name} {{",
        f"  tier_budget({', '.join(budget_parts)})",
        f"  pin({', '.join(pin_items)}) -> L1.VRAM",
        f"  stream({moe_target}, policy={policy}) -> {stream_chain}",
        f"  prefetch(layer + 1, overlap=compute, lead={prefetch_lead}{io_arg})",
    ]
    if cpu_split_toks is not None:
        sched_lines.append(f"  cpu_split(tokens < {cpu_split_toks}) -> L2.PINNED_RAM")
    sched_lines.append(f"  graph(decode) -> {rig.graph_backends}")
    if spec.lora_rank > 0:
        sched_lines.append("  backward(lora, router) -> triton_fused(fp32_master, muon)")
    else:
        sched_lines.append("  backward(router) -> triton_fused(fp32_master)")
    sched_lines.append("}")

    ver_lines = [
        f"verify {v_name} for {spec.name} {{",
        f"  vram_budget <= {rig.vram_lit}",
        f"  ram_budget <= {rig.ram_lit}",
    ]
    if stream_mode == "three_tier":
        ver_lines.append(f"  nvme_budget <= {rig.nvme_lit}")
    ver_lines.append(f"  kv_bytes_per_token <= {kv_ceil_lit}")
    ver_lines.append(f"  quant_align(group_size={qc.group_align})")
    ver_lines.append("}")
    return "\n".join(sched_lines) + "\n\n" + "\n".join(ver_lines)


def _describe_arch_topology(spec: _ArchSpec) -> str:
    if spec.topology == "gqa_only":
        return f"Grouped-Query Attention (GQA, {spec.heads} query heads / {spec.kv_heads} KV heads, head_dim={spec.head_dim})"
    if spec.topology == "mla_dsa":
        return (
            f"Multi-Head Latent Attention (MLA, {spec.heads} heads, kv_lora_rank={spec.mla_kv_rank}, "
            f"q_lora_rank={spec.mla_q_rank}) with DeepSeek-style Sparse Attention (DSA)"
        )
    if spec.topology == "mla_dense":
        return (
            f"Multi-Head Latent Attention (MLA, {spec.heads} heads, kv_lora_rank={spec.mla_kv_rank}, "
            f"q_lora_rank={spec.mla_q_rank}, dense)"
        )
    if spec.topology == "swa_only":
        return (
            f"Sliding-Window Attention (SWA, {spec.heads} query heads / {spec.kv_heads} KV heads, "
            f"window={spec.swa_window})"
        )
    if spec.topology == "hybrid_kda_gqa":
        return (
            f"Hybrid {spec.hybrid_period - 1}:1 KDA recurrent (`cptc3_s4`) + periodic GQA "
            f"(every {spec.hybrid_period}th layer, {spec.heads} heads / {spec.kv_heads} KV heads)"
        )
    if spec.topology == "hybrid_kda_mla":
        dsa_txt = "with DSA" if spec.mla_dsa else "dense"
        return (
            f"Hybrid {spec.hybrid_period - 1}:1 KDA recurrent (`cptc3_s4`) + periodic MLA ({dsa_txt}, "
            f"kv_lora_rank={spec.mla_kv_rank}, q_lora_rank={spec.mla_q_rank})"
        )
    return (
        f"Hybrid {spec.hybrid_period - 1}:1 local Sliding-Window Attention (window={spec.swa_window}) "
        f"+ periodic full GQA ({spec.heads} heads / {spec.kv_heads} KV heads)"
    )


def _generate_arch_synthesis(rng: random.Random, idx: int) -> Optional[_GeneratedCandidate]:
    target_rig = _HARDWARE_RIGS[(idx - 1) % len(_HARDWARE_RIGS)]
    forced_topo = _ARCH_TOPOLOGIES[(idx - 1) % len(_ARCH_TOPOLOGIES)]
    spec = _sample_arch_spec(rng, idx, target_rig=target_rig, forced_topology=forced_topo)
    policy = rng.choice(["slru", "lfu_lru", "lru"])
    prefetch_lead = rng.choice([1, 2])
    cpu_split_toks = rng.choice([None, 8, 16, 32])

    arch_src = _render_arch_block(spec)
    # Provisional 3-tier schedule to measure exact analytical tier budgets via Vane IR
    prov_sched = _render_schedule_and_verify(
        spec,
        _HARDWARE_RIGS[-1],
        policy=policy,
        stream_mode="three_tier",
        prefetch_lead=prefetch_lead,
        cpu_split_toks=cpu_split_toks,
        kv_ceil_lit="1048576B",
    )
    try:
        mod0 = lower_to_ir(parse_source(arch_src + "\n\n" + prov_sched))
        arch0 = mod0.archs[spec.name]
        sched0 = mod0.schedule_for(spec.name)
        est_3tier = estimate_arch_memory(arch0, sched0)
    except Exception:
        return None

    # Choose 2-tier (L2 -> L1) occasionally when total experts fit well within RAM
    stream_mode = "three_tier"
    chosen_rig: Optional[_HardwareRig] = None
    if rng.random() < 0.25:
        for rig in _HARDWARE_RIGS:
            if est_3tier.total_vram_required <= rig.vram_bytes and est_3tier.expert_total_bytes <= rig.ram_bytes:
                stream_mode = "two_tier"
                chosen_rig = rig
                break

    if chosen_rig is None:
        # Select the smallest realistic consumer/workstation rig that fits 3-tier budgets
        for rig in _HARDWARE_RIGS:
            if (
                est_3tier.total_vram_required <= rig.vram_bytes
                and est_3tier.l2_ram_bytes <= rig.ram_bytes
                and est_3tier.l3_nvme_bytes <= rig.nvme_bytes
            ):
                chosen_rig = rig
                break

    if chosen_rig is None:
        return None

    kv_ceil_lit, kv_ceil_bytes = _format_kv_ceil_literal(est_3tier.kv_bytes_per_token)
    sched_verify_src = _render_schedule_and_verify(
        spec,
        chosen_rig,
        policy=policy,
        stream_mode=stream_mode,
        prefetch_lead=prefetch_lead,
        cpu_split_toks=cpu_split_toks,
        kv_ceil_lit=kv_ceil_lit,
    )
    vane_source = f"{arch_src}\n\n{sched_verify_src}\n"

    verified = _verify_arch_program(vane_source)
    if verified is None:
        return None
    _mod, arch_ir, sched_ir, vc_ir, est, ese_cpp, canonical = verified

    # Build diverse, high-signal natural-language engineering prompt
    moe_desc = (
        f"LatentMoE (`latent_dim={spec.LATENT}`, `experts={spec.E}`, `topk={spec.K}`, `inter_dim={spec.INTER}`, "
        f"`shared_expert={spec.shared_expert}`, `{spec.gating}` gating)"
        if spec.LATENT is not None
        else f"Sparse MoE FFN (`experts={spec.E}`, `topk={spec.K}`, `inter_dim={spec.INTER}`, "
             f"`shared_expert={spec.shared_expert}`, `{spec.gating}` gating)"
    )
    kv_desc = (
        f"`kvbits_int4` ({spec.kv_budget_str}/token, r={spec.kv_r}, g={spec.kv_g}, b={spec.kv_b})"
        if spec.kv_codec == "kvbits_int4"
        else ("`turbo3_tcq` (3-bit trellis KV cache)" if spec.kv_codec == "turbo3_tcq" else "`f16` KV cache")
    )
    extras: List[str] = []
    if spec.has_ple:
        extras.append(f"Per-Layer Embedding (PLE, rank={spec.ple_rank})")
    if spec.has_loop:
        extras.append(f"selective mHC `loop_core` over layers `{spec.loop_start}..{spec.loop_end}` (max_loops={spec.loop_max})")
    if spec.lora_rank > 0:
        extras.append(f"LoRA adapters (rank={spec.lora_rank} on {', '.join(spec.lora_targets)})")
    extras_s = "; ".join(extras) if extras else "no extra PLE/loop adapters"

    tier_desc = (
        f"L1.VRAM <= {chosen_rig.vram_lit}, L2.PINNED_RAM <= {chosen_rig.ram_lit}, L3.NVME_DIRECT <= {chosen_rig.nvme_lit}"
        if stream_mode == "three_tier"
        else f"L1.VRAM <= {chosen_rig.vram_lit}, L2.PINNED_RAM <= {chosen_rig.ram_lit}"
    )

    prompt_style = rng.randint(0, 3)
    if prompt_style == 0:
        prompt = (
            f"Design a complete `.vane` architecture, 5-tier async streaming `schedule`, and `verify` contract "
            f"for model `{spec.name}` targeting a {chosen_rig.description}.\n\n"
            f"Model specification:\n"
            f"- Dimensions: `H={spec.H}`, `L={spec.L}` layers, `vocab={spec.V}`, `streams={spec.streams}`\n"
            f"- Attention/Recurrence: {_describe_arch_topology(spec)}\n"
            f"- FFN / MoE: {moe_desc}\n"
            f"- Weight quantization codec: `{spec.Q}` | KV cache codec: {kv_desc}\n"
            f"- Optional modules: {extras_s}\n"
            f"- Memory budget: {tier_desc}, expert eviction policy `{policy}`, async prefetch lead={prefetch_lead}"
            + (f", CPU decode split for `tokens < {cpu_split_toks}`" if cpu_split_toks else "")
            + ".\n\nProvide the complete `.vane` program and summarize the ESE C++ graph builder & analytical memory budget."
        )
    elif prompt_style == 1:
        prompt = (
            f"You are deploying `{spec.name}` on a {chosen_rig.description} using Vane and the Expert Streaming Engine (ESE). "
            f"Write a verified `.vane` specification (`arch`, `schedule`, `verify`) with `H={spec.H}`, `L={spec.L}`, "
            f"`streams={spec.streams}`, `V={spec.V}`, {_describe_arch_topology(spec)}, {moe_desc}, weight codec `{spec.Q}`, "
            f"and KV codec {kv_desc}. Include {extras_s}. "
            f"Enforce hardware tier budgets ({tier_desc}), KV ceiling `<= {kv_ceil_lit}`, and `{policy}` expert cache streaming "
            f"with `prefetch(layer + 1, lead={prefetch_lead})`."
        )
    elif prompt_style == 2:
        prompt = (
            f"Synthesize a clean-room `.vane` module for `{spec.name}` that compiles cleanly to ESE C++ (`vanec compile --target ese-cpp`) "
            f"and passes `vanec check` within `{tier_desc}`:\n"
            f"  1. Backbone: {spec.L} layers, hidden size {spec.H}, {spec.streams} residual stream(s), vocab {spec.V}.\n"
            f"  2. Sequence mixer: {_describe_arch_topology(spec)} using {kv_desc}.\n"
            f"  3. Expert layer: {moe_desc} quantized in `{spec.Q}`.\n"
            f"  4. Enhancements: {extras_s}.\n"
            f"  5. Schedule: pin dense/attention/router/KV weights in `L1.VRAM`, stream experts via `{policy}` "
            f"({'L3.NVME_DIRECT -> L2.PINNED_RAM -> L1.VRAM' if stream_mode == 'three_tier' else 'L2.PINNED_RAM -> L1.VRAM'}), "
            f"and verify `quant_align(group_size={CODEC_REGISTRY[spec.Q].group_align})`."
        )
    else:
        prompt = (
            f"Create an execution-verified `.vane` file defining `arch {spec.name}` plus its 5-tier ESE `schedule` and `verify` block. "
            f"Target rig: {chosen_rig.description} ({tier_desc}). "
            f"Use `H={spec.H}`, `L={spec.L}`, `E={spec.E}`, `K={spec.K}`, `INTER={spec.INTER}`"
            + (f", `LATENT={spec.LATENT}`" if spec.LATENT is not None else "")
            + f", `Q={spec.Q}`, `V={spec.V}`, `streams={spec.streams}`, {_describe_arch_topology(spec)}, "
            f"{kv_desc}, {extras_s}, policy `{policy}`, prefetch lead={prefetch_lead}."
        )

    snake = _to_snake(spec.name)
    cpp_loc = len(ese_cpp.splitlines())
    response = (
        f"```vane\n{vane_source.rstrip()}\n```\n\n"
        f"**ESE C++ & Analytical Budget Summary:**\n"
        f"- Generated ESE builder: `llm_build_context::build_{snake}()` + `vane_schedule_{snake}_desc` ({cpp_loc} LOC C++17)\n"
        f"- {est.summary()}\n"
        f"- Verified tier contract: L1.VRAM <= {chosen_rig.vram_lit}, L2.RAM <= {chosen_rig.ram_lit}"
        + (f", L3.NVMe <= {chosen_rig.nvme_lit}" if stream_mode == "three_tier" else "")
        + f", KV <= {kv_ceil_lit} ({est.kv_bytes_per_token} B/tok actual)"
    )

    verification: Dict[str, Optional[bool]] = {
        "vanec_check": True,
        "roundtrip_fmt": True,
        "ese_cpp_emitted": True,
        "ese_cpp_gpp_checked": None,
        "ssa_ad_verified": None,
        "cuda_triton_emitted": None,
        "multi_target_emitted": None,
        "static_ptx_audit": None,
        "nvcc_ptx_zero_spill": None,
        "lean4_zero_sorry": None,
        "lean4_machine_checked": None,
    }
    metadata: Dict[str, Any] = {
        "arch_name": spec.name,
        "topology": spec.topology,
        "rig": chosen_rig.key,
        "vram_budget_gib": chosen_rig.vram_gib,
        "ram_budget_gib": chosen_rig.ram_gib,
        "H": spec.H,
        "L": spec.L,
        "E": spec.E,
        "K": spec.K,
        "INTER": spec.INTER,
        "LATENT": spec.LATENT,
        "streams": spec.streams,
        "quant_codec": spec.Q,
        "kv_codec": spec.kv_codec,
        "has_ple": spec.has_ple,
        "has_loop_core": spec.has_loop,
        "lora_rank": spec.lora_rank,
        "stream_mode": stream_mode,
        "policy": policy,
        "estimated_vram_bytes": est.total_vram_required,
        "estimated_ram_bytes": est.l2_ram_bytes,
        "estimated_nvme_bytes": est.l3_nvme_bytes,
        "kv_bytes_per_token": est.kv_bytes_per_token,
        "ese_cpp_loc": cpp_loc,
        "canonical_sha256": _sha256_text(canonical),
    }

    return _GeneratedCandidate(
        task="arch_synthesis",
        prompt=prompt,
        response=response,
        vane_source=vane_source,
        canonical_sha256=_sha256_text(canonical),
        raw_sha256=_sha256_text(vane_source),
        verification=verification,
        metadata=metadata,
        arch_ir=arch_ir,
        sched_ir=sched_ir,
        verify_ir=vc_ir,
        ese_cpp_source=ese_cpp,
        strat_key=f"arch:{spec.topology}:{chosen_rig.key}",
    )


# ============================================================================
# Task 2: Custom Fused GPU Kernel Synthesis (~35%)
# ============================================================================

def _build_kernel_2d_norm_gate(rng: random.Random, idx: int) -> Tuple[str, str, str, str]:
    """2D [M, H] fused norm (rmsnorm/layernorm) + gated activation + residual + math ops."""
    H = rng.choice([64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048])
    block_sz = rng.choice([64, 128, 256])
    eps = rng.choice([1e-6, 1e-5])
    scale = rng.choice([0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
    clamp_lim = rng.choice([2.0, 3.0, 4.0, 6.0])

    norm_kind = rng.choice(["rmsnorm", "layernorm"])
    gate_kind = rng.choice(["swiglu", "geglu", "silu", "gelu", "relu", "tanh", "sigmoid"])
    use_residual = rng.random() < 0.65
    use_gate_tensor = gate_kind in ("swiglu", "geglu") or (rng.random() < 0.6)
    use_post_bias = rng.random() < 0.5
    use_runtime_alpha = rng.random() < 0.5
    use_clamp = rng.random() < 0.55
    use_branchless_if = rng.random() < 0.35
    math_tail = rng.choice(["none", "exp_damp", "log_abs", "sqrt_abs", "rsqrt_abs", "tanh_mix"])

    pref = rng.choice(_KERNEL_PREFIXES)
    kname = f"{pref}_{norm_kind}_{gate_kind}_{idx % 199}"
    pascal = _pascal_from_snake(kname)

    params = [f"H={H}", f"BLOCK_SIZE={block_sz}", f"EPS={_fmt_float(eps)}"]
    if scale != 1.0:
        params.append(f"SCALE={_fmt_float(scale)}")
    if use_clamp:
        params.append(f"CLAMP_LIM={_fmt_float(clamp_lim)}")

    args: List[str] = ["x: f32[M, H]"]
    stream_args = ["x"]
    bwd_args = ["x"]
    if use_gate_tensor:
        args.append("gate: f32[M, H]")
        stream_args.append("gate")
        bwd_args.append("gate")
    if use_residual:
        args.append("residual: f32[M, H]")
        stream_args.append("residual")
        bwd_args.append("residual")
    if norm_kind == "rmsnorm":
        args.append("gamma: f32[H]")
        stream_args.append("gamma")
        bwd_args.append("gamma")
    else:
        args.extend(["weight: f32[H]", "ln_bias: f32[H]"])
        stream_args.extend(["weight", "ln_bias"])
        bwd_args.extend(["weight", "ln_bias"])
    if use_post_bias:
        args.append("out_bias: f32[H]")
        stream_args.append("out_bias")
        bwd_args.append("out_bias")
    if use_runtime_alpha:
        args.append("alpha: f32")

    body: List[str] = [
        "  shared s_hidden: f32[H]",
        "  shared s_red: f32[32]",
        "",
    ]
    if use_residual:
        body.append("  let h_in = x + residual")
    else:
        body.append("  let h_in = x")
    body.append("  s_hidden = h_in")
    body.append("  sync()")

    if norm_kind == "rmsnorm":
        body.append("  let x_norm = rmsnorm(s_hidden, gamma, eps=EPS)")
    else:
        body.append("  let x_norm = layernorm(s_hidden, weight, ln_bias, eps=EPS)")

    gate_src = "gate" if use_gate_tensor else "x_norm"
    if use_clamp:
        body.append(f"  let g_safe = clamp({gate_src}, -CLAMP_LIM, CLAMP_LIM)")
        g_var = "g_safe"
    else:
        g_var = gate_src

    if gate_kind == "swiglu":
        body.append(f"  let act = swiglu({g_var}, x_norm)")
    elif gate_kind == "geglu":
        body.append(f"  let act = geglu({g_var}, x_norm)")
    elif use_gate_tensor:
        body.append(f"  let act = {gate_kind}({g_var}) * x_norm")
    else:
        body.append(f"  let act = {gate_kind}({g_var})")

    cur = "act"
    if scale != 1.0:
        body.append(f"  let scaled = SCALE * {cur}")
        cur = "scaled"
    if use_runtime_alpha:
        body.append(f"  let mod_v = {cur} * alpha")
        cur = "mod_v"

    if math_tail == "exp_damp":
        body.append(f"  let damp = 0.05 * exp(clamp({cur}, -2.0, 2.0))")
        body.append(f"  let y0 = {cur} + damp")
        cur = "y0"
    elif math_tail == "log_abs":
        body.append(f"  let y0 = {cur} + 0.1 * log(abs(x_norm) + 1.0)")
        cur = "y0"
    elif math_tail == "sqrt_abs":
        body.append(f"  let y0 = {cur} + 0.1 * sqrt(abs(x_norm) + 0.25)")
        cur = "y0"
    elif math_tail == "rsqrt_abs":
        body.append(f"  let y0 = {cur} + 0.1 * rsqrt(abs(x_norm) + 1.0)")
        cur = "y0"
    elif math_tail == "tanh_mix":
        body.append(f"  let y0 = {cur} + 0.15 * tanh(x_norm)")
        cur = "y0"

    if use_branchless_if:
        body.append(f"  let y_cond = {cur}")
        body.append("  if x_norm > 0.0 {")
        body.append("    y_cond += 0.05 * x_norm")
        body.append("  } else {")
        body.append("    y_cond -= 0.02 * x_norm")
        body.append("  }")
        cur = "y_cond"

    if use_post_bias:
        body.append(f"  let y = {cur} + out_bias")
    else:
        body.append(f"  let y = {cur}")

    body.extend([
        "",
        "  backward {",
        "    mode = exact_autograd",
        "    match_reduction = tree_fp32",
        "  }",
        "  return y",
    ])

    args_s = ",\n  ".join(args)
    vane_src = (
        f"kernel {kname}<{', '.join(params)}>(\n"
        f"  {args_s}\n"
        f") -> f32[M, H] {{\n"
        + "\n".join(body)
        + "\n}\n\n"
        f"schedule {pascal}Sched for {kname} {{\n"
        f"  pin(s_hidden, s_red) -> L0.SMEM\n"
        f"  stream({', '.join(stream_args)}) -> L1.VRAM -> L0.REG\n"
        f"  graph(decode) -> cuda_graph | metal_icb | musa_graph\n"
        f"  backward({', '.join(bwd_args)}) -> triton_fused(fp32_master)\n"
        f"}}\n\n"
        f"verify {pascal}Verify for {kname} {{\n"
        f"  no_data_race\n"
        f"  bounds_safe\n"
        f"  barrier_uniform\n"
        f"  zero_register_spill\n"
        f"  fp_error(fwd) <= 1e-3\n"
        f"  fp_error(bwd) <= 1e-3\n"
        f"}}\n"
    )

    prompt = (
        f"Write a custom 2D `[M, H]` fused GPU `.vane` kernel `{kname}` (`H={H}`, `BLOCK_SIZE={block_sz}`, `EPS={_fmt_float(eps)}`) "
        f"with its `schedule` and `verify` contract:\n"
        f"- Inputs: {', '.join(args)} -> output `f32[M, H]`.\n"
        f"- Stage hidden activations into `L0.SMEM` (`shared s_hidden: f32[H]`, `shared s_red: f32[32]`) with uniform `sync()`.\n"
        f"- Compute {'residual add `x + residual` followed by ' if use_residual else ''}`{norm_kind}`"
        f", then `{gate_kind}` gating"
        + (f" with `clamp(..., -{clamp_lim}, {clamp_lim})`" if use_clamp else "")
        + (f", compile-time scale `SCALE={_fmt_float(scale)}`" if scale != 1.0 else "")
        + (", runtime scalar `alpha: f32`" if use_runtime_alpha else "")
        + (f", post-math `{math_tail}`" if math_tail != "none" else "")
        + (", branchless conditional adjustment on `x_norm > 0.0`" if use_branchless_if else "")
        + (", and additive `out_bias: f32[H]`" if use_post_bias else "")
        + ".\n- Enable `backward { mode = exact_autograd; match_reduction = tree_fp32 }` and verify 0-spill, race-free, uniform-barrier execution."
    )
    return kname, "2d_norm_gate", prompt, vane_src


def _build_kernel_2d_softmax(rng: random.Random, idx: int) -> Tuple[str, str, str, str]:
    """2D [M, H] fused temperature-scaled softmax + pre-gate + optional reduction/bias."""
    H = rng.choice([64, 96, 128, 192, 256, 384, 512, 768, 1024])
    block_sz = rng.choice([64, 128, 256])
    inv_temp = rng.choice([0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
    scale = rng.choice([0.25, 0.5, 0.8, 1.0])
    pre_op = rng.choice(["silu", "gelu", "tanh", "sigmoid", "relu", "swiglu", "geglu"])
    use_runtime_temp = rng.random() < 0.45
    use_bias = rng.random() < 0.7
    use_row_reduce = rng.choice(["none", "mean", "max", "sum"])
    post_log = rng.random() < 0.3

    pref = rng.choice(_KERNEL_PREFIXES)
    kname = f"{pref}_softmax_{pre_op}_{idx % 199}"
    pascal = _pascal_from_snake(kname)

    params = [f"H={H}", f"BLOCK_SIZE={block_sz}", f"SCALE={_fmt_float(scale)}", f"INV_TEMP={_fmt_float(inv_temp)}"]
    args = ["x: f32[M, H]", "gate: f32[M, H]"]
    stream_args = ["x", "gate"]
    bwd_args = ["x", "gate"]
    if use_bias:
        args.append("bias: f32[H]")
        stream_args.append("bias")
        bwd_args.append("bias")
    if use_runtime_temp:
        args.append("temp_scale: f32")

    body = [
        "  shared s_logits: f32[H]",
        "  shared s_red: f32[32]",
        "",
    ]
    if pre_op in ("swiglu", "geglu"):
        body.append(f"  let gated = SCALE * {pre_op}(clamp(gate, -4.0, 4.0), x)")
    else:
        body.append(f"  let gated = SCALE * x * {pre_op}(gate)")
    if use_runtime_temp:
        body.append("  let logits = gated * INV_TEMP * temp_scale")
    else:
        body.append("  let logits = gated * INV_TEMP")
    body.extend([
        "  s_logits = logits",
        "  sync()",
        "  let probs = softmax(s_logits)",
    ])

    cur = "probs"
    if post_log:
        body.append("  let log_p = log(probs + 1e-6)")
        body.append("  let shaped = probs + 0.05 * log_p")
        cur = "shaped"
    if use_row_reduce != "none":
        body.append(f"  let row_stat = reduce({use_row_reduce}, x, axis=1)")
        body.append(f"  let mixed = {cur} + 0.02 * row_stat")
        cur = "mixed"
    if use_bias:
        body.append(f"  let y = {cur} + bias")
    else:
        body.append(f"  let y = {cur}")

    body.extend([
        "",
        "  backward {",
        "    mode = exact_autograd",
        "    match_reduction = tree_fp32",
        "  }",
        "  return y",
    ])

    vane_src = (
        f"kernel {kname}<{', '.join(params)}>(\n"
        f"  " + ",\n  ".join(args) + "\n"
        f") -> f32[M, H] {{\n"
        + "\n".join(body)
        + "\n}\n\n"
        f"schedule {pascal}Sched for {kname} {{\n"
        f"  pin(s_logits, s_red) -> L0.SMEM\n"
        f"  stream({', '.join(stream_args)}) -> L1.VRAM -> L0.REG\n"
        f"  graph(decode) -> cuda_graph | metal_icb | musa_graph\n"
        f"  backward({', '.join(bwd_args)}) -> triton_fused(fp32_master)\n"
        f"}}\n\n"
        f"verify {pascal}Verify for {kname} {{\n"
        f"  no_data_race\n"
        f"  bounds_safe\n"
        f"  barrier_uniform\n"
        f"  zero_register_spill\n"
        f"  fp_error(fwd) <= 1e-3\n"
        f"  fp_error(bwd) <= 1e-3\n"
        f"}}\n"
    )

    prompt = (
        f"Synthesize a Zero-TIM 2D `[M, H]` fused softmax kernel `{kname}` in Vane (`H={H}`, `BLOCK_SIZE={block_sz}`, "
        f"`SCALE={_fmt_float(scale)}`, `INV_TEMP={_fmt_float(inv_temp)}`). "
        f"Pre-gate `x: f32[M, H]` with `gate: f32[M, H]` using `{pre_op}`, scale logits by `INV_TEMP`"
        + (" and runtime scalar `temp_scale: f32`" if use_runtime_temp else "")
        + ", stage into `shared s_logits: f32[H]` with `sync()`, apply row-wise `softmax`"
        + (", blend stabilized `log(probs + 1e-6)`" if post_log else "")
        + (f", incorporate `reduce({use_row_reduce}, x, axis=1)`" if use_row_reduce != "none" else "")
        + (", and add learnable `bias: f32[H]`" if use_bias else "")
        + ". Include `exact_autograd` + `tree_fp32`, `schedule`, and `verify` blocks."
    )
    return kname, "2d_softmax_gate", prompt, vane_src


def _build_kernel_2d_multi_reduce(rng: random.Random, idx: int) -> Tuple[str, str, str, str]:
    """2D [M, H] multi-reduction statistical kernel using reduce(sum|max|mean) + manual rsqrt/norm + math."""
    H = rng.choice([64, 128, 192, 256, 384, 512, 768, 1024])
    block_sz = rng.choice([64, 128, 256])
    eps = rng.choice([1e-6, 1e-5])
    act_op = rng.choice(["silu", "gelu", "tanh", "sigmoid", "relu"])
    red_a = rng.choice(["mean", "sum", "max"])
    red_b = rng.choice([r for r in ("mean", "sum", "max") if r != red_a])
    use_residual = rng.random() < 0.6
    use_weight = rng.random() < 0.75
    use_bias = rng.random() < 0.65

    pref = rng.choice(_KERNEL_PREFIXES)
    kname = f"{pref}_stat_{red_a}_{red_b}_{idx % 199}"
    pascal = _pascal_from_snake(kname)

    args = ["x: f32[M, H]"]
    stream_args = ["x"]
    bwd_args = ["x"]
    if use_residual:
        args.append("residual: f32[M, H]")
        stream_args.append("residual")
        bwd_args.append("residual")
    if use_weight:
        args.append("gamma: f32[H]")
        stream_args.append("gamma")
        bwd_args.append("gamma")
    if use_bias:
        args.append("bias: f32[H]")
        stream_args.append("bias")
        bwd_args.append("bias")

    body = [
        "  shared s_buf: f32[H]",
        "  shared s_red: f32[32]",
        "",
        "  let h = x + residual" if use_residual else "  let h = x",
        "  let ms = reduce(mean, h * h, axis=1)",
        "  let inv_rms = rsqrt(ms + EPS)",
        "  let normed = h * inv_rms * gamma" if use_weight else "  let normed = h * inv_rms",
        "  s_buf = normed",
        "  sync()",
        f"  let stat_a = reduce({red_a}, s_buf, axis=1)",
        f"  let stat_b = reduce({red_b}, abs(h), axis=1)",
        f"  let centered = s_buf - 0.1 * stat_a",
        f"  let safe_pos = sqrt(abs(centered) + 0.25)",
        f"  let core = {act_op}(clamp(centered, -4.0, 4.0)) + 0.05 * log(safe_pos + 1.0) + 0.01 * stat_b",
        "  let y = core + bias" if use_bias else "  let y = core",
        "",
        "  backward {",
        "    mode = exact_autograd",
        "    match_reduction = tree_fp32",
        "  }",
        "  return y",
    ]

    vane_src = (
        f"kernel {kname}<H={H}, BLOCK_SIZE={block_sz}, EPS={_fmt_float(eps)}>(\n"
        f"  " + ",\n  ".join(args) + "\n"
        f") -> f32[M, H] {{\n"
        + "\n".join(body)
        + "\n}\n\n"
        f"schedule {pascal}Sched for {kname} {{\n"
        f"  pin(s_buf, s_red) -> L0.SMEM\n"
        f"  stream({', '.join(stream_args)}) -> L1.VRAM -> L0.REG\n"
        f"  graph(decode) -> cuda_graph | metal_icb | musa_graph\n"
        f"  backward({', '.join(bwd_args)}) -> triton_fused(fp32_master)\n"
        f"}}\n\n"
        f"verify {pascal}Verify for {kname} {{\n"
        f"  no_data_race\n"
        f"  bounds_safe\n"
        f"  barrier_uniform\n"
        f"  zero_register_spill\n"
        f"  fp_error(fwd) <= 1e-3\n"
        f"  fp_error(bwd) <= 1e-3\n"
        f"}}\n"
    )

    prompt = (
        f"Author a 2D `[M, H]` multi-reduction `.vane` kernel `{kname}` (`H={H}`, `BLOCK_SIZE={block_sz}`, `EPS={_fmt_float(eps)}`) "
        f"combining explicit `reduce(mean, h * h, axis=1)` + `rsqrt`, shared SMEM staging (`s_buf`, `s_red`, `sync()`), "
        f"secondary row reductions `reduce({red_a}, ..., axis=1)` and `reduce({red_b}, abs(h), axis=1)`, "
        f"`{act_op}(clamp(...))`, `sqrt`, and `log`"
        + (", with residual input `residual: f32[M, H]`" if use_residual else "")
        + (", learnable `gamma: f32[H]`" if use_weight else "")
        + (", and `bias: f32[H]`" if use_bias else "")
        + ". Include `schedule` and `verify` contracts."
    )
    return kname, "2d_multi_reduce", prompt, vane_src


def _build_kernel_2d_int4_tile(rng: random.Random, idx: int) -> Tuple[str, str, str, str]:
    """2D [M, H] -> [M, N] general SSA quantized INT4 dequant + dot + tile loop fused projection."""
    H = rng.choice([128, 192, 256, 384, 512, 768, 1024])
    valid_g = [g for g in (32, 64, 128) if H % g == 0]
    G = rng.choice(valid_g)
    N = rng.choice([64, 96, 128, 192, 256, 384, 512])
    block_sz = rng.choice([64, 128, 256])
    eps = rng.choice([1e-6, 1e-5])
    norm_kind = rng.choice(["rmsnorm", "layernorm"])
    dual_proj = rng.random() < 0.65

    if dual_proj:
        # Use geglu with rmsnorm OR swiglu/geglu with layernorm, and arg names wg_q/wu_q so it stays generic SSA/AD!
        act_kind = rng.choice(["geglu", "swiglu"])
        pref = rng.choice(["qproj", "tile", "fused", "sparse"])
        kname = f"{pref}_{norm_kind}_{act_kind}_int4_{idx % 199}"
    else:
        act_kind = rng.choice(["silu", "gelu", "relu", "tanh", "sigmoid"])
        pref = rng.choice(["qproj", "tile", "fused", "dense"])
        kname = f"{pref}_{norm_kind}_{act_kind}_int4_{idx % 199}"
    pascal = _pascal_from_snake(kname)

    args = ["x: f32[M, H]"]
    bwd_args = ["x"]
    if norm_kind == "rmsnorm":
        args.append("gamma: f32[H]")
        bwd_args.append("gamma")
    else:
        args.extend(["weight: f32[H]", "bias: f32[H]"])
        bwd_args.extend(["weight", "bias"])

    if dual_proj:
        args.extend([
            "wg_q: int4[N, H / 2]",
            "sg: f32[N, H / G]",
            "wu_q: int4[N, H / 2]",
            "su: f32[N, H / G]",
        ])
        stream_q = "wg_q, wu_q"
    else:
        args.extend([
            "w_q: int4[N, H / 2]",
            "sc: f32[N, H / G]",
        ])
        stream_q = "w_q"

    norm_line = (
        "  s_xn = rmsnorm(x, gamma, eps=EPS)"
        if norm_kind == "rmsnorm"
        else "  s_xn = layernorm(x, weight, bias, eps=EPS)"
    )

    body = [
        "  shared s_xn: f32[H]",
        "  shared s_red: f32[32]",
        "",
        norm_line,
        "  sync()",
        "  tile k in 0..H step G {",
    ]
    if dual_proj:
        body.extend([
            "    let wg = dequant(wg_q, sg, group=G, codec=int4)",
            "    let wu = dequant(wu_q, su, group=G, codec=int4)",
            "    let g_acc = dot(s_xn, wg)",
            "    let u_acc = dot(s_xn, wu)",
            f"    let y = {act_kind}(g_acc, u_acc)",
        ])
    else:
        body.extend([
            "    let wf = dequant(w_q, sc, group=G, codec=int4)",
            "    let proj = dot(s_xn, wf)",
            f"    let y = {act_kind}(proj)",
        ])
    body.extend([
        "  }",
        "",
        "  backward {",
        "    mode = frozen_base_qlora",
        "    match_reduction = tree_fp32",
        "  }",
        "  return y",
    ])

    vane_src = (
        f"kernel {kname}<H={H}, N={N}, G={G}, BLOCK_SIZE={block_sz}, EPS={_fmt_float(eps)}>(\n"
        f"  " + ",\n  ".join(args) + "\n"
        f") -> f32[M, N] {{\n"
        + "\n".join(body)
        + "\n}\n\n"
        f"schedule {pascal}Sched for {kname} {{\n"
        f"  pin(s_xn, s_red) -> L0.SMEM\n"
        f"  stream({stream_q}) -> L1.VRAM -> L0.REG\n"
        f"  graph(decode) -> cuda_graph | metal_icb | musa_graph\n"
        f"  backward({', '.join(bwd_args)}) -> triton_fused(fp32_master)\n"
        f"}}\n\n"
        f"verify {pascal}Verify for {kname} {{\n"
        f"  no_data_race\n"
        f"  bounds_safe\n"
        f"  barrier_uniform\n"
        f"  zero_register_spill\n"
        f"  fp_error(fwd) <= 1e-3\n"
        f"  fp_error(bwd) <= 1e-3\n"
        f"  quant_align(group_size={G})\n"
        f"}}\n"
    )

    proj_desc = f"dual gate/up INT4 `dequant` + `dot` + `{act_kind}`" if dual_proj else f"single INT4 `dequant` + `dot` + `{act_kind}`"
    prompt = (
        f"Implement a tiled quantized INT4 `.vane` kernel `{kname}` (`H={H}`, `N={N}`, `G={G}`, `BLOCK_SIZE={block_sz}`, `EPS={_fmt_float(eps)}`) "
        f"mapping `f32[M, H] -> f32[M, N]`. Normalize input with `{norm_kind}` into `shared s_xn: f32[H]`, synchronize with `sync()`, "
        f"then run a `tile k in 0..H step G` loop performing {proj_desc} (`codec=int4`, `group=G`). "
        f"Use `frozen_base_qlora` + `tree_fp32`, pin SMEM buffers, stream INT4 weights `L1.VRAM -> L0.REG`, and verify `quant_align(group_size={G})`."
    )
    return kname, "2d_int4_tile_dot", prompt, vane_src


def _build_kernel_1d_elem(rng: random.Random, idx: int) -> Tuple[str, str, str, str]:
    """1D [N] elementwise fused kernel with rich math, activations, clamps, conditionals, and scalar params."""
    block_sz = rng.choice([64, 128, 256])
    scale = rng.choice([0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
    clamp_hi = rng.choice([2.5, 3.0, 4.0, 5.0])
    primary = rng.choice(["swiglu", "geglu", "silu", "gelu", "relu", "tanh", "sigmoid"])
    secondary = rng.choice(["exp_clamp", "log_abs", "sqrt_pos", "rsqrt_pos", "pow_pos", "minmax_blend"])
    use_cond = rng.choice(["none", "ternary", "if_else"])
    use_bias = rng.random() < 0.65
    use_runtime_scalar = rng.random() < 0.55

    pref = rng.choice(["vec1d", "elem1d", "fused1d", "fast1d"])
    kname = f"{pref}_{primary}_{secondary}_{idx % 199}"
    pascal = _pascal_from_snake(kname)

    params = [f"BLOCK_SIZE={block_sz}", f"SCALE={_fmt_float(scale)}", f"CLAMP_HI={_fmt_float(clamp_hi)}"]
    args = ["x: f32[N]", "gate: f32[N]"]
    stream_args = ["x", "gate"]
    bwd_args = ["x", "gate"]
    if use_bias:
        args.append("bias: f32[N]")
        stream_args.append("bias")
        bwd_args.append("bias")
    if use_runtime_scalar:
        args.append("alpha: f32")

    body: List[str] = ["  let pos = abs(x) + 0.5"]
    if primary in ("swiglu", "geglu"):
        body.append(f"  let main_act = {primary}(clamp(gate, -CLAMP_HI, CLAMP_HI), x)")
    else:
        body.append(f"  let main_act = {primary}(clamp(x, -CLAMP_HI, CLAMP_HI)) * sigmoid(gate)")

    if secondary == "exp_clamp":
        body.append("  let aux = 0.1 * exp(clamp(gate, -2.0, 2.0))")
    elif secondary == "log_abs":
        body.append("  let aux = 0.15 * log(pos + 0.5)")
    elif secondary == "sqrt_pos":
        body.append("  let aux = 0.2 * sqrt(pos)")
    elif secondary == "rsqrt_pos":
        body.append("  let aux = 0.2 * rsqrt(pos)")
    elif secondary == "pow_pos":
        body.append("  let aux = 0.15 * pow(pos, 1.5)")
    else:
        body.append("  let aux = 0.1 * max(x, gate) - 0.05 * min(x, gate)")

    scale_expr = "SCALE * alpha" if use_runtime_scalar else "SCALE"
    if use_cond == "ternary":
        body.append(f"  let blended = (x > 0.0) ? ({scale_expr} * main_act + aux) : ({scale_expr} * main_act - 0.5 * aux)")
    elif use_cond == "if_else":
        body.append(f"  let blended = {scale_expr} * main_act")
        body.append("  if gate > 0.0 {")
        body.append("    blended += aux")
        body.append("  } else {")
        body.append("    blended -= 0.5 * aux")
        body.append("  }")
    else:
        body.append(f"  let blended = {scale_expr} * main_act + aux")

    body.append("  let y = blended + bias" if use_bias else "  let y = blended")
    body.extend([
        "",
        "  backward {",
        "    mode = exact_autograd",
        "    match_reduction = tree_fp32",
        "  }",
        "  return y",
    ])

    vane_src = (
        f"kernel {kname}<{', '.join(params)}>(\n"
        f"  " + ",\n  ".join(args) + "\n"
        f") -> f32[N] {{\n"
        + "\n".join(body)
        + "\n}\n\n"
        f"schedule {pascal}Sched for {kname} {{\n"
        f"  stream({', '.join(stream_args)}) -> L1.VRAM -> L0.REG\n"
        f"  graph(decode) -> cuda_graph | metal_icb | musa_graph\n"
        f"  backward({', '.join(bwd_args)}) -> triton_fused(fp32_master)\n"
        f"}}\n\n"
        f"verify {pascal}Verify for {kname} {{\n"
        f"  no_data_race\n"
        f"  bounds_safe\n"
        f"  barrier_uniform\n"
        f"  zero_register_spill\n"
        f"  fp_error(fwd) <= 1e-3\n"
        f"  fp_error(bwd) <= 1e-3\n"
        f"}}\n"
    )

    prompt = (
        f"Write a 1D `[N]` elementwise fused `.vane` kernel `{kname}` (`BLOCK_SIZE={block_sz}`, `SCALE={_fmt_float(scale)}`, `CLAMP_HI={_fmt_float(clamp_hi)}`) "
        f"taking {', '.join(args)} and returning `f32[N]`. Combine `{primary}` on clamped inputs with `{secondary}` (`abs(x) + 0.5` safe domain)"
        + (f", branchless `{use_cond}` gating" if use_cond != "none" else "")
        + (", and additive `bias: f32[N]`" if use_bias else "")
        + ". Emit full `exact_autograd`, `schedule`, and `verify` blocks."
    )
    return kname, "1d_elementwise", prompt, vane_src


def _build_kernel_1d_reduce(rng: random.Random, idx: int) -> Tuple[str, str, str, str]:
    """1D [N] vector normalization / softmax / reduction fused kernel."""
    block_sz = rng.choice([64, 128, 256])
    eps = rng.choice([1e-6, 1e-5])
    norm_kind = rng.choice(["rmsnorm", "layernorm"])
    red_kind = rng.choice(["mean", "max", "sum"])
    act_kind = rng.choice(["silu", "gelu", "tanh", "sigmoid", "relu"])
    use_softmax = rng.random() < 0.65
    use_if = rng.random() < 0.5

    pref = rng.choice(["vec1d", "row1d", "norm1d", "red1d"])
    kname = f"{pref}_{norm_kind}_{red_kind}_{idx % 199}"
    pascal = _pascal_from_snake(kname)

    args = ["x: f32[N]", "w: f32[N]"]
    stream_args = ["x", "w"]
    bwd_args = ["x", "w"]
    if norm_kind == "layernorm":
        args.append("b: f32[N]")
        stream_args.append("b")
        bwd_args.append("b")
    args.append("alpha: f32")

    body: List[str] = []
    if norm_kind == "rmsnorm":
        body.append("  let xn = rmsnorm(x, w, eps=EPS)")
    else:
        body.append("  let xn = layernorm(x, w, b, eps=EPS)")

    if use_softmax:
        body.append("  let p = softmax(xn * alpha)")
        body.append(f"  let stat = reduce({red_kind}, xn, axis=0)")
        body.append(f"  let acc = p + 0.1 * {act_kind}(xn - 0.05 * stat)")
    else:
        body.append(f"  let stat = reduce({red_kind}, xn, axis=0)")
        body.append(f"  let acc = {act_kind}(xn * alpha) + 0.1 * rsqrt(abs(xn - stat) + 1.0)")

    if use_if:
        body.append("  if x > 0.0 {")
        body.append("    acc += 0.15 * xn")
        body.append("  } else {")
        body.append("    acc -= 0.05 * xn")
        body.append("  }")

    body.extend([
        "",
        "  backward {",
        "    mode = exact_autograd",
        "    match_reduction = tree_fp32",
        "  }",
        "  return acc",
    ])

    vane_src = (
        f"kernel {kname}<BLOCK_SIZE={block_sz}, EPS={_fmt_float(eps)}>(\n"
        f"  " + ",\n  ".join(args) + "\n"
        f") -> f32[N] {{\n"
        + "\n".join(body)
        + "\n}\n\n"
        f"schedule {pascal}Sched for {kname} {{\n"
        f"  stream({', '.join(stream_args)}) -> L1.VRAM -> L0.REG\n"
        f"  graph(decode) -> cuda_graph | metal_icb | musa_graph\n"
        f"  backward({', '.join(bwd_args)}) -> triton_fused(fp32_master)\n"
        f"}}\n\n"
        f"verify {pascal}Verify for {kname} {{\n"
        f"  no_data_race\n"
        f"  bounds_safe\n"
        f"  barrier_uniform\n"
        f"  zero_register_spill\n"
        f"  fp_error(fwd) <= 1e-3\n"
        f"  fp_error(bwd) <= 1e-3\n"
        f"}}\n"
    )

    prompt = (
        f"Design a 1D `[N]` vector reduction `.vane` kernel `{kname}` (`BLOCK_SIZE={block_sz}`, `EPS={_fmt_float(eps)}`) "
        f"with inputs {', '.join(args)} -> `f32[N]`. Apply `{norm_kind}`"
        + (", temperature-scaled `softmax(xn * alpha)`" if use_softmax else ", `alpha`-scaled activation")
        + f", `reduce({red_kind}, xn, axis=0)`, and `{act_kind}`"
        + (", plus branchless `if x > 0.0` refinement" if use_if else "")
        + ". Include `exact_autograd` + `tree_fp32`, `schedule`, and `verify` blocks."
    )
    return kname, "1d_reduction", prompt, vane_src


def _build_kernel_flagship_variant(
    rng: random.Random,
    idx: int,
    forced_family: Optional[str] = None,
) -> Tuple[str, str, str, str]:
    """Hyperparameterized variations of the 3 Vane flagship kernel families."""
    fam = forced_family or rng.choice(["rmsnorm_swiglu_int4", "kvbits_cyclic_attn", "kda_gated_delta"])

    if fam == "rmsnorm_swiglu_int4":
        H = rng.choice([128, 192, 256, 384, 512, 768, 1024, 1536, 2048])
        N = rng.choice([64, 96, 128, 192, 256, 384, 512, 1024])
        valid_g = [g for g in (32, 64, 128) if H % g == 0]
        G = rng.choice(valid_g)
        block_n = rng.choice([64, 128, 256])
        eps = rng.choice([1e-6, 1e-5])
        fp_tol = rng.choice([1e-3, 2e-3])
        kname = f"rmsnorm_swiglu_int4_h{H}_n{N}_g{G}_{idx % 89}"
        pascal = _pascal_from_snake(kname)

        vane_src = (
            f"kernel {kname}<H={H}, N={N}, G={G}, BLOCK_N={block_n}, EPS={_fmt_float(eps)}>(\n"
            f"  x: f32[M, H],\n"
            f"  gamma: f32[H],\n"
            f"  w_gate_q: int4[N, H / 2],\n"
            f"  s_gate: f32[N, H / G],\n"
            f"  w_up_q: int4[N, H / 2],\n"
            f"  s_up: f32[N, H / G]\n"
            f") -> f32[M, N] {{\n"
            f"  shared s_xnorm: f32[H]\n"
            f"  shared s_red: f32[32]\n"
            f"\n"
            f"  let inv_rms = rsqrt(reduce(sum, x * x, axis=1) / H + EPS)\n"
            f"  sync()\n"
            f"  s_xnorm = rmsnorm(x, gamma, eps=EPS)\n"
            f"  sync()\n"
            f"\n"
            f"  tile k in 0..H step G {{\n"
            f"    let wg = dequant(w_gate_q, s_gate, group=G, codec=int4)\n"
            f"    let wu = dequant(w_up_q, s_up, group=G, codec=int4)\n"
            f"    let g_acc = dot(s_xnorm, wg)\n"
            f"    let u_acc = dot(s_xnorm, wu)\n"
            f"    let y = swiglu(g_acc, u_acc)\n"
            f"  }}\n"
            f"\n"
            f"  backward {{\n"
            f"    mode = frozen_base_qlora\n"
            f"    match_reduction = tree_fp32\n"
            f"  }}\n"
            f"  return y\n"
            f"}}\n\n"
            f"schedule {pascal}Sched for {kname} {{\n"
            f"  pin(s_xnorm, s_red) -> L0.SMEM\n"
            f"  stream(w_gate_q, w_up_q) -> L1.VRAM -> L0.REG\n"
            f"  graph(decode) -> cuda_graph | metal_icb | musa_graph\n"
            f"  backward(x, gamma) -> triton_fused(fp32_master)\n"
            f"}}\n\n"
            f"verify {pascal}Verify for {kname} {{\n"
            f"  no_data_race\n"
            f"  bounds_safe\n"
            f"  barrier_uniform\n"
            f"  zero_register_spill\n"
            f"  fp_error(fwd) <= {_fmt_float(fp_tol)}\n"
            f"  fp_error(bwd) <= {_fmt_float(fp_tol)}\n"
            f"  quant_align(group_size={G})\n"
            f"}}\n"
        )
        prompt = (
            f"Generate a Vane flagship `rmsnorm_swiglu_int4` fused kernel `{kname}` with `H={H}`, `N={N}`, "
            f"group size `G={G}`, `BLOCK_N={block_n}`, and `EPS={_fmt_float(eps)}`. Stage normalized activations in "
            f"`L0.SMEM`, stream packed INT4 gate/up matrices `L1.VRAM -> L0.REG`, enable `frozen_base_qlora` backward, "
            f"and enforce `quant_align(group_size={G})` and `fp_error <= {_fmt_float(fp_tol)}`."
        )
        return kname, "flagship_rmsnorm_swiglu_int4", prompt, vane_src

    if fam == "kvbits_cyclic_attn":
        R = rng.choice([1024, 2048, 3072, 4096, 6144, 8192])
        G_SLICE = rng.choice([g for g in (64, 128, 256, 512) if g < R // 2])
        valid_b = [b for b in (256, 384, 512, 640, 768, 1024, 1280, 1536, 2048) if G_SLICE + b <= R and 8 * (G_SLICE + b) <= 65536]
        B_SLICE = rng.choice(valid_b)
        D = rng.choice([64, 128])
        D_V = rng.choice([64, 128])
        block_sz = rng.choice([64, 128, 256])
        fp_tol = rng.choice([1e-3, 2e-3])
        kname = f"kvbits_cyclic_attn_r{R}_g{G_SLICE}_b{B_SLICE}_{idx % 89}"
        pascal = _pascal_from_snake(kname)

        vane_src = (
            f"kernel {kname}<R={R}, G_SLICE={G_SLICE}, B_SLICE={B_SLICE}, D={D}, D_V={D_V}, BLOCK_SIZE={block_sz}>(\n"
            f"  q_tilde: f32[B, Hq, G_SLICE + B_SLICE],\n"
            f"  q_raw: f32[B, Hq, D],\n"
            f"  mu: f32[Hq, D],\n"
            f"  c_bias: f32[Hq],\n"
            f"  z_packed: kvbits_int4[T, R / 2],\n"
            f"  z_scale: f32[T],\n"
            f"  w_v: f32[G_SLICE + B_SLICE, D_V],\n"
            f"  inv_freq: f32[D / 2]\n"
            f") -> f32[B, Hq, D_V] {{\n"
            f"  shared s_q_tilde: f32[G_SLICE + B_SLICE]\n"
            f"  shared s_z_bar: f32[G_SLICE + B_SLICE]\n"
            f"\n"
            f"  sync()\n"
            f"  tile t in 0..T step 1 {{\n"
            f"    let z_t = cyclic_slice(z_packed, g=G_SLICE, b=B_SLICE, r=R)\n"
            f"    let code_dot = dot(z_t, s_q_tilde)\n"
            f"    let rope_dot = rope_mean_dot(q_raw, mu, inv_freq)\n"
            f"    let p_t = softmax(code_dot + c_bias + rope_dot)\n"
            f"    sync()\n"
            f"    s_z_bar += p_t * z_t\n"
            f"    sync()\n"
            f"  }}\n"
            f"  let out = matmul(s_z_bar, w_v)\n"
            f"\n"
            f"  backward {{\n"
            f"    mode = exact_autograd\n"
            f"    match_reduction = tree_fp32\n"
            f"  }}\n"
            f"  return out\n"
            f"}}\n\n"
            f"schedule {pascal}Sched for {kname} {{\n"
            f"  pin(s_q_tilde, s_z_bar) -> L0.SMEM\n"
            f"  stream(z_packed) -> L1.VRAM -> L0.REG\n"
            f"  graph(decode) -> cuda_graph | metal_icb | musa_graph\n"
            f"  backward(q_tilde, q_raw, mu, w_v) -> triton_fused(fp32_master)\n"
            f"}}\n\n"
            f"verify {pascal}Verify for {kname} {{\n"
            f"  no_data_race\n"
            f"  bounds_safe\n"
            f"  barrier_uniform\n"
            f"  zero_register_spill\n"
            f"  fp_error(fwd) <= {_fmt_float(fp_tol)}\n"
            f"  fp_error(bwd) <= {_fmt_float(fp_tol)}\n"
            f"  quant_align(group_size=64)\n"
            f"}}\n"
        )
        prompt = (
            f"Write a Vane `kvbits_cyclic_attn` direct code-space attention kernel `{kname}` with shared INT4 code dim `R={R}`, "
            f"global slice `G_SLICE={G_SLICE}`, ring slice `B_SLICE={B_SLICE}`, head dims `D={D}`, `D_V={D_V}`, and `BLOCK_SIZE={block_sz}`. "
            f"Pin `s_q_tilde` and `s_z_bar` in `L0.SMEM`, stream `z_packed` from `L1.VRAM -> L0.REG`, fold RoPE key-mean dots analytically, "
            f"and verify 0-spill, uniform barriers, `quant_align(group_size=64)`, and `fp_error <= {_fmt_float(fp_tol)}`."
        )
        return kname, "flagship_kvbits_cyclic_attn", prompt, vane_src

    # Flagship 3: kda_gated_delta
    D_K = rng.choice([16, 24, 32, 48, 64, 96, 128])
    valid_dv = [dv for dv in (16, 24, 32, 48, 64, 96, 128) if 4 * (D_K * dv + D_K) <= 81920]
    D_V = rng.choice(valid_dv)
    chunk_sz = rng.choice([8, 16, 32, 64])
    block_sz = rng.choice([32, 64, 128])
    fp_tol = rng.choice([1e-3, 2e-3])
    kname = f"kda_gated_delta_dk{D_K}_dv{D_V}_c{chunk_sz}_{idx % 89}"
    pascal = _pascal_from_snake(kname)

    vane_src = (
        f"kernel {kname}<D_K={D_K}, D_V={D_V}, CHUNK_SIZE={chunk_sz}, BLOCK_SIZE={block_sz}>(\n"
        f"  q: f32[B, H, T, D_K],\n"
        f"  k: f32[B, H, T, D_K],\n"
        f"  v: f32[B, H, T, D_V],\n"
        f"  g: f32[B, H, T, D_K],\n"
        f"  beta: f32[B, H, T],\n"
        f"  s0: f32[B, H, D_K, D_V]\n"
        f") -> f32[B, H, T, D_V] {{\n"
        f"  shared s_state: f32[D_K, D_V]\n"
        f"  shared s_vec: f32[D_K]\n"
        f"\n"
        f"  s_state = s0\n"
        f"  sync()\n"
        f"\n"
        f"  tile c in 0..T step CHUNK_SIZE {{\n"
        f"    let alpha = exp(g)\n"
        f"    let out = scan(delta_rule, s_state, q, k, v, alpha, beta)\n"
        f"    sync()\n"
        f"  }}\n"
        f"\n"
        f"  backward {{\n"
        f"    mode = exact_autograd\n"
        f"    match_reduction = tree_fp32\n"
        f"  }}\n"
        f"  return out\n"
        f"}}\n\n"
        f"schedule {pascal}Sched for {kname} {{\n"
        f"  pin(s_state, s_vec) -> L0.SMEM\n"
        f"  stream(q, k, v, g) -> L1.VRAM -> L0.REG\n"
        f"  graph(decode) -> cuda_graph | metal_icb | musa_graph\n"
        f"  backward(q, k, v, g, beta, s0) -> triton_fused(fp32_master)\n"
        f"}}\n\n"
        f"verify {pascal}Verify for {kname} {{\n"
        f"  no_data_race\n"
        f"  bounds_safe\n"
        f"  barrier_uniform\n"
        f"  zero_register_spill\n"
        f"  fp_error(fwd) <= {_fmt_float(fp_tol)}\n"
        f"  fp_error(bwd) <= {_fmt_float(fp_tol)}\n"
        f"}}\n"
    )
    prompt = (
        f"Implement a chunked KDA channel-wise gated delta-rule recurrence kernel `{kname}` in Vane "
        f"with `D_K={D_K}`, `D_V={D_V}`, `CHUNK_SIZE={chunk_sz}`, and `BLOCK_SIZE={block_sz}`. "
        f"Keep the recurrent state matrix `s_state: f32[D_K, D_V]` pinned in `L0.SMEM`, stream `q, k, v, g` into registers, "
        f"configure `exact_autograd` + `tree_fp32`, and verify 0-spill, race-free, uniform-barrier execution within `fp_error <= {_fmt_float(fp_tol)}`."
    )
    return kname, "flagship_kda_gated_delta", prompt, vane_src


# Weighted 15-slot deterministic cycle: 12/15 (80%) general SSA/AD kernels across all 6 archetypes,
# 3/15 (20%) flagship variations cycling all 3 flagship families cleanly even in small batches.
_KERNEL_ARCHETYPE_CYCLE: Tuple[str, ...] = (
    "2d_norm_gate",
    "2d_softmax_gate",
    "2d_multi_reduce",
    "2d_int4_tile_dot",
    "1d_elementwise",
    "1d_reduction",
    "flagship_rmsnorm_swiglu_int4",
    "2d_norm_gate",
    "2d_multi_reduce",
    "2d_softmax_gate",
    "flagship_kvbits_cyclic_attn",
    "2d_int4_tile_dot",
    "1d_elementwise",
    "2d_norm_gate",
    "flagship_kda_gated_delta",
)


def _generate_kernel_synthesis(rng: random.Random, idx: int) -> Optional[_GeneratedCandidate]:
    slot = _KERNEL_ARCHETYPE_CYCLE[(idx - 1) % len(_KERNEL_ARCHETYPE_CYCLE)]
    if slot == "2d_norm_gate":
        kname, archetype, prompt, vane_source = _build_kernel_2d_norm_gate(rng, idx)
    elif slot == "2d_softmax_gate":
        kname, archetype, prompt, vane_source = _build_kernel_2d_softmax(rng, idx)
    elif slot == "2d_multi_reduce":
        kname, archetype, prompt, vane_source = _build_kernel_2d_multi_reduce(rng, idx)
    elif slot == "2d_int4_tile_dot":
        kname, archetype, prompt, vane_source = _build_kernel_2d_int4_tile(rng, idx)
    elif slot == "1d_elementwise":
        kname, archetype, prompt, vane_source = _build_kernel_1d_elem(rng, idx)
    elif slot == "1d_reduction":
        kname, archetype, prompt, vane_source = _build_kernel_1d_reduce(rng, idx)
    elif slot == "flagship_rmsnorm_swiglu_int4":
        kname, archetype, prompt, vane_source = _build_kernel_flagship_variant(rng, idx, forced_family="rmsnorm_swiglu_int4")
    elif slot == "flagship_kvbits_cyclic_attn":
        kname, archetype, prompt, vane_source = _build_kernel_flagship_variant(rng, idx, forced_family="kvbits_cyclic_attn")
    else:
        kname, archetype, prompt, vane_source = _build_kernel_flagship_variant(rng, idx, forced_family="kda_gated_delta")

    verified = _verify_kernel_program_static(vane_source)
    if verified is None:
        return None
    _mod, kern_ir, sched_ir, vc_ir, cuda_src, canonical, static_audit, ssa_ad_ok, info = verified

    ssa_note = (
        f"SSA IR ({info['ssa_ops']} fwd ops, {info['bwd_ops']} reverse-mode AD ops; differentiable inputs: {', '.join(info['diff_inputs'])})"
        if ssa_ad_ok
        else f"Specialized Zero-TIM flagship emitter (`{kern_ir.kernel_kind}`)"
    )
    response = (
        f"```vane\n{vane_source.rstrip()}\n```\n\n"
        f"**Zero-TIM & Formal Verification Metadata:**\n"
        f"- Kernel: `{kname}` (`{kern_ir.kernel_kind}` / `{archetype}`)\n"
        f"- Lowering & Autograd: {ssa_note}\n"
        f"- Emitted targets: CUDA ({info['cuda_loc']} LOC), Triton+Autograd ({info['triton_loc']} LOC), "
        f"MUSA ({info['musa_loc']} LOC), Metal ({info['metal_loc']} LOC), CPU AVX2/FMA ({info['cpu_avx_loc']} LOC)\n"
        f"- Safety & Proofs: static PTX/barrier audit PASS, Lean 4 / Lachesis module ({info['lean_loc']} LOC, {info['lean_theorems']} theorems, zero `sorry`)"
    )

    verification: Dict[str, Optional[bool]] = {
        "vanec_check": True,
        "roundtrip_fmt": True,
        "ese_cpp_emitted": None,
        "ese_cpp_gpp_checked": None,
        "ssa_ad_verified": True if ssa_ad_ok else None,
        "cuda_triton_emitted": True,
        "multi_target_emitted": True,
        "static_ptx_audit": True,
        "nvcc_ptx_zero_spill": None,
        "lean4_zero_sorry": True,
        "lean4_machine_checked": None,
    }
    metadata: Dict[str, Any] = {
        "kernel_name": kname,
        "kernel_kind": kern_ir.kernel_kind,
        "archetype": archetype,
        "backward_mode": kern_ir.backward_mode,
        "match_reduction": kern_ir.match_reduction,
        **info,
        "canonical_sha256": _sha256_text(canonical),
    }

    return _GeneratedCandidate(
        task="kernel_synthesis",
        prompt=prompt,
        response=response,
        vane_source=vane_source,
        canonical_sha256=_sha256_text(canonical),
        raw_sha256=_sha256_text(vane_source),
        verification=verification,
        metadata=metadata,
        kernel_ir=kern_ir,
        sched_ir=sched_ir,
        verify_ir=vc_ir,
        cuda_source=cuda_src,
        static_audit=static_audit,
        strat_key=f"kern:{archetype}",
    )


# ============================================================================
# Task 3: Schedule Optimization (~15%)
# ============================================================================

def _generate_schedule_optimization(rng: random.Random, idx: int) -> Optional[_GeneratedCandidate]:
    # Pick a tight consumer/workstation hardware budget first, then build a matching arch
    target_rig = rng.choice([
        _HardwareRig("opt_8gb_16ram", "Tight8GB", "8 GiB VRAM GPU + 16 GiB pinned RAM + 128 GiB NVMe", 8, 16, 128, "cuda_graph | metal_icb | musa_graph"),
        _HardwareRig("opt_8gb_32ram", "Consumer8GB", "8 GiB VRAM GPU + 32 GiB RAM + 128 GiB NVMe", 8, 32, 128, "cuda_graph | metal_icb | musa_graph"),
        _HardwareRig("opt_12gb_32ram", "Tight12GB", "12 GiB VRAM GPU + 32 GiB RAM + 192 GiB NVMe", 12, 32, 192, "cuda_graph | metal_icb | musa_graph"),
        _HardwareRig("opt_16gb_32ram", "Consumer16GB", "16 GiB VRAM GPU + 32 GiB RAM + 256 GiB NVMe", 16, 32, 256, "cuda_graph | metal_icb | musa_graph"),
        _HardwareRig("opt_24gb_64ram", "Prosumer24GB", "24 GiB VRAM GPU + 64 GiB RAM + 256 GiB NVMe", 24, 64, 256, "cuda_graph | metal_icb | musa_graph"),
        _HardwareRig("opt_26gb_64ram", "DualGPU26GB", "26 GiB dual-GPU VRAM + 64 GiB RAM + 512 GiB NVMe", 26, 64, 512, "cuda_graph | metal_icb | musa_graph"),
        _HardwareRig("opt_64gb_128ram", "Workstation64GB", "64 GiB VRAM workstation + 128 GiB RAM + 1 TiB NVMe", 64, 128, 1024, "cuda_graph | metal_icb | musa_graph"),
    ])
    spec = _sample_arch_spec(rng, idx + 5000, target_rig=target_rig)
    arch_src = _render_arch_block(spec)

    policy = rng.choice(["slru", "lfu_lru", "lru"])
    prefetch_lead = rng.choice([1, 2])
    cpu_split_toks = rng.choice([8, 16, 32, None])

    # Evaluate unstreamed vs 3-tier streamed analytical memory
    try:
        mod_unstreamed = lower_to_ir(parse_source(arch_src))
        est_unstreamed = estimate_arch_memory(mod_unstreamed.archs[spec.name], None)
    except Exception:
        return None

    prov_sched = _render_schedule_and_verify(
        spec,
        _HARDWARE_RIGS[-1],
        policy=policy,
        stream_mode="three_tier",
        prefetch_lead=prefetch_lead,
        cpu_split_toks=cpu_split_toks,
        kv_ceil_lit="1048576B",
    )
    try:
        mod_s = lower_to_ir(parse_source(arch_src + "\n\n" + prov_sched))
        est_3tier = estimate_arch_memory(mod_s.archs[spec.name], mod_s.schedule_for(spec.name))
    except Exception:
        return None

    # Ensure the target rig actually fits the streamed model (if not, tighten rig selection cleanly)
    if (
        est_3tier.total_vram_required > target_rig.vram_bytes
        or est_3tier.l2_ram_bytes > target_rig.ram_bytes
        or est_3tier.l3_nvme_bytes > target_rig.nvme_bytes
    ):
        v_lit, v_bytes = _format_gib_literal(est_3tier.total_vram_required, min_gib=8)
        r_lit, r_bytes = _format_gib_literal(est_3tier.l2_ram_bytes, min_gib=16)
        n_lit, n_bytes = _format_gib_literal(est_3tier.l3_nvme_bytes, min_gib=64)
        if v_bytes > 64 * (1024 ** 3):
            return None
        target_rig = _HardwareRig(
            key=f"opt_{v_lit}_{r_lit}",
            schedule_suffix=f"Opt{v_lit}",
            description=f"{v_lit} VRAM + {r_lit} pinned RAM + {n_lit} NVMe storage",
            vram_gib=v_bytes // (1024 ** 3),
            ram_gib=r_bytes // (1024 ** 3),
            nvme_gib=n_bytes // (1024 ** 3),
            graph_backends="cuda_graph | metal_icb | musa_graph",
        )

    stream_mode = "two_tier" if (est_3tier.expert_total_bytes <= target_rig.ram_bytes and rng.random() < 0.25) else "three_tier"
    kv_ceil_lit, _ = _format_kv_ceil_literal(est_3tier.kv_bytes_per_token)
    sched_verify_src = _render_schedule_and_verify(
        spec,
        target_rig,
        policy=policy,
        stream_mode=stream_mode,
        prefetch_lead=prefetch_lead,
        cpu_split_toks=cpu_split_toks,
        kv_ceil_lit=kv_ceil_lit,
        sched_name=f"Optimized{target_rig.schedule_suffix}For{spec.name}",
        verify_name=f"Verified{target_rig.schedule_suffix}For{spec.name}",
    )
    vane_source = f"{arch_src}\n\n{sched_verify_src}\n"

    verified = _verify_arch_program(vane_source)
    if verified is None:
        return None
    _mod, arch_ir, sched_ir, vc_ir, est, ese_cpp, canonical = verified

    budget_str = (
        f"`L1.VRAM <= {target_rig.vram_lit}`, `L2.PINNED_RAM <= {target_rig.ram_lit}`, `L3.NVME_DIRECT <= {target_rig.nvme_lit}`"
        if stream_mode == "three_tier"
        else f"`L1.VRAM <= {target_rig.vram_lit}`, `L2.PINNED_RAM <= {target_rig.ram_lit}`"
    )
    chain_str = "L3.NVME_DIRECT -> L2.PINNED_RAM -> L1.VRAM" if stream_mode == "three_tier" else "L2.PINNED_RAM -> L1.VRAM"
    prompt = (
        f"Given the following existing `.vane` architecture declaration, synthesize an optimized 5-tier ESE `schedule` "
        f"and `verify` contract that satisfies strict hardware memory budgets ({budget_str}, KV ceiling `<= {kv_ceil_lit}`) "
        f"and tier lattice ordering (`{chain_str}`).\n"
        f"Note that keeping all experts resident in VRAM would require {format_bytes(est_unstreamed.total_vram_required)}, "
        f"so configure `{policy}` expert cache streaming with async `prefetch(layer + 1, lead={prefetch_lead})`"
        + (f" and `cpu_split(tokens < {cpu_split_toks}) -> L2.PINNED_RAM`" if cpu_split_toks else "")
        + ". Return the complete verifiable `.vane` program.\n\n"
        f"```vane\n{arch_src}\n```"
    )

    response = (
        f"```vane\n{vane_source.rstrip()}\n```\n\n"
        f"**Schedule Optimization Summary:**\n"
        f"- Unstreamed VRAM requirement: {format_bytes(est_unstreamed.total_vram_required)} -> Streamed L1.VRAM: {format_bytes(est.total_vram_required)} (budget: {target_rig.vram_lit})\n"
        f"- {est.summary()}\n"
        f"- Tier ordering (`{'L3.NVME_DIRECT -> L2.PINNED_RAM -> L1.VRAM' if stream_mode == 'three_tier' else 'L2.PINNED_RAM -> L1.VRAM'}`), policy `{policy}`, and `quant_align` verified cleanly."
    )

    verification: Dict[str, Optional[bool]] = {
        "vanec_check": True,
        "roundtrip_fmt": True,
        "ese_cpp_emitted": True,
        "ese_cpp_gpp_checked": None,
        "ssa_ad_verified": None,
        "cuda_triton_emitted": None,
        "multi_target_emitted": None,
        "static_ptx_audit": None,
        "nvcc_ptx_zero_spill": None,
        "lean4_zero_sorry": None,
        "lean4_machine_checked": None,
    }
    metadata: Dict[str, Any] = {
        "arch_name": spec.name,
        "topology": spec.topology,
        "rig": target_rig.key,
        "stream_mode": stream_mode,
        "policy": policy,
        "unstreamed_vram_bytes": est_unstreamed.total_vram_required,
        "streamed_vram_bytes": est.total_vram_required,
        "vram_budget_gib": target_rig.vram_gib,
        "ram_budget_gib": target_rig.ram_gib,
        "kv_bytes_per_token": est.kv_bytes_per_token,
        "canonical_sha256": _sha256_text(canonical),
    }

    return _GeneratedCandidate(
        task="schedule_optimization",
        prompt=prompt,
        response=response,
        vane_source=vane_source,
        canonical_sha256=_sha256_text(canonical),
        raw_sha256=_sha256_text(vane_source),
        verification=verification,
        metadata=metadata,
        arch_ir=arch_ir,
        sched_ir=sched_ir,
        verify_ir=vc_ir,
        ese_cpp_source=ese_cpp,
        strat_key=f"sched:{stream_mode}:{target_rig.vram_gib}gb",
    )


# ============================================================================
# Task 4: Compiler-Guided Repair (~10%)
# ============================================================================

def _real_vanec_diagnostics(buggy_source: str) -> Tuple[bool, List[str], Set[str]]:
    """Run the real Vane parser + IR lowerer + verifier on buggy source and return formatted diagnostics."""
    prog = parse_source(buggy_source, filename="broken.vane")
    mod = lower_to_ir(prog)
    rep = verify_module(mod)
    diag_lines = [str(d) for d in rep.errors]
    codes = {d.code for d in rep.errors}
    return rep.ok, diag_lines, codes


_REPAIR_BUG_CYCLE: Tuple[str, ...] = (
    "tier_order_violation",
    "vram_budget_exceeded",
    "quant_align_error",
    "barrier_non_uniform",
    "undefined_symbol",
    "shape_mismatch",
)


def _generate_compiler_repair(rng: random.Random, idx: int) -> Optional[_GeneratedCandidate]:
    bug_kind = _REPAIR_BUG_CYCLE[(idx - 1) % len(_REPAIR_BUG_CYCLE)]

    is_kernel_repair = False
    buggy_source = ""
    fixed_source = ""
    expected_code = ""
    fix_explanation = ""

    if bug_kind == "tier_order_violation":
        expected_code = "TIER_ORDER_VIOLATION"
        base = _generate_arch_synthesis(rng, idx + 9000)
        if base is None or "L3.NVME_DIRECT -> L2.PINNED_RAM -> L1.VRAM" not in base.vane_source:
            # Force 3-tier if 2-tier was picked
            if base is not None and "L2.PINNED_RAM -> L1.VRAM" in base.vane_source:
                fixed_source = base.vane_source
                buggy_source = fixed_source.replace("L2.PINNED_RAM -> L1.VRAM", "L1.VRAM -> L2.PINNED_RAM", 1)
                fix_explanation = (
                    "Reversed the inverted streaming tier chain `L1.VRAM -> L2.PINNED_RAM` so backing host RAM "
                    "streams toward faster compute memory (`L2.PINNED_RAM -> L1.VRAM`)."
                )
            else:
                return None
        else:
            fixed_source = base.vane_source
            invert_variant = rng.choice([
                "L1.VRAM -> L3.NVME_DIRECT",
                "L1.VRAM -> L2.PINNED_RAM -> L3.NVME_DIRECT",
                "L3.NVME_DIRECT < L1.VRAM",
            ])
            buggy_source = fixed_source.replace(
                "L3.NVME_DIRECT -> L2.PINNED_RAM -> L1.VRAM",
                invert_variant,
                1,
            )
            fix_explanation = (
                f"Replaced the invalid streaming chain `{invert_variant}` with strictly decreasing storage-to-compute "
                f"flow `L3.NVME_DIRECT -> L2.PINNED_RAM -> L1.VRAM`."
            )

    elif bug_kind == "vram_budget_exceeded":
        expected_code = "VRAM_BUDGET_EXCEEDED"
        base = _generate_arch_synthesis(rng, idx + 9100)
        if base is None or base.arch_ir is None:
            return None
        fixed_source = base.vane_source
        vram_lit = f"{base.metadata['vram_budget_gib']}GiB"
        tiny_budget = rng.choice(["256MiB", "512MiB", "1GiB"])
        buggy_source = fixed_source.replace(f"L1.VRAM <= {vram_lit}", f"L1.VRAM <= {tiny_budget}", 1).replace(
            f"vram_budget <= {vram_lit}", f"vram_budget <= {tiny_budget}", 1
        )
        if buggy_source == fixed_source:
            return None
        fix_explanation = (
            f"Raised the infeasible L1.VRAM tier budget from `{tiny_budget}` to `{vram_lit}` so the pinned dense/KV "
            f"footprint + L1 expert working set ({format_bytes(base.metadata['estimated_vram_bytes'])}) fits within contract."
        )

    elif bug_kind == "quant_align_error":
        expected_code = "QUANT_ALIGN_ERROR"
        if rng.random() < 0.5:
            # Kernel INT4 quantization alignment error
            is_kernel_repair = True
            kname, _arch, _pr, fixed_source = _build_kernel_2d_int4_tile(rng, idx + 9200)
            # Corrupt H to a misaligned value (e.g. H + 12 which is even so only group align triggers, or odd)
            mod_ok = lower_to_ir(parse_source(fixed_source))
            kern_ok = next(iter(mod_ok.kernels.values()))
            H_ok = int(kern_ok.params["H"])
            G_ok = int(kern_ok.params["G"])
            H_bad = H_ok + 12  # not divisible by 32/64/128
            buggy_source = fixed_source.replace(f"H={H_ok}", f"H={H_bad}", 1)
            fix_explanation = (
                f"Aligned hidden dimension `H` from `{H_bad}` to `{H_ok}` so `H % G == 0` for `int4` quantization group size `G={G_ok}`."
            )
        else:
            # Arch quantization alignment error
            base = _generate_arch_synthesis(rng, idx + 9250)
            if base is None:
                return None
            fixed_source = base.vane_source
            H_ok = int(base.metadata["H"])
            Q_name = str(base.metadata["quant_codec"])
            align = CODEC_REGISTRY[Q_name].group_align
            H_bad = H_ok + 16
            buggy_source = fixed_source.replace(f"H={H_ok}", f"H={H_bad}", 1)
            fix_explanation = (
                f"Aligned architecture hidden dimension `H` from `{H_bad}` to `{H_ok}` so it satisfies "
                f"codec `{Q_name}` superblock alignment (`group_size={align}`)."
            )

    elif bug_kind == "barrier_non_uniform":
        expected_code = "BARRIER_NON_UNIFORM"
        is_kernel_repair = True
        kname, _arch, _pr, fixed_source = _build_kernel_2d_norm_gate(rng, idx + 9300)
        if "  sync()\n" not in fixed_source:
            return None
        cond_expr = rng.choice(["x > 0.0", "h_in > 0.0", "H > 64"])
        buggy_source = fixed_source.replace(
            "  sync()\n",
            f"  if {cond_expr} {{\n    sync()\n  }}\n",
            1,
        )
        fix_explanation = (
            f"Hoisted `sync()` out of the conditional `if {cond_expr} {{ ... }}` branch into uniform CTA control flow "
            f"to satisfy `barrier_uniform` and eliminate warp deadlock."
        )

    elif bug_kind == "undefined_symbol":
        expected_code = "UNDEFINED_SYMBOL"
        if rng.random() < 0.5:
            is_kernel_repair = True
            kname, _arch, _pr, fixed_source = _build_kernel_1d_elem(rng, idx + 9400)
            typo = rng.choice(["x_undefined", "gate_missing", "input_vec_typo"])
            buggy_source = fixed_source.replace("abs(x)", f"abs({typo})", 1)
            if buggy_source == fixed_source:
                return None
            fix_explanation = f"Replaced undefined identifier `{typo}` with declared kernel input tensor `x`."
        else:
            base = _generate_arch_synthesis(rng, idx + 9450)
            if base is None:
                return None
            fixed_source = base.vane_source
            typo = rng.choice(["hidden_missing", "x_uninit", "residual_bad"])
            buggy_source = fixed_source.replace("x = rmsnorm(x, eps=1e-6)", f"x = rmsnorm({typo}, eps=1e-6)", 1)
            if buggy_source == fixed_source:
                return None
            fix_explanation = f"Replaced undefined symbol `{typo}` inside the layer loop with the active residual stream `x`."

    else:
        # shape_mismatch (arch topk > experts or heads % kv_heads != 0)
        expected_code = "SHAPE_MISMATCH"
        base = _generate_arch_synthesis(rng, idx + 9500)
        if base is None:
            return None
        fixed_source = base.vane_source
        E_ok = int(base.metadata["E"])
        K_ok = int(base.metadata["K"])
        K_bad = E_ok + rng.choice([2, 4, 8])
        buggy_source = fixed_source.replace(f"K={K_ok}", f"K={K_bad}", 1)
        if buggy_source == fixed_source:
            return None
        fix_explanation = (
            f"Reduced MoE active routing `K` from `{K_bad}` (which exceeded `E={E_ok}`) back to valid `K={K_ok}` (`1 <= K <= E`)."
        )

    # Gate 1: Buggy source MUST fail `verify_module` with the expected real diagnostic code!
    try:
        buggy_ok, diag_lines, codes = _real_vanec_diagnostics(buggy_source)
    except Exception:
        return None
    if buggy_ok or expected_code not in codes or not diag_lines:
        return None

    # Gate 2: Fixed source MUST pass full verification + backend emission!
    if is_kernel_repair:
        verified_k = _verify_kernel_program_static(fixed_source)
        if verified_k is None:
            return None
        _mod, kern_ir, sched_ir, vc_ir, cuda_src, canonical, static_audit, ssa_ad_ok, info = verified_k
        verification: Dict[str, Optional[bool]] = {
            "vanec_check": True,
            "roundtrip_fmt": True,
            "ese_cpp_emitted": None,
            "ese_cpp_gpp_checked": None,
            "ssa_ad_verified": True if ssa_ad_ok else None,
            "cuda_triton_emitted": True,
            "multi_target_emitted": True,
            "static_ptx_audit": True,
            "nvcc_ptx_zero_spill": None,
            "lean4_zero_sorry": True,
            "lean4_machine_checked": None,
        }
        metadata: Dict[str, Any] = {
            "repair_target": "kernel",
            "bug_kind": bug_kind,
            "diagnostic_codes": sorted(codes),
            "kernel_name": kern_ir.name,
            "kernel_kind": kern_ir.kernel_kind,
            **info,
            "canonical_sha256": _sha256_text(canonical),
        }
        arch_ir = None
        ese_cpp = None
    else:
        verified_a = _verify_arch_program(fixed_source)
        if verified_a is None:
            return None
        _mod, arch_ir, sched_ir, vc_ir, est, ese_cpp, canonical = verified_a
        verification = {
            "vanec_check": True,
            "roundtrip_fmt": True,
            "ese_cpp_emitted": True,
            "ese_cpp_gpp_checked": None,
            "ssa_ad_verified": None,
            "cuda_triton_emitted": None,
            "multi_target_emitted": None,
            "static_ptx_audit": None,
            "nvcc_ptx_zero_spill": None,
            "lean4_zero_sorry": None,
            "lean4_machine_checked": None,
        }
        metadata = {
            "repair_target": "arch",
            "bug_kind": bug_kind,
            "diagnostic_codes": sorted(codes),
            "arch_name": arch_ir.name,
            "estimated_vram_bytes": est.total_vram_required,
            "kv_bytes_per_token": est.kv_bytes_per_token,
            "canonical_sha256": _sha256_text(canonical),
        }
        kern_ir = None
        cuda_src = None
        static_audit = None

    diag_block = "\n".join(diag_lines)
    prompt = (
        f"The following `.vane` program failed `vanec check` with the compiler diagnostic(s) below. "
        f"Diagnose the root cause and return the minimal corrected `.vane` program that passes verification cleanly.\n\n"
        f"**Compiler Diagnostic (`vanec check`):**\n"
        f"```\n{diag_block}\n```\n\n"
        f"**Buggy `.vane` Program:**\n"
        f"```vane\n{buggy_source.rstrip()}\n```"
    )
    response = (
        f"**Root Cause & Fix (`{expected_code}`):** {fix_explanation}\n\n"
        f"```vane\n{fixed_source.rstrip()}\n```"
    )

    return _GeneratedCandidate(
        task="compiler_repair",
        prompt=prompt,
        response=response,
        vane_source=fixed_source,
        canonical_sha256=_sha256_text(canonical),
        raw_sha256=_sha256_text(fixed_source),
        verification=verification,
        metadata=metadata,
        arch_ir=arch_ir,
        kernel_ir=kern_ir,
        sched_ir=sched_ir,
        verify_ir=vc_ir,
        ese_cpp_source=ese_cpp,
        cuda_source=cuda_src,
        static_audit=static_audit,
        strat_key=f"repair:{bug_kind}",
    )


# ============================================================================
# Stratified Sampler & Parallel Live Compiler Verification (Phase 2)
# ============================================================================

def _allocate_task_counts(total: int) -> Dict[str, int]:
    """Allocate 40% arch_synthesis, 35% kernel_synthesis, 15% schedule_optimization, 10% compiler_repair."""
    if total <= 0:
        raise ValueError(f"count must be positive, got {total}")
    if total < 4:
        names = ["arch_synthesis", "kernel_synthesis", "schedule_optimization", "compiler_repair"]
        return {names[i]: (1 if i < total else 0) for i in range(4)}

    n_arch = max(1, int(round(total * 0.40)))
    n_kern = max(1, int(round(total * 0.35)))
    n_sched = max(1, int(round(total * 0.15)))
    n_repair = total - (n_arch + n_kern + n_sched)
    if n_repair < 1:
        deficit = 1 - n_repair
        n_arch = max(1, n_arch - deficit)
        n_repair = total - (n_arch + n_kern + n_sched)
    return {
        "arch_synthesis": n_arch,
        "kernel_synthesis": n_kern,
        "schedule_optimization": n_sched,
        "compiler_repair": n_repair,
    }


def _stratified_select(
    indices: Sequence[int],
    candidates: Sequence[_GeneratedCandidate],
    sample_size: int,
    rng: random.Random,
    *,
    priority_task: Optional[str] = None,
) -> List[int]:
    """Select `min(sample_size, len(indices))` distinct indices evenly stratified across `strat_key` buckets."""
    if sample_size <= 0 or not indices:
        return []
    k = min(sample_size, len(indices))

    primary = [i for i in indices if priority_task is None or candidates[i].task == priority_task]
    secondary = [i for i in indices if priority_task is not None and candidates[i].task != priority_task]

    def _round_robin(pool: List[int], limit: int) -> List[int]:
        buckets: Dict[str, List[int]] = {}
        for i in pool:
            buckets.setdefault(candidates[i].strat_key, []).append(i)
        keys = sorted(buckets.keys())
        for bk in keys:
            rng.shuffle(buckets[bk])
        chosen: List[int] = []
        while len(chosen) < limit:
            progressed = False
            for bk in keys:
                if buckets[bk]:
                    chosen.append(buckets[bk].pop())
                    progressed = True
                    if len(chosen) >= limit:
                        break
            if not progressed:
                break
        return chosen

    selected = _round_robin(primary, k)
    if len(selected) < k and secondary:
        selected.extend(_round_robin(secondary, k - len(selected)))
    return selected


def _run_live_nvcc_check(cand: _GeneratedCandidate, arch: str = "sm_86") -> Tuple[bool, PTXAuditReport, str]:
    assert cand.kernel_ir is not None and cand.cuda_source is not None
    report = audit_cuda_and_ptx(
        cand.kernel_ir,
        cand.cuda_source,
        vc=cand.verify_ir,
        arch=arch,
        run_nvcc=True,
    )
    ok = (
        report.nvcc_available
        and report.ptx_compiled
        and report.passed
        and report.local_spill_bytes == 0
        and report.predicated_barriers == 0
    )
    detail = "; ".join(f"{f.check}={f.passed} ({f.detail})" for f in report.findings if not f.passed)
    return ok, report, detail


def _run_live_lean_check(cand: _GeneratedCandidate, audit: PTXAuditReport) -> Tuple[bool, LeanVerifyArtifact]:
    assert cand.kernel_ir is not None
    art = emit_lachesis_lean(cand.kernel_ir, cand.verify_ir, audit, standalone=True)
    ok = (
        art.lean_installed
        and art.lean_checked
        and not art.has_sorry
        and not source_contains_native_decide(art.lean_source)
    )
    return ok, art


def _run_live_gpp_check(cand: _GeneratedCandidate, ese_root: Path, gpp_bin: str) -> Tuple[bool, str]:
    assert cand.arch_ir is not None and cand.ese_cpp_source is not None
    snake = _to_snake(cand.arch_ir.name)
    with tempfile.TemporaryDirectory(prefix="vane_corpus_gpp_") as td:
        cpp_path = Path(td) / f"build_{snake}.cpp"
        cpp_path.write_text(cand.ese_cpp_source, encoding="utf-8")
        proc = subprocess.run(
            [
                gpp_bin,
                "-std=c++17",
                "-fsyntax-only",
                "-Wall",
                "-Wextra",
                "-Wno-unused-parameter",
                f"-I{ese_root / 'src'}",
                f"-I{ese_root / 'include'}",
                f"-I{ese_root / 'ggml' / 'include'}",
                f"-I{ese_root / 'common'}",
                str(cpp_path),
            ],
            capture_output=True,
            text=True,
            timeout=45,
        )
        return proc.returncode == 0, proc.stderr.strip()


# ============================================================================
# Main Public API: generate_verified_corpus
# ============================================================================

def generate_verified_corpus(
    output_path: Path,
    count: int,
    seed: int = 42,
    nvcc_sample: int = 64,
    lean_sample: int = 32,
    gpp_sample: int = 24,
    ese_root: Optional[Path] = None,
) -> CorpusStats:
    """Generate an execution-verified Vane SFT/RLVR JSONL corpus and companion MANIFEST.json.

    Every accepted record is deduplicated by SHA-256 of canonical `vane_source` and passes:
      - 100% `vanec check` + AST `format_ast` round-trip verification
      - 100% backend emission (`emit_ese_cpp` for archs; SSA+AD, `emit_dual`, `emit_musa`,
        `emit_metal`, `emit_cpu_avx`, static PTX audit, and zero-sorry Lean 4 for kernels)
      - Live `nvcc --ptx` 0-spill checks on `min(nvcc_sample, num_kernels)` distinct kernels
      - Live `lean -DwarningAsError=true` checks on `min(lean_sample, num_kernels)` distinct kernels
      - Live `g++ -std=c++17 -fsyntax-only` checks on `min(gpp_sample, num_archs)` distinct archs
        against ESE headers when `ese_root` (or `ESE_ROOT` / local ESE checkout) is available.
    """
    t0 = time.monotonic()
    out_path = Path(output_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = out_path.parent / "MANIFEST.json"

    rng = random.Random(seed)
    quotas = _allocate_task_counts(count)
    generators: Dict[str, Callable[[random.Random, int], Optional[_GeneratedCandidate]]] = {
        "arch_synthesis": _generate_arch_synthesis,
        "kernel_synthesis": _generate_kernel_synthesis,
        "schedule_optimization": _generate_schedule_optimization,
        "compiler_repair": _generate_compiler_repair,
    }

    seen_canonical: Set[str] = set()
    seen_raw: Set[str] = set()
    candidates: List[_GeneratedCandidate] = []
    attempts = 0
    rejected_duplicates = 0
    rejected_verification = 0

    # ---- Phase 1: Deterministic generation + 100% static & backend verification ----
    for task_name in ("arch_synthesis", "kernel_synthesis", "schedule_optimization", "compiler_repair"):
        target_n = quotas[task_name]
        gen_fn = generators[task_name]
        produced = 0
        seq_idx = 0
        max_attempts = max(200, target_n * 25)
        task_attempts = 0

        while produced < target_n:
            task_attempts += 1
            attempts += 1
            seq_idx += 1
            if task_attempts > max_attempts:
                raise RuntimeError(
                    f"Unable to reach quota {target_n} for task `{task_name}` after {task_attempts} attempts "
                    f"(produced={produced}, dup={rejected_duplicates}, rej={rejected_verification})"
                )
            cand = gen_fn(rng, seq_idx)
            if cand is None:
                rejected_verification += 1
                continue
            if cand.canonical_sha256 in seen_canonical or cand.raw_sha256 in seen_raw:
                rejected_duplicates += 1
                continue
            seen_canonical.add(cand.canonical_sha256)
            seen_raw.add(cand.raw_sha256)
            candidates.append(cand)
            produced += 1

    # Deterministic interleave so batches drawn from the head of the JSONL span all 4 task families
    rng.shuffle(candidates)

    # ---- Phase 2: Parallel live external-compiler verification (nvcc, lean, g++) ----
    nvcc_bin = find_nvcc()
    lean_bin, lake_bin = find_lean_toolchain()
    gpp_bin = shutil.which("g++")
    resolved_ese = _resolve_ese_root(ese_root)

    kernel_indices = [i for i, c in enumerate(candidates) if c.kernel_ir is not None]
    arch_indices = [i for i, c in enumerate(candidates) if c.arch_ir is not None]

    # Sample distinct kernels for live nvcc --ptx & live lean 4 (prioritizing kernel_synthesis)
    nvcc_targets = (
        _stratified_select(kernel_indices, candidates, nvcc_sample, rng, priority_task="kernel_synthesis")
        if (nvcc_bin is not None and nvcc_sample > 0)
        else []
    )
    # Pick lean targets from nvcc_targets first so Lean proofs are grounded in real nvcc PTX audits
    if lean_bin is not None and lean_sample > 0:
        if len(nvcc_targets) >= lean_sample:
            lean_targets = _stratified_select(nvcc_targets, candidates, lean_sample, rng, priority_task="kernel_synthesis")
        else:
            extra_pool = [i for i in kernel_indices if i not in set(nvcc_targets)]
            lean_targets = list(nvcc_targets) + _stratified_select(
                extra_pool, candidates, lean_sample - len(nvcc_targets), rng, priority_task="kernel_synthesis"
            )
    else:
        lean_targets = []

    gpp_targets = (
        _stratified_select(arch_indices, candidates, gpp_sample, rng, priority_task="arch_synthesis")
        if (gpp_bin is not None and resolved_ese is not None and gpp_sample > 0)
        else []
    )

    max_workers = min(16, max(4, (os.cpu_count() or 4) // 2))
    live_audits: Dict[int, PTXAuditReport] = {}
    nvcc_passed = 0
    nvcc_failed = 0
    lean_passed = 0
    lean_failed = 0
    gpp_passed = 0
    gpp_failed = 0

    # 2a. Live nvcc --ptx 0-spill checks + live g++ -fsyntax-only ESE checks in parallel
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        nvcc_futs = {pool.submit(_run_live_nvcc_check, candidates[i]): i for i in nvcc_targets}
        gpp_futs = (
            {pool.submit(_run_live_gpp_check, candidates[i], resolved_ese, gpp_bin): i for i in gpp_targets}
            if (resolved_ese is not None and gpp_bin is not None)
            else {}
        )

        for fut in as_completed(nvcc_futs):
            idx_i = nvcc_futs[fut]
            ok, rep, detail = fut.result()
            if not ok:
                nvcc_failed += 1
                raise RuntimeError(
                    f"Live nvcc --ptx 0-spill check FAILED for kernel `{candidates[idx_i].metadata.get('kernel_name')}`: "
                    f"spill={rep.local_spill_bytes}B, pred_bar={rep.predicated_barriers}, detail={detail}"
                )
            nvcc_passed += 1
            live_audits[idx_i] = rep
            candidates[idx_i].verification["nvcc_ptx_zero_spill"] = True
            candidates[idx_i].metadata["ptx_audit"] = {
                "arch": rep.arch,
                "local_spill_bytes": rep.local_spill_bytes,
                "shared_bytes": rep.shared_bytes,
                "barrier_count": rep.barrier_count,
                "predicated_barriers": rep.predicated_barriers,
                "detected_instructions": list(rep.detected_instructions),
            }

        for fut in as_completed(gpp_futs):
            idx_i = gpp_futs[fut]
            ok, err = fut.result()
            if not ok:
                gpp_failed += 1
                raise RuntimeError(
                    f"Live g++ -fsyntax-only ESE C++ check FAILED for arch `{candidates[idx_i].metadata.get('arch_name')}`:\n{err}"
                )
            gpp_passed += 1
            candidates[idx_i].verification["ese_cpp_gpp_checked"] = True
            candidates[idx_i].metadata["ese_cpp_gpp_syntax_ok"] = True

    # 2b. Live Lean 4 (-DwarningAsError=true) formal proof checks in parallel
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        lean_futs = {}
        for idx_i in lean_targets:
            audit_for_lean = live_audits.get(idx_i) or candidates[idx_i].static_audit
            assert audit_for_lean is not None
            lean_futs[pool.submit(_run_live_lean_check, candidates[idx_i], audit_for_lean)] = idx_i

        for fut in as_completed(lean_futs):
            idx_i = lean_futs[fut]
            ok, art = fut.result()
            if not ok:
                lean_failed += 1
                raise RuntimeError(
                    f"Live Lean 4 machine-check FAILED for kernel `{candidates[idx_i].metadata.get('kernel_name')}` "
                    f"(sorry={art.has_sorry}):\n{art.lean_output}"
                )
            lean_passed += 1
            candidates[idx_i].verification["lean4_machine_checked"] = True
            candidates[idx_i].metadata["lean4"] = {
                "lean_version": art.lean_version,
                "standalone": art.standalone,
                "has_sorry": art.has_sorry,
                "elapsed_sec": round(art.elapsed_sec, 3),
            }

    # ---- Phase 3: Serialize JSONL + compute MANIFEST.json ----
    task_counts: Dict[str, int] = {}
    kernel_kind_counts: Dict[str, int] = {}
    kernel_archetype_counts: Dict[str, int] = {}
    arch_topology_counts: Dict[str, int] = {}
    repair_bug_counts: Dict[str, int] = {}

    ese_cpp_emitted = 0
    ssa_ad_verified = 0
    cuda_triton_emitted = 0
    multi_target_emitted = 0
    static_ptx_audited = 0
    lean4_zero_sorry_passed = 0

    hasher = hashlib.sha256()
    with out_path.open("w", encoding="utf-8") as fh:
        for seq_num, cand in enumerate(candidates, start=1):
            rec_id = f"vane_{seq_num:06d}"
            record = {
                "id": rec_id,
                "task": cand.task,
                "prompt": cand.prompt,
                "response": cand.response,
                "vane_source": cand.vane_source,
                "verification": cand.verification,
                "metadata": cand.metadata,
            }
            line = json.dumps(record, ensure_ascii=False) + "\n"
            fh.write(line)
            hasher.update(line.encode("utf-8"))

            task_counts[cand.task] = task_counts.get(cand.task, 0) + 1
            v = cand.verification
            if v.get("ese_cpp_emitted"):
                ese_cpp_emitted += 1
            if v.get("ssa_ad_verified"):
                ssa_ad_verified += 1
            if v.get("cuda_triton_emitted"):
                cuda_triton_emitted += 1
            if v.get("multi_target_emitted"):
                multi_target_emitted += 1
            if v.get("static_ptx_audit"):
                static_ptx_audited += 1
            if v.get("lean4_zero_sorry"):
                lean4_zero_sorry_passed += 1

            if "kernel_kind" in cand.metadata:
                kk = str(cand.metadata["kernel_kind"])
                kernel_kind_counts[kk] = kernel_kind_counts.get(kk, 0) + 1
            if "archetype" in cand.metadata:
                ak = str(cand.metadata["archetype"])
                kernel_archetype_counts[ak] = kernel_archetype_counts.get(ak, 0) + 1
            if "topology" in cand.metadata:
                tp = str(cand.metadata["topology"])
                arch_topology_counts[tp] = arch_topology_counts.get(tp, 0) + 1
            if "bug_kind" in cand.metadata:
                bk = str(cand.metadata["bug_kind"])
                repair_bug_counts[bk] = repair_bug_counts.get(bk, 0) + 1

    file_size = out_path.stat().st_size
    elapsed = time.monotonic() - t0
    task_shares = {k: round(100.0 * v / len(candidates), 2) for k, v in sorted(task_counts.items())}

    lean_ver, _ = detect_lean_version(lean_bin)
    toolchains = {
        "nvcc_path": nvcc_bin,
        "nvcc_version": _detect_nvcc_version(nvcc_bin),
        "lean_path": lean_bin,
        "lake_path": lake_bin,
        "lean_version": lean_ver,
        "gpp_path": gpp_bin,
        "gpp_version": _detect_gpp_version(gpp_bin),
        "ese_root": str(resolved_ese) if resolved_ese is not None else None,
    }

    stats = CorpusStats(
        output_path=str(out_path),
        manifest_path=str(manifest_path),
        seed=seed,
        total_requested=count,
        total_generated=len(candidates),
        unique_sha256=len(seen_canonical),
        attempts=attempts,
        rejected_duplicates=rejected_duplicates,
        rejected_verification=rejected_verification,
        task_counts=dict(sorted(task_counts.items())),
        task_shares=task_shares,
        vanec_check_passed=len(candidates),
        vanec_check_total=len(candidates),
        roundtrip_fmt_passed=len(candidates),
        ese_cpp_emitted=ese_cpp_emitted,
        ese_cpp_gpp_checked=len(gpp_targets),
        ese_cpp_gpp_passed=gpp_passed,
        ese_cpp_gpp_failed=gpp_failed,
        ssa_ad_verified=ssa_ad_verified,
        cuda_triton_emitted=cuda_triton_emitted,
        multi_target_emitted=multi_target_emitted,
        static_ptx_audited=static_ptx_audited,
        nvcc_ptx_checked=len(nvcc_targets),
        nvcc_ptx_passed=nvcc_passed,
        nvcc_ptx_failed=nvcc_failed,
        lean4_zero_sorry_passed=lean4_zero_sorry_passed,
        lean4_checked=len(lean_targets),
        lean4_passed=lean_passed,
        lean4_failed=lean_failed,
        kernel_kind_counts=dict(sorted(kernel_kind_counts.items())),
        kernel_archetype_counts=dict(sorted(kernel_archetype_counts.items())),
        arch_topology_counts=dict(sorted(arch_topology_counts.items())),
        repair_bug_counts=dict(sorted(repair_bug_counts.items())),
        toolchains=toolchains,
        elapsed_sec=elapsed,
        file_size_bytes=file_size,
        corpus_sha256=hasher.hexdigest(),
    )

    manifest_path.write_text(json.dumps(stats.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return stats


# ============================================================================
# CLI Entrypoint (`python3 -m vane.corpus`)
# ============================================================================

def _build_cli_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python3 -m vane.corpus",
        description="Generate an execution-verified Vane (.vane) SFT/RLVR training corpus.",
    )
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Destination JSONL file path (MANIFEST.json is written alongside it)",
    )
    p.add_argument("-n", "--count", type=int, default=2500, help="Number of unique verified records to generate (default: 2500)")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    p.add_argument("--nvcc-sample", type=int, default=64, help="Distinct kernel records for live `nvcc --ptx` 0-spill check (default: 64)")
    p.add_argument("--lean-sample", type=int, default=32, help="Distinct kernel records for live `lean` 4 machine-check (default: 32)")
    p.add_argument("--gpp-sample", type=int, default=24, help="Distinct arch records for live `g++ -fsyntax-only` ESE check (default: 24)")
    p.add_argument("--ese-root", type=Path, default=None, help="Optional ESE repository root for live `g++ -fsyntax-only` header checks")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_cli_parser().parse_args(argv)
    stats = generate_verified_corpus(
        output_path=args.output,
        count=args.count,
        seed=args.seed,
        nvcc_sample=args.nvcc_sample,
        lean_sample=args.lean_sample,
        gpp_sample=args.gpp_sample,
        ese_root=args.ese_root,
    )
    print(
        f"[vane.corpus] Generated {stats.total_generated} unique verified records -> {stats.output_path} "
        f"({format_bytes(stats.file_size_bytes)}, {stats.elapsed_sec:.2f}s)"
    )
    print(f"  Tasks:      {stats.task_counts} ({stats.task_shares})")
    print(
        f"  Static:     vanec_check={stats.vanec_check_passed}/{stats.vanec_check_total} (100%), "
        f"roundtrip_fmt={stats.roundtrip_fmt_passed}/{stats.total_generated} (100%), "
        f"ese_cpp={stats.ese_cpp_emitted}, ssa_ad={stats.ssa_ad_verified}, "
        f"dual={stats.cuda_triton_emitted}, multi_target={stats.multi_target_emitted}, "
        f"lean_zero_sorry={stats.lean4_zero_sorry_passed}"
    )
    print(
        f"  Live tools: nvcc_ptx_0spill={stats.nvcc_ptx_passed}/{stats.nvcc_ptx_checked}, "
        f"lean4={stats.lean4_passed}/{stats.lean4_checked}, "
        f"gpp_ese={stats.ese_cpp_gpp_passed}/{stats.ese_cpp_gpp_checked}"
    )
    print(f"  Manifest:   {stats.manifest_path}")
    return 0


__all__ = ["CorpusStats", "generate_verified_corpus", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
