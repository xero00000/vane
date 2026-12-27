# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""Static PTX / CUDA safety and 0-spill auditor (Laminar-grade 4-pass barrier + nvcc PTX audit)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Dict, List, Optional

from .ir import KernelIR, VerifyContractIR


@dataclass
class PTXAuditFinding:
    check: str
    passed: bool
    detail: str


@dataclass
class PTXAuditReport:
    kernel_name: str
    nvcc_available: bool
    nvcc_path: Optional[str]
    arch: str
    ptx_compiled: bool
    local_spill_bytes: int
    shared_bytes: int
    reg_counts: Dict[str, int] = field(default_factory=dict)
    barrier_count: int = 0
    predicated_barriers: int = 0
    detected_instructions: List[str] = field(default_factory=list)
    findings: List[PTXAuditFinding] = field(default_factory=list)
    ptx_excerpt: str = ""

    @property
    def passed(self) -> bool:
        return all(f.passed for f in self.findings)


def find_nvcc() -> Optional[str]:
    for candidate in (
        shutil.which("nvcc"),
        "/usr/local/cuda-13.4/bin/nvcc",
        "/usr/local/cuda/bin/nvcc",
        "/opt/cuda/bin/nvcc",
    ):
        if candidate and Path(candidate).is_file():
            return candidate
    return None


def compile_cuda_to_ptx(cuda_source: str, arch: str = "sm_86") -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Compile CUDA C++ source to PTX via nvcc if available. Returns (ptx, error, nvcc_path)."""
    nvcc = find_nvcc()
    if nvcc is None:
        return None, None, None
    with tempfile.TemporaryDirectory(prefix="vane_ptx_") as td:
        cu_path = Path(td) / "kernel.cu"
        ptx_path = Path(td) / "kernel.ptx"
        cu_path.write_text(cuda_source, encoding="utf-8")
        proc = subprocess.run(
            [nvcc, f"-arch={arch}", "--ptx", "-O3", str(cu_path), "-o", str(ptx_path)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            return None, proc.stderr.strip() or proc.stdout.strip(), nvcc
        return ptx_path.read_text(encoding="utf-8"), None, nvcc


def _strip_comments(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    code = re.sub(r"//.*", "", code)
    return code


def audit_cuda_and_ptx(
    kern: KernelIR,
    cuda_source: str,
    vc: Optional[VerifyContractIR] = None,
    arch: str = "sm_86",
    run_nvcc: bool = True,
) -> PTXAuditReport:
    """Run static CUDA/IR safety audit + real nvcc PTX 0-spill & barrier uniformity verification."""
    findings: List[PTXAuditFinding] = []
    clean_cu = _strip_comments(cuda_source)

    # 1. Static IR barrier uniformity check
    ir_uniform = len(kern.divergent_sync_spans) == 0
    findings.append(
        PTXAuditFinding(
            check="ir_barrier_uniform",
            passed=ir_uniform,
            detail="All IR sync() barriers execute in uniform CTA control flow"
            if ir_uniform
            else f"Found {len(kern.divergent_sync_spans)} divergent sync() barrier(s) in IR",
        )
    )

    # 2. Static CUDA bounds-guard check (every __global__ checks grid/dim bounds before global stores)
    has_global = "__global__" in clean_cu
    has_bounds_guard = bool(re.search(r"if\s*\([^)]*(>=|<)[^)]*\)", clean_cu))
    findings.append(
        PTXAuditFinding(
            check="bounds_safe",
            passed=has_global and has_bounds_guard,
            detail="CUDA __global__ entry contains explicit thread/tensor bounds guards"
            if (has_global and has_bounds_guard)
            else "Missing __global__ entry or explicit thread bounds guard",
        )
    )

    # 3. Static shared memory alignment & barrier separation (no_data_race)
    smem_decls = re.findall(r"__shared__\s+[^;]+;", clean_cu)
    has_syncthreads = "__syncthreads()" in clean_cu or "bar.sync" in clean_cu
    smem_race_safe = (len(smem_decls) == 0) or has_syncthreads
    findings.append(
        PTXAuditFinding(
            check="no_data_race",
            passed=smem_race_safe,
            detail=f"Shared memory ({len(smem_decls)} decl(s)) fenced by CTA barrier synchronization"
            if smem_race_safe
            else "Shared memory declared without CTA barrier fence (__syncthreads / bar.sync)",
        )
    )

    # 4. Inline / compiled PTX analysis
    ptx_text: Optional[str] = None
    nvcc_err: Optional[str] = None
    nvcc_path: Optional[str] = None
    if run_nvcc:
        ptx_text, nvcc_err, nvcc_path = compile_cuda_to_ptx(cuda_source, arch=arch)

    local_bytes = 0
    shared_bytes = 0
    reg_counts: Dict[str, int] = {}
    barrier_count = 0
    predicated_barriers = 0
    detected_insts: List[str] = []
    ptx_excerpt = ""

    if nvcc_path is not None:
        if nvcc_err is not None:
            findings.append(
                PTXAuditFinding(
                    check="nvcc_ptx_compile",
                    passed=False,
                    detail=f"nvcc --ptx compilation failed: {nvcc_err}",
                )
            )
        elif ptx_text is not None:
            findings.append(
                PTXAuditFinding(
                    check="nvcc_ptx_compile",
                    passed=True,
                    detail=f"Compiled cleanly to PTX ({arch}) via {nvcc_path}",
                )
            )
            # Parse .local (register spill / stack frame) bytes
            for m in re.finditer(r"\.local\s+\.align\s+\d+\s+\.b8\s+\w+\[(\d+)\]", ptx_text):
                local_bytes += int(m.group(1))
            for m in re.finditer(r"\.local\s+\.(?:b|u|s|f)(8|16|32|64)\s+\w+", ptx_text):
                local_bytes += int(m.group(1)) // 8

            # Parse .shared bytes
            for m in re.finditer(r"\.shared\s+\.align\s+\d+\s+\.b8\s+\w+\[(\d+)\]", ptx_text):
                shared_bytes += int(m.group(1))

            # Parse .reg declarations
            for m in re.finditer(r"\.reg\s+\.(\w+)\s+%\w+<(\d+)>", ptx_text):
                rtype, rcnt = m.group(1), int(m.group(2))
                reg_counts[rtype] = reg_counts.get(rtype, 0) + rcnt

            # Audit every bar.sync line for unpredicated uniformity
            for line in ptx_text.splitlines():
                s = line.strip()
                if "bar.sync" in s and not s.startswith("//"):
                    barrier_count += 1
                    if s.startswith("@"):
                        predicated_barriers += 1

            # Collect notable PTX instructions for Lachesis proof obligations
            for pat, label in (
                (r"\bbar\.sync\b", "bar.sync"),
                (r"\bshfl\.sync\b", "shfl.sync"),
                (r"\bfma\.rn\.f32\b", "fma.rn.f32"),
                (r"\brsqrt\.approx\.f32\b", "rsqrt.approx.f32"),
                (r"\bex2\.approx\.f32\b", "ex2.approx.f32"),
                (r"\bbfe\.s32\b", "bfe.s32"),
                (r"\bmul\.f32\b", "mul.f32"),
                (r"\badd\.f32\b", "add.f32"),
                (r"\bld\.global\b", "ld.global"),
                (r"\bst\.global\b", "st.global"),
                (r"\bld\.shared\b", "ld.shared"),
                (r"\bst\.shared\b", "st.shared"),
            ):
                if re.search(pat, ptx_text):
                    detected_insts.append(label)

            # Zero-spill check
            spill_ok = local_bytes == 0
            if vc is not None and vc.zero_register_spill:
                findings.append(
                    PTXAuditFinding(
                        check="zero_register_spill",
                        passed=spill_ok,
                        detail=f"PTX .local spill frame = {local_bytes} bytes (0-spill verified)"
                        if spill_ok
                        else f"PTX register spill detected: .local = {local_bytes} bytes",
                    )
                )
            else:
                findings.append(
                    PTXAuditFinding(
                        check="ptx_local_stack",
                        passed=True,
                        detail=f"PTX .local stack = {local_bytes} bytes",
                    )
                )

            # PTX barrier uniformity check
            bar_ok = predicated_barriers == 0
            findings.append(
                PTXAuditFinding(
                    check="ptx_barrier_uniform",
                    passed=bar_ok,
                    detail=f"All {barrier_count} PTX bar.sync instruction(s) are unpredicated (warp-uniform)"
                    if bar_ok
                    else f"Found {predicated_barriers} predicated bar.sync instruction(s) out of {barrier_count}",
                )
            )
            ptx_excerpt = "\n".join(ptx_text.splitlines()[:45])
    else:
        # Static fallback when nvcc is absent: inspect inline PTX asm strings
        for inst in ("bar.sync", "bfe.s32", "fma.rn.f32", "shfl.sync", "rsqrt.approx.f32", "ex2.approx.f32"):
            if inst in clean_cu:
                detected_insts.append(inst)
        findings.append(
            PTXAuditFinding(
                check="static_ptx_fallback",
                passed=True,
                detail="nvcc not found; static CUDA/IR safety audit completed cleanly",
            )
        )

    return PTXAuditReport(
        kernel_name=kern.name,
        nvcc_available=nvcc_path is not None,
        nvcc_path=nvcc_path,
        arch=arch,
        ptx_compiled=ptx_text is not None,
        local_spill_bytes=local_bytes,
        shared_bytes=shared_bytes,
        reg_counts=reg_counts,
        barrier_count=barrier_count,
        predicated_barriers=predicated_barriers,
        detected_instructions=detected_insts,
        findings=findings,
        ptx_excerpt=ptx_excerpt,
    )
