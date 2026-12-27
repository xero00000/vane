# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end ESE CMake & C++ build integration for Vane (.vane -> ESE).

Stages `.vane` architectures and CUDA kernels as drop-in ESE CMake fragments and
compilable C++/CUDA sources, compiles & links generated graph builders against a
live ESE checkout (`libllama.so` + `libggml.so`), and runs a C++ verification
harness that validates compile-time schedule descriptors and runtime bindings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple

from ..ir import ArchIR, KernelIR, ScheduleIR, VerifyContractIR, lower_to_ir
from ..parser import parse_file
from ..types import resolve_tier
from ..verify import ArchMemoryEstimate, estimate_arch_memory, verify_module
from .ese_cpp import _to_snake, emit_ese_cpp
from .zero_tim import emit_cuda


@dataclass
class ESEBuildConfig:
    """Configuration for staging, compiling, and linking Vane targets with ESE."""

    ese_root: Optional[Path] = None
    build_dir: Optional[Path] = None
    cxx_compiler: str = "g++"
    cxx_standard: str = "c++17"
    opt_level: str = "-O2"
    extra_cxx_flags: List[str] = field(default_factory=list)
    cuda_arch: str = "sm_86"
    cuda_kernel_sources: List[Path] = field(default_factory=list)
    run_harness: bool = True
    compile_timeout_s: int = 120
    run_timeout_s: int = 30


@dataclass
class ESEBuildLayout:
    """Discovered include paths and built shared library locations inside an ESE tree."""

    ese_root: Path
    build_dir: Optional[Path]
    include_dirs: List[Path] = field(default_factory=list)
    libllama_path: Optional[Path] = None
    libggml_path: Optional[Path] = None
    library_dirs: List[Path] = field(default_factory=list)


@dataclass
class ESEBuildResult:
    """Result of staging, compiling, linking, and/or verifying a Vane target for ESE."""

    kind: str  # "arch" | "kernel"
    name: str
    snake_name: str
    vane_path: Path
    out_dir: Path
    ok: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    # Staged files
    source_path: Optional[Path] = None
    cmake_path: Optional[Path] = None
    harness_source_path: Optional[Path] = None

    # Compiled / linked artifacts
    object_path: Optional[Path] = None
    binary_path: Optional[Path] = None
    ese_root: Optional[Path] = None
    ese_build_dir: Optional[Path] = None
    libllama_path: Optional[Path] = None
    libggml_path: Optional[Path] = None

    # Build & verification telemetry
    compiled: bool = False
    linked: bool = False
    harness_ran: bool = False
    compile_command: List[str] = field(default_factory=list)
    link_command: List[str] = field(default_factory=list)
    compiler_stdout: str = ""
    compiler_stderr: str = ""
    harness_stdout: str = ""
    harness_stderr: str = ""
    harness_json: Optional[Dict[str, Any]] = None
    expected_metadata: Dict[str, Any] = field(default_factory=dict)


def _extract_arch_schedule_metadata(
    arch: ArchIR,
    sched: Optional[ScheduleIR],
    vc: Optional[VerifyContractIR],
    mem_est: Optional[ArchMemoryEstimate],
) -> Dict[str, Any]:
    """Compute the exact schedule descriptor metadata emitted into `vane_schedule_<snake>_desc`."""
    snake = _to_snake(arch.name)
    est = mem_est or estimate_arch_memory(arch, sched)

    cache_policy = "GGML_GPU_EXPERT_POLICY_SLRU"
    has_l3_nvme = False
    has_l2_ram = False
    has_prefetch = False
    graph_modes = "cuda_graph"
    backward_desc = "none"
    pin_summary = "attention, router, norm"
    vram_budget = int(vc.vram_budget[0]) if (vc and vc.vram_budget) else int(est.total_vram_required)
    ram_budget = int(vc.ram_budget[0]) if (vc and vc.ram_budget) else int(est.l2_ram_bytes)

    if sched is not None:
        if sched.pins:
            pin_items: List[str] = []
            for tlist, tr, _ in sched.pins:
                pin_items.append(f"{','.join(tlist)}->{tr.dotted}")
            pin_summary = "; ".join(pin_items)
        for sr in sched.streams:
            if sr.policy in ("lru",):
                cache_policy = "GGML_GPU_EXPERT_POLICY_LRU"
            else:
                cache_policy = "GGML_GPU_EXPERT_POLICY_SLRU"
            for tr in sr.tiers:
                ts = resolve_tier(tr.prefix, tr.name)
                if ts and ts.rank == 4:
                    has_l3_nvme = True
                if ts and ts.rank == 3:
                    has_l2_ram = True
        has_prefetch = len(sched.prefetches) > 0
        if sched.graphs:
            graph_modes = " | ".join(sched.graphs[0][1])
        if sched.backwards:
            b_targs, b_name, _b_kw, _ = sched.backwards[0]
            backward_desc = f"{','.join(b_targs)} -> {b_name}"

    return {
        "arch": arch.name,
        "snake_name": snake,
        "n_layer": int(arch.num_layers),
        "n_embd": int(arch.hidden_size),
        "hc_streams": int(arch.streams),
        "n_expert": int(arch.experts),
        "n_expert_used": int(arch.topk),
        "latent_dim": int(arch.latent_dim or 0),
        "lora_rank": int(arch.lora_rank),
        "kv_bytes_per_token": int(est.kv_bytes_per_token),
        "vram_budget_bytes": vram_budget,
        "ram_budget_bytes": ram_budget,
        "stream_l3_nvme": has_l3_nvme,
        "stream_l2_ram": has_l2_ram,
        "async_prefetch": has_prefetch,
        "expert_policy": cache_policy,
        "pin_plan": pin_summary,
        "graph_backends": graph_modes,
        "backward_plan": backward_desc,
    }


def _cmake_escape_path(p: Path) -> str:
    return p.as_posix().replace('"', '\\"')


def _emit_ese_arch_cmake(
    arch: ArchIR,
    snake: str,
    meta: Dict[str, Any],
    ese_root: Optional[Path] = None,
    cuda_kernel_sources: Optional[List[Path]] = None,
) -> str:
    """Emit a drop-in CMake integration fragment for ESE's `src/CMakeLists.txt`."""
    upper = snake.upper()
    cuda_paths = [Path(p) for p in (cuda_kernel_sources or [])]

    lines: List[str] = [
        "# ============================================================================",
        f"# Auto-generated by vanec (Vane v0.2) ESE CMake Integration for arch `{arch.name}`",
        "# License: Apache-2.0 (Clean-Room Generated)",
        "#",
        f"# Architecture: L={meta['n_layer']}, H={meta['n_embd']}, E={meta['n_expert']}, "
        f"K={meta['n_expert_used']}, kv={meta['kv_bytes_per_token']} B/tok, policy={meta['expert_policy']}",
        "#",
        "# Drop-in usage in ESE `src/CMakeLists.txt`:",
        f'#   1. Declare `ggml_cgraph * build_{snake}();` on `struct llm_build_context` in `src/llama-build-context.h`.',
        f'#   2. Add `include("<staged_dir>/vane_ese_{snake}.cmake")` after `add_library(llama ...)` in `src/CMakeLists.txt`.',
        "# ============================================================================",
        "",
        f'set(VANE_ARCH_{upper}_NAME "{arch.name}")',
        f'set(VANE_ARCH_{upper}_SNAKE "{snake}")',
        f'set(VANE_ARCH_{upper}_SOURCE "${{CMAKE_CURRENT_LIST_DIR}}/build_{snake}.cpp")',
    ]

    if ese_root is not None:
        lines.append(
            f'set(VANE_ESE_ROOT "{_cmake_escape_path(ese_root)}" CACHE PATH "Path to ESE source checkout")'
        )

    lines.extend([
        "",
        "# Register Vane-generated graph builder directly on ESE's `llama` target",
        "if (TARGET llama)",
        "    target_sources(llama PRIVATE",
        f'        "${{VANE_ARCH_{upper}_SOURCE}}"',
        "    )",
        "    target_compile_definitions(llama PRIVATE",
        "        VANE_ESE_MEMBER_METHOD=1",
        "    )",
        "endif()",
        "",
        "# Optional Vane-compiled CUDA kernel integration into ESE's `ggml` CUDA backend",
    ])

    if cuda_paths:
        lines.append(f"set(VANE_ARCH_{upper}_CUDA_KERNELS")
        for cu in cuda_paths:
            lines.append(f'    "{_cmake_escape_path(cu)}"')
        lines.append(")")
    else:
        lines.append(
            f'set(VANE_ARCH_{upper}_CUDA_KERNELS "" '
            f'CACHE STRING "Optional Vane-generated .cu kernel sources for {arch.name}")'
        )

    lines.extend([
        f"if (TARGET ggml AND GGML_CUDA AND VANE_ARCH_{upper}_CUDA_KERNELS)",
        f"    set_source_files_properties(${{VANE_ARCH_{upper}_CUDA_KERNELS}} PROPERTIES LANGUAGE CUDA)",
        "    target_sources(ggml PRIVATE",
        f"        ${{VANE_ARCH_{upper}_CUDA_KERNELS}}",
        "    )",
        "endif()",
        "",
    ])
    return "\n".join(lines)


def _emit_ese_arch_verify_harness(arch: ArchIR, snake: str) -> str:
    """Emit a runnable C++17 verification harness linked against live `libllama.so` + `libggml.so`."""
    desc = f"vane_schedule_{snake}_desc"
    builder = f"vane_{snake}_builder"
    return f'''// ============================================================================
// Auto-generated by vanec (Vane v0.2) ESE C++ Integration Verification Harness
// Architecture: {arch.name} ({snake})
// License: Apache-2.0 (Clean-Room Generated)
// ============================================================================

#include "build_{snake}.cpp"

#include "ggml.h"
#include "llama.h"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <string>

namespace {{

static std::string vane_json_escape(const char * s) {{
    std::string out;
    if (!s) {{
        return out;
    }}
    for (const unsigned char * p = reinterpret_cast<const unsigned char *>(s); *p != '\\0'; ++p) {{
        switch (*p) {{
            case '"':  out += "\\\\\\""; break;
            case '\\\\': out += "\\\\\\\\"; break;
            case '\\b': out += "\\\\b";  break;
            case '\\f': out += "\\\\f";  break;
            case '\\n': out += "\\\\n";  break;
            case '\\r': out += "\\\\r";  break;
            case '\\t': out += "\\\\t";  break;
            default:
                if (*p < 0x20) {{
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\\\u%04x", static_cast<unsigned int>(*p));
                    out += buf;
                }} else {{
                    out.push_back(static_cast<char>(*p));
                }}
                break;
        }}
    }}
    return out;
}}

static const char * vane_expert_policy_name(enum ggml_gpu_expert_policy policy) {{
    switch (policy) {{
        case GGML_GPU_EXPERT_POLICY_LRU:  return "GGML_GPU_EXPERT_POLICY_LRU";
        case GGML_GPU_EXPERT_POLICY_SLRU: return "GGML_GPU_EXPERT_POLICY_SLRU";
        default:                          return "GGML_GPU_EXPERT_POLICY_UNKNOWN";
    }}
}}

}} // namespace

int main() {{
    // 1. Compile-time checks against generated schedule descriptor and builder class
    static_assert(sizeof({builder}) > 0, "{builder} must be complete and non-empty");
    static_assert({desc}::n_layer > 0, "n_layer must be positive");
    static_assert({desc}::n_embd > 0, "n_embd must be positive");
    static_assert({desc}::kv_bytes_per_token > 0, "kv_bytes_per_token must be positive");

    // 2. Take the member function pointer so the linker resolves all builder symbols
    using builder_method_t = ggml_cgraph * ({builder}::*)();
    const builder_method_t build_fn = &{builder}::build_{snake};
    const builder_method_t * volatile build_fn_sink = &build_fn;
    const bool builder_method_bound = ((*build_fn_sink) != nullptr);

    // 3. Call live runtime entry points from libggml.so and libllama.so
    ggml_time_init();
    const size_t max_devices = llama_max_devices();

    const std::string arch_esc           = vane_json_escape("{arch.name}");
    const std::string snake_esc          = vane_json_escape("{snake}");
    const std::string pin_plan_esc       = vane_json_escape({desc}::pin_plan);
    const std::string graph_backends_esc = vane_json_escape({desc}::graph_backends);
    const std::string backward_plan_esc  = vane_json_escape({desc}::backward_plan);
    const char * policy_name             = vane_expert_policy_name({desc}::expert_policy);

    std::printf(
        "{{\\n"
        "  \\"arch\\": \\"%s\\",\\n"
        "  \\"snake_name\\": \\"%s\\",\\n"
        "  \\"n_layer\\": %" PRId64 ",\\n"
        "  \\"n_embd\\": %" PRId64 ",\\n"
        "  \\"hc_streams\\": %" PRId64 ",\\n"
        "  \\"n_expert\\": %" PRId64 ",\\n"
        "  \\"n_expert_used\\": %" PRId64 ",\\n"
        "  \\"latent_dim\\": %" PRId64 ",\\n"
        "  \\"lora_rank\\": %" PRId64 ",\\n"
        "  \\"kv_bytes_per_token\\": %" PRId64 ",\\n"
        "  \\"vram_budget_bytes\\": %" PRIu64 ",\\n"
        "  \\"ram_budget_bytes\\": %" PRIu64 ",\\n"
        "  \\"stream_l3_nvme\\": %s,\\n"
        "  \\"stream_l2_ram\\": %s,\\n"
        "  \\"async_prefetch\\": %s,\\n"
        "  \\"expert_policy\\": \\"%s\\",\\n"
        "  \\"expert_policy_id\\": %d,\\n"
        "  \\"pin_plan\\": \\"%s\\",\\n"
        "  \\"graph_backends\\": \\"%s\\",\\n"
        "  \\"backward_plan\\": \\"%s\\",\\n"
        "  \\"builder_sizeof\\": %zu,\\n"
        "  \\"builder_method_bound\\": %s,\\n"
        "  \\"ggml_time_initialized\\": true,\\n"
        "  \\"llama_max_devices\\": %zu\\n"
        "}}\\n",
        arch_esc.c_str(),
        snake_esc.c_str(),
        {desc}::n_layer,
        {desc}::n_embd,
        {desc}::hc_streams,
        {desc}::n_expert,
        {desc}::n_expert_used,
        {desc}::latent_dim,
        {desc}::lora_rank,
        {desc}::kv_bytes_per_token,
        {desc}::vram_budget_bytes,
        {desc}::ram_budget_bytes,
        {desc}::stream_l3_nvme ? "true" : "false",
        {desc}::stream_l2_ram ? "true" : "false",
        {desc}::async_prefetch ? "true" : "false",
        policy_name,
        static_cast<int>({desc}::expert_policy),
        pin_plan_esc.c_str(),
        graph_backends_esc.c_str(),
        backward_plan_esc.c_str(),
        sizeof({builder}),
        builder_method_bound ? "true" : "false",
        max_devices
    );

    return (sizeof({builder}) > 0 && builder_method_bound && max_devices > 0) ? 0 : 1;
}}
'''


def _emit_ese_kernel_cmake(
    kern: KernelIR,
    kernel_snake: str,
    cuda_arch: str = "sm_86",
) -> str:
    """Emit a drop-in CMake fragment for ESE's `ggml/src/ggml-cuda/`."""
    upper = kernel_snake.upper()
    params_summary = ", ".join(f"{k}={v}" for k, v in kern.params.items()) or "default"
    return "\n".join([
        "# ============================================================================",
        f"# Auto-generated by vanec (Vane v0.2) ESE ggml-cuda Integration for kernel `{kern.name}`",
        "# License: Apache-2.0 (Clean-Room Generated)",
        "#",
        f"# Kernel kind: {kern.kernel_kind} | Entry: `{kernel_snake}_cuda_kernel`",
        f"# Compile-time params: {params_summary}",
        "#",
        "# Drop-in usage in ESE `ggml/src/ggml-cuda/`:",
        f"#   Option A: Copy `{kernel_snake}.cu` into `ggml/src/ggml-cuda/` (auto-globbed by `ggml/src/CMakeLists.txt`).",
        f'#   Option B: Add `include("<staged_dir>/vane_cuda_{kernel_snake}.cmake")` in `ggml/src/CMakeLists.txt` after `add_library(ggml ...)`.',
        "# ============================================================================",
        "",
        f'set(VANE_CUDA_{upper}_NAME "{kern.name}")',
        f'set(VANE_CUDA_{upper}_ENTRY "{kernel_snake}_cuda_kernel")',
        f'set(VANE_CUDA_{upper}_SOURCE "${{CMAKE_CURRENT_LIST_DIR}}/{kernel_snake}.cu")',
        f'set(VANE_CUDA_{upper}_DEFAULT_ARCH "{cuda_arch}" CACHE STRING "Target SM architecture for {kern.name}")',
        "",
        "if (TARGET ggml AND GGML_CUDA)",
        f'    set_source_files_properties("${{VANE_CUDA_{upper}_SOURCE}}" PROPERTIES',
        "        LANGUAGE CUDA",
        '        COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:-ftz=false>"',
        "    )",
        "    target_sources(ggml PRIVATE",
        f'        "${{VANE_CUDA_{upper}_SOURCE}}"',
        "    )",
        "    target_compile_definitions(ggml PRIVATE",
        f"        VANE_CUDA_KERNEL_{upper}=1",
        "    )",
        "endif()",
        "",
    ])


def discover_ese_build_layout(
    ese_root: Path,
    build_dir: Optional[Path] = None,
) -> ESEBuildLayout:
    """Locate ESE headers and compiled `libllama.so` + `libggml.so` under `ese_root`."""
    root = Path(ese_root).resolve()
    include_dirs = [
        root / "src",
        root / "include",
        root / "ggml" / "include",
        root / "common",
    ]

    candidate_build_dirs: List[Path] = []
    if build_dir is not None:
        bd = Path(build_dir)
        candidate_build_dirs.append(bd if bd.is_absolute() else (root / bd))
    for name in ("build_cuda_release", "build_release", "build_cuda", "build"):
        cand = root / name
        if cand not in candidate_build_dirs:
            candidate_build_dirs.append(cand)
    if root not in candidate_build_dirs:
        candidate_build_dirs.append(root)

    chosen_build_dir: Optional[Path] = None
    libllama: Optional[Path] = None
    libggml: Optional[Path] = None

    for bd in candidate_build_dirs:
        if not bd.is_dir():
            continue
        found_llama = None
        for rel in (
            Path("bin") / "libllama.so",
            Path("src") / "libllama.so",
            Path("lib") / "libllama.so",
            Path("libllama.so"),
        ):
            p = bd / rel
            if p.is_file():
                found_llama = p.resolve()
                break

        found_ggml = None
        for rel in (
            Path("bin") / "libggml.so",
            Path("ggml") / "src" / "libggml.so",
            Path("src") / "libggml.so",
            Path("lib") / "libggml.so",
            Path("libggml.so"),
        ):
            p = bd / rel
            if p.is_file():
                found_ggml = p.resolve()
                break

        if found_llama and found_ggml:
            chosen_build_dir = bd.resolve()
            libllama = found_llama
            libggml = found_ggml
            break

    lib_dirs: List[Path] = []
    for lib_p in (libllama, libggml):
        if lib_p is not None and lib_p.parent not in lib_dirs:
            lib_dirs.append(lib_p.parent)

    return ESEBuildLayout(
        ese_root=root,
        build_dir=chosen_build_dir,
        include_dirs=include_dirs,
        libllama_path=libllama,
        libggml_path=libggml,
        library_dirs=lib_dirs,
    )


def stage_ese_arch(
    vane_path: Path,
    out_dir: Path,
    ese_root: Optional[Path] = None,
    config: Optional[ESEBuildConfig] = None,
) -> ESEBuildResult:
    """Parse, verify, and stage an ESE C++ arch builder, CMake fragment, and verification harness."""
    vpath = Path(vane_path).resolve()
    odir = Path(out_dir).resolve()
    cfg = config or ESEBuildConfig()
    resolved_ese_root = Path(ese_root).resolve() if ese_root is not None else (
        Path(cfg.ese_root).resolve() if cfg.ese_root is not None else None
    )

    prog = parse_file(vpath)
    mod = lower_to_ir(prog)
    rep = verify_module(mod)
    if not rep.ok:
        err_msgs = "; ".join(str(e) for e in rep.errors)
        raise ValueError(f"Vane verification failed for {vpath}: {err_msgs}")
    if not mod.archs:
        raise ValueError(f"No `arch` declaration found in {vpath}")

    arch = next(iter(mod.archs.values()))
    sched = mod.schedule_for(arch.name)
    vc = mod.verify_for(arch.name)
    mem_est = rep.memory_estimates.get(arch.name)
    snake = _to_snake(arch.name)

    cpp_src = emit_ese_cpp(arch, sched=sched, vc=vc, mem_est=mem_est)
    meta = _extract_arch_schedule_metadata(arch, sched, vc, mem_est)
    cmake_src = _emit_ese_arch_cmake(
        arch,
        snake,
        meta,
        ese_root=resolved_ese_root,
        cuda_kernel_sources=cfg.cuda_kernel_sources,
    )
    harness_src = _emit_ese_arch_verify_harness(arch, snake)

    odir.mkdir(parents=True, exist_ok=True)
    source_path = odir / f"build_{snake}.cpp"
    cmake_path = odir / f"vane_ese_{snake}.cmake"
    harness_path = odir / f"verify_{snake}.cpp"

    source_path.write_text(cpp_src, encoding="utf-8")
    cmake_path.write_text(cmake_src, encoding="utf-8")
    harness_path.write_text(harness_src, encoding="utf-8")

    return ESEBuildResult(
        kind="arch",
        name=arch.name,
        snake_name=snake,
        vane_path=vpath,
        out_dir=odir,
        ok=True,
        warnings=[str(w) for w in rep.warnings],
        source_path=source_path,
        cmake_path=cmake_path,
        harness_source_path=harness_path,
        ese_root=resolved_ese_root,
        expected_metadata=meta,
    )


def _validate_harness_json(
    payload: Dict[str, Any],
    expected: Dict[str, Any],
) -> List[str]:
    """Validate JSON emitted by the live C++ harness against Vane IR/schedule metadata."""
    errors: List[str] = []
    for key, exp_val in expected.items():
        if key not in payload:
            errors.append(f"Harness JSON missing expected key `{key}`")
            continue
        actual_val = payload[key]
        if actual_val != exp_val:
            errors.append(
                f"Harness JSON mismatch for `{key}`: expected {exp_val!r}, got {actual_val!r}"
            )

    if not isinstance(payload.get("builder_sizeof"), int) or payload["builder_sizeof"] <= 0:
        errors.append(f"Expected builder_sizeof > 0, got {payload.get('builder_sizeof')!r}")
    if payload.get("builder_method_bound") is not True:
        errors.append(f"Expected builder_method_bound == True, got {payload.get('builder_method_bound')!r}")
    if payload.get("ggml_time_initialized") is not True:
        errors.append(f"Expected ggml_time_initialized == True, got {payload.get('ggml_time_initialized')!r}")
    if not isinstance(payload.get("llama_max_devices"), int) or payload["llama_max_devices"] <= 0:
        errors.append(f"Expected llama_max_devices > 0, got {payload.get('llama_max_devices')!r}")

    return errors


def compile_and_link_ese_arch(
    vane_path: Path,
    out_dir: Path,
    ese_root: Path,
    run_harness: bool = True,
    config: Optional[ESEBuildConfig] = None,
) -> ESEBuildResult:
    """Stage, compile, link against live `libllama.so` + `libggml.so`, and optionally execute the harness."""
    cfg = config or ESEBuildConfig(ese_root=Path(ese_root), run_harness=run_harness)
    res = stage_ese_arch(vane_path, out_dir, ese_root=ese_root, config=cfg)

    layout = discover_ese_build_layout(Path(ese_root), build_dir=cfg.build_dir)
    res.ese_root = layout.ese_root
    res.ese_build_dir = layout.build_dir
    res.libllama_path = layout.libllama_path
    res.libggml_path = layout.libggml_path

    cxx = shutil.which(cfg.cxx_compiler)
    if cxx is None:
        res.ok = False
        res.errors.append(f"C++ compiler `{cfg.cxx_compiler}` not found in PATH")
        return res

    missing_inc = [d for d in layout.include_dirs if not d.is_dir()]
    if missing_inc:
        res.ok = False
        res.errors.append(
            "Missing ESE include directory(ies): " + ", ".join(str(d) for d in missing_inc)
        )
        return res

    if layout.libllama_path is None or layout.libggml_path is None:
        res.ok = False
        res.errors.append(
            f"Could not locate built libllama.so and libggml.so under ESE root `{layout.ese_root}`"
        )
        return res

    assert res.source_path is not None and res.harness_source_path is not None

    include_flags = [f"-I{d}" for d in layout.include_dirs]
    base_cxx_flags = [
        cxx,
        f"-std={cfg.cxx_standard}",
        cfg.opt_level,
        "-Wall",
        "-Wextra",
        "-Wno-unused-parameter",
        "-Wno-unused-function",
        *cfg.extra_cxx_flags,
    ]

    # Step 1: Standalone object compilation of build_<arch_snake>.cpp
    obj_path = res.out_dir / f"build_{res.snake_name}.o"
    compile_cmd = [
        *base_cxx_flags,
        "-c",
        *include_flags,
        str(res.source_path),
        "-o",
        str(obj_path),
    ]
    res.compile_command = compile_cmd
    res.object_path = obj_path

    proc_obj = subprocess.run(
        compile_cmd,
        capture_output=True,
        text=True,
        timeout=cfg.compile_timeout_s,
    )
    res.compiler_stdout = proc_obj.stdout
    res.compiler_stderr = proc_obj.stderr
    if proc_obj.returncode != 0 or not obj_path.is_file():
        res.ok = False
        res.errors.append(
            f"Object compilation failed (rc={proc_obj.returncode}) for {res.source_path.name}: "
            f"{proc_obj.stderr.strip()}"
        )
        return res
    res.compiled = True

    # Step 2: Compile & link verify_<arch_snake>.cpp (which includes build_<arch_snake>.cpp)
    # against live libllama.so + libggml.so with embedded RPATH
    bin_path = res.out_dir / f"verify_{res.snake_name}"
    lib_flags: List[str] = []
    for lib_dir in layout.library_dirs:
        lib_flags.append(f"-L{lib_dir}")
        lib_flags.append(f"-Wl,-rpath,{lib_dir}")

    link_cmd = [
        *base_cxx_flags,
        f"-I{res.out_dir}",
        *include_flags,
        str(res.harness_source_path),
        *lib_flags,
        "-lllama",
        "-lggml",
        "-o",
        str(bin_path),
    ]
    res.link_command = link_cmd
    res.binary_path = bin_path

    proc_link = subprocess.run(
        link_cmd,
        capture_output=True,
        text=True,
        timeout=cfg.compile_timeout_s,
    )
    if proc_link.stdout:
        res.compiler_stdout = (res.compiler_stdout + "\n" + proc_link.stdout).strip()
    if proc_link.stderr:
        res.compiler_stderr = (res.compiler_stderr + "\n" + proc_link.stderr).strip()
    if proc_link.returncode != 0 or not bin_path.is_file():
        res.ok = False
        res.errors.append(
            f"Link failed (rc={proc_link.returncode}) for {bin_path.name}: "
            f"{proc_link.stderr.strip()}"
        )
        return res
    res.linked = True

    # Step 3: Execute live verification binary & validate JSON metadata
    if run_harness and cfg.run_harness:
        proc_run = subprocess.run(
            [str(bin_path)],
            capture_output=True,
            text=True,
            timeout=cfg.run_timeout_s,
        )
        res.harness_stdout = proc_run.stdout
        res.harness_stderr = proc_run.stderr
        if proc_run.returncode != 0:
            res.ok = False
            res.errors.append(
                f"Verification harness exited with rc={proc_run.returncode}: "
                f"{proc_run.stderr.strip() or proc_run.stdout.strip()}"
            )
            return res

        try:
            payload = json.loads(proc_run.stdout)
        except json.JSONDecodeError as exc:
            res.ok = False
            res.errors.append(
                f"Verification harness emitted invalid JSON: {exc}; stdout={proc_run.stdout!r}"
            )
            return res

        res.harness_json = payload
        res.harness_ran = True
        val_errors = _validate_harness_json(payload, res.expected_metadata)
        if val_errors:
            res.ok = False
            res.errors.extend(val_errors)

    return res


def stage_ese_kernel(
    vane_path: Path,
    out_dir: Path,
    config: Optional[ESEBuildConfig] = None,
) -> ESEBuildResult:
    """Emit `.cu` + `vane_cuda_<kernel_snake>.cmake` for dropping a Vane CUDA kernel into ESE `ggml-cuda`."""
    vpath = Path(vane_path).resolve()
    odir = Path(out_dir).resolve()
    cfg = config or ESEBuildConfig()

    prog = parse_file(vpath)
    mod = lower_to_ir(prog)
    rep = verify_module(mod)
    if not rep.ok:
        err_msgs = "; ".join(str(e) for e in rep.errors)
        raise ValueError(f"Vane verification failed for {vpath}: {err_msgs}")
    if not mod.kernels:
        raise ValueError(f"No `kernel` declaration found in {vpath}")

    kern = next(iter(mod.kernels.values()))
    vc = mod.verify_for(kern.name)
    kernel_snake = _to_snake(kern.name)

    cuda_src = emit_cuda(kern, vc=vc)
    cmake_src = _emit_ese_kernel_cmake(kern, kernel_snake, cuda_arch=cfg.cuda_arch)

    odir.mkdir(parents=True, exist_ok=True)
    cu_path = odir / f"{kernel_snake}.cu"
    cmake_path = odir / f"vane_cuda_{kernel_snake}.cmake"
    cu_path.write_text(cuda_src, encoding="utf-8")
    cmake_path.write_text(cmake_src, encoding="utf-8")

    meta: Dict[str, Any] = {
        "kernel": kern.name,
        "snake_name": kernel_snake,
        "kernel_kind": kern.kernel_kind,
        "cuda_entry": f"{kernel_snake}_cuda_kernel",
        "cuda_arch": cfg.cuda_arch,
        "params": dict(kern.params),
    }

    return ESEBuildResult(
        kind="kernel",
        name=kern.name,
        snake_name=kernel_snake,
        vane_path=vpath,
        out_dir=odir,
        ok=True,
        warnings=[str(w) for w in rep.warnings],
        source_path=cu_path,
        cmake_path=cmake_path,
        expected_metadata=meta,
    )


__all__ = [
    "ESEBuildConfig",
    "ESEBuildLayout",
    "ESEBuildResult",
    "discover_ese_build_layout",
    "stage_ese_arch",
    "compile_and_link_ese_arch",
    "stage_ese_kernel",
]
