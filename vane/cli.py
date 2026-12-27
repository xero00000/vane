# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""CLI entry point for `vanec` (Vane compiler)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import List, Optional

from .backends.ese_builder import (
    compile_and_link_ese_arch,
    stage_ese_arch,
    stage_ese_kernel,
)
from .backends.ese_cpp import emit_ese_cpp
from .backends.lachesis_lean import LeanVerifyArtifact, emit_lachesis_lean
from .backends.lean_runner import emit_lake_workspace, run_lake_build
from .backends.multi_target import emit_cpu_avx, emit_metal, emit_musa
from .backends.zero_tim import emit_cuda, emit_dual, emit_triton
from .ir import lower_to_ir
from .lexer import VaneSyntaxError
from .parity import format_parity_table, run_kernel_parity
from .parser import format_ast, parse_file
from .ptx_audit import audit_cuda_and_ptx
from .verify import verify_module


def _write_or_print(content: str, out_path: Optional[Path], label: str) -> None:
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content, encoding="utf-8")
        print(f"[vanec] wrote {label} -> {out_path}")
    else:
        print(f"// === {label} ===")
        print(content)


def cmd_check(args: argparse.Namespace) -> int:
    try:
        prog = parse_file(args.input)
    except VaneSyntaxError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    mod = lower_to_ir(prog)
    report = verify_module(mod)
    for d in report.diagnostics:
        print(str(d), file=sys.stderr if d.severity == "error" else sys.stdout)
    for est in report.memory_estimates.values():
        print(f"[vanec] {est.summary()}")
    if not report.ok:
        print(f"[vanec] FAILED with {len(report.errors)} error(s)", file=sys.stderr)
        return 1
    print(
        f"[vanec] OK: {args.input} verified ({len(mod.archs)} arch, {len(mod.kernels)} kernel, "
        f"{len(mod.schedules)} schedule, {len(mod.verifications)} verify)"
    )
    return 0


def cmd_fmt(args: argparse.Namespace) -> int:
    try:
        prog = parse_file(args.input)
    except VaneSyntaxError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(format_ast(prog), end="")
    return 0


def cmd_compile(args: argparse.Namespace) -> int:
    try:
        prog = parse_file(args.input)
    except VaneSyntaxError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    mod = lower_to_ir(prog)
    report = verify_module(mod)
    for d in report.diagnostics:
        print(str(d), file=sys.stderr if d.severity == "error" else sys.stdout)
    if not report.ok:
        print(f"[vanec] compilation aborted: {len(report.errors)} verification error(s)", file=sys.stderr)
        return 1

    target = args.target
    out_arg = Path(args.output) if args.output else None
    out_is_dir = out_arg is not None and (
        out_arg.is_dir()
        or str(args.output).endswith("/")
        or target in ("dual", "all")
        or args.verify_lean
        or args.lake_workspace
    )

    if target == "ese-cpp":
        if not mod.archs:
            print("[vanec] error: --target ese-cpp requires an `arch` block", file=sys.stderr)
            return 1
        for arch in mod.archs.values():
            cpp = emit_ese_cpp(
                arch,
                sched=mod.schedule_for(arch.name),
                vc=mod.verify_for(arch.name),
                mem_est=report.memory_estimates.get(arch.name),
            )
            dest = (out_arg / f"build_{arch.name.lower()}.cpp") if out_is_dir and out_arg else out_arg
            _write_or_print(cpp, dest, f"ese-cpp ({arch.name})")
        return 0

    if target == "all":
        if not mod.archs and not mod.kernels:
            print("[vanec] error: --target all requires at least one `arch` or `kernel` block", file=sys.stderr)
            return 1
        for arch in mod.archs.values():
            cpp = emit_ese_cpp(
                arch,
                sched=mod.schedule_for(arch.name),
                vc=mod.verify_for(arch.name),
                mem_est=report.memory_estimates.get(arch.name),
            )
            dest = (out_arg / f"build_{arch.name.lower()}.cpp") if out_arg else None
            _write_or_print(cpp, dest, f"ese-cpp ({arch.name})")

    kernel_targets = ("cuda", "triton", "dual", "musa", "metal", "cpu-avx", "all")
    if target in kernel_targets:
        if target != "all" and not mod.kernels:
            print(f"[vanec] error: --target {target} requires a `kernel` block", file=sys.stderr)
            return 1

        lean_artifacts: List[LeanVerifyArtifact] = []
        for kern in mod.kernels.values():
            sched = mod.schedule_for(kern.name)
            vc = mod.verify_for(kern.name)
            kstem = kern.name.lower()
            cuda_src: Optional[str] = None

            if target == "cuda":
                cuda_src = emit_cuda(kern, vc=vc, sched=sched)
                dest = (out_arg / f"{kstem}.cu") if out_is_dir and out_arg else out_arg
                _write_or_print(cuda_src, dest, f"cuda ({kern.name})")
            elif target == "triton":
                tri_src = emit_triton(kern, vc=vc, sched=sched)
                dest = (out_arg / f"{kstem}_triton.py") if out_is_dir and out_arg else out_arg
                _write_or_print(tri_src, dest, f"triton ({kern.name})")
            elif target == "dual":
                dual = emit_dual(kern, vc=vc, sched=sched)
                cuda_src = dual.cuda_source
                cu_dest = (out_arg / f"{kstem}.cu") if out_arg else None
                tr_dest = (out_arg / f"{kstem}_triton.py") if out_arg else None
                _write_or_print(dual.cuda_source, cu_dest, f"cuda ({kern.name})")
                _write_or_print(dual.triton_source, tr_dest, f"triton ({kern.name})")
            elif target == "musa":
                musa_src = emit_musa(kern, sched=sched, vc=vc)
                dest = (out_arg / f"{kstem}.mu") if out_is_dir and out_arg else out_arg
                _write_or_print(musa_src, dest, f"musa ({kern.name})")
            elif target == "metal":
                metal_src = emit_metal(kern, sched=sched, vc=vc)
                dest = (out_arg / f"{kstem}.metal") if out_is_dir and out_arg else out_arg
                _write_or_print(metal_src, dest, f"metal ({kern.name})")
            elif target == "cpu-avx":
                cpu_src = emit_cpu_avx(kern, sched=sched, vc=vc)
                dest = (out_arg / f"{kstem}_cpu_avx.cpp") if out_is_dir and out_arg else out_arg
                _write_or_print(cpu_src, dest, f"cpu-avx ({kern.name})")
            elif target == "all":
                dual = emit_dual(kern, vc=vc, sched=sched)
                cuda_src = dual.cuda_source
                musa_src = emit_musa(kern, sched=sched, vc=vc)
                metal_src = emit_metal(kern, sched=sched, vc=vc)
                cpu_src = emit_cpu_avx(kern, sched=sched, vc=vc)
                _write_or_print(dual.cuda_source, (out_arg / f"{kstem}.cu") if out_arg else None, f"cuda ({kern.name})")
                _write_or_print(dual.triton_source, (out_arg / f"{kstem}_triton.py") if out_arg else None, f"triton ({kern.name})")
                _write_or_print(musa_src, (out_arg / f"{kstem}.mu") if out_arg else None, f"musa ({kern.name})")
                _write_or_print(metal_src, (out_arg / f"{kstem}.metal") if out_arg else None, f"metal ({kern.name})")
                _write_or_print(cpu_src, (out_arg / f"{kstem}_cpu_avx.cpp") if out_arg else None, f"cpu-avx ({kern.name})")

            if args.verify_lean or args.audit_ptx or args.lake_workspace:
                if cuda_src is None:
                    cuda_src = emit_cuda(kern, vc=vc, sched=sched)
                audit = audit_cuda_and_ptx(kern, cuda_src, vc=vc, arch=args.sm, run_nvcc=not args.no_nvcc)
                for f in audit.findings:
                    status = "PASS" if f.passed else "FAIL"
                    print(f"[vanec:audit] [{status}] {f.check}: {f.detail}")
                if not audit.passed:
                    print(f"[vanec] PTX safety audit FAILED for `{kern.name}`", file=sys.stderr)
                    return 1
                if args.verify_lean or args.lake_workspace:
                    art = emit_lachesis_lean(kern, vc, audit, standalone=not args.import_lachesis)
                    lean_dest = (out_arg / f"{kstem}_lachesis.lean") if out_arg else None
                    _write_or_print(art.lean_source, lean_dest, f"lean4/lachesis ({kern.name})")
                    print(
                        f"[vanec:lean4] kernel={kern.name} lean_installed={art.lean_installed} "
                        f"lean_checked={art.lean_checked} sorry={art.has_sorry} "
                        f"elapsed={art.elapsed_sec:.2f}s"
                    )
                    if art.lean_installed and not art.lean_checked:
                        print(
                            f"[vanec:lean4] FAILED machine-checking `{kern.name}`:\n{art.lean_output}",
                            file=sys.stderr,
                        )
                        return 1
                    lean_artifacts.append(art)

        if args.lake_workspace and lean_artifacts:
            if out_arg is not None:
                ws_dir = emit_lake_workspace(lean_artifacts, out_arg / "lake_workspace", use_remote_lachesis=False)
                lake_res = run_lake_build(ws_dir)
                print(
                    f"[vanec:lake] workspace={ws_dir} lake_installed={lake_res.lake_path is not None} "
                    f"ok={lake_res.ok} sorry={lake_res.has_sorry} elapsed={lake_res.elapsed_sec:.2f}s"
                )
                if lake_res.has_sorry or (lake_res.lake_path is not None and not lake_res.ok):
                    print(f"[vanec:lake] FAILED `lake build`:\n{lake_res.output}", file=sys.stderr)
                    return 1
            else:
                with tempfile.TemporaryDirectory(prefix="vane_lake_") as td:
                    ws_dir = emit_lake_workspace(lean_artifacts, Path(td) / "lake_workspace", use_remote_lachesis=False)
                    lake_res = run_lake_build(ws_dir)
                    print(
                        f"[vanec:lake] workspace={ws_dir} lake_installed={lake_res.lake_path is not None} "
                        f"ok={lake_res.ok} sorry={lake_res.has_sorry} elapsed={lake_res.elapsed_sec:.2f}s"
                    )
                    if lake_res.has_sorry or (lake_res.lake_path is not None and not lake_res.ok):
                        print(f"[vanec:lake] FAILED `lake build`:\n{lake_res.output}", file=sys.stderr)
                        return 1

        return 0

    print(f"[vanec] unsupported target: {target}", file=sys.stderr)
    return 2


def cmd_build(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    try:
        prog = parse_file(in_path)
    except VaneSyntaxError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    mod = lower_to_ir(prog)
    report = verify_module(mod)
    for d in report.diagnostics:
        print(str(d), file=sys.stderr if d.severity == "error" else sys.stdout)
    if not report.ok:
        print(f"[vanec:build] aborted: {len(report.errors)} verification error(s)", file=sys.stderr)
        return 1

    if not mod.archs and not mod.kernels:
        print("[vanec:build] error: input file contains no `arch` or `kernel` declaration", file=sys.stderr)
        return 1

    out_dir = Path(args.output) if args.output else (Path.cwd() / "build_vane" / in_path.stem)
    ese_root_str = args.ese_root or os.environ.get("ESE_ROOT", "").strip()
    ese_root = Path(ese_root_str) if ese_root_str else None

    if mod.archs:
        if ese_root is not None:
            res = compile_and_link_ese_arch(
                in_path,
                out_dir,
                ese_root=ese_root,
                run_harness=bool(args.run),
            )
            if not res.ok:
                for err in res.errors:
                    print(f"[vanec:build] ERROR: {err}", file=sys.stderr)
                return 1
            print(
                f"[vanec:build] arch={res.name} compiled={res.compiled} linked={res.linked} "
                f"harness_ran={res.harness_ran}"
            )
            print(f"[vanec:build]   source : {res.source_path}")
            print(f"[vanec:build]   cmake  : {res.cmake_path}")
            if res.object_path:
                print(f"[vanec:build]   object : {res.object_path}")
            if res.binary_path:
                print(f"[vanec:build]   binary : {res.binary_path}")
            if res.harness_json is not None:
                print(f"[vanec:build]   harness: {json.dumps(res.harness_json)}")
        else:
            res = stage_ese_arch(in_path, out_dir)
            if not res.ok:
                for err in res.errors:
                    print(f"[vanec:build] ERROR: {err}", file=sys.stderr)
                return 1
            print(f"[vanec:build] staged arch={res.name} -> {res.out_dir}")
            print(f"[vanec:build]   source : {res.source_path}")
            print(f"[vanec:build]   cmake  : {res.cmake_path}")
            print(f"[vanec:build]   harness: {res.harness_source_path}")
            if args.run:
                print("[vanec:build] note: --run skipped because --ese-root / ESE_ROOT was not provided")

    if mod.kernels:
        kern_dir = out_dir / "kernel" if mod.archs else out_dir
        kres = stage_ese_kernel(in_path, kern_dir)
        if not kres.ok:
            for err in kres.errors:
                print(f"[vanec:build] ERROR: {err}", file=sys.stderr)
            return 1
        print(f"[vanec:build] staged kernel={kres.name} -> {kres.out_dir}")
        print(f"[vanec:build]   cuda   : {kres.source_path}")
        print(f"[vanec:build]   cmake  : {kres.cmake_path}")

    return 0


def cmd_parity(args: argparse.Namespace) -> int:
    try:
        res = run_kernel_parity(
            Path(args.input),
            sm=args.sm,
            iters=args.iters,
            run_cpu_avx=bool(args.cpu_avx),
        )
    except VaneSyntaxError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"[vanec:parity] error: {exc}", file=sys.stderr)
        return 1

    print(format_parity_table(res))
    return 0 if res.passed else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vanec",
        description="Vane (.vane) Halide-style Sparse Streaming & GPU Kernel Compiler for ESE",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_chk = sub.add_parser("check", help="Parse, lower to IR, and run static verification + memory estimator")
    p_chk.add_argument("input", help="Path to .vane source file")
    p_chk.set_defaults(func=cmd_check)

    p_fmt = sub.add_parser("fmt", help="Parse and round-trip pretty-print a .vane source file")
    p_fmt.add_argument("input", help="Path to .vane source file")
    p_fmt.set_defaults(func=cmd_fmt)

    p_cmp = sub.add_parser(
        "compile",
        help="Compile a .vane file to ESE C++, CUDA, Triton, Dual, MUSA, Metal, CPU-AVX, or all + Lean 4 Lachesis",
    )
    p_cmp.add_argument("input", help="Path to .vane source file")
    p_cmp.add_argument(
        "--target",
        choices=["ese-cpp", "cuda", "triton", "dual", "musa", "metal", "cpu-avx", "all"],
        default="dual",
        help="Compilation target backend",
    )
    p_cmp.add_argument("-o", "--output", default=None, help="Output file or directory")
    p_cmp.add_argument(
        "--verify-lean",
        action="store_true",
        help="Emit Lean 4 / Lachesis formal proof obligations, run PTX audit, and machine-check with Lean 4",
    )
    p_cmp.add_argument(
        "--lake-workspace",
        action="store_true",
        help="Emit a self-contained Lean 4 Lake workspace and run `lake build`",
    )
    p_cmp.add_argument("--audit-ptx", action="store_true", help="Run static PTX/CUDA 0-spill & barrier safety audit")
    p_cmp.add_argument("--sm", default="sm_86", help="Target CUDA SM architecture for nvcc PTX audit (default: sm_86)")
    p_cmp.add_argument("--no-nvcc", action="store_true", help="Skip invoking nvcc during PTX audit")
    p_cmp.add_argument("--import-lachesis", action="store_true", help="Emit `import Lachesis.PTX.*` headers instead of standalone prelude")
    p_cmp.set_defaults(func=cmd_compile)

    p_bld = sub.add_parser(
        "build",
        help="Stage ESE CMake/C++/CUDA integration artifacts, and optionally compile, link, and run against ESE",
    )
    p_bld.add_argument("input", help="Path to .vane source file")
    p_bld.add_argument(
        "--ese-root",
        default=None,
        help="Path to live ESE checkout (defaults to ESE_ROOT env var if set); compiles & links arch targets",
    )
    p_bld.add_argument("-o", "--output", default=None, help="Output directory for staged/built artifacts")
    p_bld.add_argument(
        "--run",
        action="store_true",
        help="Execute the linked ESE C++ verification harness after compiling & linking",
    )
    p_bld.set_defaults(func=cmd_build)

    p_par = sub.add_parser(
        "parity",
        help="Run live CUDA vs Triton (+autograd) vs PyTorch FP64 numerical parity, PTX 0-spill audit, and latency benchmark",
    )
    p_par.add_argument("input", help="Path to .vane kernel source file")
    p_par.add_argument("--sm", default="sm_86", help="Target CUDA SM architecture (default: sm_86)")
    p_par.add_argument("--iters", type=int, default=10, help="Benchmark timing iterations (default: 10)")
    p_par.add_argument("--cpu-avx", action="store_true", help="Also compile and benchmark x86_64 AVX2/FMA C++17 CPU parity")
    p_par.set_defaults(func=cmd_parity)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
