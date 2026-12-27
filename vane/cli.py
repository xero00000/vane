# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""CLI entry point for `vanec` (Vane compiler)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List, Optional

from .backends.ese_cpp import emit_ese_cpp
from .backends.lachesis_lean import emit_lachesis_lean
from .backends.zero_tim import emit_cuda, emit_dual, emit_triton
from .ir import lower_to_ir
from .lexer import VaneSyntaxError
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
    print(f"[vanec] OK: {args.input} verified ({len(mod.archs)} arch, {len(mod.kernels)} kernel, "
          f"{len(mod.schedules)} schedule, {len(mod.verifications)} verify)")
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
    out_is_dir = out_arg is not None and (out_arg.is_dir() or str(args.output).endswith("/") or target == "dual" or args.verify_lean)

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

    if target in ("cuda", "triton", "dual"):
        if not mod.kernels:
            print(f"[vanec] error: --target {target} requires a `kernel` block", file=sys.stderr)
            return 1
        for kern in mod.kernels.values():
            vc = mod.verify_for(kern.name)
            cuda_src = None
            if target == "cuda":
                cuda_src = emit_cuda(kern, vc)
                dest = (out_arg / f"{kern.name.lower()}.cu") if out_is_dir and out_arg else out_arg
                _write_or_print(cuda_src, dest, f"cuda ({kern.name})")
            elif target == "triton":
                tri_src = emit_triton(kern, vc)
                dest = (out_arg / f"{kern.name.lower()}_triton.py") if out_is_dir and out_arg else out_arg
                _write_or_print(tri_src, dest, f"triton ({kern.name})")
            else:
                dual = emit_dual(kern, vc)
                cuda_src = dual.cuda_source
                cu_dest = (out_arg / f"{kern.name.lower()}.cu") if out_arg else None
                tr_dest = (out_arg / f"{kern.name.lower()}_triton.py") if out_arg else None
                _write_or_print(dual.cuda_source, cu_dest, f"cuda ({kern.name})")
                _write_or_print(dual.triton_source, tr_dest, f"triton ({kern.name})")

            if args.verify_lean or args.audit_ptx:
                if cuda_src is None:
                    cuda_src = emit_cuda(kern, vc)
                audit = audit_cuda_and_ptx(kern, cuda_src, vc=vc, arch=args.sm, run_nvcc=not args.no_nvcc)
                for f in audit.findings:
                    status = "PASS" if f.passed else "FAIL"
                    print(f"[vanec:audit] [{status}] {f.check}: {f.detail}")
                if not audit.passed:
                    print(f"[vanec] PTX safety audit FAILED for `{kern.name}`", file=sys.stderr)
                    return 1
                if args.verify_lean:
                    art = emit_lachesis_lean(kern, vc, audit, standalone=not args.import_lachesis)
                    lean_dest = (out_arg / f"{kern.name.lower()}_lachesis.lean") if out_arg else None
                    _write_or_print(art.lean_source, lean_dest, f"lean4/lachesis ({kern.name})")
        return 0

    print(f"[vanec] unsupported target: {target}", file=sys.stderr)
    return 2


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

    p_cmp = sub.add_parser("compile", help="Compile a .vane file to ESE C++, CUDA, Triton, Dual, and/or Lean 4 Lachesis")
    p_cmp.add_argument("input", help="Path to .vane source file")
    p_cmp.add_argument(
        "--target",
        choices=["ese-cpp", "cuda", "triton", "dual"],
        default="dual",
        help="Compilation target backend",
    )
    p_cmp.add_argument("-o", "--output", default=None, help="Output file or directory")
    p_cmp.add_argument("--verify-lean", action="store_true", help="Emit Lean 4 / Lachesis formal proof obligations + run PTX audit")
    p_cmp.add_argument("--audit-ptx", action="store_true", help="Run static PTX/CUDA 0-spill & barrier safety audit")
    p_cmp.add_argument("--sm", default="sm_86", help="Target CUDA SM architecture for nvcc PTX audit (default: sm_86)")
    p_cmp.add_argument("--no-nvcc", action="store_true", help="Skip invoking nvcc during PTX audit")
    p_cmp.add_argument("--import-lachesis", action="store_true", help="Emit `import Lachesis.PTX.*` headers instead of standalone prelude")
    p_cmp.set_defaults(func=cmd_compile)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
