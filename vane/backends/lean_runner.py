# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""Live Lean 4 + Lake formal verification runner and Lachesis PTX workspace emitter."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import List, Optional, Sequence, TYPE_CHECKING, Tuple

if TYPE_CHECKING:
    from .lachesis_lean import LeanVerifyArtifact

LACHESIS_GIT_URL = "https://github.com/builtin-pb/Lachesis"
DEFAULT_LEAN_TOOLCHAIN = "leanprover/lean4:v4.37.1"

# ---------------------------------------------------------------------------
# Clean-room Apache-2.0 Lean 4 PTX Formal Semantics (Single Source of Truth)
# Shared between standalone emitted modules and the offline `Lachesis.PTX.*`
# Lake shim library so both modes type-check identically under real Lean 4.
# ---------------------------------------------------------------------------

_PTX_SEMANTICS_BODY = """\
/-- GPU CTA launch geometry, SMEM footprint, register-spill count, and PTX barrier profile. -/
structure PTXGridSpec where
  blockDimX          : Nat
  hiddenDim          : Nat
  quantGroupSize     : Nat
  smemBytes          : Nat
  localSpillBytes    : Nat
  barrierCount       : Nat
  predicatedBarriers : Nat
  deriving Repr, DecidableEq

/-- Canonical 1D linear thread index `bid * blockDimX + tid`. -/
def PTXGridSpec.linearIdx (g : PTXGridSpec) (bid tid : Nat) : Nat :=
  bid * g.blockDimX + tid

/-- PTX `.local` stack / register-spill frame equals zero bytes. -/
def PTXGridSpec.zeroRegisterSpill (g : PTXGridSpec) : Prop :=
  g.localSpillBytes = 0

/--
  Exact rational-scaled Higham FP32 rounding-error contract.
  IEEE-754 binary32 unit roundoff is `u = 2^(-24) = 1 / 16777216`.
  Higham's bound `gamma_n = n * u / (1 - n * u) = n / (2^24 - n)` satisfies
  `gamma_n <= eps_scaled / epsScale` iff
  `n < 2^24` and `n * epsScale <= eps_scaled * (2^24 - n)`.
-/
structure FPErrorContract where
  reductionTerms       : Nat
  ieee754InvU          : Nat := 16777216
  epsScale             : Nat := 1000000000000
  contractEpsFwdScaled : Nat
  contractEpsBwdScaled : Nat
  deriving Repr, DecidableEq

/-- Forward-pass Higham gamma_n bound against `.vane` verify contract `fp_error(fwd)`. -/
def FPErrorContract.withinFwdBound (c : FPErrorContract) : Prop :=
  c.reductionTerms < c.ieee754InvU ∧
  c.reductionTerms * c.epsScale ≤ c.contractEpsFwdScaled * (c.ieee754InvU - c.reductionTerms)

/-- Backward-pass Higham gamma_n bound against `.vane` verify contract `fp_error(bwd)`. -/
def FPErrorContract.withinBwdBound (c : FPErrorContract) : Prop :=
  c.reductionTerms < c.ieee754InvU ∧
  c.reductionTerms * c.epsScale ≤ c.contractEpsBwdScaled * (c.ieee754InvU - c.reductionTerms)"""

_PTX_MEMORY_MODEL_BODY = """\
/-- Contiguous byte region inside CTA shared memory or device global memory. -/
structure MemRegion where
  name       : String
  baseOffset : Nat
  byteLen    : Nat
  deriving Repr, DecidableEq

/-- Two memory regions occupy strictly non-overlapping byte ranges. -/
def MemRegion.disjoint (a b : MemRegion) : Prop :=
  a.baseOffset + a.byteLen ≤ b.baseOffset ∨ b.baseOffset + b.byteLen ≤ a.baseOffset

/-- A memory region fits completely within `0 .. capacity - 1`. -/
def MemRegion.inBounds (r : MemRegion) (capacity : Nat) : Prop :=
  r.baseOffset + r.byteLen ≤ capacity

/-- Shared memory footprint is 16-byte aligned and within Ampere `sm_86` 96 KiB limit. -/
def PTXGridSpec.smemAligned16 (g : PTXGridSpec) : Prop :=
  g.smemBytes % 16 = 0 ∧ g.smemBytes ≤ 98304

/--
  Thread-grid memory bounds safety:
  For any valid thread `(bid, tid)` in the launch grid (`tid < blockDimX`, `bid < gridDim`),
  its linear address `idx = bid * blockDimX + tid` stays strictly below `gridDim * blockDimX`,
  uniquely recovers `(bid, tid)` via integer division and modulo, and when guarded by
  `idx < len` remains strictly below `min len (gridDim * blockDimX)`.
-/
def PTXGridSpec.boundsSafe (g : PTXGridSpec) (tid bid gridDim len : Nat) : Prop :=
  tid < g.blockDimX → bid < gridDim →
  let idx := g.linearIdx bid tid
  idx < gridDim * g.blockDimX ∧
  idx / g.blockDimX = bid ∧
  idx % g.blockDimX = tid ∧
  (idx < len → idx < min len (gridDim * g.blockDimX))"""

_PTX_BARRIER_BODY = """\
/-- Every PTX `bar.sync` executes unpredicated across all CTA threads (zero divergent barriers). -/
def PTXGridSpec.barrierUniform (g : PTXGridSpec) : Prop :=
  g.predicatedBarriers = 0

/--
  CTA and grid data-race freedom:
  Any two distinct threads `(bid1, tid1) != (bid2, tid2)` map to strictly distinct linear output
  indices (disjoint ownership), and all shared-memory phases are separated by uniform `bar.sync`.
-/
def PTXGridSpec.noDataRace (g : PTXGridSpec) (bid1 tid1 bid2 tid2 : Nat) : Prop :=
  tid1 < g.blockDimX → tid2 < g.blockDimX →
  (bid1 ≠ bid2 ∨ tid1 ≠ tid2) →
  g.linearIdx bid1 tid1 ≠ g.linearIdx bid2 tid2 ∧ g.predicatedBarriers = 0"""

STANDALONE_PRELUDE_LEAN = "\n\n".join(
    [
        "/- Clean-room Lean 4 interface matching Apache-2.0 `builtin-pb/Lachesis` PTX formal semantics. -/",
        _PTX_SEMANTICS_BODY,
        _PTX_MEMORY_MODEL_BODY,
        _PTX_BARRIER_BODY,
    ]
)

LACHESIS_PTX_SEMANTICS_LEAN = (
    "/-\n"
    "  Clean-room Apache-2.0 Lake shim matching `builtin-pb/Lachesis` PTX formal semantics.\n"
    "  Used for offline Lake builds when upstream `builtin-pb/Lachesis` is not fetched.\n"
    "  License: Apache-2.0\n"
    "-/\n\n"
    "namespace Lachesis.PTX\n\n"
    f"{_PTX_SEMANTICS_BODY}\n\n"
    "end Lachesis.PTX\n"
)

LACHESIS_PTX_MEMORY_MODEL_LEAN = (
    "/-\n"
    "  Clean-room Apache-2.0 Lake shim for `builtin-pb/Lachesis` PTX shared/global memory model.\n"
    "  License: Apache-2.0\n"
    "-/\n\n"
    "import Lachesis.PTX.Semantics\n\n"
    "namespace Lachesis.PTX\n\n"
    f"{_PTX_MEMORY_MODEL_BODY}\n\n"
    "end Lachesis.PTX\n"
)

LACHESIS_PTX_BARRIER_LEAN = (
    "/-\n"
    "  Clean-room Apache-2.0 Lake shim for `builtin-pb/Lachesis` PTX warp-uniform barrier semantics.\n"
    "  License: Apache-2.0\n"
    "-/\n\n"
    "import Lachesis.PTX.Semantics\n"
    "import Lachesis.PTX.MemoryModel\n\n"
    "namespace Lachesis.PTX\n\n"
    f"{_PTX_BARRIER_BODY}\n\n"
    "end Lachesis.PTX\n"
)

LACHESIS_ROOT_LEAN = (
    "/-\n"
    "  Clean-room Apache-2.0 local Lachesis PTX formal-semantics root module.\n"
    "  License: Apache-2.0\n"
    "-/\n\n"
    "import Lachesis.PTX.Semantics\n"
    "import Lachesis.PTX.MemoryModel\n"
    "import Lachesis.PTX.Barrier\n"
)


@dataclass
class LeanCheckResult:
    ok: bool
    lean_installed: bool
    lean_path: Optional[str]
    lake_path: Optional[str]
    lean_version: str
    exit_code: int
    stdout: str
    stderr: str
    output: str
    has_sorry: bool
    has_native_decide: bool
    elapsed_sec: float
    command: List[str] = field(default_factory=list)


def _find_tool(name: str) -> Optional[str]:
    candidates: List[Optional[str]] = [shutil.which(name)]
    elan_home = os.environ.get("ELAN_HOME")
    if elan_home:
        candidates.append(str(Path(elan_home) / "bin" / name))
    candidates.append(str(Path.home() / ".elan" / "bin" / name))
    candidates.append(f"/usr/local/bin/{name}")

    for cand in candidates:
        if not cand:
            continue
        p = Path(cand)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return None


def find_lean_toolchain() -> Tuple[Optional[str], Optional[str]]:
    """Locate `lean` and `lake` binaries across PATH and user-local `~/.elan/bin`."""
    return _find_tool("lean"), _find_tool("lake")


@lru_cache(maxsize=8)
def detect_lean_version(lean_bin: Optional[str]) -> Tuple[str, str]:
    """Return `(raw_version_line, lean_toolchain_spec)` for an installed `lean` binary."""
    if not lean_bin:
        return "", DEFAULT_LEAN_TOOLCHAIN
    try:
        proc = subprocess.run(
            [lean_bin, "--version"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        raw = (proc.stdout or proc.stderr).strip().splitlines()[0] if (proc.stdout or proc.stderr).strip() else ""
    except (OSError, subprocess.SubprocessError):
        return "", DEFAULT_LEAN_TOOLCHAIN

    m = re.search(r"version\s+(\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?)", raw)
    if m:
        return raw, f"leanprover/lean4:v{m.group(1)}"
    return raw, DEFAULT_LEAN_TOOLCHAIN


def _strip_lean_comments_and_strings(src: str) -> str:
    """Strip Lean 4 nested block comments `/- ... -/`, `-- ...` line comments, and string literals."""
    out: List[str] = []
    i = 0
    n = len(src)
    block_depth = 0
    in_string = False

    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue

        if in_string:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_string = False
            elif ch == "\n":
                out.append("\n")
            i += 1
            continue

        if ch == "/" and nxt == "-":
            block_depth = 1
            out.append(" ")
            i += 2
            continue
        if ch == "-" and nxt == "-":
            out.append(" ")
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(" ")
            i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def source_contains_sorry(lean_source: str) -> bool:
    """Return True if Lean 4 proof code (outside comments/strings) uses `sorry` or `admit`."""
    cleaned = _strip_lean_comments_and_strings(lean_source)
    return bool(re.search(r"\b(?:sorry|admit)\b", cleaned))


def source_contains_native_decide(lean_source: str) -> bool:
    """Return True if Lean 4 proof code (outside comments/strings) uses `native_decide`."""
    cleaned = _strip_lean_comments_and_strings(lean_source)
    return bool(re.search(r"\bnative_decide\b", cleaned))


def _env_with_toolchain(lean_bin: Optional[str], lake_bin: Optional[str], lean_path: Optional[str] = None) -> dict[str, str]:
    env = os.environ.copy()
    extra_dirs: List[str] = []
    for binary in (lean_bin, lake_bin):
        if binary:
            parent = str(Path(binary).parent)
            if parent not in extra_dirs:
                extra_dirs.append(parent)
    if extra_dirs:
        existing = env.get("PATH", "")
        env["PATH"] = os.pathsep.join(extra_dirs + ([existing] if existing else []))
    if lean_path:
        existing_lp = env.get("LEAN_PATH", "")
        env["LEAN_PATH"] = os.pathsep.join([lean_path] + ([existing_lp] if existing_lp else []))
    return env


def emit_lachesis_ptx_shim(out_dir: Path) -> List[Path]:
    """Write the clean-room Apache-2.0 offline `Lachesis.PTX.*` Lake library shim into `out_dir`."""
    out_dir = Path(out_dir)
    ptx_dir = out_dir / "Lachesis" / "PTX"
    ptx_dir.mkdir(parents=True, exist_ok=True)

    files = [
        (ptx_dir / "Semantics.lean", LACHESIS_PTX_SEMANTICS_LEAN),
        (ptx_dir / "MemoryModel.lean", LACHESIS_PTX_MEMORY_MODEL_LEAN),
        (ptx_dir / "Barrier.lean", LACHESIS_PTX_BARRIER_LEAN),
        (out_dir / "Lachesis.lean", LACHESIS_ROOT_LEAN),
    ]
    written: List[Path] = []
    for path, content in files:
        path.write_text(content, encoding="utf-8")
        written.append(path)
    return written


def _compile_lachesis_shim_oleans(lean_bin: str, work_dir: Path, olean_dir: Path, env: dict[str, str], timeout: int) -> Optional[subprocess.CompletedProcess[str]]:
    """Compile the 3 `Lachesis.PTX.*` shim modules into `.olean` files for direct `lean` checking."""
    emit_lachesis_ptx_shim(work_dir)
    (olean_dir / "Lachesis" / "PTX").mkdir(parents=True, exist_ok=True)
    for mod in ("Semantics", "MemoryModel", "Barrier"):
        src = work_dir / "Lachesis" / "PTX" / f"{mod}.lean"
        out = olean_dir / "Lachesis" / "PTX" / f"{mod}.olean"
        proc = subprocess.run(
            [lean_bin, "-R", str(work_dir), "-DwarningAsError=true", "-o", str(out), str(src)],
            cwd=work_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            return proc
    return None


def _safe_file_stem(name: str) -> str:
    stem = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in name)
    return stem or "VaneKernel"


def _lake_module_name(kernel_name: str) -> str:
    """Convert a kernel identifier (e.g. `rmsnorm_swiglu_int4`) into a clean Lean module name."""
    parts = [p for p in re.split(r"[^0-9A-Za-z]+", kernel_name) if p]
    if not parts:
        return "VaneKernel"
    camel = "".join(p[:1].upper() + p[1:] for p in parts)
    if camel[0].isdigit():
        camel = f"K{camel}"
    return camel


def check_lean_source(
    lean_source: str,
    module_name: str,
    timeout: int = 60,
    *,
    warning_as_error: bool = True,
    with_lachesis_shim: Optional[bool] = None,
) -> LeanCheckResult:
    """Type-check Lean 4 proof source using the live `lean` compiler and verify zero `sorry`."""
    t0 = time.monotonic()
    lean_bin, lake_bin = find_lean_toolchain()
    lean_ver, _ = detect_lean_version(lean_bin)
    has_sorry = source_contains_sorry(lean_source)
    has_native_decide = source_contains_native_decide(lean_source)

    if lean_bin is None:
        return LeanCheckResult(
            ok=False,
            lean_installed=False,
            lean_path=None,
            lake_path=lake_bin,
            lean_version="",
            exit_code=-1,
            stdout="",
            stderr="",
            output="lean binary not installed; emitted Lean 4 module + passed static PTX safety audit",
            has_sorry=has_sorry,
            has_native_decide=has_native_decide,
            elapsed_sec=time.monotonic() - t0,
            command=[],
        )

    if has_sorry:
        msg = f"Rejected `{module_name}`: Lean 4 proof source contains forbidden `sorry` or `admit`."
        return LeanCheckResult(
            ok=False,
            lean_installed=True,
            lean_path=lean_bin,
            lake_path=lake_bin,
            lean_version=lean_ver,
            exit_code=1,
            stdout="",
            stderr=msg,
            output=msg,
            has_sorry=True,
            has_native_decide=has_native_decide,
            elapsed_sec=time.monotonic() - t0,
            command=[lean_bin],
        )

    needs_shim = with_lachesis_shim if with_lachesis_shim is not None else ("import Lachesis.PTX." in lean_source)
    stem = _safe_file_stem(module_name)

    with tempfile.TemporaryDirectory(prefix="vane_lean_") as td:
        td_path = Path(td)
        olean_dir = td_path / ".olean"
        env = _env_with_toolchain(lean_bin, lake_bin, lean_path=str(olean_dir) if needs_shim else None)

        try:
            if needs_shim:
                shim_err = _compile_lachesis_shim_oleans(lean_bin, td_path, olean_dir, env, timeout=timeout)
                if shim_err is not None:
                    combined = (shim_err.stdout + "\n" + shim_err.stderr).strip()
                    return LeanCheckResult(
                        ok=False,
                        lean_installed=True,
                        lean_path=lean_bin,
                        lake_path=lake_bin,
                        lean_version=lean_ver,
                        exit_code=shim_err.returncode,
                        stdout=shim_err.stdout,
                        stderr=shim_err.stderr,
                        output=combined or "Failed compiling Lachesis.PTX shim",
                        has_sorry=False,
                        has_native_decide=has_native_decide,
                        elapsed_sec=time.monotonic() - t0,
                        command=[lean_bin],
                    )

            lp = td_path / f"{stem}.lean"
            lp.write_text(lean_source, encoding="utf-8")
            cmd = [lean_bin]
            if warning_as_error:
                cmd.append("-DwarningAsError=true")
            cmd.append(str(lp))

            proc = subprocess.run(
                cmd,
                cwd=td_path,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            combined = "\n".join(s for s in (proc.stdout.strip(), proc.stderr.strip()) if s).strip()
            ok = proc.returncode == 0
            return LeanCheckResult(
                ok=ok,
                lean_installed=True,
                lean_path=lean_bin,
                lake_path=lake_bin,
                lean_version=lean_ver,
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                output=combined or f"lean type-check succeeded ({lean_ver})",
                has_sorry=False,
                has_native_decide=has_native_decide,
                elapsed_sec=time.monotonic() - t0,
                command=cmd,
            )
        except subprocess.TimeoutExpired as exc:
            out_s = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err_s = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            msg = f"lean type-check timed out after {timeout}s"
            return LeanCheckResult(
                ok=False,
                lean_installed=True,
                lean_path=lean_bin,
                lake_path=lake_bin,
                lean_version=lean_ver,
                exit_code=124,
                stdout=out_s,
                stderr=err_s or msg,
                output=msg,
                has_sorry=False,
                has_native_decide=has_native_decide,
                elapsed_sec=time.monotonic() - t0,
                command=[lean_bin],
            )


def emit_lake_workspace(
    artifacts: Sequence["LeanVerifyArtifact"],
    out_dir: Path,
    use_remote_lachesis: bool = False,
) -> Path:
    """
    Emit a complete, self-contained Lean 4 Lake workspace containing:
      - `lean-toolchain` (pinned to the active local Lean 4 release)
      - `lakefile.toml` (with offline `Lachesis.PTX` shim or remote `builtin-pb/Lachesis` git require)
      - `Lachesis.lean` + `Lachesis/PTX/{Semantics,MemoryModel,Barrier}.lean` (when offline)
      - `VaneLachesis/<KernelModule>.lean` for every emitted kernel verification artifact
      - `VaneLachesis.lean` root aggregator importing every kernel proof module
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lib_dir = out_dir / "VaneLachesis"
    lib_dir.mkdir(parents=True, exist_ok=True)

    lean_bin, _ = find_lean_toolchain()
    _, toolchain_spec = detect_lean_version(lean_bin)
    (out_dir / "lean-toolchain").write_text(f"{toolchain_spec}\n", encoding="utf-8")

    # Build lakefile.toml with exact upstream builtin-pb/Lachesis documentation
    lake_lines: List[str] = [
        "# Auto-generated by vanec (Vane v0.2) --verify-lean Lake workspace generator",
        "# License: Apache-2.0",
        "#",
        "# Upstream Apache-2.0 builtin-pb/Lachesis Lake configuration:",
        "#   lakefile.lean syntax:",
        f'#     require lachesis from git "{LACHESIS_GIT_URL}"',
        "#   lakefile.toml syntax:",
        "#     [[require]]",
        '#     name = "lachesis"',
        f'#     git = "{LACHESIS_GIT_URL}"',
        '#     rev = "main"',
        "",
        'name = "vane_lachesis"',
        'version = "0.2.0"',
        'defaultTargets = ["VaneLachesis"]',
        "",
        "[leanOptions]",
        "warningAsError = true",
        "",
    ]

    if use_remote_lachesis:
        lake_lines.extend(
            [
                "[[require]]",
                'name = "lachesis"',
                f'git = "{LACHESIS_GIT_URL}"',
                'rev = "main"',
                "",
            ]
        )
    else:
        emit_lachesis_ptx_shim(out_dir)
        lake_lines.extend(
            [
                "[[lean_lib]]",
                'name = "Lachesis"',
                "",
            ]
        )

    lake_lines.extend(
        [
            "[[lean_lib]]",
            'name = "VaneLachesis"',
            "",
        ]
    )
    (out_dir / "lakefile.toml").write_text("\n".join(lake_lines), encoding="utf-8")

    # Emit each kernel proof module under VaneLachesis/
    seen_mods: set[str] = set()
    imported_mods: List[str] = []
    for art in artifacts:
        base_mod = _lake_module_name(art.kernel_name)
        mod_name = base_mod
        suffix = 2
        while mod_name in seen_mods:
            mod_name = f"{base_mod}_{suffix}"
            suffix += 1
        seen_mods.add(mod_name)
        imported_mods.append(mod_name)
        (lib_dir / f"{mod_name}.lean").write_text(art.lean_source, encoding="utf-8")

    # Root VaneLachesis.lean importing every proof module (and offline Lachesis shim)
    root_lines: List[str] = [
        "/-",
        "  VaneLachesis root verification bundle.",
        "  Building this library machine-checks every emitted Vane kernel proof module.",
        "  License: Apache-2.0",
        "-/",
        "",
    ]
    if not use_remote_lachesis:
        root_lines.append("import Lachesis")
    for mod_name in imported_mods:
        root_lines.append(f"import VaneLachesis.{mod_name}")
    root_lines.append("")
    (out_dir / "VaneLachesis.lean").write_text("\n".join(root_lines), encoding="utf-8")

    return out_dir


def run_lake_build(workspace_dir: Path, timeout: int = 120) -> LeanCheckResult:
    """Audit all `.lean` files in `workspace_dir` for zero `sorry`, then execute `lake build`."""
    t0 = time.monotonic()
    workspace_dir = Path(workspace_dir)
    lean_bin, lake_bin = find_lean_toolchain()
    lean_ver, _ = detect_lean_version(lean_bin)

    # Audit every `.lean` source file in workspace (skipping `.lake/` cache dir)
    sorry_files: List[str] = []
    has_native_decide = False
    for lp in sorted(workspace_dir.rglob("*.lean")):
        if ".lake" in lp.parts:
            continue
        text = lp.read_text(encoding="utf-8")
        if source_contains_sorry(text):
            sorry_files.append(str(lp.relative_to(workspace_dir)))
        if source_contains_native_decide(text):
            has_native_decide = True

    if sorry_files:
        msg = f"Rejected Lake workspace: forbidden `sorry`/`admit` found in {', '.join(sorry_files)}"
        return LeanCheckResult(
            ok=False,
            lean_installed=lean_bin is not None,
            lean_path=lean_bin,
            lake_path=lake_bin,
            lean_version=lean_ver,
            exit_code=1,
            stdout="",
            stderr=msg,
            output=msg,
            has_sorry=True,
            has_native_decide=has_native_decide,
            elapsed_sec=time.monotonic() - t0,
            command=[lake_bin or "lake", "build"],
        )

    if lake_bin is None:
        return LeanCheckResult(
            ok=False,
            lean_installed=lean_bin is not None,
            lean_path=lean_bin,
            lake_path=None,
            lean_version=lean_ver,
            exit_code=-1,
            stdout="",
            stderr="",
            output="lake binary not installed; cannot execute `lake build`",
            has_sorry=False,
            has_native_decide=has_native_decide,
            elapsed_sec=time.monotonic() - t0,
            command=[],
        )

    env = _env_with_toolchain(lean_bin, lake_bin)
    cmd = [lake_bin, "build"]
    try:
        proc = subprocess.run(
            cmd,
            cwd=workspace_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        combined = "\n".join(s for s in (proc.stdout.strip(), proc.stderr.strip()) if s).strip()
        return LeanCheckResult(
            ok=proc.returncode == 0,
            lean_installed=True,
            lean_path=lean_bin,
            lake_path=lake_bin,
            lean_version=lean_ver,
            exit_code=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            output=combined or "lake build succeeded",
            has_sorry=False,
            has_native_decide=has_native_decide,
            elapsed_sec=time.monotonic() - t0,
            command=cmd,
        )
    except subprocess.TimeoutExpired as exc:
        out_s = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err_s = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        msg = f"lake build timed out after {timeout}s"
        return LeanCheckResult(
            ok=False,
            lean_installed=True,
            lean_path=lean_bin,
            lake_path=lake_bin,
            lean_version=lean_ver,
            exit_code=124,
            stdout=out_s,
            stderr=err_s or msg,
            output=msg,
            has_sorry=False,
            has_native_decide=has_native_decide,
            elapsed_sec=time.monotonic() - t0,
            command=cmd,
        )
