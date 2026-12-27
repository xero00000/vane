# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the Execution-Verified Vane Training Corpus Generator (`vane/corpus.py`)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional, Set

import pytest

from vane.backends.lean_runner import find_lean_toolchain
from vane.corpus import CorpusStats, generate_verified_corpus
from vane.ir import lower_to_ir
from vane.parser import format_ast, parse_source
from vane.ptx_audit import find_nvcc
from vane.verify import verify_module

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_JSONL = ROOT / "examples" / "corpus" / "vane_verified_sample.jsonl"
SAMPLE_MANIFEST = ROOT / "examples" / "corpus" / "MANIFEST.json"

REQUIRED_TOP_KEYS = {"id", "task", "prompt", "response", "vane_source", "verification", "metadata"}
REQUIRED_TASKS = {"arch_synthesis", "kernel_synthesis", "schedule_optimization", "compiler_repair"}
REQUIRED_VERIFICATION_KEYS = {
    "vanec_check",
    "roundtrip_fmt",
    "ese_cpp_emitted",
    "ssa_ad_verified",
    "cuda_triton_emitted",
    "multi_target_emitted",
    "nvcc_ptx_zero_spill",
    "lean4_machine_checked",
}


def _resolve_ese_root() -> Optional[Path]:
    env_val = os.environ.get("ESE_ROOT")
    if env_val is not None:
        if not env_val.strip():
            return None
        p = Path(env_val)
        return p if p.is_dir() else None
    sibling = Path(__file__).resolve().parents[2] / "expert-streaming-engine"
    return sibling if sibling.is_dir() else None


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [json.loads(ln) for ln in lines]


def test_generate_verified_corpus_minibatch_live(tmp_path: Path) -> None:
    """Fast 24-record mini-batch verifying live nvcc, Lean 4, g++, schema, dedup, and 100% pass rate."""
    out_path = tmp_path / "mini_corpus.jsonl"
    ese_root = _resolve_ese_root()

    stats = generate_verified_corpus(
        output_path=out_path,
        count=24,
        seed=42,
        nvcc_sample=6,
        lean_sample=4,
        gpp_sample=4,
        ese_root=ese_root,
    )

    assert isinstance(stats, CorpusStats)
    assert stats.total_requested == 24
    assert stats.total_generated == 24
    assert stats.unique_sha256 == 24
    assert stats.vanec_check_passed == 24
    assert stats.vanec_check_total == 24
    assert stats.roundtrip_fmt_passed == 24
    assert stats.nvcc_ptx_failed == 0
    assert stats.lean4_failed == 0
    assert stats.ese_cpp_gpp_failed == 0

    if find_nvcc() is not None:
        assert stats.nvcc_ptx_checked == 6
        assert stats.nvcc_ptx_passed == 6
    lean_bin, _ = find_lean_toolchain()
    if lean_bin is not None:
        assert stats.lean4_checked == 4
        assert stats.lean4_passed == 4
    if ese_root is not None and shutil.which("g++") is not None:
        assert stats.ese_cpp_gpp_checked == 4
        assert stats.ese_cpp_gpp_passed == 4

    # All 4 task families covered
    assert set(stats.task_counts.keys()) == REQUIRED_TASKS
    assert sum(stats.task_counts.values()) == 24

    # Validate JSONL records, schema, uniqueness, and live parse+verify
    records = _load_jsonl(out_path)
    assert len(records) == 24

    seen_ids: Set[str] = set()
    seen_sha: Set[str] = set()
    nvcc_true = 0
    lean_true = 0
    gpp_true = 0

    for idx, rec in enumerate(records, start=1):
        assert REQUIRED_TOP_KEYS.issubset(rec.keys())
        assert rec["id"] == f"vane_{idx:06d}"
        assert rec["id"] not in seen_ids
        seen_ids.add(rec["id"])

        assert rec["task"] in REQUIRED_TASKS
        assert isinstance(rec["prompt"], str) and len(rec["prompt"]) > 40
        assert isinstance(rec["response"], str) and "```vane\n" in rec["response"]
        assert isinstance(rec["vane_source"], str) and len(rec["vane_source"]) > 40

        ver = rec["verification"]
        assert REQUIRED_VERIFICATION_KEYS.issubset(ver.keys())
        assert ver["vanec_check"] is True
        assert ver["roundtrip_fmt"] is True

        # No record may contain a False verification gate
        for gate_name, gate_val in ver.items():
            assert gate_val in (True, None), f"Unexpected failed gate {gate_name}={gate_val!r} on {rec['id']}"

        if ver["nvcc_ptx_zero_spill"] is True:
            nvcc_true += 1
        if ver["lean4_machine_checked"] is True:
            lean_true += 1
        if ver.get("ese_cpp_gpp_checked") is True:
            gpp_true += 1

        prog = parse_source(rec["vane_source"])
        canonical = format_ast(prog)
        sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        assert sha not in seen_sha, f"Duplicate canonical SHA-256 detected at {rec['id']}"
        seen_sha.add(sha)
        assert rec["metadata"]["canonical_sha256"] == sha

        rep = verify_module(lower_to_ir(prog))
        assert rep.ok, f"{rec['id']} ({rec['task']}) failed verify_module: {rep.errors}"

    assert nvcc_true == stats.nvcc_ptx_passed
    assert lean_true == stats.lean4_passed
    assert gpp_true == stats.ese_cpp_gpp_passed

    # Validate companion MANIFEST.json
    manifest_path = out_path.parent / "MANIFEST.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["license"] == "Apache-2.0"
    assert manifest["total_generated"] == 24
    assert manifest["unique_sha256"] == 24
    assert manifest["verification_summary"]["vanec_check"]["pass_rate"] == 100.0
    assert manifest["verification_summary"]["roundtrip_fmt"]["pass_rate"] == 100.0

    print(
        f"\n  [CORPUS:mini24] generated={stats.total_generated} unique={stats.unique_sha256} "
        f"tasks={stats.task_counts} nvcc={stats.nvcc_ptx_passed}/{stats.nvcc_ptx_checked} "
        f"lean4={stats.lean4_passed}/{stats.lean4_checked} "
        f"gpp={stats.ese_cpp_gpp_passed}/{stats.ese_cpp_gpp_checked} elapsed={stats.elapsed_sec:.2f}s"
    )


def test_deterministic_reproducibility(tmp_path: Path) -> None:
    """Running with the same seed reproduces identical canonical SHA-256 programs."""
    out_a = tmp_path / "run_a" / "corpus.jsonl"
    out_b = tmp_path / "run_b" / "corpus.jsonl"

    stats_a = generate_verified_corpus(out_a, count=12, seed=123, nvcc_sample=0, lean_sample=0, gpp_sample=0)
    stats_b = generate_verified_corpus(out_b, count=12, seed=123, nvcc_sample=0, lean_sample=0, gpp_sample=0)

    assert stats_a.corpus_sha256 == stats_b.corpus_sha256
    recs_a = _load_jsonl(out_a)
    recs_b = _load_jsonl(out_b)
    assert [r["metadata"]["canonical_sha256"] for r in recs_a] == [r["metadata"]["canonical_sha256"] for r in recs_b]
    assert [r["task"] for r in recs_a] == [r["task"] for r in recs_b]


def test_checked_in_verified_sample_corpus() -> None:
    """Every record in examples/corpus/vane_verified_sample.jsonl parses, verifies, and round-trips cleanly."""
    assert SAMPLE_JSONL.is_file(), f"Missing checked-in sample corpus: {SAMPLE_JSONL}"
    assert SAMPLE_MANIFEST.is_file(), f"Missing checked-in sample manifest: {SAMPLE_MANIFEST}"

    records = _load_jsonl(SAMPLE_JSONL)
    manifest = json.loads(SAMPLE_MANIFEST.read_text(encoding="utf-8"))

    assert len(records) == 60
    assert manifest["total_generated"] == 60
    assert manifest["unique_sha256"] == 60
    assert manifest["verification_summary"]["vanec_check"]["pass_rate"] == 100.0
    assert manifest["verification_summary"]["roundtrip_fmt"]["pass_rate"] == 100.0

    seen_sha: Set[str] = set()
    task_counts: Dict[str, int] = {}
    kernel_records = 0
    kernel_nvcc_ok = 0
    kernel_lean_ok = 0

    for rec in records:
        assert REQUIRED_TOP_KEYS.issubset(rec.keys())
        ver = rec["verification"]
        assert REQUIRED_VERIFICATION_KEYS.issubset(ver.keys())
        assert ver["vanec_check"] is True
        assert ver["roundtrip_fmt"] is True

        task_counts[rec["task"]] = task_counts.get(rec["task"], 0) + 1

        prog = parse_source(rec["vane_source"])
        mod = lower_to_ir(prog)
        rep = verify_module(mod)
        assert rep.ok, f"Sample record {rec['id']} ({rec['task']}) failed verify_module: {rep.errors}"

        rt = format_ast(prog)
        rep_rt = verify_module(lower_to_ir(parse_source(rt)))
        assert rep_rt.ok, f"Sample record {rec['id']} failed format_ast round-trip: {rep_rt.errors}"

        sha = hashlib.sha256(rt.encode("utf-8")).hexdigest()
        assert sha not in seen_sha, f"Duplicate SHA-256 in checked-in sample at {rec['id']}"
        seen_sha.add(sha)

        if mod.kernels:
            kernel_records += 1
            assert ver["cuda_triton_emitted"] is True
            assert ver["multi_target_emitted"] is True
            assert ver["nvcc_ptx_zero_spill"] is True
            assert ver["lean4_machine_checked"] is True
            kernel_nvcc_ok += 1
            kernel_lean_ok += 1
        if mod.archs:
            assert ver["ese_cpp_emitted"] is True

    assert set(task_counts.keys()) == REQUIRED_TASKS
    assert kernel_records >= 21
    assert kernel_nvcc_ok == kernel_records
    assert kernel_lean_ok == kernel_records

    print(
        f"\n  [SAMPLE:60] verified=60/60 unique=60/60 tasks={task_counts} "
        f"kernels_live_nvcc={kernel_nvcc_ok}/{kernel_records} "
        f"kernels_live_lean4={kernel_lean_ok}/{kernel_records}"
    )
