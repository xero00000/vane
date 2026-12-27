# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for Vane lexer, recursive-descent parser, AST round-trip, and IR lowering."""

from pathlib import Path
import pytest

from vane.ir import lower_to_ir
from vane.lexer import VaneSyntaxError, tokenize
from vane.parser import format_ast, parse_file, parse_source

ROOT = Path(__file__).resolve().parent.parent
ALL_EXAMPLES = sorted(list((ROOT / "examples" / "arch").glob("*.vane")) + list((ROOT / "examples" / "kernels").glob("*.vane")))


@pytest.mark.parametrize("vane_path", ALL_EXAMPLES, ids=lambda p: p.name)
def test_flagship_examples_parse_and_roundtrip(vane_path: Path):
    prog1 = parse_file(vane_path)
    formatted1 = format_ast(prog1)
    prog2 = parse_source(formatted1, filename=str(vane_path))
    formatted2 = format_ast(prog2)
    assert formatted1 == formatted2, f"Round-trip AST formatting diverged for {vane_path.name}"

    mod = lower_to_ir(prog1)
    assert len(mod.archs) + len(mod.kernels) >= 1
    assert len(mod.schedules) >= 1
    assert len(mod.verifications) >= 1


def test_lexer_handles_ranges_vs_floats_and_byte_units():
    toks = tokenize("layer l in 0..40 { x = 1.5GiB + 2KB + 1e-6 }")
    kinds = [(t.kind, t.value) for t in toks if t.kind != "EOF"]
    assert ("INT", "0") in kinds
    assert ("DOTDOT", "..") in kinds
    assert ("INT", "40") in kinds
    assert ("BYTES", "1.5GiB") in kinds
    assert ("BYTES", "2KB") in kinds
    assert ("FLOAT", "1e-6") in kinds


def test_syntax_error_reports_exact_line_and_column():
    bad = """arch BadModel<H=4096> {
  layer l in 0..4 {
    x = rmsnorm(x
  }
}
"""
    with pytest.raises(VaneSyntaxError) as exc_info:
        parse_source(bad, filename="bad.vane")
    err = exc_info.value
    assert err.span.file == "bad.vane"
    assert err.span.line == 4
    assert "^" in str(err)


def test_unterminated_block_comment_error():
    with pytest.raises(VaneSyntaxError) as exc_info:
        parse_source("arch A {\n  /* never closed\n}\n", filename="comment.vane")
    assert "unterminated block comment" in str(exc_info.value)
    assert exc_info.value.span.line == 2


def test_unexpected_top_level_token_error():
    with pytest.raises(VaneSyntaxError) as exc_info:
        parse_source("fn foo() {}\n", filename="top.vane")
    assert "top-level declaration" in str(exc_info.value)
    assert exc_info.value.span.line == 1
    assert exc_info.value.span.col == 1
