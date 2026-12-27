# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""Zero-dependency tokenizer for the Vane (.vane) language with crisp line:col diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Set

from .ast_nodes import SourceSpan
from .types import parse_byte_literal


KEYWORDS: Set[str] = {
    "arch",
    "kernel",
    "schedule",
    "verify",
    "for",
    "layer",
    "in",
    "tile",
    "step",
    "shared",
    "let",
    "return",
    "if",
    "else",
    "true",
    "false",
    "pin",
    "stream",
    "prefetch",
    "overlap",
    "graph",
    "backward",
    "tier_budget",
    "cpu_split",
    "sync",
}

_TWO_CHAR_OPS = {
    "->": "ARROW",
    "<=": "LE",
    ">=": "GE",
    "==": "EQ",
    "!=": "NE",
    "&&": "AND",
    "||": "OR",
    "..": "DOTDOT",
    "+=": "PLUSEQ",
    "-=": "MINUSEQ",
    "*=": "STAREQ",
}

_ONE_CHAR_OPS = {
    "<": "LT",
    ">": "GT",
    "+": "PLUS",
    "-": "MINUS",
    "*": "STAR",
    "/": "SLASH",
    "%": "PERCENT",
    "=": "ASSIGN",
    "?": "QUESTION",
    ":": "COLON",
    "|": "PIPE",
    "!": "BANG",
    ".": "DOT",
    ",": "COMMA",
    ";": "SEMI",
    "(": "LPAREN",
    ")": "RPAREN",
    "{": "LBRACE",
    "}": "RBRACE",
    "[": "LBRACKET",
    "]": "RBRACKET",
}

_BYTE_SUFFIXES = ("TiB", "GiB", "MiB", "KiB", "TB", "GB", "MB", "KB", "B")


class VaneSyntaxError(Exception):
    """Syntax error with exact file:line:col span and source caret."""

    def __init__(self, message: str, span: SourceSpan, source_line: str = "") -> None:
        self.message = message
        self.span = span
        self.source_line = source_line
        formatted = f"{span}: syntax error: {message}"
        if source_line:
            caret = " " * max(0, span.col - 1) + "^"
            formatted += f"\n  {source_line}\n  {caret}"
        super().__init__(formatted)


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    span: SourceSpan


def tokenize(source: str, filename: str = "<string>") -> List[Token]:
    tokens: List[Token] = []
    lines = source.splitlines()
    n = len(source)
    i = 0
    line = 1
    col = 1

    def get_line(ln: int) -> str:
        return lines[ln - 1] if 1 <= ln <= len(lines) else ""

    while i < n:
        ch = source[i]

        # Whitespace
        if ch in " \t\r":
            i += 1
            col += 1
            continue
        if ch == "\n":
            i += 1
            line += 1
            col = 1
            continue

        # Line comment //
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            i += 2
            col += 2
            while i < n and source[i] != "\n":
                i += 1
                col += 1
            continue

        # Block comment /* ... */
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            start_span = SourceSpan(filename, line, col)
            i += 2
            col += 2
            closed = False
            while i + 1 < n:
                if source[i] == "*" and source[i + 1] == "/":
                    i += 2
                    col += 2
                    closed = True
                    break
                if source[i] == "\n":
                    i += 1
                    line += 1
                    col = 1
                else:
                    i += 1
                    col += 1
            if not closed:
                raise VaneSyntaxError("unterminated block comment", start_span, get_line(start_span.line))
            continue

        span = SourceSpan(filename, line, col)

        # String literal
        if ch == '"':
            i += 1
            col += 1
            buf: List[str] = []
            closed = False
            while i < n:
                c = source[i]
                if c == '"':
                    i += 1
                    col += 1
                    closed = True
                    break
                if c == "\\":
                    if i + 1 >= n:
                        raise VaneSyntaxError("unterminated escape sequence", span, get_line(span.line))
                    nxt = source[i + 1]
                    esc_map = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"'}
                    buf.append(esc_map.get(nxt, nxt))
                    i += 2
                    col += 2
                elif c == "\n":
                    raise VaneSyntaxError("unterminated string literal", span, get_line(span.line))
                else:
                    buf.append(c)
                    i += 1
                    col += 1
            if not closed:
                raise VaneSyntaxError("unterminated string literal", span, get_line(span.line))
            tokens.append(Token("STRING", "".join(buf), span))
            continue

        # Numbers (INT, FLOAT, or BYTES literal like 2KB, 8GiB, 1.5GiB, 1e-6)
        if ch.isdigit():
            start = i
            is_float = False
            while i < n and (source[i].isdigit() or source[i] == "_"):
                i += 1
                col += 1
            # Decimal fraction only when followed by a digit (so `0..40` keeps `..`)
            if i + 1 < n and source[i] == "." and source[i + 1].isdigit():
                is_float = True
                i += 1
                col += 1
                while i < n and (source[i].isdigit() or source[i] == "_"):
                    i += 1
                    col += 1
            # Scientific notation exponent
            if i < n and source[i] in "eE":
                j = i + 1
                if j < n and source[j] in "+-":
                    j += 1
                if j < n and source[j].isdigit():
                    is_float = True
                    col += j - i
                    i = j
                    while i < n and source[i].isdigit():
                        i += 1
                        col += 1
            num_raw = source[start:i].replace("_", "")

            # Check for byte-size unit suffix directly attached (e.g., 2KB, 8GiB, 2048B)
            matched_unit = None
            for suf in _BYTE_SUFFIXES:
                if source.startswith(suf, i):
                    end_idx = i + len(suf)
                    if end_idx >= n or not (source[end_idx].isalnum() or source[end_idx] == "_"):
                        matched_unit = suf
                        break
            if matched_unit is not None:
                raw_bytes = num_raw + matched_unit
                try:
                    parse_byte_literal(raw_bytes)
                except ValueError as exc:
                    raise VaneSyntaxError(str(exc), span, get_line(span.line)) from exc
                i += len(matched_unit)
                col += len(matched_unit)
                tokens.append(Token("BYTES", raw_bytes, span))
            elif is_float:
                tokens.append(Token("FLOAT", num_raw, span))
            else:
                tokens.append(Token("INT", num_raw, span))
            continue

        # Identifier or keyword
        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
                col += 1
            word = source[start:i]
            kind = f"KW_{word.upper()}" if word in KEYWORDS else "IDENT"
            tokens.append(Token(kind, word, span))
            continue

        # Two-char operators
        if i + 1 < n:
            two = source[i : i + 2]
            if two in _TWO_CHAR_OPS:
                tokens.append(Token(_TWO_CHAR_OPS[two], two, span))
                i += 2
                col += 2
                continue

        # One-char operators
        if ch in _ONE_CHAR_OPS:
            tokens.append(Token(_ONE_CHAR_OPS[ch], ch, span))
            i += 1
            col += 1
            continue

        raise VaneSyntaxError(f"unexpected character {ch!r}", span, get_line(span.line))

    tokens.append(Token("EOF", "", SourceSpan(filename, line, col)))
    return tokens
