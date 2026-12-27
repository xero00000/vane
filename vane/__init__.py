# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""Vane (.vane / vanec): Halide-style Sparse Streaming & GPU Kernel DSL for ESE."""

from .lexer import VaneSyntaxError, tokenize
from .parser import format_ast, parse_file, parse_source
from .ir import ModuleIR, lower_to_ir
from .verify import VerificationDiagnostic, VerificationReport, verify_module

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "VaneSyntaxError",
    "tokenize",
    "parse_source",
    "parse_file",
    "format_ast",
    "ModuleIR",
    "lower_to_ir",
    "VerificationDiagnostic",
    "VerificationReport",
    "verify_module",
]
