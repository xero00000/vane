# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""Abstract Syntax Tree (AST) nodes for the Vane (.vane) language."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union


@dataclass(frozen=True)
class SourceSpan:
    file: str
    line: int
    col: int

    def __str__(self) -> str:
        return f"{self.file}:{self.line}:{self.col}"


# ---- Expressions ----

@dataclass(frozen=True)
class IntLit:
    value: int
    span: SourceSpan


@dataclass(frozen=True)
class FloatLit:
    value: float
    span: SourceSpan


@dataclass(frozen=True)
class BytesLit:
    value: int
    raw: str
    span: SourceSpan


@dataclass(frozen=True)
class StringLit:
    value: str
    span: SourceSpan


@dataclass(frozen=True)
class BoolLit:
    value: bool
    span: SourceSpan


@dataclass(frozen=True)
class Ident:
    name: str
    span: SourceSpan


@dataclass(frozen=True)
class ListLit:
    items: List[Expr]
    span: SourceSpan


@dataclass(frozen=True)
class UnaryOp:
    op: str
    operand: Expr
    span: SourceSpan


@dataclass(frozen=True)
class BinaryOp:
    op: str
    left: Expr
    right: Expr
    span: SourceSpan


@dataclass(frozen=True)
class TernaryOp:
    cond: Expr
    then_expr: Expr
    else_expr: Expr
    span: SourceSpan


@dataclass(frozen=True)
class AttrAccess:
    obj: Expr
    attr: str
    span: SourceSpan


@dataclass(frozen=True)
class IndexExpr:
    obj: Expr
    indices: List[Expr]
    span: SourceSpan


@dataclass(frozen=True)
class CallArg:
    name: Optional[str]
    value: Expr
    span: SourceSpan


@dataclass(frozen=True)
class CallExpr:
    callee: Expr
    args: List[CallArg]
    span: SourceSpan


Expr = Union[
    IntLit,
    FloatLit,
    BytesLit,
    StringLit,
    BoolLit,
    Ident,
    ListLit,
    UnaryOp,
    BinaryOp,
    TernaryOp,
    AttrAccess,
    IndexExpr,
    CallExpr,
]


# ---- Type & Generic Parameter Nodes ----

@dataclass(frozen=True)
class TypeSpec:
    dtype: str
    shape: Optional[List[Expr]]
    span: SourceSpan


@dataclass(frozen=True)
class ParamBinding:
    name: str
    default: Optional[Expr]
    span: SourceSpan


# ---- Statements (Arch / Kernel) ----

@dataclass(frozen=True)
class LetStmt:
    name: str
    type_spec: Optional[TypeSpec]
    value: Expr
    span: SourceSpan


@dataclass(frozen=True)
class AssignStmt:
    target: Expr
    op: str  # '=', '+=', '-=', '*='
    value: Expr
    span: SourceSpan


@dataclass(frozen=True)
class ExprStmt:
    expr: Expr
    span: SourceSpan


@dataclass(frozen=True)
class LayerLoopStmt:
    var: str
    start: Expr
    end: Expr
    body: List[Stmt]
    span: SourceSpan


@dataclass(frozen=True)
class SharedDeclStmt:
    name: str
    type_spec: TypeSpec
    span: SourceSpan


@dataclass(frozen=True)
class TileLoopStmt:
    var: str
    start: Expr
    end: Expr
    step: Optional[Expr]
    body: List[Stmt]
    span: SourceSpan


@dataclass(frozen=True)
class IfStmt:
    cond: Expr
    then_body: List[Stmt]
    else_body: List[Stmt]
    span: SourceSpan


@dataclass(frozen=True)
class SyncStmt:
    span: SourceSpan


@dataclass(frozen=True)
class ReturnStmt:
    value: Expr
    span: SourceSpan


@dataclass(frozen=True)
class BackwardConfigStmt:
    entries: Dict[str, Expr]
    span: SourceSpan


# ---- Statements (Schedule) ----

@dataclass(frozen=True)
class TierRef:
    prefix: str
    name: str
    args: List[CallArg]
    span: SourceSpan

    @property
    def dotted(self) -> str:
        return f"{self.prefix}.{self.name}"


@dataclass(frozen=True)
class PinStmt:
    targets: List[CallArg]
    tier: TierRef
    span: SourceSpan


@dataclass(frozen=True)
class StreamStmt:
    targets: List[CallArg]
    tiers: List[TierRef]
    operators: List[str]  # each is '->' or '<'
    span: SourceSpan


@dataclass(frozen=True)
class PrefetchStmt:
    args: List[CallArg]
    overlap: Optional[Expr]
    span: SourceSpan


@dataclass(frozen=True)
class GraphStmt:
    args: List[CallArg]
    target: Expr
    span: SourceSpan


@dataclass(frozen=True)
class BackwardSchedStmt:
    args: List[CallArg]
    target: Expr
    span: SourceSpan


@dataclass(frozen=True)
class TierBudgetStmt:
    constraints: List[Expr]
    span: SourceSpan


@dataclass(frozen=True)
class CpuSplitStmt:
    condition: Expr
    tier: TierRef
    span: SourceSpan


# ---- Statements (Verify) ----

@dataclass(frozen=True)
class VerifyRuleStmt:
    name: str
    args: List[CallArg]
    op: Optional[str]
    rhs: Optional[Expr]
    span: SourceSpan


Stmt = Union[
    LetStmt,
    AssignStmt,
    ExprStmt,
    LayerLoopStmt,
    SharedDeclStmt,
    TileLoopStmt,
    IfStmt,
    SyncStmt,
    ReturnStmt,
    BackwardConfigStmt,
    PinStmt,
    StreamStmt,
    PrefetchStmt,
    GraphStmt,
    BackwardSchedStmt,
    TierBudgetStmt,
    CpuSplitStmt,
    VerifyRuleStmt,
]


# ---- Top-Level Declarations ----

@dataclass(frozen=True)
class ArchDecl:
    name: str
    params: List[ParamBinding]
    body: List[Stmt]
    span: SourceSpan


@dataclass(frozen=True)
class KernelArg:
    name: str
    type_spec: TypeSpec
    span: SourceSpan


@dataclass(frozen=True)
class KernelDecl:
    name: str
    params: List[ParamBinding]
    args: List[KernelArg]
    ret_type: Optional[TypeSpec]
    body: List[Stmt]
    span: SourceSpan


@dataclass(frozen=True)
class ScheduleDecl:
    name: str
    target: str
    body: List[Stmt]
    span: SourceSpan


@dataclass(frozen=True)
class VerifyDecl:
    name: str
    target: str
    body: List[VerifyRuleStmt]
    span: SourceSpan


TopDecl = Union[ArchDecl, KernelDecl, ScheduleDecl, VerifyDecl]


@dataclass(frozen=True)
class Program:
    decls: List[TopDecl] = field(default_factory=list)
    source_path: str = "<string>"
