# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""Recursive-descent parser and round-trip AST formatter for Vane (.vane)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .ast_nodes import (
    ArchDecl,
    AssignStmt,
    AttrAccess,
    BackwardConfigStmt,
    BackwardSchedStmt,
    BinaryOp,
    BoolLit,
    BytesLit,
    CallArg,
    CallExpr,
    CpuSplitStmt,
    Expr,
    ExprStmt,
    FloatLit,
    GraphStmt,
    Ident,
    IfStmt,
    IndexExpr,
    IntLit,
    KernelArg,
    KernelDecl,
    LayerLoopStmt,
    LetStmt,
    ListLit,
    ParamBinding,
    PinStmt,
    PrefetchStmt,
    Program,
    ReturnStmt,
    ScheduleDecl,
    SharedDeclStmt,
    SourceSpan,
    Stmt,
    StreamStmt,
    StringLit,
    SyncStmt,
    TernaryOp,
    TierBudgetStmt,
    TierRef,
    TileLoopStmt,
    TopDecl,
    TypeSpec,
    UnaryOp,
    VerifyDecl,
    VerifyRuleStmt,
)
from .lexer import Token, VaneSyntaxError, tokenize
from .types import parse_byte_literal


_COMP_KINDS = {"LE", "GE", "EQ", "NE", "LT", "GT"}
_ASSIGN_KINDS = {"ASSIGN", "PLUSEQ", "MINUSEQ", "STAREQ"}


class Parser:
    def __init__(self, tokens: List[Token], source: str, filename: str = "<string>") -> None:
        self.tokens = tokens
        self.lines = source.splitlines()
        self.filename = filename
        self.pos = 0

    def cur(self) -> Token:
        return self.tokens[self.pos]

    def peek(self, offset: int = 1) -> Token:
        idx = min(self.pos + offset, len(self.tokens) - 1)
        return self.tokens[idx]

    def _line_text(self, line: int) -> str:
        return self.lines[line - 1] if 1 <= line <= len(self.lines) else ""

    def error(self, msg: str, tok: Optional[Token] = None) -> VaneSyntaxError:
        t = tok or self.cur()
        return VaneSyntaxError(msg, t.span, self._line_text(t.span.line))

    def match(self, *kinds: str) -> Optional[Token]:
        if self.cur().kind in kinds:
            tok = self.cur()
            self.pos += 1
            return tok
        return None

    def expect(self, kind: str, what: Optional[str] = None) -> Token:
        tok = self.cur()
        if tok.kind != kind:
            desc = what or kind
            got = tok.value if tok.value else tok.kind
            raise self.error(f"expected {desc}, got {got!r}", tok)
        self.pos += 1
        return tok

    def expect_ident_like(self, what: str = "identifier") -> Token:
        """Accept IDENT or contextual keywords when used as field/arg/op names."""
        tok = self.cur()
        if tok.kind == "IDENT" or tok.kind.startswith("KW_"):
            self.pos += 1
            return tok
        raise self.error(f"expected {what}, got {tok.value or tok.kind!r}", tok)

    # ---- Top-Level ----

    def parse_program(self) -> Program:
        decls: List[TopDecl] = []
        while self.cur().kind != "EOF":
            k = self.cur().kind
            if k == "KW_ARCH":
                decls.append(self.parse_arch())
            elif k == "KW_KERNEL":
                decls.append(self.parse_kernel())
            elif k == "KW_SCHEDULE":
                decls.append(self.parse_schedule())
            elif k == "KW_VERIFY":
                decls.append(self.parse_verify())
            else:
                raise self.error(
                    f"expected top-level declaration ('arch', 'kernel', 'schedule', or 'verify'), got {self.cur().value!r}"
                )
        return Program(decls=decls, source_path=self.filename)

    def parse_param_list(self) -> List[ParamBinding]:
        params: List[ParamBinding] = []
        if not self.match("LT"):
            return params
        while self.cur().kind != "GT":
            name_tok = self.expect_ident_like("parameter name")
            default: Optional[Expr] = None
            if self.match("ASSIGN"):
                default = self.parse_add()
            params.append(ParamBinding(name=name_tok.value, default=default, span=name_tok.span))
            if not self.match("COMMA"):
                break
        self.expect("GT", "'>' to close parameter list")
        return params

    def parse_type_spec(self) -> TypeSpec:
        dtype_tok = self.expect_ident_like("type/codec name")
        shape: Optional[List[Expr]] = None
        if self.match("LBRACKET"):
            shape = []
            while self.cur().kind != "RBRACKET":
                shape.append(self.parse_expr())
                if not self.match("COMMA"):
                    break
            self.expect("RBRACKET", "']' to close tensor shape")
        return TypeSpec(dtype=dtype_tok.value, shape=shape, span=dtype_tok.span)

    # ---- 1. Arch Block ----

    def parse_arch(self) -> ArchDecl:
        kw = self.expect("KW_ARCH", "'arch'")
        name = self.expect_ident_like("architecture name").value
        params = self.parse_param_list()
        self.expect("LBRACE", "'{' to begin arch block")
        body: List[Stmt] = []
        while self.cur().kind not in ("RBRACE", "EOF"):
            body.append(self.parse_arch_stmt())
        self.expect("RBRACE", "'}' to close arch block")
        return ArchDecl(name=name, params=params, body=body, span=kw.span)

    def parse_arch_stmt(self) -> Stmt:
        if self.cur().kind == "KW_LAYER":
            kw = self.expect("KW_LAYER")
            var = self.expect_ident_like("layer index variable").value
            self.expect("KW_IN", "'in'")
            start = self.parse_expr()
            self.expect("DOTDOT", "'..'")
            end = self.parse_expr()
            self.expect("LBRACE", "'{' to begin layer loop")
            body: List[Stmt] = []
            while self.cur().kind not in ("RBRACE", "EOF"):
                body.append(self.parse_arch_stmt())
            self.expect("RBRACE", "'}' to close layer loop")
            return LayerLoopStmt(var=var, start=start, end=end, body=body, span=kw.span)

        if self.cur().kind == "KW_LET":
            return self.parse_let_stmt()

        stmt = self.parse_assign_or_expr_stmt()
        self.match("SEMI")
        return stmt

    # ---- 2. Kernel Block ----

    def parse_kernel(self) -> KernelDecl:
        kw = self.expect("KW_KERNEL", "'kernel'")
        name = self.expect_ident_like("kernel name").value
        params = self.parse_param_list()
        self.expect("LPAREN", "'(' for kernel arguments")
        args: List[KernelArg] = []
        while self.cur().kind not in ("RPAREN", "EOF"):
            arg_tok = self.expect_ident_like("argument name")
            self.expect("COLON", "':' after kernel argument name")
            ts = self.parse_type_spec()
            args.append(KernelArg(name=arg_tok.value, type_spec=ts, span=arg_tok.span))
            if not self.match("COMMA"):
                break
        self.expect("RPAREN", "')' after kernel arguments")
        ret_type: Optional[TypeSpec] = None
        if self.match("ARROW"):
            ret_type = self.parse_type_spec()
        self.expect("LBRACE", "'{' to begin kernel block")
        body: List[Stmt] = []
        while self.cur().kind not in ("RBRACE", "EOF"):
            body.append(self.parse_kernel_stmt())
        self.expect("RBRACE", "'}' to close kernel block")
        return KernelDecl(name=name, params=params, args=args, ret_type=ret_type, body=body, span=kw.span)

    def parse_kernel_stmt(self) -> Stmt:
        k = self.cur().kind
        if k == "KW_SHARED":
            kw = self.expect("KW_SHARED")
            name = self.expect_ident_like("shared buffer name").value
            self.expect("COLON", "':' after shared buffer name")
            ts = self.parse_type_spec()
            self.match("SEMI")
            return SharedDeclStmt(name=name, type_spec=ts, span=kw.span)
        if k == "KW_TILE":
            kw = self.expect("KW_TILE")
            var = self.expect_ident_like("tile loop variable").value
            self.expect("KW_IN", "'in'")
            start = self.parse_expr()
            self.expect("DOTDOT", "'..'")
            end = self.parse_expr()
            step: Optional[Expr] = None
            if self.match("KW_STEP"):
                step = self.parse_expr()
            self.expect("LBRACE", "'{' to begin tile loop")
            body: List[Stmt] = []
            while self.cur().kind not in ("RBRACE", "EOF"):
                body.append(self.parse_kernel_stmt())
            self.expect("RBRACE", "'}' to close tile loop")
            return TileLoopStmt(var=var, start=start, end=end, step=step, body=body, span=kw.span)
        if k == "KW_IF":
            kw = self.expect("KW_IF")
            cond = self.parse_expr()
            self.expect("LBRACE", "'{' to begin if body")
            then_body: List[Stmt] = []
            while self.cur().kind not in ("RBRACE", "EOF"):
                then_body.append(self.parse_kernel_stmt())
            self.expect("RBRACE", "'}' to close if body")
            else_body: List[Stmt] = []
            if self.match("KW_ELSE"):
                self.expect("LBRACE", "'{' to begin else body")
                while self.cur().kind not in ("RBRACE", "EOF"):
                    else_body.append(self.parse_kernel_stmt())
                self.expect("RBRACE", "'}' to close else body")
            return IfStmt(cond=cond, then_body=then_body, else_body=else_body, span=kw.span)
        if k == "KW_LET":
            return self.parse_let_stmt()
        if k == "KW_SYNC":
            kw = self.expect("KW_SYNC")
            self.expect("LPAREN", "'(' after sync")
            self.expect("RPAREN", "')' after sync(")
            self.match("SEMI")
            return SyncStmt(span=kw.span)
        if k == "KW_RETURN":
            kw = self.expect("KW_RETURN")
            val = self.parse_expr()
            self.match("SEMI")
            return ReturnStmt(value=val, span=kw.span)
        if k == "KW_BACKWARD":
            kw = self.expect("KW_BACKWARD")
            self.expect("LBRACE", "'{' to begin backward config block")
            entries: Dict[str, Expr] = {}
            while self.cur().kind not in ("RBRACE", "EOF"):
                key = self.expect_ident_like("backward config key").value
                self.expect("ASSIGN", "'='")
                val = self.parse_expr()
                self.match("SEMI")
                self.match("COMMA")
                entries[key] = val
            self.expect("RBRACE", "'}' to close backward config block")
            return BackwardConfigStmt(entries=entries, span=kw.span)

        stmt = self.parse_assign_or_expr_stmt()
        self.match("SEMI")
        return stmt

    def parse_let_stmt(self) -> LetStmt:
        kw = self.expect("KW_LET")
        name = self.expect_ident_like("variable name").value
        ts: Optional[TypeSpec] = None
        if self.match("COLON"):
            ts = self.parse_type_spec()
        self.expect("ASSIGN", "'=' in let binding")
        val = self.parse_expr()
        self.match("SEMI")
        return LetStmt(name=name, type_spec=ts, value=val, span=kw.span)

    def parse_assign_or_expr_stmt(self) -> Stmt:
        lhs = self.parse_expr()
        if self.cur().kind in _ASSIGN_KINDS:
            op_tok = self.cur()
            self.pos += 1
            rhs = self.parse_expr()
            return AssignStmt(target=lhs, op=op_tok.value, value=rhs, span=op_tok.span)
        return ExprStmt(expr=lhs, span=lhs.span)

    # ---- 3. Schedule Block ----

    def parse_schedule(self) -> ScheduleDecl:
        kw = self.expect("KW_SCHEDULE", "'schedule'")
        name = self.expect_ident_like("schedule name").value
        self.expect("KW_FOR", "'for'")
        target = self.expect_ident_like("target architecture/kernel name").value
        self.expect("LBRACE", "'{' to begin schedule block")
        body: List[Stmt] = []
        while self.cur().kind not in ("RBRACE", "EOF"):
            body.append(self.parse_schedule_stmt())
        self.expect("RBRACE", "'}' to close schedule block")
        return ScheduleDecl(name=name, target=target, body=body, span=kw.span)

    def parse_tier_ref(self) -> TierRef:
        pref = self.expect_ident_like("memory tier level (L0/L1/L2/L3)")
        self.expect("DOT", "'.' in memory tier (e.g. L1.VRAM)")
        sub = self.expect_ident_like("memory tier name (e.g. VRAM, PINNED_RAM, NVME_DIRECT)")
        args: List[CallArg] = []
        if self.match("LPAREN"):
            args = self.parse_arg_list()
            self.expect("RPAREN", "')' after tier arguments")
        return TierRef(prefix=pref.value, name=sub.value, args=args, span=pref.span)

    def parse_schedule_stmt(self) -> Stmt:
        k = self.cur().kind
        if k == "KW_PIN":
            kw = self.expect("KW_PIN")
            self.expect("LPAREN", "'(' after pin")
            targets = self.parse_arg_list()
            self.expect("RPAREN", "')' after pin targets")
            self.expect("ARROW", "'->' after pin(...)")
            tier = self.parse_tier_ref()
            self.match("SEMI")
            return PinStmt(targets=targets, tier=tier, span=kw.span)

        if k == "KW_STREAM":
            kw = self.expect("KW_STREAM")
            self.expect("LPAREN", "'(' after stream")
            targets = self.parse_arg_list()
            self.expect("RPAREN", "')' after stream targets")
            self.expect("ARROW", "'->' after stream(...)")
            tiers = [self.parse_tier_ref()]
            ops: List[str] = []
            while self.cur().kind in ("ARROW", "LT"):
                op_tok = self.cur()
                self.pos += 1
                ops.append(op_tok.value)
                tiers.append(self.parse_tier_ref())
            self.match("SEMI")
            return StreamStmt(targets=targets, tiers=tiers, operators=ops, span=kw.span)

        if k == "KW_PREFETCH":
            kw = self.expect("KW_PREFETCH")
            self.expect("LPAREN", "'(' after prefetch")
            args = self.parse_arg_list()
            self.expect("RPAREN", "')' after prefetch(...)")
            overlap: Optional[Expr] = None
            if self.match("KW_OVERLAP"):
                overlap = self.parse_expr()
            self.match("SEMI")
            return PrefetchStmt(args=args, overlap=overlap, span=kw.span)

        if k == "KW_GRAPH":
            kw = self.expect("KW_GRAPH")
            self.expect("LPAREN", "'(' after graph")
            args = self.parse_arg_list()
            self.expect("RPAREN", "')' after graph(...)")
            self.expect("ARROW", "'->' after graph(...)")
            target = self.parse_expr()
            self.match("SEMI")
            return GraphStmt(args=args, target=target, span=kw.span)

        if k == "KW_BACKWARD":
            kw = self.expect("KW_BACKWARD")
            self.expect("LPAREN", "'(' after backward")
            args = self.parse_arg_list()
            self.expect("RPAREN", "')' after backward(...)")
            self.expect("ARROW", "'->' after backward(...)")
            target = self.parse_expr()
            self.match("SEMI")
            return BackwardSchedStmt(args=args, target=target, span=kw.span)

        if k == "KW_TIER_BUDGET":
            kw = self.expect("KW_TIER_BUDGET")
            self.expect("LPAREN", "'(' after tier_budget")
            constraints: List[Expr] = []
            while self.cur().kind not in ("RPAREN", "EOF"):
                constraints.append(self.parse_expr())
                if not self.match("COMMA"):
                    break
            self.expect("RPAREN", "')' after tier_budget(...)")
            self.match("SEMI")
            return TierBudgetStmt(constraints=constraints, span=kw.span)

        if k == "KW_CPU_SPLIT":
            kw = self.expect("KW_CPU_SPLIT")
            self.expect("LPAREN", "'(' after cpu_split")
            cond = self.parse_expr()
            self.expect("RPAREN", "')' after cpu_split(...)")
            self.expect("ARROW", "'->' after cpu_split(...)")
            tier = self.parse_tier_ref()
            self.match("SEMI")
            return CpuSplitStmt(condition=cond, tier=tier, span=kw.span)

        raise self.error(
            f"unexpected token {self.cur().value!r} in schedule block "
            "(expected pin, stream, prefetch, graph, backward, tier_budget, or cpu_split)"
        )

    # ---- 4. Verify Block ----

    def parse_verify(self) -> VerifyDecl:
        kw = self.expect("KW_VERIFY", "'verify'")
        name = self.expect_ident_like("verify block name").value
        self.expect("KW_FOR", "'for'")
        target = self.expect_ident_like("target architecture/kernel name").value
        self.expect("LBRACE", "'{' to begin verify block")
        rules: List[VerifyRuleStmt] = []
        while self.cur().kind not in ("RBRACE", "EOF"):
            rules.append(self.parse_verify_rule())
        self.expect("RBRACE", "'}' to close verify block")
        return VerifyDecl(name=name, target=target, body=rules, span=kw.span)

    def parse_verify_rule(self) -> VerifyRuleStmt:
        name_tok = self.expect_ident_like("verification rule name")
        args: List[CallArg] = []
        if self.match("LPAREN"):
            args = self.parse_arg_list()
            self.expect("RPAREN", "')' after verify rule arguments")
        op: Optional[str] = None
        rhs: Optional[Expr] = None
        if self.cur().kind in _COMP_KINDS:
            op = self.cur().value
            self.pos += 1
            rhs = self.parse_expr()
        self.match("SEMI")
        return VerifyRuleStmt(name=name_tok.value, args=args, op=op, rhs=rhs, span=name_tok.span)

    # ---- Expressions ----

    def parse_arg_list(self) -> List[CallArg]:
        args: List[CallArg] = []
        while self.cur().kind not in ("RPAREN", "EOF"):
            if (self.cur().kind == "IDENT" or self.cur().kind.startswith("KW_")) and self.peek().kind == "ASSIGN":
                name_tok = self.cur()
                self.pos += 2  # skip name and '='
                val = self.parse_expr()
                args.append(CallArg(name=name_tok.value, value=val, span=name_tok.span))
            else:
                val = self.parse_expr()
                args.append(CallArg(name=None, value=val, span=val.span))
            if not self.match("COMMA"):
                break
        return args

    def parse_expr(self) -> Expr:
        return self.parse_ternary()

    def parse_ternary(self) -> Expr:
        expr = self.parse_or()
        if self.match("QUESTION"):
            then_e = self.parse_expr()
            self.expect("COLON", "':' in ternary expression")
            else_e = self.parse_expr()
            return TernaryOp(cond=expr, then_expr=then_e, else_expr=else_e, span=expr.span)
        return expr

    def parse_or(self) -> Expr:
        left = self.parse_and()
        while self.cur().kind in ("OR", "PIPE"):
            op = self.cur().value
            self.pos += 1
            right = self.parse_and()
            left = BinaryOp(op=op, left=left, right=right, span=left.span)
        return left

    def parse_and(self) -> Expr:
        left = self.parse_eq()
        while self.cur().kind == "AND":
            op = self.cur().value
            self.pos += 1
            right = self.parse_eq()
            left = BinaryOp(op=op, left=left, right=right, span=left.span)
        return left

    def parse_eq(self) -> Expr:
        left = self.parse_rel()
        while self.cur().kind in ("EQ", "NE"):
            op = self.cur().value
            self.pos += 1
            right = self.parse_rel()
            left = BinaryOp(op=op, left=left, right=right, span=left.span)
        return left

    def parse_rel(self) -> Expr:
        left = self.parse_add()
        while self.cur().kind in ("LT", "GT", "LE", "GE"):
            op = self.cur().value
            self.pos += 1
            right = self.parse_add()
            left = BinaryOp(op=op, left=left, right=right, span=left.span)
        return left

    def parse_add(self) -> Expr:
        left = self.parse_mul()
        while self.cur().kind in ("PLUS", "MINUS"):
            op = self.cur().value
            self.pos += 1
            right = self.parse_mul()
            left = BinaryOp(op=op, left=left, right=right, span=left.span)
        return left

    def parse_mul(self) -> Expr:
        left = self.parse_unary()
        while self.cur().kind in ("STAR", "SLASH", "PERCENT"):
            op = self.cur().value
            self.pos += 1
            right = self.parse_unary()
            left = BinaryOp(op=op, left=left, right=right, span=left.span)
        return left

    def parse_unary(self) -> Expr:
        if self.cur().kind in ("MINUS", "BANG"):
            tok = self.cur()
            self.pos += 1
            return UnaryOp(op=tok.value, operand=self.parse_unary(), span=tok.span)
        return self.parse_postfix()

    def parse_postfix(self) -> Expr:
        expr = self.parse_primary()
        while True:
            if self.match("LPAREN"):
                args = self.parse_arg_list()
                self.expect("RPAREN", "')' to close call arguments")
                expr = CallExpr(callee=expr, args=args, span=expr.span)
            elif self.match("LBRACKET"):
                indices: List[Expr] = []
                while self.cur().kind not in ("RBRACKET", "EOF"):
                    indices.append(self.parse_expr())
                    if not self.match("COMMA"):
                        break
                self.expect("RBRACKET", "']' to close index expression")
                expr = IndexExpr(obj=expr, indices=indices, span=expr.span)
            elif self.match("DOT"):
                attr = self.expect_ident_like("attribute name").value
                expr = AttrAccess(obj=expr, attr=attr, span=expr.span)
            else:
                break
        return expr

    def parse_primary(self) -> Expr:
        tok = self.cur()
        if tok.kind == "INT":
            self.pos += 1
            return IntLit(value=int(tok.value), span=tok.span)
        if tok.kind == "FLOAT":
            self.pos += 1
            return FloatLit(value=float(tok.value), span=tok.span)
        if tok.kind == "BYTES":
            self.pos += 1
            return BytesLit(value=parse_byte_literal(tok.value), raw=tok.value, span=tok.span)
        if tok.kind == "STRING":
            self.pos += 1
            return StringLit(value=tok.value, span=tok.span)
        if tok.kind == "KW_TRUE":
            self.pos += 1
            return BoolLit(value=True, span=tok.span)
        if tok.kind == "KW_FALSE":
            self.pos += 1
            return BoolLit(value=False, span=tok.span)
        if tok.kind == "IDENT" or tok.kind in ("KW_LAYER", "KW_OVERLAP", "KW_STEP", "KW_SHARED", "KW_GRAPH", "KW_STREAM"):
            self.pos += 1
            return Ident(name=tok.value, span=tok.span)
        if tok.kind == "LPAREN":
            self.pos += 1
            e = self.parse_expr()
            self.expect("RPAREN", "')'")
            return e
        if tok.kind == "LBRACKET":
            self.pos += 1
            items: List[Expr] = []
            while self.cur().kind not in ("RBRACKET", "EOF"):
                items.append(self.parse_expr())
                if not self.match("COMMA"):
                    break
            self.expect("RBRACKET", "']'")
            return ListLit(items=items, span=tok.span)
        raise self.error(f"unexpected token {tok.value or tok.kind!r} in expression", tok)


def parse_source(source: str, filename: str = "<string>") -> Program:
    tokens = tokenize(source, filename=filename)
    return Parser(tokens, source, filename=filename).parse_program()


def parse_file(path: str | Path) -> Program:
    p = Path(path)
    return parse_source(p.read_text(encoding="utf-8"), filename=str(p))


# ---- Pretty-Printer for Round-Trip Verification ----

def format_expr(e: Expr) -> str:
    if isinstance(e, IntLit):
        return str(e.value)
    if isinstance(e, FloatLit):
        return repr(e.value)
    if isinstance(e, BytesLit):
        return e.raw
    if isinstance(e, StringLit):
        return '"' + e.value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(e, BoolLit):
        return "true" if e.value else "false"
    if isinstance(e, Ident):
        return e.name
    if isinstance(e, ListLit):
        return "[" + ", ".join(format_expr(x) for x in e.items) + "]"
    if isinstance(e, UnaryOp):
        return f"({e.op}{format_expr(e.operand)})"
    if isinstance(e, BinaryOp):
        return f"({format_expr(e.left)} {e.op} {format_expr(e.right)})"
    if isinstance(e, TernaryOp):
        return f"({format_expr(e.cond)} ? {format_expr(e.then_expr)} : {format_expr(e.else_expr)})"
    if isinstance(e, AttrAccess):
        return f"{format_expr(e.obj)}.{e.attr}"
    if isinstance(e, IndexExpr):
        return f"{format_expr(e.obj)}[{', '.join(format_expr(x) for x in e.indices)}]"
    if isinstance(e, CallExpr):
        args_s = ", ".join(
            f"{a.name}={format_expr(a.value)}" if a.name else format_expr(a.value)
            for a in e.args
        )
        return f"{format_expr(e.callee)}({args_s})"
    raise TypeError(f"Unknown expr: {type(e)}")


def format_type(ts: TypeSpec) -> str:
    if ts.shape is None:
        return ts.dtype
    return f"{ts.dtype}[{', '.join(format_expr(d) for d in ts.shape)}]"


def format_tier(tr: TierRef) -> str:
    if not tr.args:
        return tr.dotted
    args_s = ", ".join(f"{a.name}={format_expr(a.value)}" if a.name else format_expr(a.value) for a in tr.args)
    return f"{tr.dotted}({args_s})"


def _fmt_args(args: List[CallArg]) -> str:
    return ", ".join(f"{a.name}={format_expr(a.value)}" if a.name else format_expr(a.value) for a in args)


def _fmt_stmt(s: Stmt, indent: str = "  ") -> str:
    if isinstance(s, LetStmt):
        ty = f": {format_type(s.type_spec)}" if s.type_spec else ""
        return f"{indent}let {s.name}{ty} = {format_expr(s.value)}"
    if isinstance(s, AssignStmt):
        return f"{indent}{format_expr(s.target)} {s.op} {format_expr(s.value)}"
    if isinstance(s, ExprStmt):
        return f"{indent}{format_expr(s.expr)}"
    if isinstance(s, LayerLoopStmt):
        inner = "\n".join(_fmt_stmt(st, indent + "  ") for st in s.body)
        return f"{indent}layer {s.var} in {format_expr(s.start)}..{format_expr(s.end)} {{\n{inner}\n{indent}}}"
    if isinstance(s, SharedDeclStmt):
        return f"{indent}shared {s.name}: {format_type(s.type_spec)}"
    if isinstance(s, TileLoopStmt):
        step_s = f" step {format_expr(s.step)}" if s.step else ""
        inner = "\n".join(_fmt_stmt(st, indent + "  ") for st in s.body)
        return f"{indent}tile {s.var} in {format_expr(s.start)}..{format_expr(s.end)}{step_s} {{\n{inner}\n{indent}}}"
    if isinstance(s, IfStmt):
        t_in = "\n".join(_fmt_stmt(st, indent + "  ") for st in s.then_body)
        if s.else_body:
            e_in = "\n".join(_fmt_stmt(st, indent + "  ") for st in s.else_body)
            return f"{indent}if {format_expr(s.cond)} {{\n{t_in}\n{indent}}} else {{\n{e_in}\n{indent}}}"
        return f"{indent}if {format_expr(s.cond)} {{\n{t_in}\n{indent}}}"
    if isinstance(s, SyncStmt):
        return f"{indent}sync()"
    if isinstance(s, ReturnStmt):
        return f"{indent}return {format_expr(s.value)}"
    if isinstance(s, BackwardConfigStmt):
        inner = "\n".join(f"{indent}  {k} = {format_expr(v)}" for k, v in s.entries.items())
        return f"{indent}backward {{\n{inner}\n{indent}}}"
    if isinstance(s, PinStmt):
        return f"{indent}pin({_fmt_args(s.targets)}) -> {format_tier(s.tier)}"
    if isinstance(s, StreamStmt):
        chain = format_tier(s.tiers[0])
        for op, tr in zip(s.operators, s.tiers[1:]):
            chain += f" {op} {format_tier(tr)}"
        return f"{indent}stream({_fmt_args(s.targets)}) -> {chain}"
    if isinstance(s, PrefetchStmt):
        ov = f" overlap {format_expr(s.overlap)}" if s.overlap else ""
        return f"{indent}prefetch({_fmt_args(s.args)}){ov}"
    if isinstance(s, GraphStmt):
        return f"{indent}graph({_fmt_args(s.args)}) -> {format_expr(s.target)}"
    if isinstance(s, BackwardSchedStmt):
        return f"{indent}backward({_fmt_args(s.args)}) -> {format_expr(s.target)}"
    if isinstance(s, TierBudgetStmt):
        return f"{indent}tier_budget({', '.join(format_expr(c) for c in s.constraints)})"
    if isinstance(s, CpuSplitStmt):
        return f"{indent}cpu_split({format_expr(s.condition)}) -> {format_tier(s.tier)}"
    if isinstance(s, VerifyRuleStmt):
        a = f"({_fmt_args(s.args)})" if s.args else ""
        r = f" {s.op} {format_expr(s.rhs)}" if s.op and s.rhs else ""
        return f"{indent}{s.name}{a}{r}"
    raise TypeError(f"Unknown stmt: {type(s)}")


def format_ast(prog: Program) -> str:
    blocks: List[str] = []
    for d in prog.decls:
        if isinstance(d, ArchDecl):
            ps = ""
            if d.params:
                ps = "<" + ", ".join(
                    f"{p.name}={format_expr(p.default)}" if p.default else p.name for p in d.params
                ) + ">"
            body = "\n".join(_fmt_stmt(st, "  ") for st in d.body)
            blocks.append(f"arch {d.name}{ps} {{\n{body}\n}}")
        elif isinstance(d, KernelDecl):
            ps = ""
            if d.params:
                ps = "<" + ", ".join(
                    f"{p.name}={format_expr(p.default)}" if p.default else p.name for p in d.params
                ) + ">"
            args = ", ".join(f"{a.name}: {format_type(a.type_spec)}" for a in d.args)
            ret = f" -> {format_type(d.ret_type)}" if d.ret_type else ""
            body = "\n".join(_fmt_stmt(st, "  ") for st in d.body)
            blocks.append(f"kernel {d.name}{ps}({args}){ret} {{\n{body}\n}}")
        elif isinstance(d, ScheduleDecl):
            body = "\n".join(_fmt_stmt(st, "  ") for st in d.body)
            blocks.append(f"schedule {d.name} for {d.target} {{\n{body}\n}}")
        elif isinstance(d, VerifyDecl):
            body = "\n".join(_fmt_stmt(st, "  ") for st in d.body)
            blocks.append(f"verify {d.name} for {d.target} {{\n{body}\n}}")
    return "\n\n".join(blocks) + "\n"
