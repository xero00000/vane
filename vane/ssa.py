# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""SSA & Halide-style Tiled IR lowering + Reverse-Mode Automatic Differentiation for Vane kernels.

Lowers arbitrary `.vane` `KernelIR` (`KernelDecl` AST) + optional `ScheduleIR` into:
  1. `TileSchedule`: Halide-style execution & memory schedule (block_size, tile_k, vector_width,
     unroll_factor, use_smem, match_reduction).
  2. `SSAFunction`: Strongly-typed, layout-annotated Static Single Assignment graph covering
     elementwise arithmetic/math, fused activations (silu, gelu, swiglu, geglu), row-wise
     reductions/normalizations (reduce sum/max/mean/min, rmsnorm, layernorm, softmax),
     quantized/linear ops (dequant, dot), shared buffers, tile loops, conditionals, and barriers.
  3. `SSABackwardGraph`: Symbolic Reverse-Mode Automatic Differentiation pass (`build_reverse_mode_ad`)
     that is closed over the SSA IR and automatically propagates chain-rule adjoints, fan-out
     accumulations, and broadcast-reduction adjoints for every differentiable input tensor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Set, Tuple

from .ast_nodes import (
    AssignStmt,
    AttrAccess,
    BackwardConfigStmt,
    BinaryOp,
    BoolLit,
    BytesLit,
    CallArg,
    CallExpr,
    Expr,
    ExprStmt,
    FloatLit,
    Ident,
    IfStmt,
    IndexExpr,
    IntLit,
    LetStmt,
    ListLit,
    ReturnStmt,
    SharedDeclStmt,
    Stmt,
    StringLit,
    SyncStmt,
    TernaryOp,
    TileLoopStmt,
    UnaryOp,
)
from .ir import KernelIR, ScheduleIR, SymbolicValue, TensorParamIR, eval_const_expr
from .parser import format_expr
from .types import CODEC_REGISTRY


# ---------------------------------------------------------------------------
# Constants & Op Classification
# ---------------------------------------------------------------------------

FLOAT_DTYPES: Set[str] = {"f32", "f16", "bf16"}
NON_DIFF_DTYPES: Set[str] = {"i32", "u32", "u8", "bool", "int4", "iq4_xs", "iq3_s", "turbo3_tcq", "kvbits_int4", "cptc3_s4", "prq_lcg"}

BINARY_ARITH_MAP: Dict[str, str] = {
    "+": "add",
    "-": "sub",
    "*": "mul",
    "/": "div",
    "%": "mod",
}

BINARY_CMP_MAP: Dict[str, str] = {
    "<": "lt",
    "<=": "le",
    ">": "gt",
    ">=": "ge",
    "==": "eq",
    "!=": "ne",
    "&&": "and",
    "||": "or",
    "|": "or",
}

UNARY_MATH_OPS: Set[str] = {
    "exp",
    "log",
    "sqrt",
    "rsqrt",
    "abs",
    "tanh",
    "sigmoid",
    "silu",
    "gelu",
    "relu",
    "cos",
    "sin",
}

REDUCTION_OPS: Set[str] = {
    "reduce_sum",
    "reduce_max",
    "reduce_mean",
    "reduce_min",
    "rmsnorm",
    "layernorm",
    "softmax",
    "dot",
}

# Tanh-GELU constants: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
GELU_SQRT_2_OVER_PI: float = math.sqrt(2.0 / math.pi)  # 0.7978845608028654
GELU_CUBIC_COEFF: float = 0.044715


# ---------------------------------------------------------------------------
# Schedule & SSA IR Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class TileSchedule:
    """Halide-style loop-tiling and memory-hierarchy schedule for a Vane kernel."""

    block_size: int = 128
    tile_k: int = 32
    vector_width: int = 1
    unroll_factor: int = 1
    use_smem: bool = False
    match_reduction: str = "tree_fp32"
    backward_mode: str = "exact_autograd"
    pinned_smem: List[str] = field(default_factory=list)
    stream_inputs: List[str] = field(default_factory=list)
    backward_targets: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class SSAValue:
    """Typed, layout-annotated SSA register/value."""

    id: str
    dtype: str
    rank: int
    shape: Tuple[Any, ...]
    layout: str  # "scalar" | "row_scalar" | "col_vec" | "elem" | "matrix_2d" | "shared"
    name: Optional[str] = None
    differentiable: bool = True

    def is_vector_lane(self) -> bool:
        return self.layout in ("elem", "col_vec")


@dataclass
class SSAOp:
    """Single SSA instruction (optionally holding nested structured control-flow bodies)."""

    op: str
    result: Optional[SSAValue] = None
    inputs: List[str] = field(default_factory=list)
    attrs: Dict[str, Any] = field(default_factory=dict)
    body: List["SSAOp"] = field(default_factory=list)
    else_body: List["SSAOp"] = field(default_factory=list)

    def format(self, indent: str = "  ") -> str:
        res_s = ""
        if self.result is not None:
            hint = f" ({self.result.name})" if self.result.name else ""
            res_s = f"{self.result.id}: {self.result.dtype}<{self.result.layout}>{hint} = "
        in_s = ", ".join(self.inputs)
        attr_items = [f"{k}={v!r}" for k, v in self.attrs.items()]
        attr_s = f" [{', '.join(attr_items)}]" if attr_items else ""
        head = f"{indent}{res_s}{self.op}({in_s}){attr_s}"
        if not self.body and not self.else_body:
            return head
        lines = [head + " {"]
        for sub in self.body:
            lines.append(sub.format(indent + "  "))
        if self.else_body:
            lines.append(f"{indent}}} else {{")
            for sub in self.else_body:
                lines.append(sub.format(indent + "  "))
        lines.append(f"{indent}}}")
        return "\n".join(lines)


@dataclass
class SSAKernelArg:
    """Typed kernel input parameter lowered into SSA."""

    name: str
    value: SSAValue
    dtype: str
    shape: Tuple[Any, ...]
    is_tensor: bool
    differentiable: bool


@dataclass
class SSASharedBuf:
    """Shared memory allocation metadata."""

    name: str
    dtype: str
    shape: Tuple[Any, ...]
    bytes_size: Optional[int]


@dataclass
class SSATileLoopInfo:
    """Recorded tile loop specification for schedule & loop-nest inspection."""

    var: str
    start: Any
    end: Any
    step: Any
    declarative: bool


@dataclass
class SSAFunction:
    """Complete SSA representation of a lowered `.vane` kernel."""

    name: str
    kernel_kind: str
    schedule: TileSchedule
    params: Dict[str, Any]
    dim_params: List[str]
    scalar_params: Dict[str, Any]
    args: List[SSAKernelArg]
    ret_type: Optional[TensorParamIR]
    output_rank: int
    output_shape: Tuple[Any, ...]
    shared_bufs: List[SSASharedBuf]
    tile_loops: List[SSATileLoopInfo]
    values: Dict[str, SSAValue]
    ops: List[SSAOp]
    return_val: Optional[str]
    has_reductions: bool
    has_quant_ops: bool
    has_matmul_dot: bool

    def format_ir(self) -> str:
        args_s = ", ".join(
            f"{a.name}: {a.dtype}<{a.value.layout}>[{', '.join(str(d) for d in a.shape)}]"
            if a.is_tensor
            else f"{a.name}: {a.dtype}"
            for a in self.args
        )
        lines = [
            f"ssa.kernel @{self.name}({args_s}) -> rank={self.output_rank} shape={self.output_shape} {{",
            f"  // schedule: block_size={self.schedule.block_size}, tile_k={self.schedule.tile_k}, "
            f"vec={self.schedule.vector_width}, unroll={self.schedule.unroll_factor}, "
            f"use_smem={self.schedule.use_smem}, red={self.schedule.match_reduction}",
        ]
        for op in self.ops:
            lines.append(op.format("  "))
        lines.append("}")
        return "\n".join(lines)


@dataclass
class SSABackwardGraph:
    """Symbolic reverse-mode automatic differentiation graph over an `SSAFunction`."""

    forward_fn: SSAFunction
    grad_out_id: str
    values: Dict[str, SSAValue]
    backward_ops: List[SSAOp]
    input_grads: Dict[str, Optional[str]]
    needs_batch_reduce: Dict[str, bool]

    def format_ir(self) -> str:
        lines = [
            f"ssa.backward @{self.forward_fn.name}(grad_out={self.grad_out_id}) {{",
        ]
        for op in self.backward_ops:
            lines.append(op.format("  "))
        for name, gid in self.input_grads.items():
            br = " [batch_reduce_sum]" if self.needs_batch_reduce.get(name, False) else ""
            lines.append(f"  // d_{name} = {gid}{br}")
        lines.append("}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Schedule Extraction
# ---------------------------------------------------------------------------

def _round_warp_multiple(n: int, lo: int = 32, hi: int = 256) -> int:
    n = max(lo, min(hi, int(n)))
    return ((n + 31) // 32) * 32


def extract_tile_schedule(kern: KernelIR, sched: Optional[ScheduleIR] = None) -> TileSchedule:
    """Extract a Halide-style `TileSchedule` from `KernelIR` params + optional `ScheduleIR`."""
    raw_bs = kern.params.get(
        "BLOCK_SIZE",
        kern.params.get("BLOCK_N", kern.params.get("BLOCK_H", kern.params.get("THREADS", 128))),
    )
    block_size = _round_warp_multiple(int(raw_bs)) if isinstance(raw_bs, (int, float)) else 128

    raw_tk = kern.params.get("TILE_K", kern.params.get("G", kern.params.get("GROUP_SIZE", 32)))
    tile_k = int(raw_tk) if isinstance(raw_tk, (int, float)) and int(raw_tk) > 0 else 32
    for tl in kern.tiles:
        if isinstance(tl.step, int) and tl.step > 0:
            tile_k = tl.step
            break

    raw_vec = kern.params.get("VEC_WIDTH", kern.params.get("VECTOR_WIDTH", 1))
    vector_width = int(raw_vec) if isinstance(raw_vec, (int, float)) and int(raw_vec) in (1, 2, 4) else 1

    raw_unroll = kern.params.get("UNROLL", kern.params.get("UNROLL_FACTOR", 1))
    unroll_factor = int(raw_unroll) if isinstance(raw_unroll, (int, float)) and int(raw_unroll) >= 1 else 1

    pinned_smem: List[str] = [sb.name for sb in kern.shared_bufs]
    stream_inputs: List[str] = []
    backward_targets: List[str] = []
    use_smem = len(kern.shared_bufs) > 0

    if sched is not None:
        for targets, tier_ref, _span in sched.pins:
            if tier_ref.name.upper() in ("SMEM", "SRAM"):
                use_smem = True
                for t in targets:
                    if t not in pinned_smem:
                        pinned_smem.append(t)
        for sr in sched.streams:
            for t in sr.targets:
                if t not in stream_inputs:
                    stream_inputs.append(t)
        for targets, _backend_name, _kw, _span in sched.backwards:
            for t in targets:
                if t not in backward_targets:
                    backward_targets.append(t)

    # Row-wise reductions also use a small SMEM warp-reduction scratchpad
    op_kinds = {op.kind for op in kern.ops}
    if op_kinds & {"reduce", "sum", "max", "mean", "rmsnorm", "layernorm", "softmax", "dot"}:
        use_smem = True

    return TileSchedule(
        block_size=block_size,
        tile_k=tile_k,
        vector_width=vector_width,
        unroll_factor=unroll_factor,
        use_smem=use_smem,
        match_reduction=kern.match_reduction or "tree_fp32",
        backward_mode=kern.backward_mode or "exact_autograd",
        pinned_smem=pinned_smem,
        stream_inputs=stream_inputs,
        backward_targets=backward_targets,
    )


# ---------------------------------------------------------------------------
# AST Helpers
# ---------------------------------------------------------------------------

def _expr_uses_ident(expr: Expr, name: str) -> bool:
    if isinstance(expr, Ident):
        return expr.name == name
    if isinstance(expr, UnaryOp):
        return _expr_uses_ident(expr.operand, name)
    if isinstance(expr, BinaryOp):
        return _expr_uses_ident(expr.left, name) or _expr_uses_ident(expr.right, name)
    if isinstance(expr, TernaryOp):
        return (
            _expr_uses_ident(expr.cond, name)
            or _expr_uses_ident(expr.then_expr, name)
            or _expr_uses_ident(expr.else_expr, name)
        )
    if isinstance(expr, IndexExpr):
        return _expr_uses_ident(expr.obj, name) or any(_expr_uses_ident(ix, name) for ix in expr.indices)
    if isinstance(expr, AttrAccess):
        return _expr_uses_ident(expr.obj, name)
    if isinstance(expr, CallExpr):
        return _expr_uses_ident(expr.callee, name) or any(_expr_uses_ident(a.value, name) for a in expr.args)
    if isinstance(expr, ListLit):
        return any(_expr_uses_ident(it, name) for it in expr.items)
    return False


def _stmts_use_ident(stmts: List[Stmt], name: str) -> bool:
    for st in stmts:
        if isinstance(st, LetStmt):
            if _expr_uses_ident(st.value, name):
                return True
        elif isinstance(st, AssignStmt):
            if _expr_uses_ident(st.target, name) or _expr_uses_ident(st.value, name):
                return True
        elif isinstance(st, ExprStmt):
            if _expr_uses_ident(st.expr, name):
                return True
        elif isinstance(st, ReturnStmt):
            if _expr_uses_ident(st.value, name):
                return True
        elif isinstance(st, TileLoopStmt):
            if (
                _expr_uses_ident(st.start, name)
                or _expr_uses_ident(st.end, name)
                or (st.step is not None and _expr_uses_ident(st.step, name))
                or _stmts_use_ident(st.body, name)
            ):
                return True
        elif isinstance(st, IfStmt):
            if (
                _expr_uses_ident(st.cond, name)
                or _stmts_use_ident(st.then_body, name)
                or _stmts_use_ident(st.else_body, name)
            ):
                return True
    return False


def _collect_dim_symbols(raw_shape: List[Expr]) -> List[str]:
    out: List[str] = []

    def walk(e: Expr) -> None:
        if isinstance(e, Ident):
            if e.name not in out:
                out.append(e.name)
        elif isinstance(e, BinaryOp):
            walk(e.left)
            walk(e.right)
        elif isinstance(e, UnaryOp):
            walk(e.operand)

    for d in raw_shape:
        walk(d)
    return out


def _shape_token(d: Expr) -> Any:
    if isinstance(d, IntLit):
        return d.value
    if isinstance(d, Ident):
        return d.name
    return format_expr(d)


def _merge_layout(a: str, b: str) -> str:
    if a == b:
        return a
    if a == "scalar":
        return b
    if b == "scalar":
        return a
    if "matrix_2d" in (a, b):
        return "matrix_2d"
    if "elem" in (a, b):
        return "elem"
    if {a, b} == {"row_scalar", "col_vec"}:
        return "elem"
    return "elem"


def _merge_dtype(a: str, b: str) -> str:
    if a == b:
        return a
    if "f32" in (a, b):
        return "f32"
    if "bf16" in (a, b) or "f16" in (a, b):
        return "f32"
    if "i32" in (a, b):
        return "i32"
    return "f32"


def _merge_shape(va: SSAValue, vb: SSAValue, layout: str) -> Tuple[Any, ...]:
    if len(va.shape) >= len(vb.shape) and va.layout == layout:
        return va.shape
    if len(vb.shape) >= len(va.shape) and vb.layout == layout:
        return vb.shape
    return va.shape if len(va.shape) >= len(vb.shape) else vb.shape


# ---------------------------------------------------------------------------
# AST -> SSA Lowering Engine
# ---------------------------------------------------------------------------

class _SSABuilder:
    def __init__(self, kern: KernelIR, sched: Optional[ScheduleIR]) -> None:
        self.kern = kern
        self.sched = sched
        self.schedule = extract_tile_schedule(kern, sched)
        self.values: Dict[str, SSAValue] = {}
        self.ops: List[SSAOp] = []
        self.env: Dict[str, str] = {}
        self.shared_bufs: List[SSASharedBuf] = []
        self.shared_names: Set[str] = set()
        self.tile_loops: List[SSATileLoopInfo] = []
        self.args: List[SSAKernelArg] = []
        self.return_val: Optional[str] = None
        self.has_reductions: bool = False
        self.has_quant_ops: bool = False
        self.has_matmul_dot: bool = False
        self._counter: int = 0

        # Identify primary tensor layout & symbolic dimension names
        self.dim_params: List[str] = []
        self.row_dim_sym: Optional[str] = None
        self.col_dim_sym: Optional[str] = None
        self.out_col_dim_sym: Optional[str] = None
        self.output_rank: int = 1
        self.output_shape: Tuple[Any, ...] = ()
        self._analyze_signature()

        # Non-dimension compile-time params (e.g. EPS, SCALE, INV_TEMP, G)
        dim_set = set(self.dim_params)
        self.scalar_params: Dict[str, Any] = {}
        for pname, pval in kern.params.items():
            if pname not in dim_set and not isinstance(pval, SymbolicValue):
                self.scalar_params[pname] = pval

    def _new_id(self, hint: Optional[str] = None) -> str:
        idx = self._counter
        self._counter += 1
        if hint:
            clean = "".join(c if (c.isalnum() or c == "_") else "_" for c in hint)
            return f"%v{idx}_{clean}"
        return f"%v{idx}"

    def _register_val(self, val: SSAValue) -> SSAValue:
        self.values[val.id] = val
        return val

    def emit(
        self,
        op: str,
        inputs: List[str],
        dtype: str,
        rank: int,
        shape: Tuple[Any, ...],
        layout: str,
        *,
        attrs: Optional[Dict[str, Any]] = None,
        name: Optional[str] = None,
        differentiable: Optional[bool] = None,
        body: Optional[List[SSAOp]] = None,
        else_body: Optional[List[SSAOp]] = None,
        target_list: Optional[List[SSAOp]] = None,
    ) -> SSAValue:
        if differentiable is None:
            if dtype in NON_DIFF_DTYPES or op in ("const", "param", "dim_size", "dequant"):
                differentiable = False
            else:
                differentiable = any(self.values[i].differentiable for i in inputs if i in self.values)
        val = self._register_val(
            SSAValue(
                id=self._new_id(name),
                dtype=dtype,
                rank=rank,
                shape=shape,
                layout=layout,
                name=name,
                differentiable=differentiable,
            )
        )
        inst = SSAOp(
            op=op,
            result=val,
            inputs=list(inputs),
            attrs=dict(attrs or {}),
            body=list(body or []),
            else_body=list(else_body or []),
        )
        (self.ops if target_list is None else target_list).append(inst)
        return val

    def emit_void(
        self,
        op: str,
        inputs: List[str],
        *,
        attrs: Optional[Dict[str, Any]] = None,
        body: Optional[List[SSAOp]] = None,
        else_body: Optional[List[SSAOp]] = None,
        target_list: Optional[List[SSAOp]] = None,
    ) -> None:
        inst = SSAOp(
            op=op,
            result=None,
            inputs=list(inputs),
            attrs=dict(attrs or {}),
            body=list(body or []),
            else_body=list(else_body or []),
        )
        (self.ops if target_list is None else target_list).append(inst)

    def _analyze_signature(self) -> None:
        # Collect symbolic dims from ret_type and tensor args
        tensor_args = [a for a in self.kern.args if len(a.raw_shape) > 0]
        max_rank = max((len(a.raw_shape) for a in tensor_args), default=1)
        if self.kern.ret_type is not None and len(self.kern.ret_type.raw_shape) > 0:
            self.output_rank = len(self.kern.ret_type.raw_shape)
            self.output_shape = tuple(_shape_token(d) for d in self.kern.ret_type.raw_shape)
        else:
            self.output_rank = max_rank
            first_max = next((a for a in tensor_args if len(a.raw_shape) == max_rank), None)
            self.output_shape = tuple(_shape_token(d) for d in first_max.raw_shape) if first_max else ("N",)

        # Identify primary row/col dims from the first max-rank floating input (or ret_type)
        primary_2d = next(
            (a for a in tensor_args if len(a.raw_shape) == 2 and a.dtype in FLOAT_DTYPES),
            next((a for a in tensor_args if len(a.raw_shape) == 2), None),
        )
        if primary_2d is not None:
            self.row_dim_sym = str(_shape_token(primary_2d.raw_shape[0]))
            self.col_dim_sym = str(_shape_token(primary_2d.raw_shape[1]))
            for sym in (self.row_dim_sym, self.col_dim_sym):
                if sym not in self.dim_params and sym.isidentifier():
                    self.dim_params.append(sym)
            if self.output_rank == 2:
                out_c = str(self.output_shape[1])
                self.out_col_dim_sym = out_c
                if out_c not in self.dim_params and out_c.isidentifier():
                    self.dim_params.append(out_c)
        elif self.output_rank == 1 and self.output_shape:
            self.col_dim_sym = str(self.output_shape[0])
            if self.col_dim_sym not in self.dim_params and self.col_dim_sym.isidentifier():
                self.dim_params.append(self.col_dim_sym)

        # Also record any other standalone dim symbols from tensor shapes (excluding group param G)
        for a in tensor_args:
            for d in a.raw_shape:
                if isinstance(d, Ident) and d.name not in self.dim_params:
                    self.dim_params.append(d.name)
        if self.kern.ret_type is not None:
            for d in self.kern.ret_type.raw_shape:
                if isinstance(d, Ident) and d.name not in self.dim_params:
                    self.dim_params.append(d.name)

    def _classify_arg_layout(self, arg: TensorParamIR) -> Tuple[str, Tuple[Any, ...]]:
        toks = tuple(_shape_token(d) for d in arg.raw_shape)
        rank = len(toks)
        if rank == 0:
            return "scalar", ()
        if self.output_rank == 1 and self.row_dim_sym is None:
            return "elem", toks
        if rank == 2:
            d0 = str(toks[0])
            # Match row dimension -> primary [M, H] elementwise tensor
            if self.row_dim_sym is not None and d0 == self.row_dim_sym:
                return "elem", toks
            return "matrix_2d", toks
        if rank == 1:
            d0 = str(toks[0])
            if self.row_dim_sym is not None and d0 == self.row_dim_sym and d0 != self.col_dim_sym:
                return "row_scalar", toks
            return "col_vec", toks
        return "elem", toks

    def build(self) -> SSAFunction:
        # 1. Lower kernel arguments as SSA input ops
        for a in self.kern.args:
            layout, shape_toks = self._classify_arg_layout(a)
            is_tensor = len(shape_toks) > 0
            diff = is_tensor and (a.dtype in FLOAT_DTYPES)
            val = self.emit(
                "input",
                [],
                dtype=a.dtype,
                rank=len(shape_toks),
                shape=shape_toks,
                layout=layout,
                attrs={"arg_name": a.name, "is_tensor": is_tensor},
                name=a.name,
                differentiable=diff,
            )
            self.env[a.name] = val.id
            self.args.append(
                SSAKernelArg(
                    name=a.name,
                    value=val,
                    dtype=a.dtype,
                    shape=shape_toks,
                    is_tensor=is_tensor,
                    differentiable=diff,
                )
            )

        # 2. Lower kernel body statements
        self._lower_stmts(self.kern.raw_ast.body, self.ops)

        # If no explicit return was found, use the last defined elem value
        if self.return_val is None:
            for op in reversed(self.ops):
                if op.result is not None and op.result.layout in ("elem", "row_scalar"):
                    self.return_val = op.result.id
                    break

        return SSAFunction(
            name=self.kern.name,
            kernel_kind=self.kern.kernel_kind,
            schedule=self.schedule,
            params=dict(self.kern.params),
            dim_params=list(self.dim_params),
            scalar_params=dict(self.scalar_params),
            args=self.args,
            ret_type=self.kern.ret_type,
            output_rank=self.output_rank,
            output_shape=self.output_shape,
            shared_bufs=self.shared_bufs,
            tile_loops=self.tile_loops,
            values=self.values,
            ops=self.ops,
            return_val=self.return_val,
            has_reductions=self.has_reductions,
            has_quant_ops=self.has_quant_ops,
            has_matmul_dot=self.has_matmul_dot,
        )

    def _const(self, value: Any, dtype: str, target_list: List[SSAOp]) -> SSAValue:
        return self.emit(
            "const",
            [],
            dtype=dtype,
            rank=0,
            shape=(),
            layout="scalar",
            attrs={"value": value},
            differentiable=False,
            target_list=target_list,
        )

    def _dim_val(self, dim_name: str, target_list: List[SSAOp]) -> SSAValue:
        return self.emit(
            "dim_size",
            [],
            dtype="f32",
            rank=0,
            shape=(),
            layout="scalar",
            attrs={"dim": dim_name},
            name=dim_name,
            differentiable=False,
            target_list=target_list,
        )

    def _param_val(self, param_name: str, default_val: Any, target_list: List[SSAOp]) -> SSAValue:
        dtype = "i32" if isinstance(default_val, int) and not isinstance(default_val, bool) else "f32"
        return self.emit(
            "param",
            [],
            dtype=dtype,
            rank=0,
            shape=(),
            layout="scalar",
            attrs={"name": param_name, "default": default_val},
            name=param_name,
            differentiable=False,
            target_list=target_list,
        )

    def _lower_stmts(self, stmts: List[Stmt], out_ops: List[SSAOp]) -> None:
        for st in stmts:
            if isinstance(st, SharedDeclStmt):
                sh_toks = tuple(_shape_token(d) for d in (st.type_spec.shape or []))
                sh_vals = [eval_const_expr(d, self.kern.params) for d in (st.type_spec.shape or [])]
                codec = CODEC_REGISTRY.get(st.type_spec.dtype)
                bsize: Optional[int] = None
                if codec is not None and all(isinstance(x, int) for x in sh_vals):
                    elems = 1
                    for x in sh_vals:
                        elems *= x
                    bsize = int(round(elems * codec.bytes_per_val))
                self.shared_bufs.append(SSASharedBuf(st.name, st.type_spec.dtype, sh_toks, bsize))
                self.shared_names.add(st.name)
                self.schedule.use_smem = True
                val = self.emit(
                    "shared_alloc",
                    [],
                    dtype=st.type_spec.dtype,
                    rank=len(sh_toks),
                    shape=sh_toks,
                    layout="shared",
                    attrs={"buffer": st.name, "shape": sh_toks},
                    name=st.name,
                    differentiable=False,
                    target_list=out_ops,
                )
                self.env[st.name] = val.id

            elif isinstance(st, LetStmt):
                v = self._lower_expr(st.value, out_ops, name_hint=st.name)
                self.env[st.name] = v.id

            elif isinstance(st, AssignStmt):
                if isinstance(st.target, Ident):
                    tname = st.target.name
                    rhs = self._lower_expr(st.value, out_ops, name_hint=tname if st.op == "=" else None)
                    if st.op == "=":
                        if tname in self.shared_names:
                            sv = self.emit(
                                "shared_store",
                                [rhs.id],
                                dtype=rhs.dtype,
                                rank=rhs.rank,
                                shape=rhs.shape,
                                layout=rhs.layout,
                                attrs={"buffer": tname},
                                name=tname,
                                differentiable=rhs.differentiable,
                                target_list=out_ops,
                            )
                            self.env[tname] = sv.id
                        else:
                            self.env[tname] = rhs.id
                    else:
                        bin_op = {"+=": "add", "-=": "sub", "*=": "mul"}[st.op]
                        prev_id = self.env.get(tname)
                        if prev_id is None or self.values[prev_id].layout == "shared":
                            prev_v = self._const(0.0, "f32", out_ops)
                        else:
                            prev_v = self.values[prev_id]
                        lay = _merge_layout(prev_v.layout, rhs.layout)
                        dt = _merge_dtype(prev_v.dtype, rhs.dtype)
                        sh = _merge_shape(prev_v, rhs, lay)
                        comb = self.emit(
                            bin_op,
                            [prev_v.id, rhs.id],
                            dtype=dt,
                            rank=len(sh),
                            shape=sh,
                            layout=lay,
                            name=tname,
                            target_list=out_ops,
                        )
                        if tname in self.shared_names:
                            comb = self.emit(
                                "shared_store",
                                [comb.id],
                                dtype=comb.dtype,
                                rank=comb.rank,
                                shape=comb.shape,
                                layout=comb.layout,
                                attrs={"buffer": tname},
                                name=tname,
                                differentiable=comb.differentiable,
                                target_list=out_ops,
                            )
                        self.env[tname] = comb.id
                elif isinstance(st.target, IndexExpr):
                    obj_v = self._lower_expr(st.target.obj, out_ops)
                    idx_vs = [self._lower_expr(ix, out_ops) for ix in st.target.indices]
                    rhs = self._lower_expr(st.value, out_ops)
                    if st.op != "=":
                        bin_op = {"+=": "add", "-=": "sub", "*=": "mul"}[st.op]
                        prev = self.emit(
                            "load_index",
                            [obj_v.id] + [iv.id for iv in idx_vs],
                            dtype=obj_v.dtype,
                            rank=0,
                            shape=(),
                            layout="elem",
                            target_list=out_ops,
                        )
                        rhs = self.emit(
                            bin_op,
                            [prev.id, rhs.id],
                            dtype=_merge_dtype(prev.dtype, rhs.dtype),
                            rank=0,
                            shape=(),
                            layout="elem",
                            target_list=out_ops,
                        )
                    self.emit_void(
                        "store_index",
                        [obj_v.id] + [iv.id for iv in idx_vs] + [rhs.id],
                        target_list=out_ops,
                    )

            elif isinstance(st, TileLoopStmt):
                start_e = eval_const_expr(st.start, self.kern.params)
                end_e = eval_const_expr(st.end, self.kern.params)
                step_e = eval_const_expr(st.step, self.kern.params) if st.step is not None else 1
                if isinstance(step_e, int) and step_e > 0:
                    self.schedule.tile_k = step_e
                var_used = _stmts_use_ident(st.body, st.var)
                self.tile_loops.append(
                    SSATileLoopInfo(
                        var=st.var,
                        start=start_e,
                        end=end_e,
                        step=step_e,
                        declarative=not var_used,
                    )
                )
                if not var_used:
                    # Declarative Halide-style tile scope: lower body directly in outer SSA stream
                    self._lower_stmts(st.body, out_ops)
                else:
                    # Explicit indexed loop: keep structured tile_loop op
                    saved_env = dict(self.env)
                    loop_var_val = self.emit(
                        "loop_iv",
                        [],
                        dtype="i32",
                        rank=0,
                        shape=(),
                        layout="scalar",
                        attrs={"var": st.var, "start": start_e, "end": end_e, "step": step_e},
                        name=st.var,
                        differentiable=False,
                        target_list=[],
                    )
                    self.env[st.var] = loop_var_val.id
                    body_ops: List[SSAOp] = []
                    self._lower_stmts(st.body, body_ops)
                    self.emit_void(
                        "tile_loop",
                        [],
                        attrs={"var": st.var, "iv_id": loop_var_val.id, "start": start_e, "end": end_e, "step": step_e},
                        body=body_ops,
                        target_list=out_ops,
                    )
                    # Preserve variables defined inside loop if referenced after, restore loop iv
                    self.env.pop(st.var, None)
                    for k, v in saved_env.items():
                        if k not in self.env:
                            self.env[k] = v

            elif isinstance(st, IfStmt):
                cond_v = self._lower_expr(st.cond, out_ops)
                pre_env = dict(self.env)
                then_ops: List[SSAOp] = []
                self._lower_stmts(st.then_body, then_ops)
                then_env = dict(self.env)

                self.env = dict(pre_env)
                else_ops: List[SSAOp] = []
                self._lower_stmts(st.else_body, else_ops)
                else_env = dict(self.env)

                has_side_effect = any(
                    o.op in ("sync", "store_index", "return") for o in (then_ops + else_ops)
                )
                if not has_side_effect:
                    # Pure value branches -> branchless SSA `where` (0-divergence & differentiable!)
                    out_ops.extend(then_ops)
                    out_ops.extend(else_ops)
                    self.env = dict(pre_env)
                    mutated_keys = (set(then_env.keys()) | set(else_env.keys())) - set()
                    for k in sorted(mutated_keys):
                        tv = then_env.get(k)
                        ev = else_env.get(k)
                        pv = pre_env.get(k)
                        if tv == ev:
                            if tv is not None:
                                self.env[k] = tv
                            continue
                        if tv is not None and ev is not None:
                            tval = self.values[tv]
                            eval_ = self.values[ev]
                            lay = _merge_layout(cond_v.layout, _merge_layout(tval.layout, eval_.layout))
                            dt = _merge_dtype(tval.dtype, eval_.dtype)
                            sh = _merge_shape(tval, eval_, lay)
                            merged = self.emit(
                                "where",
                                [cond_v.id, tv, ev],
                                dtype=dt,
                                rank=len(sh),
                                shape=sh,
                                layout=lay,
                                name=k,
                                target_list=out_ops,
                            )
                            self.env[k] = merged.id
                        elif tv is not None and pv is not None:
                            tval = self.values[tv]
                            pval = self.values[pv]
                            lay = _merge_layout(cond_v.layout, _merge_layout(tval.layout, pval.layout))
                            dt = _merge_dtype(tval.dtype, pval.dtype)
                            sh = _merge_shape(tval, pval, lay)
                            merged = self.emit(
                                "where",
                                [cond_v.id, tv, pv],
                                dtype=dt,
                                rank=len(sh),
                                shape=sh,
                                layout=lay,
                                name=k,
                                target_list=out_ops,
                            )
                            self.env[k] = merged.id
                        elif ev is not None and pv is not None:
                            eval_ = self.values[ev]
                            pval = self.values[pv]
                            lay = _merge_layout(cond_v.layout, _merge_layout(pval.layout, eval_.layout))
                            dt = _merge_dtype(pval.dtype, eval_.dtype)
                            sh = _merge_shape(pval, eval_, lay)
                            merged = self.emit(
                                "where",
                                [cond_v.id, pv, ev],
                                dtype=dt,
                                rank=len(sh),
                                shape=sh,
                                layout=lay,
                                name=k,
                                target_list=out_ops,
                            )
                            self.env[k] = merged.id
                        elif tv is not None:
                            self.env[k] = tv
                        elif ev is not None:
                            self.env[k] = ev
                else:
                    self.emit_void(
                        "if_stmt",
                        [cond_v.id],
                        body=then_ops,
                        else_body=else_ops,
                        target_list=out_ops,
                    )
                    self.env = dict(pre_env)

            elif isinstance(st, SyncStmt):
                self.emit_void("sync", [], target_list=out_ops)

            elif isinstance(st, ReturnStmt):
                rv = self._lower_expr(st.value, out_ops)
                self.emit_void("return", [rv.id], target_list=out_ops)
                self.return_val = rv.id

            elif isinstance(st, BackwardConfigStmt):
                if "mode" in st.entries:
                    self.schedule.backward_mode = format_expr(st.entries["mode"])
                if "match_reduction" in st.entries:
                    self.schedule.match_reduction = format_expr(st.entries["match_reduction"])

            elif isinstance(st, ExprStmt):
                self._lower_expr(st.expr, out_ops)

    def _lower_expr(self, expr: Expr, out_ops: List[SSAOp], name_hint: Optional[str] = None) -> SSAValue:
        if isinstance(expr, IntLit):
            return self._const(expr.value, "i32", out_ops)
        if isinstance(expr, FloatLit):
            return self._const(expr.value, "f32", out_ops)
        if isinstance(expr, BoolLit):
            return self._const(expr.value, "bool", out_ops)
        if isinstance(expr, BytesLit):
            return self._const(expr.value, "i32", out_ops)
        if isinstance(expr, StringLit):
            return self._const(expr.value, "str", out_ops)

        if isinstance(expr, Ident):
            if expr.name in self.env:
                return self.values[self.env[expr.name]]
            if expr.name in self.dim_params:
                return self._dim_val(expr.name, out_ops)
            if expr.name in self.scalar_params:
                return self._param_val(expr.name, self.scalar_params[expr.name], out_ops)
            if expr.name in self.kern.params:
                val = self.kern.params[expr.name]
                if not isinstance(val, SymbolicValue):
                    return self._param_val(expr.name, val, out_ops)
                return self._dim_val(expr.name, out_ops)
            raise KeyError(f"Undefined identifier {expr.name!r} during SSA lowering of kernel `{self.kern.name}`")

        if isinstance(expr, UnaryOp):
            operand = self._lower_expr(expr.operand, out_ops)
            op_name = "neg" if expr.op == "-" else "not"
            dt = "bool" if op_name == "not" else operand.dtype
            return self.emit(
                op_name,
                [operand.id],
                dtype=dt,
                rank=operand.rank,
                shape=operand.shape,
                layout=operand.layout,
                name=name_hint,
                differentiable=operand.differentiable if op_name == "neg" else False,
                target_list=out_ops,
            )

        if isinstance(expr, BinaryOp):
            lhs = self._lower_expr(expr.left, out_ops)
            rhs = self._lower_expr(expr.right, out_ops)
            lay = _merge_layout(lhs.layout, rhs.layout)
            sh = _merge_shape(lhs, rhs, lay)
            if expr.op in BINARY_ARITH_MAP:
                op_name = BINARY_ARITH_MAP[expr.op]
                dt = "f32" if op_name == "div" else _merge_dtype(lhs.dtype, rhs.dtype)
                return self.emit(
                    op_name,
                    [lhs.id, rhs.id],
                    dtype=dt,
                    rank=len(sh),
                    shape=sh,
                    layout=lay,
                    name=name_hint,
                    target_list=out_ops,
                )
            if expr.op in BINARY_CMP_MAP:
                op_name = BINARY_CMP_MAP[expr.op]
                return self.emit(
                    op_name,
                    [lhs.id, rhs.id],
                    dtype="bool",
                    rank=len(sh),
                    shape=sh,
                    layout=lay,
                    name=name_hint,
                    differentiable=False,
                    target_list=out_ops,
                )
            raise ValueError(f"Unsupported binary operator {expr.op!r}")

        if isinstance(expr, TernaryOp):
            c = self._lower_expr(expr.cond, out_ops)
            t = self._lower_expr(expr.then_expr, out_ops)
            e = self._lower_expr(expr.else_expr, out_ops)
            lay = _merge_layout(c.layout, _merge_layout(t.layout, e.layout))
            dt = _merge_dtype(t.dtype, e.dtype)
            sh = _merge_shape(t, e, lay)
            return self.emit(
                "where",
                [c.id, t.id, e.id],
                dtype=dt,
                rank=len(sh),
                shape=sh,
                layout=lay,
                name=name_hint,
                target_list=out_ops,
            )

        if isinstance(expr, IndexExpr):
            obj_v = self._lower_expr(expr.obj, out_ops)
            idx_vs = [self._lower_expr(ix, out_ops) for ix in expr.indices]
            return self.emit(
                "load_index",
                [obj_v.id] + [iv.id for iv in idx_vs],
                dtype=obj_v.dtype,
                rank=max(0, obj_v.rank - len(idx_vs)),
                shape=obj_v.shape[len(idx_vs):],
                layout="elem" if obj_v.layout != "scalar" else "scalar",
                name=name_hint,
                differentiable=obj_v.differentiable,
                target_list=out_ops,
            )

        if isinstance(expr, CallExpr):
            return self._lower_call(expr, out_ops, name_hint=name_hint)

        raise TypeError(f"Unsupported AST expression in SSA lowering: {type(expr).__name__}")

    def _split_call_args(self, args: List[CallArg]) -> Tuple[List[Expr], Dict[str, Expr]]:
        pos: List[Expr] = []
        kw: Dict[str, Expr] = {}
        for a in args:
            if a.name is not None:
                kw[a.name] = a.value
            else:
                pos.append(a.value)
        return pos, kw

    def _lower_call(self, expr: CallExpr, out_ops: List[SSAOp], name_hint: Optional[str] = None) -> SSAValue:
        if not isinstance(expr.callee, Ident):
            raise ValueError(f"Unsupported non-identifier callee in kernel: {format_expr(expr.callee)}")
        fn = expr.callee.name
        pos, kw = self._split_call_args(expr.args)

        # ---- Unary Elementwise Math ----
        if fn in UNARY_MATH_OPS:
            if len(pos) != 1:
                raise ValueError(f"{fn}() expects 1 positional argument, got {len(pos)}")
            x = self._lower_expr(pos[0], out_ops)
            return self.emit(
                fn,
                [x.id],
                dtype="f32",
                rank=x.rank,
                shape=x.shape,
                layout=x.layout,
                name=name_hint,
                target_list=out_ops,
            )

        # ---- Fused Activations: swiglu(a, b), geglu(a, b) ----
        if fn in ("swiglu", "geglu"):
            if len(pos) != 2:
                raise ValueError(f"{fn}(a, b) expects 2 arguments, got {len(pos)}")
            a = self._lower_expr(pos[0], out_ops)
            b = self._lower_expr(pos[1], out_ops)
            lay = _merge_layout(a.layout, b.layout)
            sh = _merge_shape(a, b, lay)
            return self.emit(
                fn,
                [a.id, b.id],
                dtype="f32",
                rank=len(sh),
                shape=sh,
                layout=lay,
                name=name_hint,
                target_list=out_ops,
            )

        # ---- pow(a, b) ----
        if fn == "pow":
            if len(pos) != 2:
                raise ValueError(f"pow(a, b) expects 2 arguments, got {len(pos)}")
            a = self._lower_expr(pos[0], out_ops)
            b = self._lower_expr(pos[1], out_ops)
            lay = _merge_layout(a.layout, b.layout)
            sh = _merge_shape(a, b, lay)
            return self.emit(
                "pow",
                [a.id, b.id],
                dtype="f32",
                rank=len(sh),
                shape=sh,
                layout=lay,
                name=name_hint,
                target_list=out_ops,
            )

        # ---- clamp(x, lo, hi) ----
        if fn == "clamp":
            if len(pos) != 3:
                raise ValueError(f"clamp(x, lo, hi) expects 3 arguments, got {len(pos)}")
            x = self._lower_expr(pos[0], out_ops)
            lo = self._lower_expr(pos[1], out_ops)
            hi = self._lower_expr(pos[2], out_ops)
            lay = _merge_layout(x.layout, _merge_layout(lo.layout, hi.layout))
            sh = _merge_shape(x, lo, lay)
            return self.emit(
                "clamp",
                [x.id, lo.id, hi.id],
                dtype="f32",
                rank=len(sh),
                shape=sh,
                layout=lay,
                name=name_hint,
                target_list=out_ops,
            )

        # ---- max / min (binary elementwise OR 1-arg row reduction) ----
        if fn in ("max", "min"):
            if len(pos) == 2:
                a = self._lower_expr(pos[0], out_ops)
                b = self._lower_expr(pos[1], out_ops)
                lay = _merge_layout(a.layout, b.layout)
                sh = _merge_shape(a, b, lay)
                return self.emit(
                    fn,
                    [a.id, b.id],
                    dtype=_merge_dtype(a.dtype, b.dtype),
                    rank=len(sh),
                    shape=sh,
                    layout=lay,
                    name=name_hint,
                    target_list=out_ops,
                )
            if len(pos) == 1:
                x = self._lower_expr(pos[0], out_ops)
                axis = eval_const_expr(kw["axis"], self.kern.params) if "axis" in kw else -1
                return self._emit_reduction(f"reduce_{fn}", x, axis, out_ops, name_hint=name_hint)
            raise ValueError(f"{fn}() expects 1 or 2 positional arguments")

        # ---- sum(x) / mean(x) shorthand reductions ----
        if fn in ("sum", "mean"):
            if len(pos) != 1:
                raise ValueError(f"{fn}() expects 1 positional argument")
            x = self._lower_expr(pos[0], out_ops)
            axis = eval_const_expr(kw["axis"], self.kern.params) if "axis" in kw else -1
            return self._emit_reduction(f"reduce_{fn}", x, axis, out_ops, name_hint=name_hint)

        # ---- reduce(sum|max|mean|min, expr, axis=...) ----
        if fn == "reduce":
            if len(pos) < 2 or not isinstance(pos[0], Ident):
                raise ValueError("reduce() expects reduce(sum|max|mean|min, expr, axis=...)")
            red_kind = pos[0].name.lower()
            if red_kind not in ("sum", "max", "mean", "min"):
                raise ValueError(f"Unsupported reduction kind {red_kind!r}")
            x = self._lower_expr(pos[1], out_ops)
            axis = eval_const_expr(kw["axis"], self.kern.params) if "axis" in kw else -1
            return self._emit_reduction(f"reduce_{red_kind}", x, axis, out_ops, name_hint=name_hint)

        # ---- rmsnorm(x, w?, eps=...) ----
        if fn == "rmsnorm":
            if len(pos) < 1:
                raise ValueError("rmsnorm() expects at least 1 argument: rmsnorm(x, w?, eps=...)")
            self.has_reductions = True
            self.schedule.use_smem = True
            x = self._lower_expr(pos[0], out_ops)
            w_expr = pos[1] if len(pos) >= 2 else (kw.get("w") or kw.get("gamma") or kw.get("weight"))
            w = self._lower_expr(w_expr, out_ops) if w_expr is not None else None
            eps_expr = kw.get("eps")
            if eps_expr is not None:
                eps_v = self._lower_expr(eps_expr, out_ops)
            elif "EPS" in self.scalar_params:
                eps_v = self._param_val("EPS", self.scalar_params["EPS"], out_ops)
            else:
                eps_v = self._const(1e-6, "f32", out_ops)
            inps = [x.id, w.id, eps_v.id] if w is not None else [x.id, eps_v.id]
            return self.emit(
                "rmsnorm",
                inps,
                dtype="f32",
                rank=x.rank,
                shape=x.shape,
                layout=x.layout,
                attrs={"has_weight": w is not None},
                name=name_hint,
                target_list=out_ops,
            )

        # ---- layernorm(x, w?, b?, eps=...) ----
        if fn == "layernorm":
            if len(pos) < 1:
                raise ValueError("layernorm() expects at least 1 argument: layernorm(x, w?, b?, eps=...)")
            self.has_reductions = True
            self.schedule.use_smem = True
            x = self._lower_expr(pos[0], out_ops)
            w_expr = pos[1] if len(pos) >= 2 else (kw.get("w") or kw.get("gamma") or kw.get("weight"))
            b_expr = pos[2] if len(pos) >= 3 else (kw.get("b") or kw.get("beta") or kw.get("bias"))
            w = self._lower_expr(w_expr, out_ops) if w_expr is not None else None
            b = self._lower_expr(b_expr, out_ops) if b_expr is not None else None
            eps_expr = kw.get("eps")
            if eps_expr is not None:
                eps_v = self._lower_expr(eps_expr, out_ops)
            elif "EPS" in self.scalar_params:
                eps_v = self._param_val("EPS", self.scalar_params["EPS"], out_ops)
            else:
                eps_v = self._const(1e-5, "f32", out_ops)
            inps = [x.id]
            if w is not None:
                inps.append(w.id)
            if b is not None:
                inps.append(b.id)
            inps.append(eps_v.id)
            return self.emit(
                "layernorm",
                inps,
                dtype="f32",
                rank=x.rank,
                shape=x.shape,
                layout=x.layout,
                attrs={"has_weight": w is not None, "has_bias": b is not None},
                name=name_hint,
                target_list=out_ops,
            )

        # ---- softmax(x, axis=...) ----
        if fn == "softmax":
            if len(pos) != 1:
                raise ValueError("softmax() expects 1 positional argument")
            self.has_reductions = True
            self.schedule.use_smem = True
            x = self._lower_expr(pos[0], out_ops)
            axis = eval_const_expr(kw["axis"], self.kern.params) if "axis" in kw else -1
            return self.emit(
                "softmax",
                [x.id],
                dtype="f32",
                rank=x.rank,
                shape=x.shape,
                layout=x.layout,
                attrs={"axis": axis},
                name=name_hint,
                target_list=out_ops,
            )

        # ---- dequant(q, scale, group=G, codec=int4) ----
        if fn == "dequant":
            if len(pos) < 2:
                raise ValueError("dequant() expects dequant(q, scale, group=G, codec=int4)")
            self.has_quant_ops = True
            q = self._lower_expr(pos[0], out_ops)
            sc = self._lower_expr(pos[1], out_ops)
            grp = eval_const_expr(kw["group"], self.kern.params) if "group" in kw else self.schedule.tile_k
            codec_name = format_expr(kw["codec"]) if "codec" in kw else q.dtype
            deq_shape = (q.shape[0], self.col_dim_sym or "H") if len(q.shape) == 2 else q.shape
            return self.emit(
                "dequant",
                [q.id, sc.id],
                dtype="f32",
                rank=len(deq_shape),
                shape=deq_shape,
                layout="matrix_2d" if len(deq_shape) == 2 else "elem",
                attrs={"group": int(grp) if isinstance(grp, int) else 32, "codec": codec_name},
                name=name_hint,
                differentiable=False,
                target_list=out_ops,
            )

        # ---- dot(a, b) ----
        if fn == "dot":
            if len(pos) != 2:
                raise ValueError("dot(a, b) expects 2 arguments")
            self.has_reductions = True
            self.schedule.use_smem = True
            a = self._lower_expr(pos[0], out_ops)
            b = self._lower_expr(pos[1], out_ops)
            if b.layout == "matrix_2d":
                self.has_matmul_dot = True
                out_sh = (self.row_dim_sym or "M", b.shape[0] if b.shape else (self.out_col_dim_sym or "N"))
                return self.emit(
                    "dot",
                    [a.id, b.id],
                    dtype="f32",
                    rank=2,
                    shape=out_sh,
                    layout="elem",
                    attrs={"mode": "matmul"},
                    name=name_hint,
                    target_list=out_ops,
                )
            # Row-wise inner product: sum_h(a * b) -> row_scalar
            red_sh = (self.row_dim_sym,) if self.row_dim_sym else ()
            return self.emit(
                "dot",
                [a.id, b.id],
                dtype="f32",
                rank=len(red_sh),
                shape=red_sh,
                layout="row_scalar",
                attrs={"mode": "row_dot"},
                name=name_hint,
                target_list=out_ops,
            )

        # ---- where(cond, a, b) ----
        if fn == "where":
            if len(pos) != 3:
                raise ValueError("where(cond, a, b) expects 3 arguments")
            c = self._lower_expr(pos[0], out_ops)
            t = self._lower_expr(pos[1], out_ops)
            e = self._lower_expr(pos[2], out_ops)
            lay = _merge_layout(c.layout, _merge_layout(t.layout, e.layout))
            dt = _merge_dtype(t.dtype, e.dtype)
            sh = _merge_shape(t, e, lay)
            return self.emit(
                "where",
                [c.id, t.id, e.id],
                dtype=dt,
                rank=len(sh),
                shape=sh,
                layout=lay,
                name=name_hint,
                target_list=out_ops,
            )

        raise ValueError(f"Unsupported kernel builtin call `{fn}(...)` in SSA lowering")

    def _emit_reduction(
        self,
        red_op: str,
        x: SSAValue,
        axis: Any,
        out_ops: List[SSAOp],
        name_hint: Optional[str] = None,
    ) -> SSAValue:
        self.has_reductions = True
        self.schedule.use_smem = True
        red_sh = (self.row_dim_sym,) if (self.output_rank == 2 and self.row_dim_sym) else ()
        return self.emit(
            red_op,
            [x.id],
            dtype="f32",
            rank=len(red_sh),
            shape=red_sh,
            layout="row_scalar",
            attrs={"axis": axis},
            name=name_hint,
            target_list=out_ops,
        )


def lower_kernel_to_ssa(kern: KernelIR, sched: Optional[ScheduleIR] = None) -> SSAFunction:
    """Lower a parsed & IR-lowered `.vane` `KernelIR` (+ optional `ScheduleIR`) to `SSAFunction`."""
    return _SSABuilder(kern, sched).build()


# ---------------------------------------------------------------------------
# Reverse-Mode Automatic Differentiation Pass
# ---------------------------------------------------------------------------

class _ReverseADBuilder:
    """Symbolic reverse-mode AD engine over `SSAFunction` (closed over SSA IR)."""

    def __init__(self, fwd: SSAFunction) -> None:
        self.fwd = fwd
        self.values: Dict[str, SSAValue] = dict(fwd.values)
        self.bwd_ops: List[SSAOp] = []
        self.adjoints: Dict[str, str] = {}
        self._counter: int = 0
        self._dim_h_id: Optional[str] = None

    def _new_id(self, hint: Optional[str] = None) -> str:
        idx = self._counter
        self._counter += 1
        if hint:
            clean = "".join(c if (c.isalnum() or c == "_") else "_" for c in hint)
            return f"%d{idx}_{clean}"
        return f"%d{idx}"

    def _emit(
        self,
        op: str,
        inputs: List[str],
        dtype: str,
        layout: str,
        *,
        attrs: Optional[Dict[str, Any]] = None,
        name: Optional[str] = None,
    ) -> str:
        shape = self._shape_for_layout(layout)
        val = SSAValue(
            id=self._new_id(name),
            dtype=dtype,
            rank=len(shape),
            shape=shape,
            layout=layout,
            name=name,
            differentiable=False,
        )
        self.values[val.id] = val
        self.bwd_ops.append(SSAOp(op=op, result=val, inputs=list(inputs), attrs=dict(attrs or {})))
        return val.id

    def _shape_for_layout(self, layout: str) -> Tuple[Any, ...]:
        if layout == "scalar":
            return ()
        if layout == "row_scalar":
            return (self.fwd.output_shape[0],) if self.fwd.output_rank == 2 else ()
        if layout == "col_vec":
            return (self.fwd.output_shape[-1],) if self.fwd.output_shape else ("H",)
        return self.fwd.output_shape

    def _const(self, value: float, dtype: str = "f32") -> str:
        return self._emit("const", [], dtype, "scalar", attrs={"value": value})

    def _dim_h(self) -> str:
        if self._dim_h_id is None:
            col_sym = str(self.fwd.output_shape[-1]) if self.fwd.output_shape else "H"
            self._dim_h_id = self._emit("dim_size", [], "f32", "scalar", attrs={"dim": col_sym}, name=col_sym)
        return self._dim_h_id

    def _bin(self, op: str, a: str, b: str, dtype: str = "f32", name: Optional[str] = None) -> str:
        lay = _merge_layout(self.values[a].layout, self.values[b].layout)
        return self._emit(op, [a, b], dtype, lay, name=name)

    def _un(self, op: str, a: str, dtype: str = "f32", name: Optional[str] = None) -> str:
        return self._emit(op, [a], dtype, self.values[a].layout, name=name)

    def _where(self, c: str, t: str, e: str, name: Optional[str] = None) -> str:
        lay = _merge_layout(
            self.values[c].layout,
            _merge_layout(self.values[t].layout, self.values[e].layout),
        )
        return self._emit("where", [c, t, e], "f32", lay, name=name)

    def _accum(self, target_id: str, contrib_id: str) -> None:
        tgt = self.values[target_id]
        if not tgt.differentiable:
            return
        src = self.values[contrib_id]

        # Automatic broadcast-reduction alignment in reverse mode:
        # 1) Forward broadcast row_scalar -> elem => backward reduces elem -> row_scalar via sum
        if tgt.layout == "row_scalar" and src.layout in ("elem", "col_vec"):
            contrib_id = self._emit("reduce_sum", [contrib_id], "f32", "row_scalar", attrs={"axis": -1})
            src = self.values[contrib_id]
        # 2) Forward reduction elem -> row_scalar => backward broadcasts row_scalar -> elem
        elif tgt.layout in ("elem", "col_vec") and src.layout in ("row_scalar", "scalar"):
            contrib_id = self._emit("broadcast_row", [contrib_id], "f32", "elem")
            src = self.values[contrib_id]

        # Note: for 1D `col_vec` ([H]) inputs in a 2D [M, H] kernel, per-row partial adjoints
        # stay in layout "elem" inside the row-parallel backward kernel and are reduced across
        # batch dim M at kernel exit (mathematically exact by linearity of sum_m dL_m/dtheta).
        if target_id not in self.adjoints:
            self.adjoints[target_id] = contrib_id
        else:
            prev_id = self.adjoints[target_id]
            self.adjoints[target_id] = self._bin("add", prev_id, contrib_id)

    def _gelu_fwd_and_grad(self, a: str) -> Tuple[str, str]:
        """Compute exact tanh-GELU(a) and d(gelu)/da in primitive SSA ops."""
        k = self._const(GELU_SQRT_2_OVER_PI)
        c = self._const(GELU_CUBIC_COEFF)
        c3 = self._const(3.0 * GELU_CUBIC_COEFF)
        half = self._const(0.5)
        one = self._const(1.0)
        a2 = self._bin("mul", a, a)
        a3 = self._bin("mul", a2, a)
        u = self._bin("mul", k, self._bin("add", a, self._bin("mul", c, a3)))
        t = self._un("tanh", u)
        one_p_t = self._bin("add", one, t)
        gelu_a = self._bin("mul", self._bin("mul", half, a), one_p_t)
        sech2 = self._bin("sub", one, self._bin("mul", t, t))
        du = self._bin("mul", k, self._bin("add", one, self._bin("mul", c3, a2)))
        term1 = self._bin("mul", half, one_p_t)
        term2 = self._bin("mul", self._bin("mul", self._bin("mul", half, a), sech2), du)
        dgelu = self._bin("add", term1, term2)
        return gelu_a, dgelu

    def build(self) -> SSABackwardGraph:
        if self.fwd.return_val is None:
            raise ValueError(f"Cannot differentiate kernel `{self.fwd.name}` with no return value")

        ret_val = self.values[self.fwd.return_val]
        grad_out_val = SSAValue(
            id="%grad_out",
            dtype="f32",
            rank=ret_val.rank,
            shape=ret_val.shape,
            layout=ret_val.layout if ret_val.layout != "scalar" else "elem",
            name="grad_out",
            differentiable=False,
        )
        self.values[grad_out_val.id] = grad_out_val
        self.adjoints[self.fwd.return_val] = grad_out_val.id

        # Walk forward ops in reverse topological order
        for op in reversed(self.fwd.ops):
            if op.result is None:
                continue
            out_id = op.result.id
            if out_id not in self.adjoints:
                continue
            g = self.adjoints[out_id]
            self._diff_op(op, g)

        # Collect input gradients & batch-reduce flags
        input_grads: Dict[str, Optional[str]] = {}
        needs_batch_reduce: Dict[str, bool] = {}
        for arg in self.fwd.args:
            if not arg.differentiable:
                input_grads[arg.name] = None
                needs_batch_reduce[arg.name] = False
                continue
            gid = self.adjoints.get(arg.value.id)
            if gid is None:
                # Differentiable input unused in forward expression -> explicit zero gradient
                z = self._const(0.0)
                if arg.value.layout in ("elem", "col_vec"):
                    gid = self._emit("broadcast_row", [z], "f32", "elem", name=f"zero_{arg.name}")
                else:
                    gid = z
            input_grads[arg.name] = gid
            needs_batch_reduce[arg.name] = (
                self.fwd.output_rank == 2
                and arg.value.layout == "col_vec"
                and self.values[gid].layout == "elem"
            )

        return SSABackwardGraph(
            forward_fn=self.fwd,
            grad_out_id=grad_out_val.id,
            values=self.values,
            backward_ops=self.bwd_ops,
            input_grads=input_grads,
            needs_batch_reduce=needs_batch_reduce,
        )

    def _diff_op(self, op: SSAOp, g: str) -> None:
        kind = op.op
        inps = op.inputs
        out_id = op.result.id if op.result is not None else ""

        if kind in ("input", "const", "param", "dim_size", "shared_alloc", "dequant"):
            return

        if kind in ("shared_store", "copy"):
            self._accum(inps[0], g)
            return

        if kind == "broadcast_row":
            self._accum(inps[0], g)
            return

        # ---- Elementwise Binary Arithmetic ----
        if kind == "add":
            self._accum(inps[0], g)
            self._accum(inps[1], g)
            return

        if kind == "sub":
            self._accum(inps[0], g)
            if self.values[inps[1]].differentiable:
                self._accum(inps[1], self._un("neg", g))
            return

        if kind == "mul":
            a, b = inps[0], inps[1]
            if self.values[a].differentiable:
                self._accum(a, self._bin("mul", g, b))
            if self.values[b].differentiable:
                self._accum(b, self._bin("mul", g, a))
            return

        if kind == "div":
            a, b = inps[0], inps[1]
            if self.values[a].differentiable:
                self._accum(a, self._bin("div", g, b))
            if self.values[b].differentiable:
                num = self._un("neg", self._bin("mul", g, a))
                den = self._bin("mul", b, b)
                self._accum(b, self._bin("div", num, den))
            return

        if kind == "pow":
            a, b = inps[0], inps[1]
            if self.values[a].differentiable:
                bm1 = self._bin("sub", b, self._const(1.0))
                da = self._bin("mul", self._bin("mul", g, b), self._bin("pow", a, bm1))
                self._accum(a, da)
            if self.values[b].differentiable:
                safe_a = self._bin("max", a, self._const(1e-12))
                db = self._bin("mul", self._bin("mul", g, out_id), self._un("log", safe_a))
                self._accum(b, db)
            return

        # ---- Elementwise Unary Ops ----
        if kind == "neg":
            self._accum(inps[0], self._un("neg", g))
            return

        if kind == "exp":
            self._accum(inps[0], self._bin("mul", g, out_id))
            return

        if kind == "log":
            self._accum(inps[0], self._bin("div", g, inps[0]))
            return

        if kind == "sqrt":
            da = self._bin("div", self._bin("mul", self._const(0.5), g), out_id)
            self._accum(inps[0], da)
            return

        if kind == "rsqrt":
            y2 = self._bin("mul", out_id, out_id)
            y3 = self._bin("mul", y2, out_id)
            da = self._bin("mul", self._bin("mul", self._const(-0.5), g), y3)
            self._accum(inps[0], da)
            return

        if kind == "abs":
            a = inps[0]
            cond = self._bin("ge", a, self._const(0.0), dtype="bool")
            self._accum(a, self._where(cond, g, self._un("neg", g)))
            return

        if kind == "tanh":
            one_m_y2 = self._bin("sub", self._const(1.0), self._bin("mul", out_id, out_id))
            self._accum(inps[0], self._bin("mul", g, one_m_y2))
            return

        if kind == "sigmoid":
            one_m_y = self._bin("sub", self._const(1.0), out_id)
            dsig = self._bin("mul", out_id, one_m_y)
            self._accum(inps[0], self._bin("mul", g, dsig))
            return

        if kind == "silu":
            a = inps[0]
            s = self._un("sigmoid", a)
            one_m_s = self._bin("sub", self._const(1.0), s)
            dsilu = self._bin("mul", s, self._bin("add", self._const(1.0), self._bin("mul", a, one_m_s)))
            self._accum(a, self._bin("mul", g, dsilu))
            return

        if kind == "gelu":
            a = inps[0]
            _, dgelu = self._gelu_fwd_and_grad(a)
            self._accum(a, self._bin("mul", g, dgelu))
            return

        if kind == "relu":
            a = inps[0]
            cond = self._bin("gt", a, self._const(0.0), dtype="bool")
            self._accum(a, self._where(cond, g, self._const(0.0)))
            return

        if kind == "cos":
            self._accum(inps[0], self._bin("mul", self._un("neg", g), self._un("sin", inps[0])))
            return

        if kind == "sin":
            self._accum(inps[0], self._bin("mul", g, self._un("cos", inps[0])))
            return

        # ---- Fused Gated Activations ----
        if kind == "swiglu":
            a, b = inps[0], inps[1]
            s = self._un("sigmoid", a)
            if self.values[a].differentiable:
                one_m_s = self._bin("sub", self._const(1.0), s)
                dsilu = self._bin("mul", s, self._bin("add", self._const(1.0), self._bin("mul", a, one_m_s)))
                self._accum(a, self._bin("mul", self._bin("mul", g, b), dsilu))
            if self.values[b].differentiable:
                silu_a = self._bin("mul", a, s)
                self._accum(b, self._bin("mul", g, silu_a))
            return

        if kind == "geglu":
            a, b = inps[0], inps[1]
            gelu_a, dgelu = self._gelu_fwd_and_grad(a)
            if self.values[a].differentiable:
                self._accum(a, self._bin("mul", self._bin("mul", g, b), dgelu))
            if self.values[b].differentiable:
                self._accum(b, self._bin("mul", g, gelu_a))
            return

        # ---- Clamping, Min/Max, Select ----
        if kind == "clamp":
            x, lo, hi = inps[0], inps[1], inps[2]
            if self.values[x].differentiable:
                ge_lo = self._bin("ge", x, lo, dtype="bool")
                le_hi = self._bin("le", x, hi, dtype="bool")
                in_rng = self._bin("and", ge_lo, le_hi, dtype="bool")
                self._accum(x, self._where(in_rng, g, self._const(0.0)))
            if self.values[lo].differentiable:
                lt_lo = self._bin("lt", x, lo, dtype="bool")
                self._accum(lo, self._where(lt_lo, g, self._const(0.0)))
            if self.values[hi].differentiable:
                gt_hi = self._bin("gt", x, hi, dtype="bool")
                self._accum(hi, self._where(gt_hi, g, self._const(0.0)))
            return

        if kind == "max":
            a, b = inps[0], inps[1]
            cond = self._bin("ge", a, b, dtype="bool")
            if self.values[a].differentiable:
                self._accum(a, self._where(cond, g, self._const(0.0)))
            if self.values[b].differentiable:
                self._accum(b, self._where(cond, self._const(0.0), g))
            return

        if kind == "min":
            a, b = inps[0], inps[1]
            cond = self._bin("le", a, b, dtype="bool")
            if self.values[a].differentiable:
                self._accum(a, self._where(cond, g, self._const(0.0)))
            if self.values[b].differentiable:
                self._accum(b, self._where(cond, self._const(0.0), g))
            return

        if kind == "where":
            c, t, e = inps[0], inps[1], inps[2]
            if self.values[t].differentiable:
                self._accum(t, self._where(c, g, self._const(0.0)))
            if self.values[e].differentiable:
                self._accum(e, self._where(c, self._const(0.0), g))
            return

        # ---- Row-Wise Reductions ----
        if kind == "reduce_sum":
            x = inps[0]
            self._accum(x, g)  # _accum automatically broadcasts row_scalar -> elem
            return

        if kind == "reduce_mean":
            x = inps[0]
            scaled = self._bin("div", g, self._dim_h())
            self._accum(x, scaled)
            return

        if kind in ("reduce_max", "reduce_min"):
            x = inps[0]
            eq_c = self._bin("eq", x, out_id, dtype="bool")
            mask = self._where(eq_c, self._const(1.0), self._const(0.0))
            cnt = self._emit("reduce_sum", [mask], "f32", "row_scalar", attrs={"axis": -1})
            norm_mask = self._bin("div", mask, cnt)
            dx = self._bin("mul", g, norm_mask)
            self._accum(x, dx)
            return

        # ---- Row-Wise Normalizations & Softmax ----
        if kind == "rmsnorm":
            has_w = bool(op.attrs.get("has_weight", False))
            x = inps[0]
            w = inps[1] if has_w else None
            eps = inps[2] if has_w else inps[1]

            x_sq = self._bin("mul", x, x)
            mean_sq = self._emit("reduce_mean", [x_sq], "f32", "row_scalar", attrs={"axis": -1})
            inv_rms = self._un("rsqrt", self._bin("add", mean_sq, eps))

            if w is not None:
                if self.values[w].differentiable:
                    x_unit = self._bin("mul", x, inv_rms)
                    self._accum(w, self._bin("mul", g, x_unit))
                a = self._bin("mul", g, w)
            else:
                a = g

            if self.values[x].differentiable:
                dot_ax = self._emit(
                    "reduce_sum",
                    [self._bin("mul", a, x)],
                    "f32",
                    "row_scalar",
                    attrs={"axis": -1},
                )
                inv2 = self._bin("mul", inv_rms, inv_rms)
                inv3 = self._bin("mul", inv2, inv_rms)
                coeff = self._bin("mul", self._bin("div", inv3, self._dim_h()), dot_ax)
                dx = self._bin("sub", self._bin("mul", inv_rms, a), self._bin("mul", coeff, x))
                self._accum(x, dx)
            return

        if kind == "layernorm":
            has_w = bool(op.attrs.get("has_weight", False))
            has_b = bool(op.attrs.get("has_bias", False))
            idx = 0
            x = inps[idx]
            idx += 1
            w = inps[idx] if has_w else None
            if has_w:
                idx += 1
            b = inps[idx] if has_b else None
            if has_b:
                idx += 1
            eps = inps[idx]

            mu = self._emit("reduce_mean", [x], "f32", "row_scalar", attrs={"axis": -1})
            xc = self._bin("sub", x, mu)
            var = self._emit("reduce_mean", [self._bin("mul", xc, xc)], "f32", "row_scalar", attrs={"axis": -1})
            inv_std = self._un("rsqrt", self._bin("add", var, eps))
            xhat = self._bin("mul", xc, inv_std)

            if b is not None and self.values[b].differentiable:
                self._accum(b, g)
            if w is not None and self.values[w].differentiable:
                self._accum(w, self._bin("mul", g, xhat))

            a = self._bin("mul", g, w) if w is not None else g
            if self.values[x].differentiable:
                mean_a = self._emit("reduce_mean", [a], "f32", "row_scalar", attrs={"axis": -1})
                mean_axhat = self._emit(
                    "reduce_mean",
                    [self._bin("mul", a, xhat)],
                    "f32",
                    "row_scalar",
                    attrs={"axis": -1},
                )
                inner = self._bin("sub", self._bin("sub", a, mean_a), self._bin("mul", xhat, mean_axhat))
                self._accum(x, self._bin("mul", inv_std, inner))
            return

        if kind == "softmax":
            x = inps[0]
            gy = self._bin("mul", g, out_id)
            dot_gy = self._emit("reduce_sum", [gy], "f32", "row_scalar", attrs={"axis": -1})
            dx = self._bin("mul", out_id, self._bin("sub", g, dot_gy))
            self._accum(x, dx)
            return

        # ---- Linear / Dot Ops ----
        if kind == "dot":
            a, b = inps[0], inps[1]
            mode = op.attrs.get("mode", "row_dot")
            if mode == "row_dot":
                if self.values[a].differentiable:
                    self._accum(a, self._bin("mul", g, b))
                if self.values[b].differentiable:
                    self._accum(b, self._bin("mul", g, a))
            else:
                # Matmul dot: out = a @ b^T  =>  d_a = g @ b,  d_b = g^T @ a
                if self.values[a].differentiable:
                    da = self._emit("dot_bwd_lhs", [g, b], "f32", "elem", attrs={"mode": "matmul"})
                    self._accum(a, da)
                if self.values[b].differentiable:
                    db = self._emit("dot_bwd_rhs", [g, a], "f32", "matrix_2d", attrs={"mode": "matmul"})
                    self._accum(b, db)
            return

        raise NotImplementedError(f"Reverse-mode AD not implemented for SSA op `{kind}`")


def build_reverse_mode_ad(ssa_fn: SSAFunction) -> SSABackwardGraph:
    """Build a symbolic reverse-mode automatic differentiation graph for `ssa_fn`."""
    return _ReverseADBuilder(ssa_fn).build()
