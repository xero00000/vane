# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""Typed Streaming Intermediate Representation (IR) and AST -> IR lowering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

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
    KernelDecl,
    LayerLoopStmt,
    LetStmt,
    ListLit,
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
    TypeSpec,
    UnaryOp,
    VerifyDecl,
    VerifyRuleStmt,
)
from .parser import format_expr
from .types import CODEC_REGISTRY


# ---- Constant Evaluation Helper ----

class SymbolicValue:
    """Represents a non-constant symbolic dimension or expression (e.g. M, T, H/2)."""

    def __init__(self, expr_str: str) -> None:
        self.expr_str = expr_str

    def __repr__(self) -> str:
        return self.expr_str

    def __eq__(self, other: object) -> bool:
        return isinstance(other, SymbolicValue) and self.expr_str == other.expr_str


def eval_const_expr(expr: Expr, env: Dict[str, Any]) -> Any:
    if isinstance(expr, IntLit):
        return expr.value
    if isinstance(expr, FloatLit):
        return expr.value
    if isinstance(expr, BytesLit):
        return expr.value
    if isinstance(expr, StringLit):
        return expr.value
    if isinstance(expr, BoolLit):
        return expr.value
    if isinstance(expr, Ident):
        if expr.name in env:
            return env[expr.name]
        if expr.name in CODEC_REGISTRY:
            return expr.name
        return SymbolicValue(expr.name)
    if isinstance(expr, ListLit):
        return [eval_const_expr(x, env) for x in expr.items]
    if isinstance(expr, UnaryOp):
        v = eval_const_expr(expr.operand, env)
        if isinstance(v, (int, float)) and expr.op == "-":
            return -v
        if isinstance(v, bool) and expr.op == "!":
            return not v
        return SymbolicValue(format_expr(expr))
    if isinstance(expr, BinaryOp):
        lv = eval_const_expr(expr.left, env)
        rv = eval_const_expr(expr.right, env)
        if isinstance(lv, (int, float)) and isinstance(rv, (int, float)):
            if expr.op == "+":
                return lv + rv
            if expr.op == "-":
                return lv - rv
            if expr.op == "*":
                return lv * rv
            if expr.op == "/":
                if rv == 0:
                    return SymbolicValue(format_expr(expr))
                return lv // rv if isinstance(lv, int) and isinstance(rv, int) and lv % rv == 0 else lv / rv
            if expr.op == "%":
                if rv == 0:
                    return SymbolicValue(format_expr(expr))
                return lv % rv
            if expr.op == "==":
                return lv == rv
            if expr.op == "!=":
                return lv != rv
            if expr.op == "<":
                return lv < rv
            if expr.op == ">":
                return lv > rv
            if expr.op == "<=":
                return lv <= rv
            if expr.op == ">=":
                return lv >= rv
        return SymbolicValue(format_expr(expr))
    if isinstance(expr, CallExpr):
        return SymbolicValue(format_expr(expr))
    return SymbolicValue(format_expr(expr))


def _eval_call_kwargs(args: List[CallArg], env: Dict[str, Any]) -> Tuple[List[Any], Dict[str, Any]]:
    pos: List[Any] = []
    kw: Dict[str, Any] = {}
    for a in args:
        val = eval_const_expr(a.value, env)
        if a.name is not None:
            kw[a.name] = val
        else:
            pos.append(val)
    return pos, kw


# ---- IR Dataclasses ----

@dataclass
class ArchOpIR:
    kind: str  # rmsnorm, gqa, mla, kda_recurrent, swa, moe_ffn, latent_moe, dense_ffn, lora, ple_inject, ...
    condition: Optional[Expr]
    kwargs: Dict[str, Any]
    raw_expr: CallExpr
    span: SourceSpan


@dataclass
class LoopCoreIR:
    start: int
    end: int
    max_loops: int
    gate: str
    bridge: str
    span: SourceSpan


@dataclass
class ArchIR:
    name: str
    params: Dict[str, Any]
    num_layers: int
    hidden_size: int
    vocab_size: int
    streams: int
    experts: int
    topk: int
    inter_dim: int
    latent_dim: Optional[int]
    shared_experts: int
    quant_codec: str
    kv_codec: str
    kv_config: Dict[str, Any]
    lora_rank: int
    lora_targets: List[str]
    ple_config: Optional[Dict[str, Any]]
    loop_core: Optional[LoopCoreIR]
    layer_var: str
    layer_start: int
    layer_end: int
    layer_ops: List[ArchOpIR]
    defined_symbols: List[str]
    referenced_symbols: List[Tuple[str, SourceSpan]]
    raw_ast: ArchDecl
    span: SourceSpan


@dataclass
class TensorParamIR:
    name: str
    dtype: str
    shape: List[Any]  # int or SymbolicValue
    raw_shape: List[Expr]
    span: SourceSpan


@dataclass
class SharedBufIR:
    name: str
    dtype: str
    shape: List[Any]
    bytes_size: Optional[int]
    span: SourceSpan


@dataclass
class TileLoopIR:
    var: str
    start: Any
    end: Any
    step: Any
    has_sync: bool
    has_divergent_sync: bool
    span: SourceSpan


@dataclass
class KernelOpIR:
    kind: str
    target: Optional[str]
    kwargs: Dict[str, Any]
    in_tile: bool
    in_conditional: bool
    span: SourceSpan


@dataclass
class KernelIR:
    name: str
    params: Dict[str, Any]
    args: List[TensorParamIR]
    ret_type: Optional[TensorParamIR]
    shared_bufs: List[SharedBufIR]
    tiles: List[TileLoopIR]
    ops: List[KernelOpIR]
    sync_spans: List[SourceSpan]
    divergent_sync_spans: List[SourceSpan]
    backward_mode: str
    match_reduction: str
    kernel_kind: str  # rmsnorm_swiglu_int4 | kvbits_cyclic_attn | kda_gated_delta | generic
    defined_symbols: List[str]
    referenced_symbols: List[Tuple[str, SourceSpan]]
    raw_ast: KernelDecl
    span: SourceSpan


@dataclass
class StreamRuleIR:
    targets: List[str]
    policy: str
    tiers: List[TierRef]
    operators: List[str]
    span: SourceSpan


@dataclass
class ScheduleIR:
    name: str
    target: str
    tier_budgets: Dict[str, Tuple[int, SourceSpan]]  # canonical tier -> (bytes, span)
    pins: List[Tuple[List[str], TierRef, SourceSpan]]
    streams: List[StreamRuleIR]
    prefetches: List[Tuple[Dict[str, Any], Optional[str], SourceSpan]]
    cpu_splits: List[Tuple[Expr, TierRef, SourceSpan]]
    graphs: List[Tuple[List[str], List[str], SourceSpan]]
    backwards: List[Tuple[List[str], str, Dict[str, Any], SourceSpan]]
    raw_ast: ScheduleDecl
    span: SourceSpan


@dataclass
class VerifyContractIR:
    name: str
    target: str
    no_data_race: bool = False
    bounds_safe: bool = False
    barrier_uniform: bool = False
    zero_register_spill: bool = False
    fp_error_fwd: Optional[float] = None
    fp_error_bwd: Optional[float] = None
    vram_budget: Optional[Tuple[int, SourceSpan]] = None
    ram_budget: Optional[Tuple[int, SourceSpan]] = None
    nvme_budget: Optional[Tuple[int, SourceSpan]] = None
    kv_bytes_per_token: Optional[Tuple[int, SourceSpan]] = None
    quant_align_group: Optional[Tuple[int, SourceSpan]] = None
    raw_rules: List[VerifyRuleStmt] = field(default_factory=list)
    span: SourceSpan = field(default_factory=lambda: SourceSpan("<none>", 0, 0))


@dataclass
class ModuleIR:
    source_path: str
    archs: Dict[str, ArchIR] = field(default_factory=dict)
    kernels: Dict[str, KernelIR] = field(default_factory=dict)
    schedules: Dict[str, ScheduleIR] = field(default_factory=dict)
    verifications: Dict[str, VerifyContractIR] = field(default_factory=dict)

    def schedule_for(self, target: str) -> Optional[ScheduleIR]:
        for s in self.schedules.values():
            if s.target == target:
                return s
        return None

    def verify_for(self, target: str) -> Optional[VerifyContractIR]:
        for v in self.verifications.values():
            if v.target == target:
                return v
        return None


# ---- Lowering AST -> IR ----

_ARCH_BUILTINS = {
    "rmsnorm", "gqa", "mla", "kda_recurrent", "swa", "moe_ffn", "latent_moe",
    "dense_ffn", "hyper_mix", "hyper_inject", "ple_inject", "ple", "lora",
    "loop_core", "lm_head", "kvbits_int4", "turbo3_tcq", "shared_expert",
    "softmax", "sigmoid", "swiglu", "silu", "relu_sqr", "auto", "mhc", "all",
    "attn_q", "attn_k", "attn_v", "attn_o", "ffn_shexp", "ffn_gate", "ffn_up", "ffn_down",
    "qsa", "dsa", "true", "false",
}

_KERNEL_BUILTINS = {
    "rmsnorm", "layernorm", "swiglu", "geglu", "silu", "gelu", "relu", "tanh", "sigmoid",
    "exp", "log", "abs", "rsqrt", "sqrt", "pow", "clamp", "where", "max", "min", "sum", "mean",
    "reduce", "scan", "dequant", "dot", "matmul", "softmax", "rope_mean_dot", "cyclic_slice",
    "outer", "norm_frob", "cos", "sin", "delta_rule", "prefix_sum", "sync",
    "exact_autograd", "frozen_base_qlora", "bcjr_soft_trellis", "tree_fp32",
    "f32", "bf16", "f16", "i32", "u32", "u8", "int4", "iq4_xs", "iq3_s", "turbo3_tcq", "kvbits_int4",
    "cptc3_s4", "prq_lcg",
}


def _collect_expr_idents(expr: Expr, out: List[Tuple[str, SourceSpan]]) -> None:
    if isinstance(expr, Ident):
        out.append((expr.name, expr.span))
    elif isinstance(expr, UnaryOp):
        _collect_expr_idents(expr.operand, out)
    elif isinstance(expr, BinaryOp):
        _collect_expr_idents(expr.left, out)
        _collect_expr_idents(expr.right, out)
    elif isinstance(expr, TernaryOp):
        _collect_expr_idents(expr.cond, out)
        _collect_expr_idents(expr.then_expr, out)
        _collect_expr_idents(expr.else_expr, out)
    elif isinstance(expr, ListLit):
        for it in expr.items:
            _collect_expr_idents(it, out)
    elif isinstance(expr, AttrAccess):
        _collect_expr_idents(expr.obj, out)
    elif isinstance(expr, IndexExpr):
        _collect_expr_idents(expr.obj, out)
        for ix in expr.indices:
            _collect_expr_idents(ix, out)
    elif isinstance(expr, CallExpr):
        # Do not flag known built-in op names or keyword names
        if not (isinstance(expr.callee, Ident) and (expr.callee.name in _ARCH_BUILTINS or expr.callee.name in _KERNEL_BUILTINS)):
            _collect_expr_idents(expr.callee, out)
        for a in expr.args:
            _collect_expr_idents(a.value, out)


def _extract_arch_calls(expr: Expr, cond: Optional[Expr], env: Dict[str, Any], out: List[ArchOpIR]) -> None:
    if isinstance(expr, TernaryOp):
        _extract_arch_calls(expr.then_expr, expr.cond, env, out)
        neg_cond = UnaryOp("!", expr.cond, expr.cond.span)
        _extract_arch_calls(expr.else_expr, neg_cond, env, out)
    elif isinstance(expr, BinaryOp):
        _extract_arch_calls(expr.left, cond, env, out)
        _extract_arch_calls(expr.right, cond, env, out)
    elif isinstance(expr, CallExpr) and isinstance(expr.callee, Ident):
        op_name = expr.callee.name
        pos, kw = _eval_call_kwargs(expr.args, env)
        # Recursively capture nested calls like moe_ffn(rmsnorm(x), ...) or gqa(..., kv=kvbits_int4(...))
        for a in expr.args:
            if isinstance(a.value, CallExpr) and isinstance(a.value.callee, Ident):
                if a.name == "kv":
                    kw["kv_codec"] = a.value.callee.name
                    _, kv_kw = _eval_call_kwargs(a.value.args, env)
                    kw["kv_args"] = kv_kw
                else:
                    _extract_arch_calls(a.value, cond, env, out)
        if pos and "pos_args" not in kw:
            kw["_pos"] = pos
        out.append(ArchOpIR(kind=op_name, condition=cond, kwargs=kw, raw_expr=expr, span=expr.span))


def _lower_arch(decl: ArchDecl) -> ArchIR:
    env: Dict[str, Any] = {}
    params: Dict[str, Any] = {}
    defined: List[str] = ["x"]
    refs: List[Tuple[str, SourceSpan]] = []

    for p in decl.params:
        val = eval_const_expr(p.default, env) if p.default is not None else SymbolicValue(p.name)
        env[p.name] = val
        params[p.name] = val
        defined.append(p.name)

    num_layers = int(params.get("L", 0)) if isinstance(params.get("L"), (int, float)) else 0
    hidden_size = int(params.get("H", 4096)) if isinstance(params.get("H"), (int, float)) else 4096
    vocab_size = int(params.get("V", 151936)) if isinstance(params.get("V"), (int, float)) else 151936
    experts = int(params.get("E", 0)) if isinstance(params.get("E"), (int, float)) else 0
    topk = int(params.get("K", 0)) if isinstance(params.get("K"), (int, float)) else 0
    inter_dim = int(params.get("INTER", hidden_size)) if isinstance(params.get("INTER"), (int, float)) else hidden_size
    latent_dim = int(params["LATENT"]) if "LATENT" in params and isinstance(params["LATENT"], (int, float)) else None
    quant_codec = str(params.get("Q", "iq4_xs"))
    streams = 1
    shared_experts = 0
    kv_codec = "f16"
    kv_config: Dict[str, Any] = {}
    lora_rank = 0
    lora_targets: List[str] = []
    ple_config: Optional[Dict[str, Any]] = None
    loop_core: Optional[LoopCoreIR] = None
    layer_var = "l"
    layer_start = 0
    layer_end = num_layers
    layer_ops: List[ArchOpIR] = []

    def process_stmt(st: Stmt, in_layer: bool) -> None:
        nonlocal streams, shared_experts, kv_codec, kv_config, lora_rank, lora_targets
        nonlocal ple_config, loop_core, num_layers, vocab_size, experts, topk, inter_dim, latent_dim, quant_codec
        nonlocal layer_var, layer_start, layer_end

        if isinstance(st, LayerLoopStmt):
            layer_var = st.var
            defined.append(st.var)
            s_val = eval_const_expr(st.start, env)
            e_val = eval_const_expr(st.end, env)
            _collect_expr_idents(st.start, refs)
            _collect_expr_idents(st.end, refs)
            if isinstance(s_val, int):
                layer_start = s_val
            if isinstance(e_val, int):
                layer_end = e_val
                num_layers = max(num_layers, e_val - layer_start)
            for inner in st.body:
                process_stmt(inner, in_layer=True)
            return

        if isinstance(st, LetStmt):
            defined.append(st.name)
            _collect_expr_idents(st.value, refs)
            v = eval_const_expr(st.value, env)
            env[st.name] = v
            if in_layer:
                _extract_arch_calls(st.value, None, env, layer_ops)
            return

        if isinstance(st, AssignStmt):
            if isinstance(st.target, Ident):
                tname = st.target.name
                if st.op == "=":
                    defined.append(tname)
                else:
                    refs.append((tname, st.target.span))
                _collect_expr_idents(st.value, refs)
                if tname == "streams":
                    sv = eval_const_expr(st.value, env)
                    if isinstance(sv, int):
                        streams = sv
                elif tname == "kv_cache" and isinstance(st.value, CallExpr) and isinstance(st.value.callee, Ident):
                    kv_codec = st.value.callee.name
                    _, kv_config = _eval_call_kwargs(st.value.args, env)
                elif tname == "output" and isinstance(st.value, CallExpr) and isinstance(st.value.callee, Ident):
                    _, okw = _eval_call_kwargs(st.value.args, env)
                    if "vocab" in okw and isinstance(okw["vocab"], int):
                        vocab_size = okw["vocab"]
                if in_layer:
                    _extract_arch_calls(st.value, None, env, layer_ops)
            return

        if isinstance(st, ExprStmt):
            _collect_expr_idents(st.expr, refs)
            if isinstance(st.expr, CallExpr) and isinstance(st.expr.callee, Ident):
                cname = st.expr.callee.name
                _, kw = _eval_call_kwargs(st.expr.args, env)
                if cname == "lora":
                    if "rank" in kw and isinstance(kw["rank"], int):
                        lora_rank = kw["rank"]
                    if "targets" in kw and isinstance(kw["targets"], list):
                        lora_targets = [str(x) for x in kw["targets"]]
                elif cname == "ple":
                    ple_config = kw
                elif cname == "loop_core":
                    loop_core = LoopCoreIR(
                        start=int(kw.get("start", 0)),
                        end=int(kw.get("end", 0)),
                        max_loops=int(kw.get("max_loops", 1)),
                        gate=str(kw.get("gate", "auto")),
                        bridge=str(kw.get("bridge", "mhc")),
                        span=st.span,
                    )
                elif in_layer:
                    _extract_arch_calls(st.expr, None, env, layer_ops)

    for st in decl.body:
        process_stmt(st, in_layer=False)

    # Extract MoE/KV/LoRA/PLE properties from layer ops
    for op in layer_ops:
        if op.kind in ("moe_ffn", "latent_moe"):
            if isinstance(op.kwargs.get("experts"), int):
                experts = op.kwargs["experts"]
            if isinstance(op.kwargs.get("topk"), int):
                topk = op.kwargs["topk"]
            if isinstance(op.kwargs.get("inter"), int):
                inter_dim = op.kwargs["inter"]
            if isinstance(op.kwargs.get("latent_dim"), int):
                latent_dim = op.kwargs["latent_dim"]
            if "quant" in op.kwargs:
                quant_codec = str(op.kwargs["quant"])
            if isinstance(op.kwargs.get("shared_expert"), int):
                shared_experts = max(shared_experts, op.kwargs["shared_expert"])
            elif op.kwargs.get("shared_expert") is True:
                shared_experts = max(shared_experts, 1)
        elif op.kind == "lora":
            if isinstance(op.kwargs.get("rank"), int):
                lora_rank = max(lora_rank, op.kwargs["rank"])
        elif op.kind in ("gqa", "mla", "swa"):
            if "kv_codec" in op.kwargs:
                kv_codec = str(op.kwargs["kv_codec"])
                kv_config = {**kv_config, **op.kwargs.get("kv_args", {})}
        elif op.kind == "ple_inject":
            ple_config = ple_config or op.kwargs

    return ArchIR(
        name=decl.name,
        params=params,
        num_layers=num_layers,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        streams=streams,
        experts=experts,
        topk=topk,
        inter_dim=inter_dim,
        latent_dim=latent_dim,
        shared_experts=shared_experts,
        quant_codec=quant_codec,
        kv_codec=kv_codec,
        kv_config=kv_config,
        lora_rank=lora_rank,
        lora_targets=lora_targets,
        ple_config=ple_config,
        loop_core=loop_core,
        layer_var=layer_var,
        layer_start=layer_start,
        layer_end=layer_end,
        layer_ops=layer_ops,
        defined_symbols=defined,
        referenced_symbols=refs,
        raw_ast=decl,
        span=decl.span,
    )


def _infer_kernel_kind(name: str, ops: List[KernelOpIR], arg_types: List[TensorParamIR]) -> str:
    low = name.lower()
    op_kinds = {o.kind for o in ops}
    dtypes = {a.dtype for a in arg_types}
    arg_names = {a.name for a in arg_types}
    if "kvbits" in low or "cyclic_slice" in op_kinds or "kvbits_int4" in dtypes:
        return "kvbits_cyclic_attn"
    if "kda" in low or ("delta" in low and "scan" in op_kinds) or "scan" in op_kinds:
        return "kda_gated_delta"
    if low == "rmsnorm_swiglu_int4" or (
        "rmsnorm" in op_kinds
        and "swiglu" in op_kinds
        and "dequant" in op_kinds
        and {"w_gate_q", "w_up_q"}.issubset(arg_names)
    ):
        return "rmsnorm_swiglu_int4"
    return "generic"


def _lower_kernel(decl: KernelDecl) -> KernelIR:
    env: Dict[str, Any] = {}
    params: Dict[str, Any] = {}
    defined: List[str] = []
    refs: List[Tuple[str, SourceSpan]] = []

    for p in decl.params:
        val = eval_const_expr(p.default, env) if p.default is not None else SymbolicValue(p.name)
        env[p.name] = val
        params[p.name] = val
        defined.append(p.name)

    # First pass over shapes to record symbolic dimension names (e.g., M, B, T, H, N)
    def collect_shape_symbols(ts: TypeSpec) -> None:
        if ts.shape:
            for dim_e in ts.shape:
                if isinstance(dim_e, Ident) and dim_e.name not in defined:
                    defined.append(dim_e.name)

    args_ir: List[TensorParamIR] = []
    for a in decl.args:
        defined.append(a.name)
        collect_shape_symbols(a.type_spec)
        shape_vals = [eval_const_expr(d, env) for d in (a.type_spec.shape or [])]
        args_ir.append(
            TensorParamIR(
                name=a.name,
                dtype=a.type_spec.dtype,
                shape=shape_vals,
                raw_shape=list(a.type_spec.shape or []),
                span=a.span,
            )
        )

    ret_ir: Optional[TensorParamIR] = None
    if decl.ret_type is not None:
        ret_shape = [eval_const_expr(d, env) for d in (decl.ret_type.shape or [])]
        for d in decl.ret_type.shape or []:
            _collect_expr_idents(d, refs)
        ret_ir = TensorParamIR(
            name="__return__",
            dtype=decl.ret_type.dtype,
            shape=ret_shape,
            raw_shape=list(decl.ret_type.shape or []),
            span=decl.ret_type.span,
        )

    shared_bufs: List[SharedBufIR] = []
    tiles: List[TileLoopIR] = []
    ops: List[KernelOpIR] = []
    sync_spans: List[SourceSpan] = []
    divergent_sync_spans: List[SourceSpan] = []
    backward_mode = "exact_autograd"
    match_reduction = "tree_fp32"

    def extract_kernel_ops(expr: Expr, target: Optional[str], in_tile: bool, in_cond: bool) -> None:
        if isinstance(expr, CallExpr) and isinstance(expr.callee, Ident):
            _, kw = _eval_call_kwargs(expr.args, env)
            ops.append(
                KernelOpIR(
                    kind=expr.callee.name,
                    target=target,
                    kwargs=kw,
                    in_tile=in_tile,
                    in_conditional=in_cond,
                    span=expr.span,
                )
            )
            for a in expr.args:
                extract_kernel_ops(a.value, None, in_tile, in_cond)
        elif isinstance(expr, BinaryOp):
            extract_kernel_ops(expr.left, None, in_tile, in_cond)
            extract_kernel_ops(expr.right, None, in_tile, in_cond)
        elif isinstance(expr, UnaryOp):
            extract_kernel_ops(expr.operand, None, in_tile, in_cond)

    def walk(stmts: List[Stmt], in_tile: bool, in_cond: bool) -> Tuple[bool, bool]:
        nonlocal backward_mode, match_reduction
        saw_sync = False
        saw_div_sync = False
        for st in stmts:
            if isinstance(st, SharedDeclStmt):
                defined.append(st.name)
                sh_vals = [eval_const_expr(d, env) for d in (st.type_spec.shape or [])]
                for d in st.type_spec.shape or []:
                    _collect_expr_idents(d, refs)
                codec = CODEC_REGISTRY.get(st.type_spec.dtype)
                bsize: Optional[int] = None
                if codec is not None and all(isinstance(x, int) for x in sh_vals):
                    elems = 1
                    for x in sh_vals:
                        elems *= x
                    bsize = int(round(elems * codec.bytes_per_val))
                shared_bufs.append(
                    SharedBufIR(
                        name=st.name,
                        dtype=st.type_spec.dtype,
                        shape=sh_vals,
                        bytes_size=bsize,
                        span=st.span,
                    )
                )
            elif isinstance(st, TileLoopStmt):
                defined.append(st.var)
                _collect_expr_idents(st.start, refs)
                _collect_expr_idents(st.end, refs)
                if st.step is not None:
                    _collect_expr_idents(st.step, refs)
                s_sync, s_div = walk(st.body, in_tile=True, in_cond=in_cond)
                saw_sync = saw_sync or s_sync
                saw_div_sync = saw_div_sync or s_div
                tiles.append(
                    TileLoopIR(
                        var=st.var,
                        start=eval_const_expr(st.start, env),
                        end=eval_const_expr(st.end, env),
                        step=eval_const_expr(st.step, env) if st.step is not None else 1,
                        has_sync=s_sync,
                        has_divergent_sync=s_div,
                        span=st.span,
                    )
                )
            elif isinstance(st, IfStmt):
                _collect_expr_idents(st.cond, refs)
                t_sync, t_div = walk(st.then_body, in_tile=in_tile, in_cond=True)
                e_sync, e_div = walk(st.else_body, in_tile=in_tile, in_cond=True)
                saw_sync = saw_sync or t_sync or e_sync
                saw_div_sync = saw_div_sync or t_div or e_div
            elif isinstance(st, SyncStmt):
                sync_spans.append(st.span)
                saw_sync = True
                if in_cond:
                    divergent_sync_spans.append(st.span)
                    saw_div_sync = True
            elif isinstance(st, LetStmt):
                defined.append(st.name)
                _collect_expr_idents(st.value, refs)
                extract_kernel_ops(st.value, st.name, in_tile, in_cond)
            elif isinstance(st, AssignStmt):
                if isinstance(st.target, Ident):
                    if st.op == "=":
                        defined.append(st.target.name)
                    else:
                        refs.append((st.target.name, st.target.span))
                    tname = st.target.name
                else:
                    _collect_expr_idents(st.target, refs)
                    tname = format_expr(st.target)
                _collect_expr_idents(st.value, refs)
                extract_kernel_ops(st.value, tname, in_tile, in_cond)
            elif isinstance(st, ReturnStmt):
                _collect_expr_idents(st.value, refs)
                extract_kernel_ops(st.value, "__return__", in_tile, in_cond)
            elif isinstance(st, BackwardConfigStmt):
                if "mode" in st.entries:
                    backward_mode = format_expr(st.entries["mode"])
                if "match_reduction" in st.entries:
                    match_reduction = format_expr(st.entries["match_reduction"])
            elif isinstance(st, ExprStmt):
                _collect_expr_idents(st.expr, refs)
                extract_kernel_ops(st.expr, None, in_tile, in_cond)
        return saw_sync, saw_div_sync

    walk(decl.body, in_tile=False, in_cond=False)
    kkind = _infer_kernel_kind(decl.name, ops, args_ir)

    return KernelIR(
        name=decl.name,
        params=params,
        args=args_ir,
        ret_type=ret_ir,
        shared_bufs=shared_bufs,
        tiles=tiles,
        ops=ops,
        sync_spans=sync_spans,
        divergent_sync_spans=divergent_sync_spans,
        backward_mode=backward_mode,
        match_reduction=match_reduction,
        kernel_kind=kkind,
        defined_symbols=defined,
        referenced_symbols=refs,
        raw_ast=decl,
        span=decl.span,
    )


def _lower_schedule(decl: ScheduleDecl) -> ScheduleIR:
    tier_budgets: Dict[str, Tuple[int, SourceSpan]] = {}
    pins: List[Tuple[List[str], TierRef, SourceSpan]] = []
    streams: List[StreamRuleIR] = []
    prefetches: List[Tuple[Dict[str, Any], Optional[str], SourceSpan]] = []
    cpu_splits: List[Tuple[Expr, TierRef, SourceSpan]] = []
    graphs: List[Tuple[List[str], List[str], SourceSpan]] = []
    backwards: List[Tuple[List[str], str, Dict[str, Any], SourceSpan]] = []

    for st in decl.body:
        if isinstance(st, TierBudgetStmt):
            for c in st.constraints:
                if isinstance(c, BinaryOp) and c.op == "<=" and isinstance(c.left, AttrAccess):
                    tkey = f"{format_expr(c.left.obj)}.{c.left.attr}"
                    val = eval_const_expr(c.right, {})
                    if isinstance(val, int):
                        tier_budgets[tkey] = (val, c.span)
        elif isinstance(st, PinStmt):
            tlist = [format_expr(a.value) for a in st.targets]
            pins.append((tlist, st.tier, st.span))
        elif isinstance(st, StreamStmt):
            tlist: List[str] = []
            policy = "slru"
            for a in st.targets:
                if a.name == "policy":
                    policy = format_expr(a.value)
                else:
                    tlist.append(format_expr(a.value))
            # Also check tier args for policy like L1.VRAM_CACHE(lfu_lru)
            for tr in st.tiers:
                for ta in tr.args:
                    if ta.name == "policy" or ta.name is None:
                        cand = format_expr(ta.value)
                        if cand in ("slru", "lru", "lfu_lru", "lru_lfu"):
                            policy = cand
            streams.append(
                StreamRuleIR(
                    targets=tlist,
                    policy=policy,
                    tiers=st.tiers,
                    operators=st.operators,
                    span=st.span,
                )
            )
        elif isinstance(st, PrefetchStmt):
            kw: Dict[str, Any] = {}
            for idx, a in enumerate(st.args):
                key = a.name if a.name else f"arg{idx}"
                kw[key] = format_expr(a.value)
            ov = format_expr(st.overlap) if st.overlap is not None else kw.get("overlap")
            prefetches.append((kw, ov, st.span))
        elif isinstance(st, CpuSplitStmt):
            cpu_splits.append((st.condition, st.tier, st.span))
        elif isinstance(st, GraphStmt):
            modes = [format_expr(a.value) for a in st.args]
            # Split '|' binary chain into backend targets
            backends: List[str] = []

            def collect_pipe(e: Expr) -> None:
                if isinstance(e, BinaryOp) and e.op == "|":
                    collect_pipe(e.left)
                    collect_pipe(e.right)
                else:
                    backends.append(format_expr(e))

            collect_pipe(st.target)
            graphs.append((modes, backends, st.span))
        elif isinstance(st, BackwardSchedStmt):
            targets = [format_expr(a.value) for a in st.args]
            if isinstance(st.target, CallExpr) and isinstance(st.target.callee, Ident):
                bname = st.target.callee.name
                pos, kw = _eval_call_kwargs(st.target.args, {})
                kw["_pos"] = [str(p) for p in pos]
            else:
                bname = format_expr(st.target)
                kw = {}
            backwards.append((targets, bname, kw, st.span))

    return ScheduleIR(
        name=decl.name,
        target=decl.target,
        tier_budgets=tier_budgets,
        pins=pins,
        streams=streams,
        prefetches=prefetches,
        cpu_splits=cpu_splits,
        graphs=graphs,
        backwards=backwards,
        raw_ast=decl,
        span=decl.span,
    )


def _lower_verify(decl: VerifyDecl) -> VerifyContractIR:
    vc = VerifyContractIR(name=decl.name, target=decl.target, raw_rules=list(decl.body), span=decl.span)
    for r in decl.body:
        rn = r.name
        if rn == "no_data_race":
            vc.no_data_race = True
        elif rn == "bounds_safe":
            vc.bounds_safe = True
        elif rn == "barrier_uniform":
            vc.barrier_uniform = True
        elif rn == "zero_register_spill":
            vc.zero_register_spill = True
        elif rn == "fp_error" and r.rhs is not None:
            v = eval_const_expr(r.rhs, {})
            if isinstance(v, (int, float)):
                tag = format_expr(r.args[0].value) if r.args else "fwd"
                if tag == "bwd":
                    vc.fp_error_bwd = float(v)
                else:
                    vc.fp_error_fwd = float(v)
        elif rn == "vram_budget" and r.rhs is not None:
            v = eval_const_expr(r.rhs, {})
            if isinstance(v, int):
                vc.vram_budget = (v, r.span)
        elif rn == "ram_budget" and r.rhs is not None:
            v = eval_const_expr(r.rhs, {})
            if isinstance(v, int):
                vc.ram_budget = (v, r.span)
        elif rn == "nvme_budget" and r.rhs is not None:
            v = eval_const_expr(r.rhs, {})
            if isinstance(v, int):
                vc.nvme_budget = (v, r.span)
        elif rn == "kv_bytes_per_token" and r.rhs is not None:
            v = eval_const_expr(r.rhs, {})
            if isinstance(v, int):
                vc.kv_bytes_per_token = (v, r.span)
        elif rn == "quant_align":
            for a in r.args:
                val = eval_const_expr(a.value, {})
                if a.name == "group_size" and isinstance(val, int):
                    vc.quant_align_group = (val, r.span)
                elif a.name is None and isinstance(val, int):
                    vc.quant_align_group = (val, r.span)
    return vc


def lower_to_ir(program: Program) -> ModuleIR:
    mod = ModuleIR(source_path=program.source_path)
    for d in program.decls:
        if isinstance(d, ArchDecl):
            mod.archs[d.name] = _lower_arch(d)
        elif isinstance(d, KernelDecl):
            mod.kernels[d.name] = _lower_kernel(d)
        elif isinstance(d, ScheduleDecl):
            mod.schedules[d.name] = _lower_schedule(d)
        elif isinstance(d, VerifyDecl):
            mod.verifications[d.name] = _lower_verify(d)
    return mod
