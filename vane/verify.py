# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""Static semantic verifier and analytical 5-tier memory estimator for Vane IR."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .ast_nodes import BinaryOp, Expr, Ident, IntLit, SourceSpan, UnaryOp
from .ir import (
    ArchIR,
    KernelIR,
    ModuleIR,
    ScheduleIR,
    SymbolicValue,
    VerifyContractIR,
    _ARCH_BUILTINS,
    _KERNEL_BUILTINS,
)
from .types import CODEC_REGISTRY, format_bytes, resolve_tier


@dataclass(frozen=True)
class VerificationDiagnostic:
    severity: str  # "error" | "warning"
    code: str
    message: str
    span: SourceSpan

    def __str__(self) -> str:
        return f"{self.span}: {self.severity}[{self.code}]: {self.message}"


@dataclass
class ArchMemoryEstimate:
    arch_name: str
    num_layers: int
    attn_layers: int
    recurrent_layers: int
    pinned_vram_bytes: int
    expert_total_bytes: int
    l1_expert_cache_bytes: int
    l2_ram_bytes: int
    l3_nvme_bytes: int
    kv_bytes_per_token: int
    kda_state_bytes: int
    lora_bytes: int
    ple_bytes: int
    nominal_ctx_tokens: int = 4096

    @property
    def total_vram_required(self) -> int:
        return self.pinned_vram_bytes + self.l1_expert_cache_bytes + self.kv_bytes_per_token * self.nominal_ctx_tokens + self.kda_state_bytes

    def summary(self) -> str:
        return (
            f"Arch `{self.arch_name}` Memory Budget (ctx={self.nominal_ctx_tokens}): "
            f"L1.VRAM={format_bytes(self.total_vram_required)} "
            f"(pinned={format_bytes(self.pinned_vram_bytes)}, l1_cache={format_bytes(self.l1_expert_cache_bytes)}, "
            f"kv={self.kv_bytes_per_token} B/tok, kda_state={format_bytes(self.kda_state_bytes)}), "
            f"L2.RAM={format_bytes(self.l2_ram_bytes)}, "
            f"L3.NVMe={format_bytes(self.l3_nvme_bytes)}, "
            f"experts_total={format_bytes(self.expert_total_bytes)}"
        )


@dataclass
class VerificationReport:
    diagnostics: List[VerificationDiagnostic] = field(default_factory=list)
    memory_estimates: Dict[str, ArchMemoryEstimate] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not any(d.severity == "error" for d in self.diagnostics)

    @property
    def errors(self) -> List[VerificationDiagnostic]:
        return [d for d in self.diagnostics if d.severity == "error"]

    @property
    def warnings(self) -> List[VerificationDiagnostic]:
        return [d for d in self.diagnostics if d.severity == "warning"]

    def add_error(self, code: str, msg: str, span: SourceSpan) -> None:
        self.diagnostics.append(VerificationDiagnostic("error", code, msg, span))

    def add_warning(self, code: str, msg: str, span: SourceSpan) -> None:
        self.diagnostics.append(VerificationDiagnostic("warning", code, msg, span))


def _eval_layer_cond(cond: Optional[Expr], var: str, idx: int) -> bool:
    if cond is None:
        return True
    if isinstance(cond, UnaryOp) and cond.op == "!":
        return not _eval_layer_cond(cond.operand, var, idx)
    if isinstance(cond, BinaryOp):
        def eval_int(e: Expr) -> Optional[int]:
            if isinstance(e, IntLit):
                return e.value
            if isinstance(e, Ident) and e.name == var:
                return idx
            if isinstance(e, BinaryOp):
                lv, rv = eval_int(e.left), eval_int(e.right)
                if lv is None or rv is None:
                    return None
                if e.op == "%":
                    return lv % rv if rv != 0 else None
                if e.op == "+":
                    return lv + rv
                if e.op == "-":
                    return lv - rv
                if e.op == "*":
                    return lv * rv
                if e.op == "/":
                    return lv // rv if rv != 0 else None
            return None

        if cond.op in ("==", "!=", "<", ">", "<=", ">="):
            lv, rv = eval_int(cond.left), eval_int(cond.right)
            if lv is not None and rv is not None:
                return {
                    "==": lv == rv,
                    "!=": lv != rv,
                    "<": lv < rv,
                    ">": lv > rv,
                    "<=": lv <= rv,
                    ">=": lv >= rv,
                }[cond.op]
        if cond.op == "&&":
            return _eval_layer_cond(cond.left, var, idx) and _eval_layer_cond(cond.right, var, idx)
        if cond.op in ("||", "|"):
            return _eval_layer_cond(cond.left, var, idx) or _eval_layer_cond(cond.right, var, idx)
    return True


def estimate_arch_memory(arch: ArchIR, sched: Optional[ScheduleIR]) -> ArchMemoryEstimate:
    L = max(1, arch.num_layers)
    H = arch.hidden_size
    V = arch.vocab_size
    E = arch.experts
    K = arch.topk
    inter = arch.inter_dim
    d_moe_in = arch.latent_dim if arch.latent_dim is not None else H

    q_codec = CODEC_REGISTRY.get(arch.quant_codec, CODEC_REGISTRY["iq4_xs"])
    kv_codec = CODEC_REGISTRY.get(arch.kv_codec, CODEC_REGISTRY["f16"])

    # Count full-attn vs recurrent layers across 0..L
    attn_layers = 0
    rec_layers = 0
    attn_heads = max(1, H // 128)
    kv_heads = max(1, attn_heads // 4)
    head_dim = 128
    mla_kv_rank = 0
    mla_q_rank = 0
    is_mla = False
    kda_heads = attn_heads
    kda_head_dim = 128

    for il in range(arch.layer_start, arch.layer_start + L):
        layer_is_rec = False
        layer_is_attn = False
        for op in arch.layer_ops:
            if not _eval_layer_cond(op.condition, arch.layer_var, il):
                continue
            if op.kind == "kda_recurrent":
                layer_is_rec = True
                if isinstance(op.kwargs.get("heads"), int):
                    kda_heads = op.kwargs["heads"]
                if isinstance(op.kwargs.get("head_dim"), int):
                    kda_head_dim = op.kwargs["head_dim"]
            elif op.kind in ("gqa", "swa"):
                layer_is_attn = True
                if isinstance(op.kwargs.get("heads"), int):
                    attn_heads = op.kwargs["heads"]
                if isinstance(op.kwargs.get("kv_heads"), int):
                    kv_heads = op.kwargs["kv_heads"]
                if isinstance(op.kwargs.get("head_dim"), int):
                    head_dim = op.kwargs["head_dim"]
            elif op.kind == "mla":
                layer_is_attn = True
                is_mla = True
                if isinstance(op.kwargs.get("heads"), int):
                    attn_heads = op.kwargs["heads"]
                if isinstance(op.kwargs.get("kv_lora_rank"), int):
                    mla_kv_rank = op.kwargs["kv_lora_rank"]
                if isinstance(op.kwargs.get("q_lora_rank"), int):
                    mla_q_rank = op.kwargs["q_lora_rank"]
                if isinstance(op.kwargs.get("head_dim"), int):
                    head_dim = op.kwargs["head_dim"]
        if layer_is_rec and not layer_is_attn:
            rec_layers += 1
        elif layer_is_attn:
            attn_layers += 1

    if attn_layers == 0 and rec_layers == 0:
        attn_layers = L

    # Pinned dense weights (attention + router + norms + shared experts + latent proj + embeddings/lm_head)
    attn_bytes_per_layer = 0
    if is_mla and mla_kv_rank > 0:
        q_r = mla_q_rank or (H // 2)
        attn_params = H * q_r + q_r * (attn_heads * head_dim) + H * (mla_kv_rank + 64) + mla_kv_rank * (attn_heads * head_dim * 2) + (attn_heads * head_dim) * H
        attn_bytes_per_layer = int(attn_params * q_codec.bytes_per_val)
    else:
        q_dim = attn_heads * head_dim
        kv_dim = kv_heads * head_dim
        attn_params = H * q_dim + 2 * H * kv_dim + q_dim * H
        attn_bytes_per_layer = int(attn_params * q_codec.bytes_per_val)

    rec_params_per_layer = 3 * H * (kda_heads * kda_head_dim) + (kda_heads * kda_head_dim) * H
    rec_bytes_per_layer = int(rec_params_per_layer * CODEC_REGISTRY["cptc3_s4"].bytes_per_val)

    router_bytes = L * H * max(1, E) * 2  # fp16/bf16 router gates
    norm_bytes = L * H * arch.streams * 4 * 4  # rmsnorms + HC stream mixers in f32
    shared_exp_bytes = L * arch.shared_experts * (3 * H * inter) * q_codec.bytes_per_val
    latent_proj_bytes = L * (2 * H * d_moe_in * 2) if arch.latent_dim is not None else 0
    # Dense FFN fallback if E == 0
    dense_ffn_bytes = 0 if E > 0 else int(L * 3 * H * inter * q_codec.bytes_per_val)
    # Embeddings & lm_head (quantized or streamed if huge; count lm_head in VRAM, tok_embd on host if streamed)
    lm_head_bytes = int(V * H * q_codec.bytes_per_val)
    lora_bytes = int(L * 4 * (2 * H * arch.lora_rank) * 2) if arch.lora_rank > 0 else 0
    ple_bytes = int(L * H * 256 * 2) if arch.ple_config is not None else 0

    pinned_vram = int(
        attn_layers * attn_bytes_per_layer
        + rec_layers * rec_bytes_per_layer
        + router_bytes
        + norm_bytes
        + shared_exp_bytes
        + latent_proj_bytes
        + dense_ffn_bytes
        + lm_head_bytes
        + lora_bytes
        + ple_bytes
    )

    # Routed MoE expert storage (3 matrices per expert: gate, up, down)
    expert_bytes_each = int(3 * d_moe_in * inter * q_codec.bytes_per_val)
    expert_total_bytes = L * E * expert_bytes_each

    # Determine streaming tiers from schedule
    uses_l3 = False
    uses_l2 = False
    experts_streamed = False
    if sched is not None:
        for sr in sched.streams:
            if any("expert" in t or "moe" in t for t in sr.targets):
                experts_streamed = True
                for tr in sr.tiers:
                    ts = resolve_tier(tr.prefix, tr.name)
                    if ts is not None:
                        if ts.rank == 4:
                            uses_l3 = True
                        elif ts.rank == 3:
                            uses_l2 = True

    if E == 0:
        l1_expert_cache = 0
        l2_ram = 0
        l3_nvme = 0
    elif experts_streamed:
        # Working set in L1 VRAM cache: max(topk, min(E, 2*topk)) slots per layer
        l1_slots = min(E, max(K, min(16, 2 * K)))
        l1_expert_cache = L * l1_slots * expert_bytes_each
        if uses_l3:
            # L2 pinned RAM holds warm slab (up to 25% of experts or capped cleanly) + double-buffer staging
            l2_ram = min(expert_total_bytes, max(l1_expert_cache * 2, expert_total_bytes // 4))
            l3_nvme = expert_total_bytes
        elif uses_l2:
            l2_ram = expert_total_bytes
            l3_nvme = 0
        else:
            l1_expert_cache = expert_total_bytes
            l2_ram = 0
            l3_nvme = 0
    else:
        # No streaming schedule -> all experts live in L1 VRAM
        l1_expert_cache = expert_total_bytes
        l2_ram = 0
        l3_nvme = 0

    # Analytical KV bytes/token
    if arch.kv_codec == "kvbits_int4":
        if isinstance(arch.kv_config.get("budget"), int):
            kv_bpt = arch.kv_config["budget"]
        else:
            r_dim = int(arch.kv_config.get("r", 4096))
            kv_bpt = (r_dim * 4) // 8
    elif is_mla and mla_kv_rank > 0:
        kv_bpt = int(round(attn_layers * (mla_kv_rank + 64) * kv_codec.bytes_per_val))
    else:
        kv_bpt = int(round(attn_layers * 2 * kv_heads * head_dim * kv_codec.bytes_per_val))

    # O(1) recurrent KDA state per sequence (f32 state matrix H_kda * d_k * d_v)
    kda_state_bytes = rec_layers * kda_heads * kda_head_dim * kda_head_dim * 4

    return ArchMemoryEstimate(
        arch_name=arch.name,
        num_layers=L,
        attn_layers=attn_layers,
        recurrent_layers=rec_layers,
        pinned_vram_bytes=pinned_vram,
        expert_total_bytes=expert_total_bytes,
        l1_expert_cache_bytes=l1_expert_cache,
        l2_ram_bytes=l2_ram,
        l3_nvme_bytes=l3_nvme,
        kv_bytes_per_token=kv_bpt,
        kda_state_bytes=kda_state_bytes,
        lora_bytes=lora_bytes,
        ple_bytes=ple_bytes,
    )


def _verify_arch(arch: ArchIR, sched: Optional[ScheduleIR], vc: Optional[VerifyContractIR], report: VerificationReport) -> None:
    # 1. Undefined symbols
    defined: Set[str] = set(arch.defined_symbols) | _ARCH_BUILTINS | set(CODEC_REGISTRY.keys())
    for sym, sp in arch.referenced_symbols:
        if sym not in defined:
            report.add_error("UNDEFINED_SYMBOL", f"undefined symbol {sym!r} in arch `{arch.name}`", sp)

    # 2. Codec validity & quantization group alignment
    if arch.quant_codec not in CODEC_REGISTRY:
        report.add_error(
            "UNKNOWN_CODEC",
            f"unknown quantization codec {arch.quant_codec!r} in arch `{arch.name}`",
            arch.span,
        )
    else:
        qc = CODEC_REGISTRY[arch.quant_codec]
        if qc.group_align > 1:
            if arch.hidden_size % qc.group_align != 0:
                report.add_error(
                    "QUANT_ALIGN_ERROR",
                    f"hidden size H={arch.hidden_size} is not divisible by codec `{qc.name}` group alignment {qc.group_align}",
                    arch.span,
                )
            if arch.inter_dim % qc.group_align != 0:
                report.add_error(
                    "QUANT_ALIGN_ERROR",
                    f"FFN inter_dim={arch.inter_dim} is not divisible by codec `{qc.name}` group alignment {qc.group_align}",
                    arch.span,
                )
            if arch.latent_dim is not None and arch.latent_dim % qc.group_align != 0:
                report.add_error(
                    "QUANT_ALIGN_ERROR",
                    f"LatentMoE latent_dim={arch.latent_dim} is not divisible by codec `{qc.name}` group alignment {qc.group_align}",
                    arch.span,
                )

    if arch.kv_codec not in CODEC_REGISTRY:
        report.add_error(
            "UNKNOWN_CODEC",
            f"unknown KV cache codec {arch.kv_codec!r} in arch `{arch.name}`",
            arch.span,
        )

    # 3. Topology / shape consistency
    if arch.num_layers <= 0:
        report.add_error("INVALID_SHAPE", f"arch `{arch.name}` must have num_layers > 0 (got {arch.num_layers})", arch.span)
    if arch.experts > 0 and (arch.topk <= 0 or arch.topk > arch.experts):
        report.add_error(
            "SHAPE_MISMATCH",
            f"invalid MoE routing: topk={arch.topk} must satisfy 1 <= topk <= experts={arch.experts}",
            arch.span,
        )
    if arch.latent_dim is not None and (arch.latent_dim <= 0 or arch.latent_dim > arch.hidden_size):
        report.add_error(
            "SHAPE_MISMATCH",
            f"LatentMoE latent_dim={arch.latent_dim} must satisfy 0 < latent_dim <= H={arch.hidden_size}",
            arch.span,
        )
    if arch.loop_core is not None:
        lc = arch.loop_core
        if not (0 <= lc.start < lc.end <= arch.num_layers):
            report.add_error(
                "SHAPE_MISMATCH",
                f"loop_core range [{lc.start}..{lc.end}) out of bounds for L={arch.num_layers}",
                lc.span,
            )

    for op in arch.layer_ops:
        if op.kind in ("gqa", "swa"):
            heads = op.kwargs.get("heads")
            kv_heads = op.kwargs.get("kv_heads")
            if isinstance(heads, int) and isinstance(kv_heads, int):
                if kv_heads <= 0 or heads % kv_heads != 0:
                    report.add_error(
                        "SHAPE_MISMATCH",
                        f"{op.kind}: heads={heads} must be divisible by kv_heads={kv_heads}",
                        op.span,
                    )
        if op.kind == "kvbits_int4" or op.kwargs.get("kv_codec") == "kvbits_int4":
            kv_a = op.kwargs.get("kv_args", op.kwargs)
            r_v = kv_a.get("r", arch.kv_config.get("r", 4096))
            g_v = kv_a.get("g", arch.kv_config.get("g", 256))
            b_v = kv_a.get("b", arch.kv_config.get("b", 1280))
            if isinstance(r_v, int) and isinstance(g_v, int) and isinstance(b_v, int):
                if g_v + b_v > r_v:
                    report.add_error(
                        "SHAPE_MISMATCH",
                        f"kvbits_int4 slice g+b={g_v + b_v} exceeds shared code dim r={r_v}",
                        op.span,
                    )

    # 4. Explicit verify quant_align rule
    if vc is not None and vc.quant_align_group is not None:
        grp, gspan = vc.quant_align_group
        if grp <= 0 or arch.hidden_size % grp != 0:
            report.add_error(
                "QUANT_ALIGN_ERROR",
                f"verify contract quant_align(group_size={grp}) violated: H={arch.hidden_size} % {grp} != 0",
                gspan,
            )

    # 5. Analytical memory & KV budget estimation
    est = estimate_arch_memory(arch, sched)
    report.memory_estimates[arch.name] = est

    # Check schedule tier_budget constraints
    if sched is not None:
        for tkey, (limit_bytes, bspan) in sched.tier_budgets.items():
            parts = tkey.split(".")
            ts = resolve_tier(parts[0], parts[1]) if len(parts) == 2 else None
            if ts is None:
                report.add_error("INVALID_TIER", f"unknown memory tier {tkey!r} in tier_budget", bspan)
                continue
            if ts.rank == 2 and est.total_vram_required > limit_bytes:
                report.add_error(
                    "VRAM_BUDGET_EXCEEDED",
                    f"arch `{arch.name}` requires {format_bytes(est.total_vram_required)} in L1.VRAM, "
                    f"exceeding schedule tier_budget {format_bytes(limit_bytes)}",
                    bspan,
                )
            elif ts.rank == 3 and est.l2_ram_bytes > limit_bytes:
                report.add_error(
                    "RAM_BUDGET_EXCEEDED",
                    f"arch `{arch.name}` requires {format_bytes(est.l2_ram_bytes)} in L2.PINNED_RAM, "
                    f"exceeding schedule tier_budget {format_bytes(limit_bytes)}",
                    bspan,
                )
            elif ts.rank == 4 and est.l3_nvme_bytes > limit_bytes:
                report.add_error(
                    "NVME_BUDGET_EXCEEDED",
                    f"arch `{arch.name}` requires {format_bytes(est.l3_nvme_bytes)} in L3.NVME_DIRECT, "
                    f"exceeding schedule tier_budget {format_bytes(limit_bytes)}",
                    bspan,
                )

    # Check verify block memory/KV contracts
    if vc is not None:
        if vc.vram_budget is not None:
            lim, sp = vc.vram_budget
            if est.total_vram_required > lim:
                report.add_error(
                    "VRAM_BUDGET_EXCEEDED",
                    f"verify contract `{vc.name}` violated: estimated L1.VRAM={format_bytes(est.total_vram_required)} "
                    f"> vram_budget={format_bytes(lim)}",
                    sp,
                )
        if vc.ram_budget is not None:
            lim, sp = vc.ram_budget
            if est.l2_ram_bytes > lim:
                report.add_error(
                    "RAM_BUDGET_EXCEEDED",
                    f"verify contract `{vc.name}` violated: estimated L2.RAM={format_bytes(est.l2_ram_bytes)} "
                    f"> ram_budget={format_bytes(lim)}",
                    sp,
                )
        if vc.nvme_budget is not None:
            lim, sp = vc.nvme_budget
            if est.l3_nvme_bytes > lim:
                report.add_error(
                    "NVME_BUDGET_EXCEEDED",
                    f"verify contract `{vc.name}` violated: estimated L3.NVMe={format_bytes(est.l3_nvme_bytes)} "
                    f"> nvme_budget={format_bytes(lim)}",
                    sp,
                )
        if vc.kv_bytes_per_token is not None:
            lim, sp = vc.kv_bytes_per_token
            if est.kv_bytes_per_token > lim:
                report.add_error(
                    "KV_BUDGET_EXCEEDED",
                    f"verify contract `{vc.name}` violated: kv_bytes_per_token={est.kv_bytes_per_token} B/tok "
                    f"> limit={lim} B/tok",
                    sp,
                )


def _verify_kernel(kern: KernelIR, vc: Optional[VerifyContractIR], report: VerificationReport) -> None:
    # 1. Undefined symbols
    defined: Set[str] = set(kern.defined_symbols) | _KERNEL_BUILTINS | set(CODEC_REGISTRY.keys())
    for sym, sp in kern.referenced_symbols:
        if sym not in defined:
            report.add_error("UNDEFINED_SYMBOL", f"undefined symbol {sym!r} in kernel `{kern.name}`", sp)

    # 2. Valid dtypes / codecs on args, ret, shared bufs
    for a in kern.args:
        if a.dtype not in CODEC_REGISTRY:
            report.add_error("UNKNOWN_CODEC", f"unknown dtype/codec {a.dtype!r} on arg `{a.name}`", a.span)
    if kern.ret_type is not None and kern.ret_type.dtype not in CODEC_REGISTRY:
        report.add_error("UNKNOWN_CODEC", f"unknown return dtype/codec {kern.ret_type.dtype!r}", kern.ret_type.span)

    total_smem = 0
    for sb in kern.shared_bufs:
        if sb.dtype not in CODEC_REGISTRY:
            report.add_error("UNKNOWN_CODEC", f"unknown dtype {sb.dtype!r} on shared buffer `{sb.name}`", sb.span)
        if sb.bytes_size is not None:
            total_smem += sb.bytes_size
    if total_smem > 98304:  # 96 KiB max dynamic SMEM on Ampere sm_86
        report.add_error(
            "SMEM_OVERFLOW",
            f"kernel `{kern.name}` allocates {format_bytes(total_smem)} shared memory (exceeds 96 KiB SMEM limit)",
            kern.span,
        )

    # 3. Quantization group alignment checks
    group_size = kern.params.get("G", kern.params.get("GROUP_SIZE"))
    for op in kern.ops:
        if op.kind == "dequant" and isinstance(op.kwargs.get("group"), int):
            group_size = op.kwargs["group"]
    if vc is not None and vc.quant_align_group is not None:
        group_size = vc.quant_align_group[0]

    h_dim = kern.params.get("H")
    if isinstance(h_dim, int) and isinstance(group_size, int):
        if group_size <= 0 or h_dim % group_size != 0:
            report.add_error(
                "QUANT_ALIGN_ERROR",
                f"kernel `{kern.name}`: H={h_dim} is not divisible by quantization group_size={group_size}",
                kern.span,
            )
    if isinstance(h_dim, int):
        for a in kern.args:
            if a.dtype in ("int4", "kvbits_int4") and h_dim % 2 != 0:
                report.add_error(
                    "QUANT_ALIGN_ERROR",
                    f"kernel `{kern.name}`: H={h_dim} must be even for packed 4-bit codec `{a.dtype}`",
                    a.span,
                )

    # 4. Shape consistency checks by kernel family & tensor dimensions
    arg_map = {a.name: a for a in kern.args}

    if kern.kernel_kind == "rmsnorm_swiglu_int4":
        x = arg_map.get("x")
        gamma = arg_map.get("gamma")
        w_gate = arg_map.get("w_gate_q") or arg_map.get("w_gate")
        w_up = arg_map.get("w_up_q") or arg_map.get("w_up")
        s_gate = arg_map.get("s_gate")
        s_up = arg_map.get("s_up")
        if x and gamma and len(x.shape) == 2 and len(gamma.shape) == 1:
            if x.shape[1] != gamma.shape[0]:
                report.add_error(
                    "SHAPE_MISMATCH",
                    f"rmsnorm dim mismatch: x has H={x.shape[1]}, gamma has {gamma.shape[0]}",
                    gamma.span,
                )
        if x and w_gate and len(x.shape) == 2 and len(w_gate.shape) == 2:
            xh = x.shape[1]
            wh = w_gate.shape[1]
            expected_packed = xh // 2 if (isinstance(xh, int) and w_gate.dtype in ("int4", "u8")) else None
            if isinstance(xh, int) and isinstance(wh, int):
                if wh not in (xh, expected_packed):
                    report.add_error(
                        "SHAPE_MISMATCH",
                        f"w_gate_q inner dim {wh} does not match x hidden dim H={xh} (or packed H/2={expected_packed})",
                        w_gate.span,
                    )
        if w_gate and w_up and len(w_gate.shape) == 2 and len(w_up.shape) == 2:
            if w_gate.shape != w_up.shape:
                report.add_error(
                    "SHAPE_MISMATCH",
                    f"SwiGLU gate/up shape mismatch: w_gate={w_gate.shape} vs w_up={w_up.shape}",
                    w_up.span,
                )
        if x and s_gate and isinstance(x.shape[-1], int) and isinstance(group_size, int) and len(s_gate.shape) == 2:
            if isinstance(s_gate.shape[1], int) and s_gate.shape[1] * group_size != x.shape[-1]:
                report.add_error(
                    "QUANT_ALIGN_ERROR",
                    f"scale tensor s_gate groups={s_gate.shape[1]} * group_size={group_size} != H={x.shape[-1]}",
                    s_gate.span,
                )
        if s_gate and s_up and s_gate.shape != s_up.shape:
            report.add_error(
                "SHAPE_MISMATCH",
                f"SwiGLU scale mismatch: s_gate={s_gate.shape} vs s_up={s_up.shape}",
                s_up.span,
            )

    elif kern.kernel_kind == "kvbits_cyclic_attn":
        r_dim = kern.params.get("R")
        g_dim = kern.params.get("G_SLICE", kern.params.get("G"))
        b_dim = kern.params.get("B_SLICE", kern.params.get("B_RING"))
        if isinstance(r_dim, int) and isinstance(g_dim, int) and isinstance(b_dim, int):
            if r_dim % 2 != 0:
                report.add_error("QUANT_ALIGN_ERROR", f"KVBits shared code R={r_dim} must be even for INT4 packing", kern.span)
            if g_dim + b_dim > r_dim:
                report.add_error(
                    "SHAPE_MISMATCH",
                    f"KVBits cyclic slice G+B={g_dim + b_dim} exceeds total code dim R={r_dim}",
                    kern.span,
                )
            q_tilde = arg_map.get("q_tilde")
            w_v = arg_map.get("w_v")
            if q_tilde and len(q_tilde.shape) >= 1 and isinstance(q_tilde.shape[-1], int):
                if q_tilde.shape[-1] != g_dim + b_dim:
                    report.add_error(
                        "SHAPE_MISMATCH",
                        f"q_tilde last dim {q_tilde.shape[-1]} != slice width G+B={g_dim + b_dim}",
                        q_tilde.span,
                    )
            if w_v and len(w_v.shape) == 2 and isinstance(w_v.shape[0], int):
                if w_v.shape[0] != g_dim + b_dim:
                    report.add_error(
                        "SHAPE_MISMATCH",
                        f"w_v first dim {w_v.shape[0]} != slice width G+B={g_dim + b_dim}",
                        w_v.span,
                    )

    elif kern.kernel_kind == "kda_gated_delta":
        q, k, v, g = arg_map.get("q"), arg_map.get("k"), arg_map.get("v"), arg_map.get("g")
        if q and k and q.shape != k.shape:
            report.add_error("SHAPE_MISMATCH", f"KDA q shape {q.shape} != k shape {k.shape}", k.span)
        if q and g and q.shape != g.shape:
            report.add_error("SHAPE_MISMATCH", f"KDA decay gate g shape {g.shape} != q shape {q.shape}", g.span)
        if q and v and len(q.shape) >= 3 and len(v.shape) >= 3 and q.shape[:3] != v.shape[:3]:
            report.add_error("SHAPE_MISMATCH", f"KDA v leading dims {v.shape[:3]} != q leading dims {q.shape[:3]}", v.span)

    # 5. Barrier uniformity check
    if kern.divergent_sync_spans:
        for dsp in kern.divergent_sync_spans:
            if vc is not None and vc.barrier_uniform:
                report.add_error(
                    "BARRIER_NON_UNIFORM",
                    f"sync() inside conditional branch violates `barrier_uniform` contract in kernel `{kern.name}`",
                    dsp,
                )
            else:
                report.add_warning(
                    "BARRIER_NON_UNIFORM",
                    f"sync() inside conditional branch may deadlock warps in kernel `{kern.name}`",
                    dsp,
                )


def _verify_schedule(sched: ScheduleIR, mod: ModuleIR, report: VerificationReport) -> None:
    if sched.target not in mod.archs and sched.target not in mod.kernels:
        report.add_error(
            "UNDEFINED_TARGET",
            f"schedule `{sched.name}` targets undefined arch/kernel `{sched.target}`",
            sched.span,
        )

    # Check pin tiers
    for _targets, tr, sp in sched.pins:
        if resolve_tier(tr.prefix, tr.name) is None:
            report.add_error("INVALID_TIER", f"unknown memory tier `{tr.dotted}` in pin()", sp)

    # Check cpu_split tiers
    for _cond, tr, sp in sched.cpu_splits:
        if resolve_tier(tr.prefix, tr.name) is None:
            report.add_error("INVALID_TIER", f"unknown memory tier `{tr.dotted}` in cpu_split()", sp)

    # Check 5-tier lattice ordering in stream() rules
    for sr in sched.streams:
        resolved = []
        for tr in sr.tiers:
            ts = resolve_tier(tr.prefix, tr.name)
            if ts is None:
                report.add_error("INVALID_TIER", f"unknown memory tier `{tr.dotted}` in stream()", tr.span)
            resolved.append((tr, ts))

        if len(set(sr.operators)) > 1:
            report.add_error(
                "TIER_ORDER_VIOLATION",
                f"stream() mixes flow operator '->' and lattice operator '<' in one chain",
                sr.span,
            )
            continue

        for idx, op in enumerate(sr.operators):
            tr_a, ts_a = resolved[idx]
            tr_b, ts_b = resolved[idx + 1]
            if ts_a is None or ts_b is None:
                continue
            if op == "->":
                # Streaming flow must progress strictly L3 -> L2 -> L1 -> L0 (strictly decreasing rank!)
                if ts_a.rank <= ts_b.rank:
                    report.add_error(
                        "TIER_ORDER_VIOLATION",
                        f"invalid streaming tier flow `{tr_a.dotted}` (rank {ts_a.rank}) -> `{tr_b.dotted}` (rank {ts_b.rank}): "
                        "streaming must flow from slower backing storage to faster compute tier (L3 -> L2 -> L1 -> L0)",
                        sr.span,
                    )
            elif op == "<":
                # Lattice inequality must be strictly ascending: L0 < L1 < L2 < L3
                if ts_a.rank >= ts_b.rank:
                    report.add_error(
                        "TIER_ORDER_VIOLATION",
                        f"invalid tier lattice order `{tr_a.dotted}` (rank {ts_a.rank}) < `{tr_b.dotted}` (rank {ts_b.rank}): "
                        "lattice must satisfy L0.REG < L0.SMEM < L1.VRAM < L2.PINNED_RAM < L3.NVME_DIRECT",
                        sr.span,
                    )


def verify_module(mod: ModuleIR) -> VerificationReport:
    report = VerificationReport()

    for sched in mod.schedules.values():
        _verify_schedule(sched, mod, report)

    for vc in mod.verifications.values():
        if vc.target not in mod.archs and vc.target not in mod.kernels:
            report.add_error(
                "UNDEFINED_TARGET",
                f"verify block `{vc.name}` targets undefined arch/kernel `{vc.target}`",
                vc.span,
            )

    for arch in mod.archs.values():
        sched = mod.schedule_for(arch.name)
        vc = mod.verify_for(arch.name)
        _verify_arch(arch, sched, vc, report)

    for kern in mod.kernels.values():
        vc = mod.verify_for(kern.name)
        _verify_kernel(kern, vc, report)

    return report
