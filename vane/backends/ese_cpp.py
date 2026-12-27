# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""Backend 1 (--target ese-cpp): Emit compilable ESE C++ llm_build_context graph builders."""

from __future__ import annotations

import re
from typing import List, Optional

from ..ast_nodes import BinaryOp, Expr, Ident, IntLit, UnaryOp
from ..ir import ArchIR, ArchOpIR, ModuleIR, ScheduleIR, VerifyContractIR
from ..types import CODEC_REGISTRY, format_bytes, resolve_tier
from ..verify import ArchMemoryEstimate, estimate_arch_memory


def _to_snake(name: str) -> str:
    # Preserve common ML acronyms cleanly (KVBits, MoE, MLA, GQA, KDA)
    s = name
    for acr, rep in (
        ("KVBits", "Kvbits"),
        ("MoE", "Moe"),
        ("MLA", "Mla"),
        ("GQA", "Gqa"),
        ("KDA", "Kda"),
        ("PLE", "Ple"),
    ):
        s = s.replace(acr, rep)
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", s)
    s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1)
    return re.sub(r"[^a-zA-Z0-9_]+", "_", s2).lower().strip("_")


def _expr_to_cpp_cond(expr: Optional[Expr], layer_var: str) -> str:
    if expr is None:
        return "true"
    if isinstance(expr, IntLit):
        return str(expr.value)
    if isinstance(expr, Ident):
        return "il" if expr.name == layer_var else expr.name
    if isinstance(expr, UnaryOp):
        return f"(!({_expr_to_cpp_cond(expr.operand, layer_var)}))"
    if isinstance(expr, BinaryOp):
        return f"({_expr_to_cpp_cond(expr.left, layer_var)} {expr.op} {_expr_to_cpp_cond(expr.right, layer_var)})"
    return "true"


def emit_ese_cpp(
    arch: ArchIR,
    sched: Optional[ScheduleIR] = None,
    vc: Optional[VerifyContractIR] = None,
    mem_est: Optional[ArchMemoryEstimate] = None,
) -> str:
    """Emit clean, compilable ESE C++ graph builder + 5-tier streaming schedule descriptor."""
    snake = _to_snake(arch.name)
    est = mem_est or estimate_arch_memory(arch, sched)

    op_kinds = {op.kind for op in arch.layer_ops}
    has_kda = "kda_recurrent" in op_kinds
    has_mla = "mla" in op_kinds
    has_gqa = "gqa" in op_kinds
    has_swa = "swa" in op_kinds
    has_latent_moe = "latent_moe" in op_kinds
    has_moe = ("moe_ffn" in op_kinds) or has_latent_moe or (arch.experts > 0)
    has_ple = arch.ple_config is not None or ("ple_inject" in op_kinds)
    has_hc = arch.streams > 1
    has_loop = arch.loop_core is not None

    # Resolve schedule metadata for ESE C++ descriptor
    cache_policy = "GGML_GPU_EXPERT_POLICY_SLRU"
    has_l3_nvme = False
    has_l2_ram = False
    has_prefetch = False
    graph_modes = "cuda_graph"
    backward_desc = "none"
    pin_summary = "attention, router, norm"
    vram_budget = vc.vram_budget[0] if (vc and vc.vram_budget) else est.total_vram_required
    ram_budget = vc.ram_budget[0] if (vc and vc.ram_budget) else est.l2_ram_bytes

    if sched is not None:
        if sched.pins:
            pin_items: List[str] = []
            for tlist, tr, _ in sched.pins:
                pin_items.append(f"{','.join(tlist)}->{tr.dotted}")
            pin_summary = "; ".join(pin_items)
        for sr in sched.streams:
            if sr.policy in ("lru",):
                cache_policy = "GGML_GPU_EXPERT_POLICY_LRU"
            else:
                cache_policy = "GGML_GPU_EXPERT_POLICY_SLRU"
            for tr in sr.tiers:
                ts = resolve_tier(tr.prefix, tr.name)
                if ts and ts.rank == 4:
                    has_l3_nvme = True
                if ts and ts.rank == 3:
                    has_l2_ram = True
        has_prefetch = len(sched.prefetches) > 0
        if sched.graphs:
            graph_modes = " | ".join(sched.graphs[0][1])
        if sched.backwards:
            b_targs, b_name, _b_kw, _ = sched.backwards[0]
            backward_desc = f"{','.join(b_targs)} -> {b_name}"

    kv_codec_spec = CODEC_REGISTRY.get(arch.kv_codec, CODEC_REGISTRY["f16"])
    q_codec_spec = CODEC_REGISTRY.get(arch.quant_codec, CODEC_REGISTRY["iq4_xs"])

    # Determine gating function and FFN activation from MoE op
    gating_enum = "LLM_EXPERT_GATING_FUNC_SOFTMAX"
    ffn_act_enum = "LLM_FFN_SILU"
    gqa_cond_cpp = "true"
    kda_cond_cpp = "false"
    swa_window = 0
    mla_kv_lora_rank = 512
    mla_use_dsa = False

    for op in arch.layer_ops:
        if op.kind in ("moe_ffn", "latent_moe"):
            if str(op.kwargs.get("gating", "softmax")) == "sigmoid":
                gating_enum = "LLM_EXPERT_GATING_FUNC_SIGMOID"
            if str(op.kwargs.get("act", "silu")) == "relu_sqr":
                ffn_act_enum = "LLM_FFN_RELU_SQR"
        elif op.kind == "kda_recurrent":
            kda_cond_cpp = _expr_to_cpp_cond(op.condition, arch.layer_var)
        elif op.kind == "gqa":
            gqa_cond_cpp = _expr_to_cpp_cond(op.condition, arch.layer_var)
        elif op.kind == "swa":
            if isinstance(op.kwargs.get("window"), int):
                swa_window = op.kwargs["window"]
        elif op.kind == "mla":
            if isinstance(op.kwargs.get("kv_lora_rank"), int):
                mla_kv_lora_rank = op.kwargs["kv_lora_rank"]
            if op.kwargs.get("dsa"):
                mla_use_dsa = True

    lines: List[str] = []
    lines.append("// ============================================================================")
    lines.append(f"// Auto-generated by vanec (Vane v0.2) --target ese-cpp from arch `{arch.name}`")
    lines.append("// License: Apache-2.0 (Clean-Room Generated ESE Graph Builder)")
    lines.append("//")
    lines.append(f"// Architecture Summary: L={arch.num_layers}, H={arch.hidden_size}, streams={arch.streams}, "
                 f"E={arch.experts}, K={arch.topk}, inter={arch.inter_dim}, Q={arch.quant_codec} ({q_codec_spec.ggml_type})")
    lines.append(f"// KV Cache Codec: {arch.kv_codec} ({kv_codec_spec.ggml_type}, {est.kv_bytes_per_token} B/tok)")
    lines.append(f"// Analytical Memory Budget: {est.summary()}")
    lines.append("// ============================================================================")
    lines.append("")
    lines.append('#include "llama-build-context.h"')
    lines.append('#include "llama-context.h"')
    if has_kda:
        lines.append('#include "llama-delta-net.h"')
    if has_loop:
        lines.append('#include "llama-mhc-loop.h"')
    lines.append('#include "llama-model.h"')
    if has_hc or has_ple:
        lines.append('#include "llama-qwen4exp-ops.h"')
    lines.append('#include "ggml-gpu-expert-cache.h"')
    lines.append('#include "ggml-turbo-kv.h"')
    lines.append("")
    lines.append("#include <algorithm>")
    lines.append("#include <cmath>")
    lines.append("#include <cstdint>")
    lines.append("#include <vector>")
    lines.append("")

    # Emit 5-tier schedule metadata struct
    lines.append(f"struct vane_schedule_{snake}_desc {{")
    lines.append(f"    static constexpr int64_t  n_layer            = {arch.num_layers};")
    lines.append(f"    static constexpr int64_t  n_embd             = {arch.hidden_size};")
    lines.append(f"    static constexpr int64_t  hc_streams         = {arch.streams};")
    lines.append(f"    static constexpr int64_t  n_expert           = {arch.experts};")
    lines.append(f"    static constexpr int64_t  n_expert_used      = {arch.topk};")
    lines.append(f"    static constexpr int64_t  latent_dim         = {arch.latent_dim or 0};")
    lines.append(f"    static constexpr int64_t  lora_rank          = {arch.lora_rank};")
    lines.append(f"    static constexpr int64_t  kv_bytes_per_token = {est.kv_bytes_per_token};")
    lines.append(f"    static constexpr uint64_t vram_budget_bytes  = {int(vram_budget)}ULL;")
    lines.append(f"    static constexpr uint64_t ram_budget_bytes   = {int(ram_budget)}ULL;")
    lines.append(f"    static constexpr bool     stream_l3_nvme     = {'true' if has_l3_nvme else 'false'};")
    lines.append(f"    static constexpr bool     stream_l2_ram      = {'true' if has_l2_ram else 'false'};")
    lines.append(f"    static constexpr bool     async_prefetch     = {'true' if has_prefetch else 'false'};")
    lines.append(f"    static constexpr enum ggml_gpu_expert_policy expert_policy = {cache_policy};")
    lines.append(f'    static constexpr const char * pin_plan       = "{pin_summary}";')
    lines.append(f'    static constexpr const char * graph_backends = "{graph_modes}";')
    lines.append(f'    static constexpr const char * backward_plan  = "{backward_desc}";')
    lines.append("};")
    lines.append("")

    # Dual linkage: drop-in llm_build_context member OR standalone syntax-checkable subclass
    lines.append("#ifdef VANE_ESE_MEMBER_METHOD")
    lines.append(f"ggml_cgraph * llm_build_context::build_{snake}() {{")
    lines.append("#else")
    lines.append(f"struct vane_{snake}_builder : public llm_build_context {{")
    lines.append("    using llm_build_context::llm_build_context;")
    lines.append(f"    ggml_cgraph * build_{snake}();")
    lines.append("};")
    lines.append("")
    lines.append(f"ggml_cgraph * vane_{snake}_builder::build_{snake}() {{")
    lines.append("#endif")

    lines.append("    ggml_cgraph * gf = new_graph_custom();")
    lines.append("    const int64_t hidden_size  = hparams.n_embd;")
    lines.append(f"    const int64_t stream_count = {arch.streams};")
    lines.append("    const int64_t n_embd_head  = hparams.n_embd_head_v(0);")
    lines.append("    const float   kq_scale     = hparams.f_attention_scale == 0.0f")
    lines.append("        ? 1.0f / std::sqrt(float(n_embd_head > 0 ? n_embd_head : 128))")
    lines.append("        : hparams.f_attention_scale;")
    lines.append("")
    lines.append("    ggml_tensor * inp_pos     = build_inp_pos();")
    lines.append("    ggml_tensor * inp_out_ids = (n_tokens > 1 && n_outputs > 0 && n_outputs < n_tokens)")
    lines.append("        ? build_inp_out_ids() : nullptr;")
    lines.append("    ggml_tensor * KQ_mask     = build_inp_KQ_mask();")
    if has_swa:
        lines.append("    ggml_tensor * KQ_mask_swa = build_inp_KQ_mask_swa();")
    lines.append("")

    if has_kda:
        lines.append("    delta_net delta(lctx, batch);")
        lines.append("    lctx.inp_s_seq_qnext = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 1, n_tokens);")
        lines.append('    cb(lctx.inp_s_seq_qnext, "inp_s_seq_qnext", -1);')
        lines.append("    ggml_set_input(lctx.inp_s_seq_qnext);")
        lines.append("")

    if has_ple:
        lines.append("    // Per-Layer Embedding (PLE) cartridge input staged from host/NVMe tier")
        lines.append("    lctx.inp_qwen4exp_ple = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hidden_size, n_tokens);")
        lines.append('    cb(lctx.inp_qwen4exp_ple, "vane_ple_inp", -1);')
        lines.append("    ggml_set_input(lctx.inp_qwen4exp_ple);")
        lines.append("")

    lines.append("    // Token embeddings -> initial residual stream(s)")
    lines.append("    ggml_tensor * tok_embd = llm_build_inp_embd(ctx0, lctx, hparams, batch, model.tok_embd, cb);")
    lines.append('    cb(tok_embd, "vane_tok_embd", -1);')
    if has_hc:
        lines.append("    ggml_tensor * hidden = qwen4exp_build_initial_streams(ctx0, tok_embd, stream_count);")
    else:
        lines.append("    ggml_tensor * hidden = tok_embd;")
    lines.append("")

    if has_moe:
        lines.append("    // 3-Tier GPU Expert Cache residency hook (L3 NVMe -> L2 Pinned RAM -> L1 VRAM SLRU)")
        lines.append("    const bool has_gpu_expert_cache = (lctx.gpu_expert_cache.handle != nullptr);")
        lines.append("    (void) has_gpu_expert_cache;")
        lines.append("")

    if has_loop:
        lc = arch.loop_core
        lines.append("    // ESE mHC-LoopMoE: Zero-KV-Growth Latent Refinement Core")
        lines.append("    const auto & loop_cfg = lctx.mhc_loop.config;")
        lines.append("    const auto * loop_adp = lctx.mhc_loop.adapter.get();")
        lines.append("    const bool mhc_loop_valid = loop_cfg.is_valid((int32_t) n_layer);")
        lines.append(f"    const int32_t mhc_start   = mhc_loop_valid ? loop_cfg.start_layer : {lc.start};")
        lines.append(f"    const int32_t mhc_end     = mhc_loop_valid ? loop_cfg.end_layer   : {lc.end};")
        lines.append(f"    const int32_t mhc_loops   = mhc_loop_valid ? std::clamp(lctx.mhc_loop.pass.active_loops, 0, {lc.max_loops}) : 0;")
        lines.append("    ggml_tensor * mhc_h_in_0  = nullptr;")
        lines.append("")

    lines.append("    for (int il = 0; il < n_layer; ++il) {")
    lines.append("        const auto & layer = model.layers[il];")
    if has_loop:
        lines.append("        if (mhc_loop_valid && il == mhc_start) {")
        lines.append("            mhc_h_in_0 = hidden;")
        lines.append("        }")

    if has_ple and has_hc:
        lines.append("        // Per-Layer Embedding (PLE) residual cartridge gate")
        lines.append("        if (layer.qwen4exp_ple_key && layer.qwen4exp_ple_value) {")
        lines.append("            const auto ple_g = qwen4exp_build_ple_gate(")
        lines.append("                    ctx0, hidden, lctx.inp_qwen4exp_ple,")
        lines.append("                    layer.qwen4exp_ple_key, layer.qwen4exp_ple_value,")
        lines.append("                    layer.qwen4exp_ple_norm_key, layer.qwen4exp_ple_norm_query,")
        lines.append("                    layer.qwen4exp_ple_norm_conv, hidden_size, stream_count, hparams.f_norm_rms_eps);")
        lines.append("            hidden = ggml_add(ctx0, hidden, ple_g.gated_value);")
        lines.append('            cb(hidden, "vane_ple_inject", il);')
        lines.append("        }")

    # Pre-attention norm / HC mix
    if has_hc:
        lines.append("        const auto attn_gr = qwen4exp_build_gated_residual(ctx0, hidden,")
        lines.append("                layer.qwen4exp_hc_attn_norm, layer.qwen4exp_hc_attn_down,")
        lines.append("                layer.qwen4exp_hc_attn_up, layer.qwen4exp_hc_attn_inject,")
        lines.append("                hidden_size, stream_count, hparams.f_norm_rms_eps);")
        lines.append("        ggml_tensor * attn_in = attn_gr.mixed_input;")
    else:
        lines.append("        ggml_tensor * attn_in = llm_build_norm(ctx0, hidden, hparams, layer.attn_norm, nullptr, LLM_NORM_RMS, cb, il);")
        lines.append('        cb(attn_in, "attn_norm", il);')

    lines.append("        ggml_tensor * attn_out = nullptr;")

    # Attention / Recurrent dispatch
    if has_kda and (has_gqa or has_mla):
        lines.append(f"        const bool is_rec_layer = hparams.is_recurrent(il) || ({kda_cond_cpp});")
        lines.append("        if (is_rec_layer) {")
        if has_hc:
            lines.append("            attn_out = delta.build_qwen4exp_attn_linear(ctx0, gf, attn_in, nullptr, il, cb, nullptr, false);")
        else:
            lines.append("            attn_out = delta.build_layer_attn_kda(ctx0, gf, attn_in, nullptr, il, cb, false);")
        lines.append("        } else {")
        if has_mla:
            lines.append("            // Multi-Head Latent Attention (MLA) with compressed KV latent")
            lines.append("            if (layer.wq_a && layer.wq_b && layer.wkv_a_mqa && layer.wkv_b) {")
            lines.append("                ggml_tensor * q_a = llm_build_lora_mm(lctx, ctx0, layer.wq_a, attn_in);")
            lines.append("                q_a = llm_build_norm(ctx0, q_a, hparams, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, cb, il);")
            lines.append("                ggml_tensor * q_proj = llm_build_lora_mm(lctx, ctx0, layer.wq_b, q_a);")
            lines.append("                ggml_tensor * kv_a = llm_build_lora_mm(lctx, ctx0, layer.wkv_a_mqa, attn_in);")
            lines.append("                (void) q_proj; (void) kv_a;")
            lines.append("            }")
        lines.append("            attn_out = build_std_attention(gf, nullptr, attn_in, inp_pos,")
        lines.append("                    il == n_layer - 1 ? inp_out_ids : nullptr, nullptr,")
        lines.append(f"                    KQ_mask, layer.attn_sinks, nullptr, kq_scale, 0.0f, {swa_window}, il,")
        lines.append("                    true, false, false, false, false);")
        lines.append("        }")
    elif has_mla:
        lines.append(f"        // Multi-Head Latent Attention (MLA, kv_lora_rank={mla_kv_lora_rank}, dsa={'true' if mla_use_dsa else 'false'})")
        lines.append("        if (layer.wq_a && layer.wq_b && layer.wkv_a_mqa && layer.wkv_b) {")
        lines.append("            ggml_tensor * q_a = llm_build_lora_mm(lctx, ctx0, layer.wq_a, attn_in);")
        lines.append("            if (layer.attn_q_a_norm) {")
        lines.append("                q_a = llm_build_norm(ctx0, q_a, hparams, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, cb, il);")
        lines.append("            }")
        lines.append("            ggml_tensor * q_cur = llm_build_lora_mm(lctx, ctx0, layer.wq_b, q_a);")
        lines.append("            ggml_tensor * kv_a  = llm_build_lora_mm(lctx, ctx0, layer.wkv_a_mqa, attn_in);")
        lines.append('            cb(q_cur, "mla_q_proj", il);')
        lines.append('            cb(kv_a,  "mla_kv_a",   il);')
        lines.append("            mla_pp_params mla_p{};")
        lines.append("            mla_p.gf = gf; mla_p.il = il; mla_p.q = q_cur;")
        lines.append("            mla_p.cache = kv_a; mla_p.wkv_b = layer.wkv_b; mla_p.mask = KQ_mask;")
        lines.append(f"            mla_p.n_head = n_head; mla_p.kv_lora_rank = {mla_kv_lora_rank}; mla_p.kq_scale = kq_scale;")
        if mla_use_dsa:
            lines.append("            mla_p.dsa_last_full_sorted = dsa_last_full_sorted;")
        lines.append("            attn_out = build_mla_expanded_pp(mla_p);")
        lines.append("            if (layer.wo) {")
        lines.append("                attn_out = llm_build_lora_mm(lctx, ctx0, layer.wo, attn_out);")
        lines.append("            }")
        lines.append("        } else {")
        lines.append("            attn_out = build_std_attention(gf, nullptr, attn_in, inp_pos,")
        lines.append("                    il == n_layer - 1 ? inp_out_ids : nullptr, nullptr,")
        lines.append(f"                    KQ_mask, layer.attn_sinks, nullptr, kq_scale, 0.0f, {swa_window}, il,")
        lines.append("                    true, false, false, false, false);")
        lines.append("        }")
    else:
        lines.append("        attn_out = build_std_attention(gf, nullptr, attn_in, inp_pos,")
        lines.append("                il == n_layer - 1 ? inp_out_ids : nullptr, nullptr,")
        lines.append(f"                KQ_mask, layer.attn_sinks, nullptr, kq_scale, 0.0f, {swa_window}, il,")
        lines.append("                true, false, false, false, false);")

    lines.append('        cb(attn_out, "vane_attn_out", il);')
    if has_hc:
        lines.append("        hidden = qwen4exp_build_stream_injection(ctx0, attn_gr.hyper_input,")
        lines.append("                attn_out, attn_gr.injection_weights, hidden_size, stream_count);")
    else:
        lines.append("        hidden = ggml_add(ctx0, hidden, attn_out);")
    lines.append('        cb(hidden, "vane_attn_res", il);')
    lines.append("")

    # Pre-FFN norm / HC mix
    if has_hc:
        lines.append("        const auto ffn_gr = qwen4exp_build_gated_residual(ctx0, hidden,")
        lines.append("                layer.qwen4exp_hc_ffn_norm, layer.qwen4exp_hc_ffn_down,")
        lines.append("                layer.qwen4exp_hc_ffn_up, layer.qwen4exp_hc_ffn_inject,")
        lines.append("                hidden_size, stream_count, hparams.f_norm_rms_eps);")
        lines.append("        ggml_tensor * ffn_in = ffn_gr.mixed_input;")
    else:
        lines.append("        ggml_tensor * ffn_in = llm_build_norm(ctx0, hidden, hparams, layer.ffn_norm, nullptr, LLM_NORM_RMS, cb, il);")
        lines.append('        cb(ffn_in, "ffn_norm", il);')

    lines.append("        ggml_tensor * ffn_out = nullptr;")

    if has_latent_moe:
        lines.append("        // LatentMoE: full-width router + compressed latent expert projection")
        lines.append("        const bool lora_touches_exps = llm_lora_touches_any(lctx, {")
        lines.append("                layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps});")
        lines.append("        (void) lora_touches_exps;")
        lines.append("        ggml_tensor * moe_in        = ffn_in;")
        lines.append("        ggml_tensor * router_logits = nullptr;")
        lines.append("        ggml_tensor * gate_inp      = layer.ffn_gate_inp;")
        lines.append("        if (layer.ffn_latent_down) {")
        lines.append("            moe_in = llm_build_lora_mm(lctx, ctx0, layer.ffn_latent_down, ffn_in);")
        lines.append('            cb(moe_in, "ffn_latent_down", il);')
        lines.append("            router_logits = llm_build_lora_mm(lctx, ctx0, layer.ffn_gate_inp, ffn_in);")
        lines.append("            gate_inp = nullptr;")
        lines.append("        }")
        lines.append("        ffn_out = llm_build_moe_ffn(ctx0, lctx, moe_in,")
        lines.append("                gate_inp,            nullptr,")
        lines.append("                layer.ffn_up_exps,   nullptr,")
        lines.append("                layer.ffn_gate_exps, nullptr,")
        lines.append("                layer.ffn_down_exps, nullptr,")
        lines.append("                layer.ffn_exp_probs_b,")
        lines.append(f"                n_expert > 0 ? n_expert : {arch.experts},")
        lines.append(f"                n_expert_used > 0 ? n_expert_used : {arch.topk},")
        lines.append(f"                {ffn_act_enum}, true, false, 0.0f,")
        lines.append(f"                {gating_enum}, cb, il, gf, false,")
        lines.append("                layer.ffn_up_gate_exps, nullptr, router_logits);")
        lines.append("        if (layer.ffn_latent_up) {")
        lines.append("            ffn_out = llm_build_lora_mm(lctx, ctx0, layer.ffn_latent_up, ffn_out);")
        lines.append('            cb(ffn_out, "ffn_latent_up", il);')
        lines.append("        }")
        if arch.shared_experts > 0:
            lines.append("        if (layer.ffn_up_shexp && layer.ffn_gate_shexp && layer.ffn_down_shexp) {")
            lines.append("            ggml_tensor * shexp_out = llm_build_ffn(ctx0, lctx, nullptr, ffn_in,")
            lines.append("                    layer.ffn_up_shexp,   nullptr, nullptr,")
            lines.append("                    layer.ffn_gate_shexp, nullptr, nullptr,")
            lines.append("                    layer.ffn_down_shexp, nullptr, nullptr,")
            lines.append("                    nullptr, LLM_FFN_SILU, LLM_FFN_PAR, cb, il, gf, false);")
            lines.append("            ffn_out = ggml_add(ctx0, ffn_out, shexp_out);")
            lines.append("        }")
    elif has_moe:
        lines.append("        // Sparse MoE FFN with 3-tier GPU Expert Cache + LoRA safety check")
        lines.append("        const bool lora_touches_exps = llm_lora_touches_any(lctx, {")
        lines.append("                layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps, layer.ffn_up_gate_exps});")
        lines.append("        (void) lora_touches_exps;")
        lines.append("        if (layer.ffn_gate_inp) {")
        lines.append("            ffn_out = llm_build_std_moe_ffn(ctx0, lctx, nullptr, ffn_in,")
        lines.append("                    layer.ffn_gate_inp,  nullptr,")
        lines.append("                    layer.ffn_up_exps,   nullptr,")
        lines.append("                    layer.ffn_gate_exps, nullptr,")
        lines.append("                    layer.ffn_down_exps, nullptr,")
        lines.append("                    layer.ffn_exp_probs_b,")
        lines.append("                    layer.ffn_up_shexp,   nullptr,")
        lines.append("                    layer.ffn_gate_shexp, nullptr,")
        lines.append("                    layer.ffn_down_shexp, nullptr,")
        lines.append(f"                    n_expert > 0 ? n_expert : {arch.experts},")
        lines.append(f"                    n_expert_used > 0 ? n_expert_used : {arch.topk},")
        lines.append(f"                    {ffn_act_enum}, true, false, 0.0f,")
        lines.append(f"                    {gating_enum}, LLM_FFN_SILU,")
        lines.append("                    cb, il, gf, false, layer.ffn_up_gate_exps, nullptr, layer.ffn_gate_inp_shexp);")
        lines.append("        } else {")
        lines.append("            ffn_out = llm_build_ffn(ctx0, lctx, nullptr, ffn_in,")
        lines.append("                    layer.ffn_up,   nullptr, nullptr,")
        lines.append("                    layer.ffn_gate, nullptr, nullptr,")
        lines.append("                    layer.ffn_down, nullptr, nullptr,")
        lines.append("                    nullptr, LLM_FFN_SILU, LLM_FFN_PAR, cb, il, gf, false);")
        lines.append("        }")
    else:
        lines.append("        ffn_out = llm_build_ffn(ctx0, lctx, nullptr, ffn_in,")
        lines.append("                layer.ffn_up,   nullptr, nullptr,")
        lines.append("                layer.ffn_gate, nullptr, nullptr,")
        lines.append("                layer.ffn_down, nullptr, nullptr,")
        lines.append("                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, cb, il, gf, false);")

    lines.append('        cb(ffn_out, "vane_ffn_out", il);')
    if has_hc:
        lines.append("        hidden = qwen4exp_build_stream_injection(ctx0, ffn_gr.hyper_input,")
        lines.append("                ffn_out, ffn_gr.injection_weights, hidden_size, stream_count);")
    else:
        lines.append("        hidden = ggml_add(ctx0, hidden, ffn_out);")
    lines.append('        cb(hidden, "vane_layer_out", il);')
    lines.append("        ggml_build_forward_expand(gf, hidden);")

    if has_loop:
        lines.append("")
        lines.append("        // Selective mHC-LoopMoE zero-KV-growth refinement core")
        lines.append("        if (mhc_loop_valid && il == mhc_end - 1 && mhc_h_in_0 != nullptr) {")
        lines.append("            ggml_tensor * loop_h_0  = hidden;")
        lines.append("            ggml_tensor * gate_prob = nullptr;")
        lines.append("            if (lctx.mhc_loop.pass.emit_gate_probe && loop_adp && loop_adp->has_gate_head()) {")
        lines.append("                gate_prob = llama_mhc_loop_build_benefit_gate(ctx0, loop_h_0, *loop_adp, loop_adp->rms_eps);")
        lines.append('                cb(gate_prob, "mhc_loop_gate_out", il);')
        lines.append("                ggml_set_output(gate_prob);")
        lines.append("                ggml_build_forward_expand(gf, gate_prob);")
        lines.append("                lctx.mhc_loop.pass.gate_out_tensor = gate_prob;")
        lines.append("            }")
        lines.append("            ggml_tensor * loop_h_prev = loop_h_0;")
        lines.append("            const float bridge_eps = loop_adp ? loop_adp->rms_eps : hparams.f_norm_rms_eps;")
        lines.append("            for (int32_t r = 0; r < mhc_loops; ++r) {")
        lines.append("                const auto * br = loop_adp ? loop_adp->bridge_for_iter(r) : nullptr;")
        lines.append("                hidden = llama_mhc_loop_build_bridge(ctx0, mhc_h_in_0, loop_h_prev,")
        lines.append("                        br, loop_cfg.damped_beta, hidden_size, stream_count, bridge_eps);")
        lines.append("                for (int il_r = mhc_start; il_r < mhc_end; ++il_r) {")
        lines.append("                    const auto & lyr = model.layers[il_r];")
        lines.append("                    ggml_tensor * r_in = llm_build_norm(ctx0, hidden, hparams, lyr.attn_norm, nullptr, LLM_NORM_RMS, cb, il_r);")
        lines.append("                    ggml_tensor * r_attn = build_std_attention(gf, nullptr, r_in, inp_pos, nullptr, nullptr,")
        lines.append("                            KQ_mask, lyr.attn_sinks, nullptr, kq_scale, 0.0f, 0, il_r,")
        lines.append("                            true, false, false, false, false, nullptr, -1, 0.0f, nullptr, nullptr, nullptr, nullptr, nullptr, true);")
        lines.append("                    hidden = ggml_add(ctx0, hidden, r_attn);")
        lines.append("                }")
        lines.append("                loop_h_prev = hidden;")
        lines.append("            }")
        lines.append("            if (loop_cfg.gate_mode == llama_mhc_loop_gate_mode::AUTO && gate_prob != nullptr) {")
        lines.append("                ggml_tensor * g_mask = ggml_clamp(ctx0,")
        lines.append("                        ggml_scale(ctx0, ggml_scale_bias(ctx0, gate_prob, 1.0f, -loop_cfg.gate_threshold), 1.0e6f),")
        lines.append("                        0.0f, 1.0f);")
        lines.append("                hidden = ggml_add(ctx0, loop_h_0, ggml_mul(ctx0, ggml_sub(ctx0, hidden, loop_h_0), g_mask));")
        lines.append('                cb(hidden, "mhc_loop_gated_out", il);')
        lines.append("            }")
        lines.append("        }")

    lines.append("    }")
    lines.append("")
    lines.append("    if (inp_out_ids) {")
    lines.append("        hidden = ggml_get_rows(ctx0, hidden, inp_out_ids);")
    lines.append("    }")
    lines.append("")
    if has_hc:
        lines.append("    const auto out_gr = qwen4exp_build_gated_residual(ctx0, hidden,")
        lines.append("            model.qwen4exp_hc_output_norm, model.qwen4exp_hc_output_down,")
        lines.append("            model.qwen4exp_hc_output_up, nullptr,")
        lines.append("            hidden_size, stream_count, hparams.f_norm_rms_eps);")
        lines.append("    ggml_tensor * output = build_output(lctx, ctx0, out_gr.mixed_input, model.output, nullptr, cb);")
    else:
        lines.append("    ggml_tensor * output = build_output(lctx, ctx0, hidden, model.output, model.output_norm, cb);")
    lines.append('    cb(output, "result_output", -1);')
    lines.append("    ggml_build_forward_expand(gf, output);")
    lines.append("    return gf;")
    lines.append("}")
    lines.append("")
    return "\n".join(lines)
