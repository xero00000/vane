# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""General AST -> SSA / Halide-Tiled IR -> Zero-TIM Dual GPU Codegen (CUDA C++ AND Triton + Autograd).

Compiles arbitrary user-written `.vane` kernels (via `vane.ssa.lower_kernel_to_ssa` and
`vane.ssa.build_reverse_mode_ad`) into:
  1. Zero-Python, 0-spill CUDA C++ (`extern "C" __global__ void <name>_cuda_kernel(...)` +
     `extern "C" void launch_<name>_cuda(...)`) using stage-partitioned liveness-colored dynamic
     shared memory, warp-shuffle FP32 tree reductions, and CTA-uniform `__syncthreads()`.
  2. Numerically matched Triton + PyTorch `torch.autograd.Function` (`<name>(...)`) implementing
     BOTH the matched FP32 Triton forward pass AND the automatically differentiated Triton
     reverse-mode backward pass generated directly from `build_reverse_mode_ad(ssa_fn)`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from ..ir import KernelIR, ScheduleIR, VerifyContractIR
from ..ssa import (
    SSABackwardGraph,
    SSAFunction,
    SSAKernelArg,
    SSAOp,
    SSAValue,
    TileSchedule,
    build_reverse_mode_ad,
    lower_kernel_to_ssa,
)


# ---------------------------------------------------------------------------
# Naming & Formatting Helpers
# ---------------------------------------------------------------------------

def _c_ident(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1)
    return re.sub(r"[^a-zA-Z0-9_]+", "_", s2).lower().strip("_")


def _var(vid: str) -> str:
    return vid.lstrip("%").replace("-", "_")


def _cuda_float(v: float) -> str:
    if math.isinf(v):
        return "-INFINITY" if v < 0 else "INFINITY"
    s = repr(float(v))
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return f"{s}f"


def _cuda_ptr_type(dtype: str, const: bool = True) -> str:
    c = "const " if const else ""
    if dtype in ("int4", "u8", "kvbits_int4", "iq4_xs", "iq3_s", "turbo3_tcq", "cptc3_s4"):
        return f"{c}uint8_t *"
    if dtype == "u32" or dtype == "prq_lcg":
        return f"{c}uint32_t *"
    if dtype == "i32":
        return f"{c}int32_t *"
    return f"{c}float *"


def _cuda_scalar_type(dtype: str) -> str:
    if dtype == "i32":
        return "int32_t"
    if dtype == "u32":
        return "uint32_t"
    if dtype == "bool":
        return "bool"
    return "float"


def _triton_float(v: float) -> str:
    if math.isinf(v):
        return '-float("inf")' if v < 0 else 'float("inf")'
    return repr(float(v))


def _is_barrier_op(op: SSAOp) -> bool:
    return op.op in (
        "sync",
        "reduce_sum",
        "reduce_mean",
        "reduce_max",
        "reduce_min",
        "rmsnorm",
        "layernorm",
        "softmax",
        "dot",
    )


def _is_scalar_compute_op(op: SSAOp) -> bool:
    if op.result is None or _is_barrier_op(op):
        return False
    return op.result.layout in ("scalar", "row_scalar")


# ---------------------------------------------------------------------------
# CUDA Inline Device Math Helpers (Guaranteed 0-Spill FP32)
# ---------------------------------------------------------------------------

_CUDA_MATH_HELPERS = r'''static __device__ __forceinline__ float vane_rsqrt_f32(float x) {
    float y;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    // One Newton-Raphson refinement step achieves full IEEE-754 FP32 mantissa precision
    y = y * (1.5f - 0.5f * x * y * y);
    return y;
}

static __device__ __forceinline__ float vane_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float vane_silu_f32(float x) {
    return x * vane_sigmoid_f32(x);
}

static __device__ __forceinline__ float vane_tanh_f32(float x) {
    return 2.0f * vane_sigmoid_f32(2.0f * x) - 1.0f;
}

static __device__ __forceinline__ float vane_gelu_f32(float x) {
    const float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return x * vane_sigmoid_f32(2.0f * u);
}

static __device__ __forceinline__ float vane_relu_f32(float x) {
    return fmaxf(x, 0.0f);
}

static __device__ __forceinline__ float vane_clamp_f32(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

static __device__ __forceinline__ float vane_pow_f32(float a, float b) {
    return powf(a, b);
}'''

_CUDA_INT4_HELPERS = r'''static __device__ __forceinline__ int32_t vane_unpack_s4_lo(uint8_t packed) {
    int32_t v;
    uint32_t b = static_cast<uint32_t>(packed);
    asm("bfe.s32 %0, %1, 0, 4;" : "=r"(v) : "r"(b));
    return v;
}

static __device__ __forceinline__ int32_t vane_unpack_s4_hi(uint8_t packed) {
    int32_t v;
    uint32_t b = static_cast<uint32_t>(packed);
    asm("bfe.s32 %0, %1, 4, 4;" : "=r"(v) : "r"(b));
    return v;
}'''


# ---------------------------------------------------------------------------
# CUDA Stage Partitioner & Liveness-Colored SMEM Allocator
# ---------------------------------------------------------------------------

@dataclass
class _ComputeStage:
    scalar_ops: List[SSAOp] = field(default_factory=list)
    elem_ops: List[SSAOp] = field(default_factory=list)


@dataclass
class _BarrierStage:
    op: SSAOp


_Stage = _ComputeStage | _BarrierStage


def _partition_into_stages(ssa_fn: SSAFunction) -> List[_Stage]:
    stages: List[_Stage] = []
    cur: Optional[_ComputeStage] = None

    def flush() -> None:
        nonlocal cur
        if cur is not None and (cur.scalar_ops or cur.elem_ops):
            stages.append(cur)
        cur = None

    for op in ssa_fn.ops:
        if op.op in ("input", "shared_alloc", "return"):
            continue
        if _is_barrier_op(op):
            flush()
            stages.append(_BarrierStage(op=op))
        else:
            if cur is None:
                cur = _ComputeStage()
            if _is_scalar_compute_op(op):
                cur.scalar_ops.append(op)
            else:
                cur.elem_ops.append(op)
    flush()
    return stages


def _emit_cuda_scalar_or_elem_expr(
    op: SSAOp,
    ref_fn,
    ssa_fn: SSAFunction,
) -> Tuple[str, str]:
    """Return (c_type, c_expr) for a non-barrier SSAOp."""
    kind = op.op
    res = op.result
    ctype = _cuda_scalar_type(res.dtype if res else "f32")

    if kind == "const":
        val = op.attrs["value"]
        if res and res.dtype == "bool":
            return "bool", ("true" if val else "false")
        if res and res.dtype == "i32":
            return "int32_t", str(int(val))
        return "float", _cuda_float(float(val))

    if kind == "param":
        default_val = op.attrs["default"]
        if res and res.dtype == "i32":
            return "int32_t", str(int(default_val))
        return "float", _cuda_float(float(default_val))

    if kind == "dim_size":
        dim = op.attrs["dim"]
        if ssa_fn.output_rank == 1 and not ssa_fn.has_reductions:
            return "float", "static_cast<float>(N)"
        if dim == (ssa_fn.output_shape[0] if ssa_fn.output_rank == 2 else "M"):
            return "float", "static_cast<float>(M)"
        return "float", "static_cast<float>(H)"

    if kind in ("shared_store", "copy", "broadcast_row"):
        return ctype, ref_fn(op.inputs[0])

    if kind == "neg":
        return ctype, f"(-({ref_fn(op.inputs[0])}))"
    if kind == "not":
        return "bool", f"(!({ref_fn(op.inputs[0])}))"

    if kind == "add":
        return ctype, f"({ref_fn(op.inputs[0])} + {ref_fn(op.inputs[1])})"
    if kind == "sub":
        return ctype, f"({ref_fn(op.inputs[0])} - {ref_fn(op.inputs[1])})"
    if kind == "mul":
        return ctype, f"({ref_fn(op.inputs[0])} * {ref_fn(op.inputs[1])})"
    if kind == "div":
        return "float", f"(static_cast<float>({ref_fn(op.inputs[0])}) / static_cast<float>({ref_fn(op.inputs[1])}))"
    if kind == "mod":
        return ctype, f"({ref_fn(op.inputs[0])} % {ref_fn(op.inputs[1])})"
    if kind == "pow":
        return "float", f"vane_pow_f32(static_cast<float>({ref_fn(op.inputs[0])}), static_cast<float>({ref_fn(op.inputs[1])}))"

    cmp_map = {
        "lt": "<",
        "le": "<=",
        "gt": ">",
        "ge": ">=",
        "eq": "==",
        "ne": "!=",
        "and": "&&",
        "or": "||",
    }
    if kind in cmp_map:
        return "bool", f"({ref_fn(op.inputs[0])} {cmp_map[kind]} {ref_fn(op.inputs[1])})"

    if kind == "exp":
        return "float", f"expf({ref_fn(op.inputs[0])})"
    if kind == "log":
        return "float", f"logf({ref_fn(op.inputs[0])})"
    if kind == "sqrt":
        return "float", f"sqrtf({ref_fn(op.inputs[0])})"
    if kind == "rsqrt":
        return "float", f"vane_rsqrt_f32({ref_fn(op.inputs[0])})"
    if kind == "abs":
        return "float", f"fabsf({ref_fn(op.inputs[0])})"
    if kind == "tanh":
        return "float", f"vane_tanh_f32({ref_fn(op.inputs[0])})"
    if kind == "sigmoid":
        return "float", f"vane_sigmoid_f32({ref_fn(op.inputs[0])})"
    if kind == "silu":
        return "float", f"vane_silu_f32({ref_fn(op.inputs[0])})"
    if kind == "gelu":
        return "float", f"vane_gelu_f32({ref_fn(op.inputs[0])})"
    if kind == "relu":
        return "float", f"vane_relu_f32({ref_fn(op.inputs[0])})"
    if kind == "cos":
        return "float", f"cosf({ref_fn(op.inputs[0])})"
    if kind == "sin":
        return "float", f"sinf({ref_fn(op.inputs[0])})"
    if kind == "swiglu":
        return "float", f"(vane_silu_f32({ref_fn(op.inputs[0])}) * ({ref_fn(op.inputs[1])}))"
    if kind == "geglu":
        return "float", f"(vane_gelu_f32({ref_fn(op.inputs[0])}) * ({ref_fn(op.inputs[1])}))"
    if kind == "clamp":
        return "float", f"vane_clamp_f32({ref_fn(op.inputs[0])}, {ref_fn(op.inputs[1])}, {ref_fn(op.inputs[2])})"
    if kind == "max":
        return "float", f"fmaxf({ref_fn(op.inputs[0])}, {ref_fn(op.inputs[1])})"
    if kind == "min":
        return "float", f"fminf({ref_fn(op.inputs[0])}, {ref_fn(op.inputs[1])})"
    if kind == "where":
        return ctype, f"(({ref_fn(op.inputs[0])}) ? ({ref_fn(op.inputs[1])}) : ({ref_fn(op.inputs[2])}))"

    raise NotImplementedError(f"Unsupported CUDA expression op `{kind}`")


def _emit_cuda_warp_reduction(
    lines: List[str],
    local_var: str,
    kind: str,  # "sum" | "max" | "min"
    final_expr: str,
    result_var: str,
    barrier_label: str,
) -> None:
    """Emit warp-shuffle tree FP32 reduction + CTA-uniform __syncthreads()."""
    if kind == "sum":
        lines.append("    for (int offset = 16; offset > 0; offset >>= 1) {")
        lines.append(f"        {local_var} += __shfl_xor_sync(0xffffffffu, {local_var}, offset);")
        lines.append("    }")
    elif kind == "max":
        lines.append("    for (int offset = 16; offset > 0; offset >>= 1) {")
        lines.append(f"        {local_var} = fmaxf({local_var}, __shfl_xor_sync(0xffffffffu, {local_var}, offset));")
        lines.append("    }")
    elif kind == "min":
        lines.append("    for (int offset = 16; offset > 0; offset >>= 1) {")
        lines.append(f"        {local_var} = fminf({local_var}, __shfl_xor_sync(0xffffffffu, {local_var}, offset));")
        lines.append("    }")

    lines.append("    if (lane == 0) {")
    lines.append(f"        s_red[warp] = {local_var};")
    lines.append("    }")
    lines.append(f"    __syncthreads();  // Uniform CTA barrier ({barrier_label} warp->block)")

    lines.append("    if (tid == 0) {")
    if kind == "sum":
        lines.append("        float total = 0.0f;")
        lines.append("        for (int32_t w = 0; w < n_warps; ++w) {")
        lines.append("            total += s_red[w];")
        lines.append("        }")
    elif kind == "max":
        lines.append("        float total = s_red[0];")
        lines.append("        for (int32_t w = 1; w < n_warps; ++w) {")
        lines.append("            total = fmaxf(total, s_red[w]);")
        lines.append("        }")
    elif kind == "min":
        lines.append("        float total = s_red[0];")
        lines.append("        for (int32_t w = 1; w < n_warps; ++w) {")
        lines.append("            total = fminf(total, s_red[w]);")
        lines.append("        }")
    lines.append(f"        s_red[0] = {final_expr};")
    lines.append("    }")
    lines.append(f"    __syncthreads();  // Uniform CTA barrier ({barrier_label} broadcast)")
    lines.append(f"    const float {result_var} = s_red[0];")


def _emit_1d_elementwise_cuda(ssa_fn: SSAFunction, vc: Optional[VerifyContractIR]) -> str:
    cname = _c_ident(ssa_fn.name)
    threads = ssa_fn.schedule.block_size
    fp_tol = vc.fp_error_fwd if (vc and vc.fp_error_fwd is not None) else 1e-3

    # Build parameter lists
    k_params: List[str] = []
    l_params: List[str] = []
    call_args: List[str] = []
    input_id_to_arg: Dict[str, SSAKernelArg] = {}
    for a in ssa_fn.args:
        input_id_to_arg[a.value.id] = a
        if a.is_tensor:
            pt = _cuda_ptr_type(a.dtype, const=True)
            k_params.append(f"    {pt} __restrict__ {a.name}")
            l_params.append(f"    {pt} {a.name}")
        else:
            st = _cuda_scalar_type(a.dtype)
            k_params.append(f"    {st} {a.name}")
            l_params.append(f"    {st} {a.name}")
        call_args.append(a.name)

    k_params.append("    float * __restrict__ out")
    k_params.append("    int32_t N")
    l_params.append("    float * out")
    l_params.append("    int32_t N")
    l_params.append("    void * stream_ptr")
    call_args.extend(["out", "N"])

    def ref_fn(vid: str) -> str:
        if vid in input_id_to_arg:
            arg = input_id_to_arg[vid]
            return f"{arg.name}[idx]" if arg.is_tensor else arg.name
        return _var(vid)

    body_lines: List[str] = [
        "    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;",
        "    if (idx >= N) return;",
    ]
    for op in ssa_fn.ops:
        if op.op in ("input", "shared_alloc", "return", "sync"):
            continue
        if op.result is None:
            continue
        ct, expr = _emit_cuda_scalar_or_elem_expr(op, ref_fn, ssa_fn)
        body_lines.append(f"    const {ct} {_var(op.result.id)} = {expr};")

    ret_expr = ref_fn(ssa_fn.return_val) if ssa_fn.return_val else "0.0f"
    body_lines.append(f"    out[idx] = {ret_expr};")

    lines = [
        "// ============================================================================",
        "// Auto-generated by vanec (Vane General SSA -> Zero-TIM CUDA C++ Emitter)",
        f"// Kernel: {ssa_fn.name} | Mode: 1D Elementwise | BLOCK_SIZE={threads}",
        f"// Verify Contract: fp_error <= {fp_tol}, bounds_safe, barrier_uniform, 0-spill",
        "// License: Apache-2.0 (Clean-Room Generated)",
        "// ============================================================================",
        "#include <cuda_runtime.h>",
        "#include <math.h>",
        "#include <stdint.h>",
        "",
        _CUDA_MATH_HELPERS,
        "",
        f'extern "C" __global__ void {cname}_cuda_kernel(',
        ",\n".join(k_params),
        ") {",
        *body_lines,
        "}",
        "",
        f'extern "C" void launch_{cname}_cuda(',
        ",\n".join(l_params),
        ") {",
        f"    const int32_t threads = {threads};",
        "    dim3 grid((N + threads - 1) / threads, 1, 1);",
        "    dim3 block(threads, 1, 1);",
        "    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);",
        f"    {cname}_cuda_kernel<<<grid, block, 0, stream>>>({', '.join(call_args)});",
        "}",
        "",
    ]
    return "\n".join(lines)


def _emit_row_parallel_cuda(ssa_fn: SSAFunction, vc: Optional[VerifyContractIR]) -> str:
    cname = _c_ident(ssa_fn.name)
    threads = ssa_fn.schedule.block_size
    fp_tol = vc.fp_error_fwd if (vc and vc.fp_error_fwd is not None) else 1e-3
    is_1d_reduced = ssa_fn.output_rank == 1

    stages = _partition_into_stages(ssa_fn)
    input_id_to_arg: Dict[str, SSAKernelArg] = {a.value.id: a for a in ssa_fn.args}

    # --- Liveness analysis across stages for vector-lane SSA values ---
    birth_stage: Dict[str, int] = {}
    last_use_stage: Dict[str, int] = {}
    op_by_result: Dict[str, SSAOp] = {}

    for si, st in enumerate(stages):
        if isinstance(st, _ComputeStage):
            for op in st.scalar_ops + st.elem_ops:
                if op.result is not None:
                    birth_stage[op.result.id] = si
                    op_by_result[op.result.id] = op
                for inp in op.inputs:
                    last_use_stage[inp] = max(last_use_stage.get(inp, -1), si)
        else:
            op = st.op
            if op.result is not None:
                birth_stage[op.result.id] = si
                op_by_result[op.result.id] = op
            for inp in op.inputs:
                last_use_stage[inp] = max(last_use_stage.get(inp, -1), si)

    ret_id = ssa_fn.return_val
    ret_val = ssa_fn.values[ret_id] if ret_id else None
    ret_stage_idx = len(stages)  # final output write conceptually at end
    if ret_id is not None:
        last_use_stage[ret_id] = max(last_use_stage.get(ret_id, -1), ret_stage_idx)

    # Decide which barrier outputs (rmsnorm/layernorm/softmax) can fuse cleanly into next ComputeStage
    # vs materialize into an SMEM slot.
    fused_barrier_into_next: Set[str] = set()
    for si, st in enumerate(stages):
        if isinstance(st, _BarrierStage) and st.op.op in ("rmsnorm", "layernorm", "softmax") and st.op.result is not None:
            rid = st.op.result.id
            next_is_compute = (si + 1 < len(stages)) and isinstance(stages[si + 1], _ComputeStage)
            only_used_in_next = (last_use_stage.get(rid, -1) == si + 1) and (ret_id != rid)
            if next_is_compute and only_used_in_next:
                fused_barrier_into_next.add(rid)
                # Extend liveness of inputs needed by the fused formula through stage si + 1
                if st.op.op in ("rmsnorm", "layernorm"):
                    for inp in st.op.inputs:
                        last_use_stage[inp] = max(last_use_stage.get(inp, -1), si + 1)

    # Determine which vector-lane SSA values need dynamic SMEM slots
    # (Also reserve one SMEM exp-buffer slot per softmax barrier op!)
    smem_slot_of: Dict[str, int] = {}
    softmax_exp_slot: Dict[str, int] = {}
    slot_intervals: List[Tuple[int, int]] = []  # slot_idx -> (last_use_stage)

    def alloc_slot(birth: int, end_use: int) -> int:
        # Reuse a slot whose previous occupant ended strictly before birth
        for idx, (_b, prev_end) in enumerate(slot_intervals):
            if prev_end < birth:
                slot_intervals[idx] = (birth, end_use)
                return idx
        slot_intervals.append((birth, end_use))
        return len(slot_intervals) - 1

    # Check if return value is computed in the final ComputeStage (so no SMEM needed for return itself)
    final_compute_stage_idx = len(stages) - 1 if (stages and isinstance(stages[-1], _ComputeStage)) else -1

    for si, st in enumerate(stages):
        if isinstance(st, _ComputeStage):
            for op in st.elem_ops:
                if op.result is None:
                    continue
                vid = op.result.id
                lu = last_use_stage.get(vid, si)
                # Needs SMEM if read in a later stage (except when it's simply written to `out` at the end of final_compute_stage)
                needs_smem = (lu > si) and not (vid == ret_id and si == final_compute_stage_idx and lu == ret_stage_idx)
                if needs_smem:
                    smem_slot_of[vid] = alloc_slot(si, lu)
        else:
            op = st.op
            if op.op == "softmax" and op.result is not None:
                rid = op.result.id
                lu = last_use_stage.get(rid, si)
                # Softmax stores exp(x - max) in SMEM; if fused into next stage, s_exp lives until si + 1
                exp_end = (si + 1) if rid in fused_barrier_into_next else si
                softmax_exp_slot[rid] = alloc_slot(si, exp_end)
                if rid not in fused_barrier_into_next and lu > si and not (rid == ret_id and si == len(stages) - 1):
                    smem_slot_of[rid] = alloc_slot(si, lu)
            elif op.op in ("rmsnorm", "layernorm") and op.result is not None:
                rid = op.result.id
                lu = last_use_stage.get(rid, si)
                if rid not in fused_barrier_into_next and lu > si and not (rid == ret_id and si == len(stages) - 1):
                    smem_slot_of[rid] = alloc_slot(si, lu)

    num_slots = len(slot_intervals)
    need_smem = ssa_fn.has_reductions or num_slots > 0

    # --- Build CUDA Kernel & Launcher Signatures ---
    k_params: List[str] = []
    l_params: List[str] = []
    call_args: List[str] = []
    for a in ssa_fn.args:
        if a.is_tensor:
            pt = _cuda_ptr_type(a.dtype, const=True)
            k_params.append(f"    {pt} __restrict__ {a.name}")
            l_params.append(f"    {pt} {a.name}")
        else:
            st = _cuda_scalar_type(a.dtype)
            k_params.append(f"    {st} {a.name}")
            l_params.append(f"    {st} {a.name}")
        call_args.append(a.name)

    k_params.append("    float * __restrict__ out")
    l_params.append("    float * out")
    call_args.append("out")
    if is_1d_reduced:
        k_params.append("    int32_t H")
        l_params.append("    int32_t N")
        call_args.append("N")
    else:
        k_params.extend(["    int32_t M", "    int32_t H"])
        l_params.extend(["    int32_t M", "    int32_t H"])
        call_args.extend(["M", "H"])
    l_params.append("    void * stream_ptr")

    # --- Emit Kernel Body ---
    lines: List[str] = []
    if is_1d_reduced:
        lines.append("    const int32_t m = blockIdx.x;")
        lines.append("    if (m >= 1) return;")
    else:
        lines.append("    const int32_t m = blockIdx.x;")
        lines.append("    if (m >= M) return;")

    lines.append("    const int32_t tid = threadIdx.x;")
    if ssa_fn.has_reductions:
        lines.append("    const int32_t lane = tid & 31;")
        lines.append("    const int32_t warp = tid >> 5;")
        lines.append("    const int32_t n_warps = (blockDim.x + 31) >> 5;")
    lines.append("    const int64_t row_off = static_cast<int64_t>(m) * H;")

    if need_smem:
        lines.append("    extern __shared__ __align__(16) float smem[];")
        if ssa_fn.has_reductions:
            lines.append("    float * s_red = smem;  // [32] warp reduction scratchpad")
            base_off = "32"
        else:
            base_off = "0"
        if num_slots > 0:
            lines.append("    const int32_t slot_stride = (H + 3) & ~3;")
            for slot_i in range(num_slots):
                off_s = f"{base_off} + {slot_i} * slot_stride" if slot_i > 0 else base_off
                lines.append(f"    float * s_slot_{slot_i} = smem + ({off_s});")

    # Helper to resolve an SSA value inside a `for (int32_t h = tid; h < H; h += blockDim.x)` loop
    # `local_regs` holds values computed as scalar registers inside the CURRENT loop.
    fused_exprs: Dict[str, str] = {}

    def make_ref_fn(local_regs: Set[str]):
        def ref(vid: str) -> str:
            if vid in local_regs:
                return _var(vid)
            if vid in fused_exprs:
                return fused_exprs[vid]
            if vid in smem_slot_of:
                return f"s_slot_{smem_slot_of[vid]}[h]"
            if vid in input_id_to_arg:
                arg = input_id_to_arg[vid]
                if not arg.is_tensor:
                    return arg.name
                if arg.value.layout == "col_vec":
                    return f"{arg.name}[h]"
                if arg.value.layout == "row_scalar":
                    return f"{arg.name}[m]"
                return f"{arg.name}[row_off + h]"
            return _var(vid)
        return ref

    # Scalar reference outside `h` loop
    def scalar_ref(vid: str) -> str:
        if vid in input_id_to_arg:
            arg = input_id_to_arg[vid]
            if not arg.is_tensor:
                return arg.name
            if arg.value.layout == "row_scalar":
                return f"{arg.name}[m]"
        return _var(vid)

    output_written = False

    for si, st in enumerate(stages):
        if isinstance(st, _ComputeStage):
            # 1. Emit all scalar / row_scalar ops outside the `h` loop
            for sop in st.scalar_ops:
                assert sop.result is not None
                ct, expr = _emit_cuda_scalar_or_elem_expr(sop, scalar_ref, ssa_fn)
                lines.append(f"    const {ct} {_var(sop.result.id)} = {expr};")

            # 2. Emit all elem / col_vec ops inside one fused `h` loop
            is_final_write = (si == final_compute_stage_idx) and (ret_val is not None) and (ret_val.layout != "row_scalar")
            if st.elem_ops or is_final_write:
                local_regs: Set[str] = set()
                ref = make_ref_fn(local_regs)
                lines.append("    for (int32_t h = tid; h < H; h += blockDim.x) {")
                for eop in st.elem_ops:
                    assert eop.result is not None
                    vid = eop.result.id
                    ct, expr = _emit_cuda_scalar_or_elem_expr(eop, ref, ssa_fn)
                    lines.append(f"        const {ct} {_var(vid)} = {expr};")
                    local_regs.add(vid)
                    if vid in smem_slot_of:
                        lines.append(f"        s_slot_{smem_slot_of[vid]}[h] = {_var(vid)};")
                if is_final_write and ret_id is not None:
                    lines.append(f"        out[row_off + h] = {ref(ret_id)};")
                    output_written = True
                lines.append("    }")

        else:
            op = st.op
            kind = op.op
            ref = make_ref_fn(set())

            if kind == "sync":
                lines.append("    __syncthreads();  // Uniform CTA barrier (explicit sync)")

            elif kind in ("reduce_sum", "reduce_mean", "reduce_max", "reduce_min"):
                assert op.result is not None
                rid = op.result.id
                rv = _var(rid)
                x_expr = ref(op.inputs[0])
                red_mode = kind.split("_", 1)[1]
                init_val = {"sum": "0.0f", "mean": "0.0f", "max": "-INFINITY", "min": "INFINITY"}[red_mode]
                acc_var = f"{rv}_local"
                lines.append(f"    float {acc_var} = {init_val};")
                lines.append("    for (int32_t h = tid; h < H; h += blockDim.x) {")
                if red_mode in ("sum", "mean"):
                    lines.append(f"        {acc_var} += {x_expr};")
                elif red_mode == "max":
                    lines.append(f"        {acc_var} = fmaxf({acc_var}, {x_expr});")
                else:
                    lines.append(f"        {acc_var} = fminf({acc_var}, {x_expr});")
                lines.append("    }")
                final_e = "total / static_cast<float>(H)" if red_mode == "mean" else "total"
                shfl_kind = "sum" if red_mode in ("sum", "mean") else red_mode
                _emit_cuda_warp_reduction(lines, acc_var, shfl_kind, final_e, rv, kind)

            elif kind == "dot":
                assert op.result is not None
                rid = op.result.id
                rv = _var(rid)
                a_expr = ref(op.inputs[0])
                b_expr = ref(op.inputs[1])
                acc_var = f"{rv}_local"
                lines.append(f"    float {acc_var} = 0.0f;")
                lines.append("    for (int32_t h = tid; h < H; h += blockDim.x) {")
                lines.append(f"        {acc_var} = fmaf({a_expr}, {b_expr}, {acc_var});")
                lines.append("    }")
                _emit_cuda_warp_reduction(lines, acc_var, "sum", "total", rv, "row_dot")

            elif kind == "rmsnorm":
                assert op.result is not None
                rid = op.result.id
                rv = _var(rid)
                has_w = bool(op.attrs.get("has_weight", False))
                x_id = op.inputs[0]
                w_id = op.inputs[1] if has_w else None
                eps_id = op.inputs[2] if has_w else op.inputs[1]
                x_expr = ref(x_id)
                eps_expr = scalar_ref(eps_id)

                acc_var = f"{rv}_ss"
                lines.append(f"    float {acc_var} = 0.0f;")
                lines.append("    for (int32_t h = tid; h < H; h += blockDim.x) {")
                lines.append(f"        const float xv = {x_expr};")
                lines.append(f"        {acc_var} = fmaf(xv, xv, {acc_var});")
                lines.append("    }")
                inv_rms_var = f"{rv}_inv_rms"
                _emit_cuda_warp_reduction(
                    lines,
                    acc_var,
                    "sum",
                    f"vane_rsqrt_f32(total / static_cast<float>(H) + {eps_expr})",
                    inv_rms_var,
                    "rmsnorm",
                )
                w_part = f" * ({ref(w_id)})" if w_id is not None else ""
                point_expr = f"(({x_expr}) * {inv_rms_var}{w_part})"
                if rid in fused_barrier_into_next:
                    fused_exprs[rid] = point_expr
                elif rid in smem_slot_of:
                    lines.append("    for (int32_t h = tid; h < H; h += blockDim.x) {")
                    lines.append(f"        s_slot_{smem_slot_of[rid]}[h] = {point_expr};")
                    lines.append("    }")
                elif rid == ret_id and si == len(stages) - 1:
                    lines.append("    for (int32_t h = tid; h < H; h += blockDim.x) {")
                    lines.append(f"        out[row_off + h] = {point_expr};")
                    lines.append("    }")
                    output_written = True

            elif kind == "layernorm":
                assert op.result is not None
                rid = op.result.id
                rv = _var(rid)
                has_w = bool(op.attrs.get("has_weight", False))
                has_b = bool(op.attrs.get("has_bias", False))
                idx = 0
                x_id = op.inputs[idx]; idx += 1
                w_id = op.inputs[idx] if has_w else None
                if has_w: idx += 1
                b_id = op.inputs[idx] if has_b else None
                if has_b: idx += 1
                eps_id = op.inputs[idx]
                x_expr = ref(x_id)
                eps_expr = scalar_ref(eps_id)

                # Pass 1: mean
                sum_var = f"{rv}_sum"
                lines.append(f"    float {sum_var} = 0.0f;")
                lines.append("    for (int32_t h = tid; h < H; h += blockDim.x) {")
                lines.append(f"        {sum_var} += {x_expr};")
                lines.append("    }")
                mu_var = f"{rv}_mu"
                _emit_cuda_warp_reduction(lines, sum_var, "sum", "total / static_cast<float>(H)", mu_var, "layernorm_mean")

                # Pass 2: variance -> inv_std
                var_acc = f"{rv}_var"
                lines.append(f"    float {var_acc} = 0.0f;")
                lines.append("    for (int32_t h = tid; h < H; h += blockDim.x) {")
                lines.append(f"        const float d = ({x_expr}) - {mu_var};")
                lines.append(f"        {var_acc} = fmaf(d, d, {var_acc});")
                lines.append("    }")
                inv_std_var = f"{rv}_inv_std"
                _emit_cuda_warp_reduction(
                    lines,
                    var_acc,
                    "sum",
                    f"vane_rsqrt_f32(total / static_cast<float>(H) + {eps_expr})",
                    inv_std_var,
                    "layernorm_var",
                )

                norm_expr = f"((({x_expr}) - {mu_var}) * {inv_std_var})"
                if w_id is not None:
                    norm_expr = f"({norm_expr} * ({ref(w_id)}))"
                if b_id is not None:
                    norm_expr = f"({norm_expr} + ({ref(b_id)}))"

                if rid in fused_barrier_into_next:
                    fused_exprs[rid] = norm_expr
                elif rid in smem_slot_of:
                    lines.append("    for (int32_t h = tid; h < H; h += blockDim.x) {")
                    lines.append(f"        s_slot_{smem_slot_of[rid]}[h] = {norm_expr};")
                    lines.append("    }")
                elif rid == ret_id and si == len(stages) - 1:
                    lines.append("    for (int32_t h = tid; h < H; h += blockDim.x) {")
                    lines.append(f"        out[row_off + h] = {norm_expr};")
                    lines.append("    }")
                    output_written = True

            elif kind == "softmax":
                assert op.result is not None
                rid = op.result.id
                rv = _var(rid)
                x_expr = ref(op.inputs[0])
                exp_slot = softmax_exp_slot[rid]

                # Pass 1: row max
                max_acc = f"{rv}_lmax"
                lines.append(f"    float {max_acc} = -INFINITY;")
                lines.append("    for (int32_t h = tid; h < H; h += blockDim.x) {")
                lines.append(f"        {max_acc} = fmaxf({max_acc}, {x_expr});")
                lines.append("    }")
                rmax_var = f"{rv}_max"
                _emit_cuda_warp_reduction(lines, max_acc, "max", "total", rmax_var, "softmax_max")

                # Pass 2: exp(x - max) & row sum
                sum_acc = f"{rv}_lsum"
                lines.append(f"    float {sum_acc} = 0.0f;")
                lines.append("    for (int32_t h = tid; h < H; h += blockDim.x) {")
                lines.append(f"        const float ev = expf(({x_expr}) - {rmax_var});")
                lines.append(f"        s_slot_{exp_slot}[h] = ev;")
                lines.append(f"        {sum_acc} += ev;")
                lines.append("    }")
                inv_sum_var = f"{rv}_inv_sum"
                _emit_cuda_warp_reduction(lines, sum_acc, "sum", "1.0f / total", inv_sum_var, "softmax_sum")

                prob_expr = f"(s_slot_{exp_slot}[h] * {inv_sum_var})"
                if rid in fused_barrier_into_next:
                    fused_exprs[rid] = prob_expr
                elif rid in smem_slot_of:
                    lines.append("    for (int32_t h = tid; h < H; h += blockDim.x) {")
                    lines.append(f"        s_slot_{smem_slot_of[rid]}[h] = {prob_expr};")
                    lines.append("    }")
                elif rid == ret_id and si == len(stages) - 1:
                    lines.append("    for (int32_t h = tid; h < H; h += blockDim.x) {")
                    lines.append(f"        out[row_off + h] = {prob_expr};")
                    lines.append("    }")
                    output_written = True

    if not output_written and ret_id is not None:
        if ret_val is not None and ret_val.layout == "row_scalar":
            lines.append("    if (tid == 0) {")
            lines.append(f"        out[m] = {scalar_ref(ret_id)};")
            lines.append("    }")
        else:
            ref = make_ref_fn(set())
            lines.append("    for (int32_t h = tid; h < H; h += blockDim.x) {")
            lines.append(f"        out[row_off + h] = {ref(ret_id)};")
            lines.append("    }")

    # Launcher SMEM calculation
    dim_h_var = "N" if is_1d_reduced else "H"
    grid_expr = "dim3 grid(1, 1, 1);" if is_1d_reduced else "dim3 grid(M, 1, 1);"
    smem_setup: List[str] = []
    if need_smem:
        if num_slots > 0:
            smem_setup.append(f"    const int32_t slot_stride = ({dim_h_var} + 3) & ~3;")
            red_base = "32" if ssa_fn.has_reductions else "0"
            smem_setup.append(f"    const size_t smem_floats = static_cast<size_t>({red_base} + {num_slots} * slot_stride);")
        else:
            smem_setup.append("    const size_t smem_floats = 32u;")
        smem_setup.append("    const size_t smem_bytes = ((smem_floats * sizeof(float) + 15u) / 16u) * 16u;")
        smem_setup.append("    if (smem_bytes > 49152u) {")
        smem_setup.append(
            f"        cudaFuncSetAttribute({cname}_cuda_kernel, "
            "cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));"
        )
        smem_setup.append("    }")
        smem_arg = "smem_bytes"
    else:
        smem_arg = "0"

    full_lines = [
        "// ============================================================================",
        "// Auto-generated by vanec (Vane General SSA -> Zero-TIM CUDA C++ Emitter)",
        f"// Kernel: {ssa_fn.name} | Mode: Row-Parallel | BLOCK_SIZE={threads} | SMEM_SLOTS={num_slots}",
        f"// Schedule: tile_k={ssa_fn.schedule.tile_k}, match_reduction={ssa_fn.schedule.match_reduction}",
        f"// Verify Contract: fp_error <= {fp_tol}, no_data_race, bounds_safe, barrier_uniform, 0-spill",
        "// License: Apache-2.0 (Clean-Room Generated)",
        "// ============================================================================",
        "#include <cuda_runtime.h>",
        "#include <math.h>",
        "#include <stdint.h>",
        "",
        _CUDA_MATH_HELPERS,
        "",
        f'extern "C" __global__ void {cname}_cuda_kernel(',
        ",\n".join(k_params),
        ") {",
        *lines,
        "}",
        "",
        f'extern "C" void launch_{cname}_cuda(',
        ",\n".join(l_params),
        ") {",
        f"    const int32_t threads = {threads};",
        f"    {grid_expr}",
        "    dim3 block(threads, 1, 1);",
        *smem_setup,
        "    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);",
        f"    {cname}_cuda_kernel<<<grid, block, {smem_arg}, stream>>>({', '.join(call_args)});",
        "}",
        "",
    ]
    return "\n".join(full_lines)


def _emit_matmul_dot_cuda(ssa_fn: SSAFunction, vc: Optional[VerifyContractIR]) -> str:
    """Emit 0-spill CUDA C++ for general kernels containing `dot(a, w)` (dense or INT4 `dequant`)."""
    cname = _c_ident(ssa_fn.name)
    threads = ssa_fn.schedule.block_size
    fp_tol = vc.fp_error_fwd if (vc and vc.fp_error_fwd is not None) else 1e-3

    # Separate SSA ops into pre-dot (row [M, H]), dot projections ([M, N]), and post-dot ([M, N])
    dequant_map: Dict[str, SSAOp] = {}
    dot_ops: List[SSAOp] = []
    pre_ops: List[SSAOp] = []
    post_ops: List[SSAOp] = []
    dot_result_ids: Set[str] = set()
    post_ids: Set[str] = set()

    for op in ssa_fn.ops:
        if op.op in ("input", "shared_alloc", "return"):
            continue
        if op.op == "dequant" and op.result is not None:
            dequant_map[op.result.id] = op
            continue
        if op.op == "dot" and op.attrs.get("mode") == "matmul" and op.result is not None:
            dot_ops.append(op)
            dot_result_ids.add(op.result.id)
            post_ids.add(op.result.id)
            continue
        if any(i in post_ids for i in op.inputs):
            post_ops.append(op)
            if op.result is not None:
                post_ids.add(op.result.id)
        else:
            pre_ops.append(op)

    input_id_to_arg: Dict[str, SSAKernelArg] = {a.value.id: a for a in ssa_fn.args}
    lhs_ids: List[str] = []
    for dop in dot_ops:
        if dop.inputs[0] not in lhs_ids:
            lhs_ids.append(dop.inputs[0])

    # Build parameters: all kernel args + out + M, H, N (+ stream_ptr for launcher)
    k_params: List[str] = []
    l_params: List[str] = []
    call_args: List[str] = []
    for a in ssa_fn.args:
        if a.is_tensor:
            pt = _cuda_ptr_type(a.dtype, const=True)
            k_params.append(f"    {pt} __restrict__ {a.name}")
            l_params.append(f"    {pt} {a.name}")
        else:
            st = _cuda_scalar_type(a.dtype)
            k_params.append(f"    {st} {a.name}")
            l_params.append(f"    {st} {a.name}")
        call_args.append(a.name)

    k_params.extend(["    float * __restrict__ out", "    int32_t M", "    int32_t H", "    int32_t N"])
    l_params.extend(["    float * out", "    int32_t M", "    int32_t H", "    int32_t N", "    void * stream_ptr"])
    call_args.extend(["out", "M", "H", "N"])

    # Assign SMEM slots for every pre-dot LHS needed by matmul dot ops
    lhs_slot: Dict[str, int] = {lid: i for i, lid in enumerate(lhs_ids)}

    # Also reserve SMEM slots for pre-dot intermediates if there is a barrier inside pre_ops
    pre_fn = SSAFunction(
        name=ssa_fn.name,
        kernel_kind=ssa_fn.kernel_kind,
        schedule=ssa_fn.schedule,
        params=ssa_fn.params,
        dim_params=ssa_fn.dim_params,
        scalar_params=ssa_fn.scalar_params,
        args=ssa_fn.args,
        ret_type=ssa_fn.ret_type,
        output_rank=2,
        output_shape=ssa_fn.output_shape,
        shared_bufs=ssa_fn.shared_bufs,
        tile_loops=ssa_fn.tile_loops,
        values=ssa_fn.values,
        ops=pre_ops,
        return_val=lhs_ids[-1] if lhs_ids else None,
        has_reductions=any(_is_barrier_op(o) for o in pre_ops),
        has_quant_ops=ssa_fn.has_quant_ops,
        has_matmul_dot=False,
    )
    pre_stages = _partition_into_stages(pre_fn)

    # Track SMEM slots: 0..len(lhs_ids)-1 reserved for dot LHS vectors; extras for intermediate pre-stages
    extra_smem: Dict[str, int] = dict(lhs_slot)
    next_slot = len(lhs_ids)
    for si, st in enumerate(pre_stages):
        if isinstance(st, _ComputeStage):
            for op in st.elem_ops:
                if op.result is not None and op.result.id not in extra_smem:
                    # Check if used in a later pre-stage
                    vid = op.result.id
                    used_later = any(
                        vid in (o.inputs if isinstance(s2, _BarrierStage) else [i for eo in (s2.scalar_ops + s2.elem_ops) for i in eo.inputs])
                        for s2 in pre_stages[si + 1:]
                        for o in ([s2.op] if isinstance(s2, _BarrierStage) else [s2])
                    )
                    if used_later:
                        extra_smem[vid] = next_slot
                        next_slot += 1
        elif isinstance(st, _BarrierStage) and st.op.result is not None:
            vid = st.op.result.id
            if st.op.op in ("rmsnorm", "layernorm", "softmax") and vid not in extra_smem:
                extra_smem[vid] = next_slot
                next_slot += 1
    num_slots = next_slot

    body: List[str] = [
        "    const int32_t m = blockIdx.x;",
        "    if (m >= M) return;",
        "    const int32_t tid = threadIdx.x;",
        "    const int32_t lane = tid & 31;",
        "    const int32_t warp = tid >> 5;",
        "    const int32_t n_warps = (blockDim.x + 31) >> 5;",
        "    const int64_t row_off = static_cast<int64_t>(m) * H;",
        "    extern __shared__ __align__(16) float smem[];",
        "    float * s_red = smem;",
        "    const int32_t slot_stride = (H + 3) & ~3;",
    ]
    for sl in range(num_slots):
        body.append(f"    float * s_slot_{sl} = smem + (32 + {sl} * slot_stride);")

    def scalar_ref(vid: str) -> str:
        if vid in input_id_to_arg:
            a = input_id_to_arg[vid]
            return a.name if not a.is_tensor else f"{a.name}[m]"
        return _var(vid)

    def make_pre_ref(local_regs: Set[str]):
        def ref(vid: str) -> str:
            if vid in local_regs:
                return _var(vid)
            if vid in extra_smem:
                return f"s_slot_{extra_smem[vid]}[h]"
            if vid in input_id_to_arg:
                a = input_id_to_arg[vid]
                if not a.is_tensor:
                    return a.name
                if a.value.layout == "col_vec":
                    return f"{a.name}[h]"
                if a.value.layout == "row_scalar":
                    return f"{a.name}[m]"
                return f"{a.name}[row_off + h]"
            return _var(vid)
        return ref

    # Emit pre-dot stages
    for st in pre_stages:
        if isinstance(st, _ComputeStage):
            for sop in st.scalar_ops:
                assert sop.result is not None
                ct, expr = _emit_cuda_scalar_or_elem_expr(sop, scalar_ref, ssa_fn)
                body.append(f"    const {ct} {_var(sop.result.id)} = {expr};")
            if st.elem_ops:
                lregs: Set[str] = set()
                ref = make_pre_ref(lregs)
                body.append("    for (int32_t h = tid; h < H; h += blockDim.x) {")
                for eop in st.elem_ops:
                    assert eop.result is not None
                    vid = eop.result.id
                    ct, expr = _emit_cuda_scalar_or_elem_expr(eop, ref, ssa_fn)
                    body.append(f"        const {ct} {_var(vid)} = {expr};")
                    lregs.add(vid)
                    if vid in extra_smem:
                        body.append(f"        s_slot_{extra_smem[vid]}[h] = {_var(vid)};")
                body.append("    }")
        else:
            op = st.op
            ref = make_pre_ref(set())
            if op.op == "sync":
                body.append("    __syncthreads();")
            elif op.op == "rmsnorm" and op.result is not None:
                rid = op.result.id
                rv = _var(rid)
                has_w = bool(op.attrs.get("has_weight", False))
                x_expr = ref(op.inputs[0])
                w_id = op.inputs[1] if has_w else None
                eps_id = op.inputs[2] if has_w else op.inputs[1]
                body.append(f"    float {rv}_ss = 0.0f;")
                body.append("    for (int32_t h = tid; h < H; h += blockDim.x) {")
                body.append(f"        const float xv = {x_expr};")
                body.append(f"        {rv}_ss = fmaf(xv, xv, {rv}_ss);")
                body.append("    }")
                _emit_cuda_warp_reduction(
                    body,
                    f"{rv}_ss",
                    "sum",
                    f"vane_rsqrt_f32(total / static_cast<float>(H) + {scalar_ref(eps_id)})",
                    f"{rv}_inv_rms",
                    "pre_rmsnorm",
                )
                w_part = f" * ({ref(w_id)})" if w_id is not None else ""
                body.append("    for (int32_t h = tid; h < H; h += blockDim.x) {")
                body.append(f"        s_slot_{extra_smem[rid]}[h] = ({x_expr}) * {rv}_inv_rms{w_part};")
                body.append("    }")
            elif op.op in ("reduce_sum", "reduce_mean", "reduce_max", "reduce_min") and op.result is not None:
                rid = op.result.id
                rv = _var(rid)
                rm = op.op.split("_", 1)[1]
                iv = {"sum": "0.0f", "mean": "0.0f", "max": "-INFINITY", "min": "INFINITY"}[rm]
                body.append(f"    float {rv}_loc = {iv};")
                body.append("    for (int32_t h = tid; h < H; h += blockDim.x) {")
                if rm in ("sum", "mean"):
                    body.append(f"        {rv}_loc += {ref(op.inputs[0])};")
                elif rm == "max":
                    body.append(f"        {rv}_loc = fmaxf({rv}_loc, {ref(op.inputs[0])});")
                else:
                    body.append(f"        {rv}_loc = fminf({rv}_loc, {ref(op.inputs[0])});")
                body.append("    }")
                fe = "total / static_cast<float>(H)" if rm == "mean" else "total"
                sk = "sum" if rm in ("sum", "mean") else rm
                _emit_cuda_warp_reduction(body, f"{rv}_loc", sk, fe, rv, op.op)

    # If any dot LHS is directly a raw input tensor, cooperatively load it into its SMEM slot
    for lid in lhs_ids:
        if lid in input_id_to_arg:
            arg = input_id_to_arg[lid]
            body.append("    for (int32_t h = tid; h < H; h += blockDim.x) {")
            body.append(f"        s_slot_{lhs_slot[lid]}[h] = {arg.name}[row_off + h];")
            body.append("    }")

    body.append("    __syncthreads();  // Uniform CTA barrier before dot projection")

    # Dot projections + post-dot elementwise ops per output column n
    body.append("    const int32_t n = blockIdx.y * blockDim.x + tid;")
    body.append("    if (n < N) {")
    for dop in dot_ops:
        assert dop.result is not None
        dv = _var(dop.result.id)
        l_sl = lhs_slot[dop.inputs[0]]
        rhs_id = dop.inputs[1]
        if rhs_id in dequant_map:
            dq = dequant_map[rhs_id]
            q_arg = input_id_to_arg[dq.inputs[0]].name
            s_arg = input_id_to_arg[dq.inputs[1]].name
            grp = int(dq.attrs.get("group", 32))
            body.append(f"        float {dv} = 0.0f;")
            body.append("        {")
            body.append("            const int32_t h_bytes = H >> 1;")
            body.append(f"            const int32_t n_groups = H / {grp};")
            body.append(f"            const uint8_t * q_row = {q_arg} + static_cast<int64_t>(n) * h_bytes;")
            body.append(f"            const float * s_row = {s_arg} + static_cast<int64_t>(n) * n_groups;")
            body.append("            for (int32_t hp = 0; hp < h_bytes; ++hp) {")
            body.append("                const int32_t h0 = hp << 1;")
            body.append(f"                const float sc = s_row[h0 / {grp}];")
            body.append("                const uint8_t pb = q_row[hp];")
            body.append(f"                {dv} = fmaf(static_cast<float>(vane_unpack_s4_lo(pb)) * sc, s_slot_{l_sl}[h0], {dv});")
            body.append(f"                {dv} = fmaf(static_cast<float>(vane_unpack_s4_hi(pb)) * sc, s_slot_{l_sl}[h0 + 1], {dv});")
            body.append("            }")
            body.append("        }")
        else:
            w_arg = input_id_to_arg[rhs_id].name
            body.append(f"        float {dv} = 0.0f;")
            body.append("        for (int32_t h = 0; h < H; ++h) {")
            body.append(f"            {dv} = fmaf(s_slot_{l_sl}[h], {w_arg}[static_cast<int64_t>(n) * H + h], {dv});")
            body.append("        }")

    def post_ref(vid: str) -> str:
        if vid in input_id_to_arg:
            a = input_id_to_arg[vid]
            if not a.is_tensor:
                return a.name
            if a.value.layout == "col_vec":
                return f"{a.name}[n]"
            return f"{a.name}[static_cast<int64_t>(m) * N + n]"
        return _var(vid)

    for pop in post_ops:
        if pop.result is None or pop.op in ("sync", "return"):
            continue
        ct, expr = _emit_cuda_scalar_or_elem_expr(pop, post_ref, ssa_fn)
        body.append(f"        const {ct} {_var(pop.result.id)} = {expr};")

    ret_expr = post_ref(ssa_fn.return_val) if ssa_fn.return_val else "0.0f"
    body.append(f"        out[static_cast<int64_t>(m) * N + n] = {ret_expr};")
    body.append("    }")

    lines = [
        "// ============================================================================",
        "// Auto-generated by vanec (Vane General SSA -> Zero-TIM CUDA C++ Emitter)",
        f"// Kernel: {ssa_fn.name} | Mode: Quantized/Linear Dot Projection | BLOCK_SIZE={threads}",
        f"// Verify Contract: fp_error <= {fp_tol}, no_data_race, bounds_safe, barrier_uniform, 0-spill",
        "// License: Apache-2.0 (Clean-Room Generated)",
        "// ============================================================================",
        "#include <cuda_runtime.h>",
        "#include <math.h>",
        "#include <stdint.h>",
        "",
        _CUDA_MATH_HELPERS,
        "",
        _CUDA_INT4_HELPERS if ssa_fn.has_quant_ops else "",
        "",
        f'extern "C" __global__ void {cname}_cuda_kernel(',
        ",\n".join(k_params),
        ") {",
        *body,
        "}",
        "",
        f'extern "C" void launch_{cname}_cuda(',
        ",\n".join(l_params),
        ") {",
        f"    const int32_t threads = {threads};",
        "    dim3 grid(M, (N + threads - 1) / threads, 1);",
        "    dim3 block(threads, 1, 1);",
        "    const int32_t slot_stride = (H + 3) & ~3;",
        f"    const size_t smem_floats = static_cast<size_t>(32 + {num_slots} * slot_stride);",
        "    const size_t smem_bytes = ((smem_floats * sizeof(float) + 15u) / 16u) * 16u;",
        "    if (smem_bytes > 49152u) {",
        f"        cudaFuncSetAttribute({cname}_cuda_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));",
        "    }",
        "    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);",
        f"    {cname}_cuda_kernel<<<grid, block, smem_bytes, stream>>>({', '.join(call_args)});",
        "}",
        "",
    ]
    return "\n".join(lines)


def emit_general_cuda(
    kern: KernelIR,
    sched: Optional[ScheduleIR] = None,
    vc: Optional[VerifyContractIR] = None,
) -> str:
    """Lower arbitrary `KernelIR` -> SSA IR -> 0-spill CUDA C++ source with host launcher."""
    ssa_fn = lower_kernel_to_ssa(kern, sched)
    if ssa_fn.has_matmul_dot:
        return _emit_matmul_dot_cuda(ssa_fn, vc)
    if ssa_fn.output_rank == 1 and not ssa_fn.has_reductions:
        return _emit_1d_elementwise_cuda(ssa_fn, vc)
    return _emit_row_parallel_cuda(ssa_fn, vc)


# ---------------------------------------------------------------------------
# Triton + PyTorch Autograd Codegen (Forward + Reverse-Mode AD Backward)
# ---------------------------------------------------------------------------

def _emit_triton_op_lines(
    op: SSAOp,
    values: Dict[str, SSAValue],
    *,
    mask_name: str,
    block_name: str,
    dim_h_name: str,
    dim_m_name: str,
    param_var_map: Dict[str, str],
    indent: str = "    ",
) -> List[str]:
    """Emit one or more Triton Python statements for an SSAOp."""
    kind = op.op
    if op.result is None or kind in ("input", "shared_alloc", "return", "sync"):
        return []
    rv = f"_{_var(op.result.id)}"

    def ref(vid: str) -> str:
        return f"_{_var(vid)}"

    def is_vec(vid: str) -> bool:
        return values[vid].is_vector_lane()

    if kind == "const":
        val = op.attrs["value"]
        if op.result.dtype == "bool":
            return [f"{indent}{rv} = {'True' if val else 'False'}"]
        if op.result.dtype == "i32":
            return [f"{indent}{rv} = {int(val)}"]
        return [f"{indent}{rv} = {_triton_float(float(val))}"]

    if kind == "param":
        pname = op.attrs["name"]
        if pname in param_var_map:
            return [f"{indent}{rv} = {param_var_map[pname]}"]
        default_val = op.attrs["default"]
        return [f"{indent}{rv} = {int(default_val) if op.result.dtype == 'i32' else _triton_float(float(default_val))}"]

    if kind == "dim_size":
        dim = op.attrs["dim"]
        if dim == dim_m_name:
            return [f"{indent}{rv} = {dim_m_name} * 1.0"]
        return [f"{indent}{rv} = {dim_h_name} * 1.0"]

    if kind in ("shared_store", "copy"):
        return [f"{indent}{rv} = {ref(op.inputs[0])}"]

    if kind == "broadcast_row":
        return [f"{indent}{rv} = tl.zeros(({block_name},), dtype=tl.float32) + {ref(op.inputs[0])}"]

    if kind == "neg":
        return [f"{indent}{rv} = -({ref(op.inputs[0])})"]
    if kind == "not":
        return [f"{indent}{rv} = ~({ref(op.inputs[0])})"]

    if kind == "add":
        return [f"{indent}{rv} = {ref(op.inputs[0])} + {ref(op.inputs[1])}"]
    if kind == "sub":
        return [f"{indent}{rv} = {ref(op.inputs[0])} - {ref(op.inputs[1])}"]
    if kind == "mul":
        return [f"{indent}{rv} = {ref(op.inputs[0])} * {ref(op.inputs[1])}"]
    if kind == "div":
        a, b = op.inputs[0], op.inputs[1]
        denom = f"tl.where({mask_name}, {ref(b)}, 1.0)" if is_vec(b) else ref(b)
        return [f"{indent}{rv} = {ref(a)} / {denom}"]
    if kind == "mod":
        return [f"{indent}{rv} = {ref(op.inputs[0])} % {ref(op.inputs[1])}"]

    if kind == "pow":
        a, b = op.inputs[0], op.inputs[1]
        if op.result.is_vector_lane():
            a_e = f"tl.where({mask_name}, {ref(a)}, 1.0)" if is_vec(a) else f"(tl.zeros(({block_name},), dtype=tl.float32) + {ref(a)})"
            b_e = f"tl.where({mask_name}, {ref(b)}, 1.0)" if is_vec(b) else f"(tl.zeros(({block_name},), dtype=tl.float32) + {ref(b)})"
            return [f"{indent}{rv} = libdevice.pow({a_e}, {b_e})"]
        return [f"{indent}{rv} = libdevice.pow({ref(a)} + 0.0, {ref(b)} + 0.0)"]

    cmp_map = {
        "lt": "<",
        "le": "<=",
        "gt": ">",
        "ge": ">=",
        "eq": "==",
        "ne": "!=",
        "and": "&",
        "or": "|",
    }
    if kind in cmp_map:
        return [f"{indent}{rv} = ({ref(op.inputs[0])} {cmp_map[kind]} {ref(op.inputs[1])})"]

    if kind == "exp":
        return [f"{indent}{rv} = tl.exp({ref(op.inputs[0])})"]
    if kind == "log":
        a = op.inputs[0]
        ae = f"tl.where({mask_name}, {ref(a)}, 1.0)" if is_vec(a) else ref(a)
        return [f"{indent}{rv} = tl.log({ae})"]
    if kind == "sqrt":
        a = op.inputs[0]
        ae = f"tl.where({mask_name}, {ref(a)}, 1.0)" if is_vec(a) else ref(a)
        return [f"{indent}{rv} = tl.sqrt({ae})"]
    if kind == "rsqrt":
        a = op.inputs[0]
        ae = f"tl.where({mask_name}, {ref(a)}, 1.0)" if is_vec(a) else ref(a)
        return [f"{indent}{rv} = tl.rsqrt({ae})"]
    if kind == "abs":
        return [f"{indent}{rv} = tl.abs({ref(op.inputs[0])})"]
    if kind == "sigmoid":
        a = ref(op.inputs[0])
        return [f"{indent}{rv} = 1.0 / (1.0 + tl.exp(-({a})))"]
    if kind == "tanh":
        a = ref(op.inputs[0])
        return [f"{indent}{rv} = 2.0 / (1.0 + tl.exp(-2.0 * ({a}))) - 1.0"]
    if kind == "silu":
        a = ref(op.inputs[0])
        return [f"{indent}{rv} = ({a}) * (1.0 / (1.0 + tl.exp(-({a}))))"]
    if kind == "gelu":
        a = ref(op.inputs[0])
        return [
            f"{indent}{rv}_u = 0.7978845608028654 * (({a}) + 0.044715 * ({a}) * ({a}) * ({a}))",
            f"{indent}{rv} = ({a}) * (1.0 / (1.0 + tl.exp(-2.0 * {rv}_u)))",
        ]
    if kind == "relu":
        return [f"{indent}{rv} = tl.maximum({ref(op.inputs[0])}, 0.0)"]
    if kind == "cos":
        return [f"{indent}{rv} = tl.cos({ref(op.inputs[0])})"]
    if kind == "sin":
        return [f"{indent}{rv} = tl.sin({ref(op.inputs[0])})"]
    if kind == "swiglu":
        a, b = ref(op.inputs[0]), ref(op.inputs[1])
        return [f"{indent}{rv} = (({a}) * (1.0 / (1.0 + tl.exp(-({a}))))) * ({b})"]
    if kind == "geglu":
        a, b = ref(op.inputs[0]), ref(op.inputs[1])
        return [
            f"{indent}{rv}_u = 0.7978845608028654 * (({a}) + 0.044715 * ({a}) * ({a}) * ({a}))",
            f"{indent}{rv} = (({a}) * (1.0 / (1.0 + tl.exp(-2.0 * {rv}_u)))) * ({b})",
        ]
    if kind == "clamp":
        x, lo, hi = ref(op.inputs[0]), ref(op.inputs[1]), ref(op.inputs[2])
        return [f"{indent}{rv} = tl.minimum(tl.maximum({x}, {lo}), {hi})"]
    if kind == "max":
        return [f"{indent}{rv} = tl.maximum({ref(op.inputs[0])}, {ref(op.inputs[1])})"]
    if kind == "min":
        return [f"{indent}{rv} = tl.minimum({ref(op.inputs[0])}, {ref(op.inputs[1])})"]
    if kind == "where":
        return [f"{indent}{rv} = tl.where({ref(op.inputs[0])}, {ref(op.inputs[1])}, {ref(op.inputs[2])})"]

    # ---- Row-wise Reductions ----
    if kind == "reduce_sum":
        return [f"{indent}{rv} = tl.sum(tl.where({mask_name}, {ref(op.inputs[0])}, 0.0), axis=0)"]
    if kind == "reduce_mean":
        return [f"{indent}{rv} = tl.sum(tl.where({mask_name}, {ref(op.inputs[0])}, 0.0), axis=0) / {dim_h_name}"]
    if kind == "reduce_max":
        return [f"{indent}{rv} = tl.max(tl.where({mask_name}, {ref(op.inputs[0])}, -float('inf')), axis=0)"]
    if kind == "reduce_min":
        return [f"{indent}{rv} = tl.min(tl.where({mask_name}, {ref(op.inputs[0])}, float('inf')), axis=0)"]
    if kind == "dot":
        return [f"{indent}{rv} = tl.sum(tl.where({mask_name}, {ref(op.inputs[0])} * {ref(op.inputs[1])}, 0.0), axis=0)"]

    # ---- Row-wise Normalizations & Softmax ----
    if kind == "rmsnorm":
        has_w = bool(op.attrs.get("has_weight", False))
        x = ref(op.inputs[0])
        w = ref(op.inputs[1]) if has_w else None
        eps = ref(op.inputs[2]) if has_w else ref(op.inputs[1])
        out_l = [
            f"{indent}{rv}_xm = tl.where({mask_name}, {x}, 0.0)",
            f"{indent}{rv}_inv_rms = tl.rsqrt(tl.sum({rv}_xm * {rv}_xm, axis=0) / {dim_h_name} + {eps})",
        ]
        if w is not None:
            out_l.append(f"{indent}{rv} = ({x}) * {rv}_inv_rms * ({w})")
        else:
            out_l.append(f"{indent}{rv} = ({x}) * {rv}_inv_rms")
        return out_l

    if kind == "layernorm":
        has_w = bool(op.attrs.get("has_weight", False))
        has_b = bool(op.attrs.get("has_bias", False))
        idx = 0
        x = ref(op.inputs[idx]); idx += 1
        w = ref(op.inputs[idx]) if has_w else None
        if has_w: idx += 1
        b = ref(op.inputs[idx]) if has_b else None
        if has_b: idx += 1
        eps = ref(op.inputs[idx])
        out_l = [
            f"{indent}{rv}_mu = tl.sum(tl.where({mask_name}, {x}, 0.0), axis=0) / {dim_h_name}",
            f"{indent}{rv}_xc = tl.where({mask_name}, ({x}) - {rv}_mu, 0.0)",
            f"{indent}{rv}_inv_std = tl.rsqrt(tl.sum({rv}_xc * {rv}_xc, axis=0) / {dim_h_name} + {eps})",
            f"{indent}{rv}_xh = (({x}) - {rv}_mu) * {rv}_inv_std",
        ]
        expr = f"{rv}_xh"
        if w is not None:
            expr = f"({expr}) * ({w})"
        if b is not None:
            expr = f"({expr}) + ({b})"
        out_l.append(f"{indent}{rv} = {expr}")
        return out_l

    if kind == "softmax":
        x = ref(op.inputs[0])
        return [
            f"{indent}{rv}_max = tl.max(tl.where({mask_name}, {x}, -float('inf')), axis=0)",
            f"{indent}{rv}_ex = tl.where({mask_name}, tl.exp(({x}) - {rv}_max), 0.0)",
            f"{indent}{rv} = {rv}_ex / tl.sum({rv}_ex, axis=0)",
        ]

    raise NotImplementedError(f"Unsupported Triton SSA op `{kind}`")


def _uses_pow(ops: List[SSAOp]) -> bool:
    return any(o.op == "pow" for o in ops)


def _emit_row_or_1d_triton(ssa_fn: SSAFunction, bwd: SSABackwardGraph, vc: Optional[VerifyContractIR]) -> str:
    cname = _c_ident(ssa_fn.name)
    is_1d_elem = (ssa_fn.output_rank == 1) and (not ssa_fn.has_reductions)
    is_1d_red = (ssa_fn.output_rank == 1) and ssa_fn.has_reductions
    ret_val = ssa_fn.values[ssa_fn.return_val] if ssa_fn.return_val else None
    ret_is_row_scalar = (ret_val is not None) and (ret_val.layout == "row_scalar")

    # Collect runtime scalar overrides from kernel generic params actually referenced by `param` ops
    used_param_names: List[str] = []
    for op in ssa_fn.ops + bwd.backward_ops:
        if op.op == "param":
            pn = op.attrs["name"]
            if pn not in used_param_names:
                used_param_names.append(pn)
    param_var_map = {pn: f"param_{_c_ident(pn)}" for pn in used_param_names}

    need_libdevice = _uses_pow(ssa_fn.ops) or _uses_pow(bwd.backward_ops)

    # Identify tensor args, scalar args, and differentiable tensor args
    tensor_args = [a for a in ssa_fn.args if a.is_tensor]
    scalar_args = [a for a in ssa_fn.args if not a.is_tensor]
    diff_args = [a for a in ssa_fn.args if a.differentiable]

    mask_name = "n_mask" if is_1d_elem else "h_mask"
    block_name = "BLOCK_N" if is_1d_elem else "BLOCK_H"
    dim_h_name = "N" if (is_1d_elem or is_1d_red) else "H"
    dim_m_name = "M"

    # ---- 1. Emit Triton Forward Kernel ----
    fwd_params: List[str] = [f"{a.name}_ptr" for a in tensor_args]
    fwd_params.append("out_ptr")
    for a in scalar_args:
        fwd_params.append(f"_{_var(a.value.id)}")
    for pn in used_param_names:
        fwd_params.append(param_var_map[pn])
    if is_1d_elem or is_1d_red:
        fwd_params.append("N")
    else:
        fwd_params.extend(["M", "H"])
        for a in tensor_args:
            if a.value.layout == "elem":
                fwd_params.append(f"stride_{a.name}_m")
        if not ret_is_row_scalar:
            fwd_params.append("stride_out_m")
    fwd_params.append(f"{block_name}: tl.constexpr")

    fwd_body: List[str] = []
    if is_1d_elem:
        fwd_body.append(f"    offs = tl.program_id(0) * {block_name} + tl.arange(0, {block_name})")
        fwd_body.append(f"    {mask_name} = offs < N")
        for a in tensor_args:
            fwd_body.append(
                f"    _{_var(a.value.id)} = tl.load({a.name}_ptr + offs, mask={mask_name}, other=0.0).to(tl.float32)"
            )
    elif is_1d_red:
        fwd_body.append(f"    offs = tl.arange(0, {block_name})")
        fwd_body.append(f"    {mask_name} = offs < N")
        for a in tensor_args:
            fwd_body.append(
                f"    _{_var(a.value.id)} = tl.load({a.name}_ptr + offs, mask={mask_name}, other=0.0).to(tl.float32)"
            )
    else:
        fwd_body.append("    m = tl.program_id(0)")
        fwd_body.append(f"    h_offs = tl.arange(0, {block_name})")
        fwd_body.append(f"    {mask_name} = h_offs < H")
        for a in tensor_args:
            if a.value.layout == "elem":
                fwd_body.append(
                    f"    _{_var(a.value.id)} = tl.load({a.name}_ptr + m * stride_{a.name}_m + h_offs, mask={mask_name}, other=0.0).to(tl.float32)"
                )
            elif a.value.layout == "col_vec":
                fwd_body.append(
                    f"    _{_var(a.value.id)} = tl.load({a.name}_ptr + h_offs, mask={mask_name}, other=0.0).to(tl.float32)"
                )
            elif a.value.layout == "row_scalar":
                fwd_body.append(f"    _{_var(a.value.id)} = tl.load({a.name}_ptr + m).to(tl.float32)")

    for op in ssa_fn.ops:
        fwd_body.extend(
            _emit_triton_op_lines(
                op,
                ssa_fn.values,
                mask_name=mask_name,
                block_name=block_name,
                dim_h_name=dim_h_name,
                dim_m_name=dim_m_name,
                param_var_map=param_var_map,
            )
        )

    ret_var = f"_{_var(ssa_fn.return_val)}" if ssa_fn.return_val else "0.0"
    if is_1d_elem or is_1d_red:
        if ret_is_row_scalar:
            fwd_body.append(f"    tl.store(out_ptr, {ret_var})")
        else:
            fwd_body.append(f"    tl.store(out_ptr + offs, {ret_var}, mask={mask_name})")
    else:
        if ret_is_row_scalar:
            fwd_body.append(f"    tl.store(out_ptr + m, {ret_var})")
        else:
            fwd_body.append(f"    tl.store(out_ptr + m * stride_out_m + h_offs, {ret_var}, mask={mask_name})")

    # ---- 2. Emit Triton Reverse-Mode AD Backward Kernel ----
    bwd_params: List[str] = [f"{a.name}_ptr" for a in tensor_args]
    bwd_params.append("grad_out_ptr")
    for a in diff_args:
        bwd_params.append(f"d_{a.name}_ptr")
    for a in scalar_args:
        bwd_params.append(f"_{_var(a.value.id)}")
    for pn in used_param_names:
        bwd_params.append(param_var_map[pn])
    if is_1d_elem or is_1d_red:
        bwd_params.append("N")
    else:
        bwd_params.extend(["M", "H"])
        for a in tensor_args:
            if a.value.layout == "elem":
                bwd_params.append(f"stride_{a.name}_m")
        if not ret_is_row_scalar:
            bwd_params.append("stride_go_m")
        for a in diff_args:
            if a.value.layout in ("elem", "col_vec"):
                bwd_params.append(f"stride_d_{a.name}_m")
    bwd_params.append(f"{block_name}: tl.constexpr")

    bwd_body: List[str] = []
    if is_1d_elem:
        bwd_body.append(f"    offs = tl.program_id(0) * {block_name} + tl.arange(0, {block_name})")
        bwd_body.append(f"    {mask_name} = offs < N")
        for a in tensor_args:
            bwd_body.append(
                f"    _{_var(a.value.id)} = tl.load({a.name}_ptr + offs, mask={mask_name}, other=0.0).to(tl.float32)"
            )
        bwd_body.append(
            f"    _{_var(bwd.grad_out_id)} = tl.load(grad_out_ptr + offs, mask={mask_name}, other=0.0).to(tl.float32)"
        )
    elif is_1d_red:
        bwd_body.append(f"    offs = tl.arange(0, {block_name})")
        bwd_body.append(f"    {mask_name} = offs < N")
        for a in tensor_args:
            bwd_body.append(
                f"    _{_var(a.value.id)} = tl.load({a.name}_ptr + offs, mask={mask_name}, other=0.0).to(tl.float32)"
            )
        if ret_is_row_scalar:
            bwd_body.append(f"    _{_var(bwd.grad_out_id)} = tl.load(grad_out_ptr).to(tl.float32)")
        else:
            bwd_body.append(
                f"    _{_var(bwd.grad_out_id)} = tl.load(grad_out_ptr + offs, mask={mask_name}, other=0.0).to(tl.float32)"
            )
    else:
        bwd_body.append("    m = tl.program_id(0)")
        bwd_body.append(f"    h_offs = tl.arange(0, {block_name})")
        bwd_body.append(f"    {mask_name} = h_offs < H")
        for a in tensor_args:
            if a.value.layout == "elem":
                bwd_body.append(
                    f"    _{_var(a.value.id)} = tl.load({a.name}_ptr + m * stride_{a.name}_m + h_offs, mask={mask_name}, other=0.0).to(tl.float32)"
                )
            elif a.value.layout == "col_vec":
                bwd_body.append(
                    f"    _{_var(a.value.id)} = tl.load({a.name}_ptr + h_offs, mask={mask_name}, other=0.0).to(tl.float32)"
                )
            elif a.value.layout == "row_scalar":
                bwd_body.append(f"    _{_var(a.value.id)} = tl.load({a.name}_ptr + m).to(tl.float32)")
        if ret_is_row_scalar:
            bwd_body.append(f"    _{_var(bwd.grad_out_id)} = tl.load(grad_out_ptr + m).to(tl.float32)")
        else:
            bwd_body.append(
                f"    _{_var(bwd.grad_out_id)} = tl.load(grad_out_ptr + m * stride_go_m + h_offs, mask={mask_name}, other=0.0).to(tl.float32)"
            )

    # Recompute forward SSA graph in SRAM/registers for backward pass
    bwd_body.append("    # Forward recomputation in SRAM/registers")
    for op in ssa_fn.ops:
        bwd_body.extend(
            _emit_triton_op_lines(
                op,
                bwd.values,
                mask_name=mask_name,
                block_name=block_name,
                dim_h_name=dim_h_name,
                dim_m_name=dim_m_name,
                param_var_map=param_var_map,
            )
        )

    bwd_body.append("    # Reverse-mode AD adjoint propagation (generated from vane.ssa.build_reverse_mode_ad)")
    for op in bwd.backward_ops:
        bwd_body.extend(
            _emit_triton_op_lines(
                op,
                bwd.values,
                mask_name=mask_name,
                block_name=block_name,
                dim_h_name=dim_h_name,
                dim_m_name=dim_m_name,
                param_var_map=param_var_map,
            )
        )

    # Store per-input gradients
    for a in diff_args:
        gid = bwd.input_grads[a.name]
        assert gid is not None
        gvar = f"_{_var(gid)}"
        if is_1d_elem or is_1d_red:
            bwd_body.append(f"    tl.store(d_{a.name}_ptr + offs, {gvar}, mask={mask_name})")
        elif a.value.layout in ("elem", "col_vec"):
            bwd_body.append(f"    tl.store(d_{a.name}_ptr + m * stride_d_{a.name}_m + h_offs, {gvar}, mask={mask_name})")
        elif a.value.layout == "row_scalar":
            bwd_body.append(f"    tl.store(d_{a.name}_ptr + m, {gvar})")

    # ---- 3. Emit PyTorch torch.autograd.Function + Python entry point ----
    all_fn_arg_names = [a.name for a in ssa_fn.args] + [param_var_map[pn] for pn in used_param_names]
    py_sig_parts: List[str] = []
    for a in ssa_fn.args:
        if a.is_tensor:
            py_sig_parts.append(f"{a.name}: torch.Tensor")
        else:
            py_sig_parts.append(f"{a.name}: {'int' if a.dtype == 'i32' else 'float'}")
    for pn in used_param_names:
        default_v = ssa_fn.scalar_params.get(pn, ssa_fn.params.get(pn, 0.0))
        if isinstance(default_v, int) and not isinstance(default_v, bool):
            py_sig_parts.append(f"{pn}: int = {default_v}")
        else:
            py_sig_parts.append(f"{pn}: float = {repr(float(default_v))}")

    apply_call_args = [a.name for a in ssa_fn.args] + used_param_names

    # Determine primary reference tensor for shape/device
    primary_2d = next((a for a in tensor_args if a.value.layout == "elem"), tensor_args[0])

    # Forward wrapper body
    fw_lines: List[str] = []
    for a in tensor_args:
        fw_lines.append(f"        {a.name}_c = {a.name}.contiguous().to(torch.float32)")
    if is_1d_elem or is_1d_red:
        fw_lines.append(f"        N = {primary_2d.name}_c.numel()")
        if ret_is_row_scalar:
            fw_lines.append(f"        out = torch.empty((1,), device={primary_2d.name}_c.device, dtype=torch.float32)")
        else:
            fw_lines.append(f"        out = torch.empty((N,), device={primary_2d.name}_c.device, dtype=torch.float32)")
        if is_1d_elem:
            fw_lines.append(f"        BLOCK_N = {max(64, ssa_fn.schedule.block_size)}")
            fw_lines.append("        grid = (triton.cdiv(N, BLOCK_N),)")
        else:
            fw_lines.append("        BLOCK_H = triton.next_power_of_2(max(1, N))")
            fw_lines.append("        grid = (1,)")
    else:
        fw_lines.append(f"        M, H = {primary_2d.name}_c.shape")
        if ret_is_row_scalar:
            fw_lines.append(f"        out = torch.empty((M,), device={primary_2d.name}_c.device, dtype=torch.float32)")
        else:
            fw_lines.append(f"        out = torch.empty((M, H), device={primary_2d.name}_c.device, dtype=torch.float32)")
        fw_lines.append("        BLOCK_H = triton.next_power_of_2(max(1, H))")
        fw_lines.append("        grid = (M,)")

    fwd_launch_args: List[str] = [f"{a.name}_c" for a in tensor_args] + ["out"]
    for a in scalar_args:
        fwd_launch_args.append(a.name)
    for pn in used_param_names:
        fwd_launch_args.append(param_var_map[pn])
    if is_1d_elem or is_1d_red:
        fwd_launch_args.append("N")
    else:
        fwd_launch_args.extend(["M", "H"])
        for a in tensor_args:
            if a.value.layout == "elem":
                fwd_launch_args.append(f"{a.name}_c.stride(0)")
        if not ret_is_row_scalar:
            fwd_launch_args.append("out.stride(0)")
    fwd_launch_args.append(f"{block_name}={block_name}")

    fw_lines.append(f"        _{cname}_fwd_kernel[grid](")
    fw_lines.append(f"            {', '.join(fwd_launch_args)},")
    fw_lines.append("        )")
    saved_t = ", ".join(f"{a.name}_c" for a in tensor_args)
    fw_lines.append(f"        ctx.save_for_backward({saved_t})")
    scalar_meta = [a.name for a in scalar_args] + [param_var_map[pn] for pn in used_param_names] + [block_name]
    fw_lines.append(f"        ctx.meta = ({', '.join(scalar_meta)},)")
    fw_lines.append(f"        ctx.orig_dtypes = ({', '.join(f'{a.name}.dtype' for a in tensor_args)},)")
    fw_lines.append("        return out")

    # Backward wrapper body
    bw_lines: List[str] = []
    if len(tensor_args) == 1:
        bw_lines.append(f"        ({tensor_args[0].name}_c,) = ctx.saved_tensors")
    else:
        bw_lines.append(f"        {', '.join(f'{a.name}_c' for a in tensor_args)} = ctx.saved_tensors")
    bw_lines.append(f"        {', '.join(scalar_meta)}, = ctx.meta")
    bw_lines.append("        orig_dtypes = ctx.orig_dtypes")
    bw_lines.append("        go = grad_out.contiguous().to(torch.float32)")

    if is_1d_elem or is_1d_red:
        bw_lines.append(f"        N = {primary_2d.name}_c.numel()")
        for a in diff_args:
            bw_lines.append(f"        d_{a.name} = torch.empty((N,), device={primary_2d.name}_c.device, dtype=torch.float32)")
        bw_lines.append("        grid = (triton.cdiv(N, BLOCK_N),)" if is_1d_elem else "        grid = (1,)")
    else:
        bw_lines.append(f"        M, H = {primary_2d.name}_c.shape")
        for a in diff_args:
            if bwd.needs_batch_reduce.get(a.name, False):
                bw_lines.append(
                    f"        d_{a.name}_partial = torch.empty((M, H), device={primary_2d.name}_c.device, dtype=torch.float32)"
                )
            elif a.value.layout == "row_scalar":
                bw_lines.append(f"        d_{a.name} = torch.empty((M,), device={primary_2d.name}_c.device, dtype=torch.float32)")
            else:
                bw_lines.append(f"        d_{a.name} = torch.empty((M, H), device={primary_2d.name}_c.device, dtype=torch.float32)")
        bw_lines.append("        grid = (M,)")

    bwd_launch_args: List[str] = [f"{a.name}_c" for a in tensor_args] + ["go"]
    for a in diff_args:
        if bwd.needs_batch_reduce.get(a.name, False):
            bwd_launch_args.append(f"d_{a.name}_partial")
        else:
            bwd_launch_args.append(f"d_{a.name}")
    for a in scalar_args:
        bwd_launch_args.append(a.name)
    for pn in used_param_names:
        bwd_launch_args.append(param_var_map[pn])
    if is_1d_elem or is_1d_red:
        bwd_launch_args.append("N")
    else:
        bwd_launch_args.extend(["M", "H"])
        for a in tensor_args:
            if a.value.layout == "elem":
                bwd_launch_args.append(f"{a.name}_c.stride(0)")
        if not ret_is_row_scalar:
            bwd_launch_args.append("go.stride(0)")
        for a in diff_args:
            if bwd.needs_batch_reduce.get(a.name, False):
                bwd_launch_args.append(f"d_{a.name}_partial.stride(0)")
            elif a.value.layout in ("elem", "col_vec"):
                bwd_launch_args.append(f"d_{a.name}.stride(0)")
    bwd_launch_args.append(f"{block_name}={block_name}")

    bw_lines.append(f"        _{cname}_bwd_kernel[grid](")
    bw_lines.append(f"            {', '.join(bwd_launch_args)},")
    bw_lines.append("        )")

    # Reduce partial gradients for 1D [H] parameters across batch dim M
    for a in diff_args:
        if bwd.needs_batch_reduce.get(a.name, False):
            bw_lines.append(f"        d_{a.name} = d_{a.name}_partial.sum(dim=0)")

    # Match original dtypes and assemble return tuple matching forward's arguments
    t_idx_map = {a.name: idx for idx, a in enumerate(tensor_args)}
    ret_grads: List[str] = []
    for a in ssa_fn.args:
        if a.differentiable:
            ti = t_idx_map[a.name]
            ret_grads.append(f"d_{a.name}.to(orig_dtypes[{ti}])")
        else:
            ret_grads.append("None")
    for _pn in used_param_names:
        ret_grads.append("None")

    if len(ret_grads) == 1:
        bw_lines.append(f"        return {ret_grads[0]}")
    else:
        bw_lines.append(f"        return ({', '.join(ret_grads)})")

    # Assemble complete Python module
    header_imports = [
        "import torch",
        "import triton",
        "import triton.language as tl",
    ]
    if need_libdevice:
        header_imports.append("from triton.language.extra.cuda import libdevice")

    mod_lines = [
        "# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors",
        "# SPDX-License-Identifier: Apache-2.0",
        f'"""Auto-generated by vanec (Vane General SSA -> Zero-TIM Triton + Autograd Emitter).',
        "",
        f"Kernel: {ssa_fn.name}",
        f"Schedule: block_size={ssa_fn.schedule.block_size}, tile_k={ssa_fn.schedule.tile_k}, "
        f"match_reduction={ssa_fn.schedule.match_reduction}",
        "Provides matched FP32 Triton forward + automatic SSA reverse-mode AD Triton backward.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        *header_imports,
        "",
        f'VANE_KERNEL_NAME = "{ssa_fn.name}"',
        "",
        "",
        "@triton.jit",
        f"def _{cname}_fwd_kernel(",
        ",\n".join(f"    {p}" for p in fwd_params),
        "):",
        *fwd_body,
        "",
        "",
        "@triton.jit",
        f"def _{cname}_bwd_kernel(",
        ",\n".join(f"    {p}" for p in bwd_params),
        "):",
        *bwd_body,
        "",
        "",
        f"class _{cname}_Fn(torch.autograd.Function):",
        "    @staticmethod",
        f"    def forward(ctx, {', '.join(all_fn_arg_names)}):",
        *fw_lines,
        "",
        "    @staticmethod",
        "    def backward(ctx, grad_out):",
        *bw_lines,
        "",
        "",
        f"def {cname}({', '.join(py_sig_parts)}) -> torch.Tensor:",
        f"    return _{cname}_Fn.apply({', '.join(apply_call_args)})",
        "",
    ]
    return "\n".join(mod_lines)


def _emit_matmul_dot_triton(ssa_fn: SSAFunction, bwd: SSABackwardGraph, vc: Optional[VerifyContractIR]) -> str:
    """Emit Triton + PyTorch Autograd for general kernels with `dot(a, w)` (dense or INT4 `dequant`)."""
    cname = _c_ident(ssa_fn.name)
    dequant_map: Dict[str, SSAOp] = {}
    dot_ops: List[SSAOp] = []
    pre_ops: List[SSAOp] = []
    post_ops: List[SSAOp] = []
    post_ids: Set[str] = set()

    for op in ssa_fn.ops:
        if op.op in ("input", "shared_alloc", "return"):
            continue
        if op.op == "dequant" and op.result is not None:
            dequant_map[op.result.id] = op
            continue
        if op.op == "dot" and op.attrs.get("mode") == "matmul" and op.result is not None:
            dot_ops.append(op)
            post_ids.add(op.result.id)
            continue
        if any(i in post_ids for i in op.inputs):
            post_ops.append(op)
            if op.result is not None:
                post_ids.add(op.result.id)
        else:
            pre_ops.append(op)

    input_id_to_arg = {a.value.id: a for a in ssa_fn.args}
    lhs_id = dot_ops[0].inputs[0]
    lhs_is_raw_input = lhs_id in input_id_to_arg

    # Build a sub-SSAFunction for pre-dot row ops (if any) so we reuse our exact row-parallel AD!
    pre_args = [a for a in ssa_fn.args if a.value.layout != "matrix_2d"]
    pre_ssa = SSAFunction(
        name=f"{ssa_fn.name}_pre",
        kernel_kind="generic",
        schedule=ssa_fn.schedule,
        params=ssa_fn.params,
        dim_params=ssa_fn.dim_params,
        scalar_params=ssa_fn.scalar_params,
        args=pre_args,
        ret_type=None,
        output_rank=2,
        output_shape=(ssa_fn.output_shape[0], ssa_fn.dim_params[1] if len(ssa_fn.dim_params) > 1 else "H"),
        shared_bufs=ssa_fn.shared_bufs,
        tile_loops=[],
        values=ssa_fn.values,
        ops=[op for op in ssa_fn.ops if op.op == "input" and op.result and op.result.layout != "matrix_2d"] + pre_ops,
        return_val=lhs_id,
        has_reductions=any(_is_barrier_op(o) for o in pre_ops),
        has_quant_ops=False,
        has_matmul_dot=False,
    )
    pre_bwd = build_reverse_mode_ad(pre_ssa) if not lhs_is_raw_input else None

    # Build a sub-SSAFunction for post-dot elementwise ops on dot outputs
    post_values: Dict[str, SSAValue] = {}
    post_in_args: List[SSAKernelArg] = []
    for dop in dot_ops:
        assert dop.result is not None
        v = SSAValue(dop.result.id, "f32", 2, dop.result.shape, "elem", dop.result.name, True)
        post_values[v.id] = v
        post_in_args.append(SSAKernelArg(_var(v.id), v, "f32", v.shape, True, True))
    for op in post_ops:
        if op.result is not None:
            post_values[op.result.id] = op.result
    post_ssa = SSAFunction(
        name=f"{ssa_fn.name}_post",
        kernel_kind="generic",
        schedule=ssa_fn.schedule,
        params=ssa_fn.params,
        dim_params=ssa_fn.dim_params,
        scalar_params=ssa_fn.scalar_params,
        args=post_in_args,
        ret_type=ssa_fn.ret_type,
        output_rank=2,
        output_shape=ssa_fn.output_shape,
        shared_bufs=[],
        tile_loops=[],
        values={**ssa_fn.values, **post_values},
        ops=post_ops,
        return_val=ssa_fn.return_val,
        has_reductions=False,
        has_quant_ops=False,
        has_matmul_dot=False,
    )
    post_bwd = build_reverse_mode_ad(post_ssa)

    # Collect referenced params
    used_params: List[str] = []
    for op in ssa_fn.ops + (pre_bwd.backward_ops if pre_bwd else []) + post_bwd.backward_ops:
        if op.op == "param":
            pn = op.attrs["name"]
            if pn not in used_params:
                used_params.append(pn)
    pvm = {pn: f"param_{_c_ident(pn)}" for pn in used_params}

    # Emit pre-dot row forward & backward Triton kernels if lhs is computed by pre_ops
    pre_code_lines: List[str] = []
    if not lhs_is_raw_input and pre_bwd is not None:
        pre_tensor_args = [a for a in pre_args if a.is_tensor]
        pre_diff_args = [a for a in pre_args if a.differentiable]
        pf_params = [f"{a.name}_ptr" for a in pre_tensor_args] + ["out_ptr"] + [pvm[p] for p in used_params] + ["M", "H"]
        pf_params += [f"stride_{a.name}_m" for a in pre_tensor_args if a.value.layout == "elem"] + ["stride_out_m", "BLOCK_H: tl.constexpr"]
        pre_code_lines.append("@triton.jit")
        pre_code_lines.append(f"def _{cname}_pre_fwd_kernel({', '.join(pf_params)}):")
        pre_code_lines.append("    m = tl.program_id(0)")
        pre_code_lines.append("    h_offs = tl.arange(0, BLOCK_H)")
        pre_code_lines.append("    h_mask = h_offs < H")
        for a in pre_tensor_args:
            if a.value.layout == "elem":
                pre_code_lines.append(f"    _{_var(a.value.id)} = tl.load({a.name}_ptr + m * stride_{a.name}_m + h_offs, mask=h_mask, other=0.0).to(tl.float32)")
            elif a.value.layout == "col_vec":
                pre_code_lines.append(f"    _{_var(a.value.id)} = tl.load({a.name}_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)")
        for op in pre_ops:
            pre_code_lines.extend(_emit_triton_op_lines(op, pre_ssa.values, mask_name="h_mask", block_name="BLOCK_H", dim_h_name="H", dim_m_name="M", param_var_map=pvm))
        pre_code_lines.append(f"    tl.store(out_ptr + m * stride_out_m + h_offs, _{_var(lhs_id)}, mask=h_mask)")
        pre_code_lines.append("")

        pb_params = [f"{a.name}_ptr" for a in pre_tensor_args] + ["grad_out_ptr"] + [f"d_{a.name}_ptr" for a in pre_diff_args]
        pb_params += [pvm[p] for p in used_params] + ["M", "H"]
        pb_params += [f"stride_{a.name}_m" for a in pre_tensor_args if a.value.layout == "elem"] + ["stride_go_m"]
        pb_params += [f"stride_d_{a.name}_m" for a in pre_diff_args] + ["BLOCK_H: tl.constexpr"]
        pre_code_lines.append("@triton.jit")
        pre_code_lines.append(f"def _{cname}_pre_bwd_kernel({', '.join(pb_params)}):")
        pre_code_lines.append("    m = tl.program_id(0)")
        pre_code_lines.append("    h_offs = tl.arange(0, BLOCK_H)")
        pre_code_lines.append("    h_mask = h_offs < H")
        for a in pre_tensor_args:
            if a.value.layout == "elem":
                pre_code_lines.append(f"    _{_var(a.value.id)} = tl.load({a.name}_ptr + m * stride_{a.name}_m + h_offs, mask=h_mask, other=0.0).to(tl.float32)")
            elif a.value.layout == "col_vec":
                pre_code_lines.append(f"    _{_var(a.value.id)} = tl.load({a.name}_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)")
        pre_code_lines.append(f"    _{_var(pre_bwd.grad_out_id)} = tl.load(grad_out_ptr + m * stride_go_m + h_offs, mask=h_mask, other=0.0).to(tl.float32)")
        for op in pre_ops:
            pre_code_lines.extend(_emit_triton_op_lines(op, pre_bwd.values, mask_name="h_mask", block_name="BLOCK_H", dim_h_name="H", dim_m_name="M", param_var_map=pvm))
        for op in pre_bwd.backward_ops:
            pre_code_lines.extend(_emit_triton_op_lines(op, pre_bwd.values, mask_name="h_mask", block_name="BLOCK_H", dim_h_name="H", dim_m_name="M", param_var_map=pvm))
        for a in pre_diff_args:
            gid = pre_bwd.input_grads[a.name]
            assert gid is not None
            pre_code_lines.append(f"    tl.store(d_{a.name}_ptr + m * stride_d_{a.name}_m + h_offs, _{_var(gid)}, mask=h_mask)")
        pre_code_lines.append("")

    # Emit tiled Tensor-Core tl.dot + small-M decode fallback INT4 dequantized dot Triton helpers
    dot_helpers = '''def _vane_resolve_dot_dtype_code(x_dtype: torch.dtype, dot_dtype: str | None) -> int:
    """Resolve compile-time DOT_DTYPE_CODE (0=fp32-ieee, 1=fp16, 2=bf16) for tiled tl.dot."""
    if dot_dtype is not None:
        key = dot_dtype.strip().lower()
        if key in ("fp16", "float16", "half"):
            return 1
        if key in ("bf16", "bfloat16"):
            return 2
        if key in ("fp32", "float32", "ieee"):
            return 0
        raise ValueError(f"Unsupported dot_dtype={dot_dtype!r}; expected 'fp16', 'bf16', or 'fp32'.")
    if x_dtype == torch.float16:
        return 1
    if x_dtype == torch.bfloat16:
        return 2
    return 0


def _vane_select_tiled_int4_blocks(
    M: int,
    block_m: int = 32,
    block_n: int = 32,
    block_k: int = 32,
) -> tuple[int, int, int]:
    """Select power-of-2 Tensor-Core tile sizes (BLOCK_M >= 16, BLOCK_N >= 16, BLOCK_K >= 32)."""
    bm = max(16, min(64, triton.next_power_of_2(max(16, min(M, int(block_m))))))
    bn = max(16, min(64, triton.next_power_of_2(max(16, int(block_n)))))
    bk = max(32, min(64, triton.next_power_of_2(max(32, int(block_k)))))
    return bm, bn, bk


@triton.jit
def _vane_dequant_dot_tiled_fwd_kernel(
    a_ptr, q_ptr, s_ptr, out_ptr, M, H, N,
    stride_am, stride_ak, stride_qn, stride_qk, stride_sn, stride_sk, stride_om, stride_on,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    DOT_DTYPE_CODE: tl.constexpr,
):
    """Tiled Tensor-Core INT4 dequantized GEMM (Y = A @ W_deq^T, register-only nibble unpack)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    h_bytes = H >> 1

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, H, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        mask_k = offs_k < H
        a_tile = tl.load(
            a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )

        # Load packed INT4 bytes [BLOCK_N, BLOCK_K // 2] coalesced along contiguous K bytes
        kb_offs = (k_start >> 1) + tl.arange(0, BLOCK_K // 2)
        kb_mask = kb_offs < h_bytes
        bq = tl.load(
            q_ptr + offs_n[:, None] * stride_qn + kb_offs[None, :] * stride_qk,
            mask=mask_n[:, None] & kb_mask[None, :],
            other=0,
        )
        lo_u = (bq & 0xF).to(tl.int32)
        hi_u = ((bq >> 4) & 0xF).to(tl.int32)
        lo_q = tl.where(lo_u >= 8, lo_u - 16, lo_u).to(tl.float32)
        hi_q = tl.where(hi_u >= 8, hi_u - 16, hi_u).to(tl.float32)

        if (GROUP_SIZE >= BLOCK_K) and ((GROUP_SIZE % BLOCK_K) == 0):
            grp_idx = k_start // GROUP_SIZE
            sv = tl.load(
                s_ptr + offs_n[:, None] * stride_sn + grp_idx * stride_sk,
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
        else:
            grp_offs = (kb_offs << 1) // GROUP_SIZE
            sv = tl.load(
                s_ptr + offs_n[:, None] * stride_sn + grp_offs[None, :] * stride_sk,
                mask=mask_n[:, None] & kb_mask[None, :],
                other=0.0,
            ).to(tl.float32)

        # Register-only interleave + transpose -> dequant_w_tile [BLOCK_K, BLOCK_N] (0 HBM weight alloc)
        w_nk = tl.interleave(lo_q * sv, hi_q * sv)
        dequant_w_tile = tl.trans(w_nk)

        if DOT_DTYPE_CODE == 1:
            acc = tl.dot(a_tile.to(tl.float16), dequant_w_tile.to(tl.float16), acc=acc)
        elif DOT_DTYPE_CODE == 2:
            acc = tl.dot(a_tile.to(tl.bfloat16), dequant_w_tile.to(tl.bfloat16), acc=acc)
        else:
            acc = tl.dot(
                a_tile.to(tl.float32),
                dequant_w_tile.to(tl.float32),
                acc=acc,
                input_precision="ieee",
            )

    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        acc,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _vane_dequant_dot_tiled_bwd_a_kernel(
    go_ptr, q_ptr, s_ptr, da_ptr, M, H, N,
    stride_gm, stride_gn, stride_qn, stride_qk, stride_sn, stride_sk, stride_dam, stride_dak,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    DOT_DTYPE_CODE: tl.constexpr,
):
    """Tiled Tensor-Core INT4 dequantized backward wrt activations (dA = dOut @ W_deq, register-only)."""
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    k_start = pid_k * BLOCK_K
    offs_k = k_start + tl.arange(0, BLOCK_K)
    kb_offs = (k_start >> 1) + tl.arange(0, BLOCK_K // 2)
    mask_m = offs_m < M
    mask_k = offs_k < H
    kb_mask = kb_offs < (H >> 1)

    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
    for n_start in range(0, N, BLOCK_N):
        offs_n = n_start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        go_tile = tl.load(
            go_ptr + offs_m[:, None] * stride_gm + offs_n[None, :] * stride_gn,
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        )

        bq = tl.load(
            q_ptr + offs_n[:, None] * stride_qn + kb_offs[None, :] * stride_qk,
            mask=mask_n[:, None] & kb_mask[None, :],
            other=0,
        )
        lo_u = (bq & 0xF).to(tl.int32)
        hi_u = ((bq >> 4) & 0xF).to(tl.int32)
        lo_q = tl.where(lo_u >= 8, lo_u - 16, lo_u).to(tl.float32)
        hi_q = tl.where(hi_u >= 8, hi_u - 16, hi_u).to(tl.float32)

        if (GROUP_SIZE >= BLOCK_K) and ((GROUP_SIZE % BLOCK_K) == 0):
            grp_idx = k_start // GROUP_SIZE
            sv = tl.load(
                s_ptr + offs_n[:, None] * stride_sn + grp_idx * stride_sk,
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
        else:
            grp_offs = (kb_offs << 1) // GROUP_SIZE
            sv = tl.load(
                s_ptr + offs_n[:, None] * stride_sn + grp_offs[None, :] * stride_sk,
                mask=mask_n[:, None] & kb_mask[None, :],
                other=0.0,
            ).to(tl.float32)

        # Unpacked tile in [BLOCK_N, BLOCK_K] feeds tl.dot directly without transpose
        dequant_w_nk = tl.interleave(lo_q * sv, hi_q * sv)

        if DOT_DTYPE_CODE == 1:
            acc = tl.dot(go_tile.to(tl.float16), dequant_w_nk.to(tl.float16), acc=acc)
        elif DOT_DTYPE_CODE == 2:
            acc = tl.dot(go_tile.to(tl.bfloat16), dequant_w_nk.to(tl.bfloat16), acc=acc)
        else:
            acc = tl.dot(
                go_tile.to(tl.float32),
                dequant_w_nk.to(tl.float32),
                acc=acc,
                input_precision="ieee",
            )

    tl.store(
        da_ptr + offs_m[:, None] * stride_dam + offs_k[None, :] * stride_dak,
        acc,
        mask=mask_m[:, None] & mask_k[None, :],
    )


@triton.jit
def _vane_dequant_dot_fwd_kernel(
    a_ptr, q_ptr, s_ptr, out_ptr, M, H, N,
    stride_am, stride_qn, stride_sn, stride_om,
    GROUP_SIZE: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_H: tl.constexpr,
):
    """Small-M / decode (M < 16) row-vectorized INT4 dequantized dot fallback."""
    m = tl.program_id(0)
    pid_n = tl.program_id(1)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        av = tl.load(a_ptr + m * stride_am + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        byte_offs = h_offs >> 1
        is_hi = h_offs & 1
        grp_offs = h_offs // GROUP_SIZE
        m2 = n_mask[:, None] & h_mask[None, :]
        bq = tl.load(q_ptr + n_offs[:, None] * stride_qn + byte_offs[None, :], mask=m2, other=0)
        nib = tl.where(is_hi[None, :] == 0, bq & 0xF, (bq >> 4) & 0xF).to(tl.int32)
        qv = tl.where(nib >= 8, nib - 16, nib).to(tl.float32)
        sv = tl.load(s_ptr + n_offs[:, None] * stride_sn + grp_offs[None, :], mask=m2, other=0.0).to(tl.float32)
        acc += tl.sum((qv * sv) * av[None, :], axis=1)
    tl.store(out_ptr + m * stride_om + n_offs, acc, mask=n_mask)


@triton.jit
def _vane_dequant_dot_bwd_a_kernel(
    go_ptr, q_ptr, s_ptr, da_ptr, M, H, N,
    stride_gm, stride_qn, stride_sn, stride_dam,
    GROUP_SIZE: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_H: tl.constexpr,
):
    """Small-M / decode (M < 16) row-vectorized INT4 backward fallback."""
    m = tl.program_id(0)
    pid_h = tl.program_id(1)
    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    byte_offs = h_offs >> 1
    is_hi = h_offs & 1
    grp_offs = h_offs // GROUP_SIZE
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for n_start in range(0, N, BLOCK_N):
        n_offs = n_start + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        m2 = n_mask[:, None] & h_mask[None, :]
        gv = tl.load(go_ptr + m * stride_gm + n_offs, mask=n_mask, other=0.0).to(tl.float32)
        bq = tl.load(q_ptr + n_offs[:, None] * stride_qn + byte_offs[None, :], mask=m2, other=0)
        nib = tl.where(is_hi[None, :] == 0, bq & 0xF, (bq >> 4) & 0xF).to(tl.int32)
        qv = tl.where(nib >= 8, nib - 16, nib).to(tl.float32)
        sv = tl.load(s_ptr + n_offs[:, None] * stride_sn + grp_offs[None, :], mask=m2, other=0.0).to(tl.float32)
        acc += tl.sum(gv[:, None] * (qv * sv), axis=0)
    tl.store(da_ptr + m * stride_dam + h_offs, acc, mask=h_mask)'''

    # Emit post-dot Triton fwd + bwd kernels
    post_dot_names = [_var(d.result.id) for d in dot_ops if d.result]
    post_fwd_lines = [
        "@triton.jit",
        f"def _{cname}_post_fwd_kernel({', '.join(f'{n}_ptr' for n in post_dot_names)}, out_ptr, {', '.join([pvm[p] for p in used_params] + ['total_elems', 'BLOCK: tl.constexpr'])}):",
        "    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)",
        "    n_mask = offs < total_elems",
    ]
    for n in post_dot_names:
        post_fwd_lines.append(f"    _{n} = tl.load({n}_ptr + offs, mask=n_mask, other=0.0).to(tl.float32)")
    for op in post_ops:
        post_fwd_lines.extend(_emit_triton_op_lines(op, post_ssa.values, mask_name="n_mask", block_name="BLOCK", dim_h_name="total_elems", dim_m_name="total_elems", param_var_map=pvm))
    post_ret = f"_{_var(ssa_fn.return_val)}" if ssa_fn.return_val else f"_{post_dot_names[0]}"
    post_fwd_lines.append(f"    tl.store(out_ptr + offs, {post_ret}, mask=n_mask)")

    post_bwd_lines = [
        "@triton.jit",
        f"def _{cname}_post_bwd_kernel({', '.join(f'{n}_ptr' for n in post_dot_names)}, grad_out_ptr, {', '.join(f'd_{n}_ptr' for n in post_dot_names)}, {', '.join([pvm[p] for p in used_params] + ['total_elems', 'BLOCK: tl.constexpr'])}):",
        "    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)",
        "    n_mask = offs < total_elems",
    ]
    for n in post_dot_names:
        post_bwd_lines.append(f"    _{n} = tl.load({n}_ptr + offs, mask=n_mask, other=0.0).to(tl.float32)")
    post_bwd_lines.append(f"    _{_var(post_bwd.grad_out_id)} = tl.load(grad_out_ptr + offs, mask=n_mask, other=0.0).to(tl.float32)")
    for op in post_ops:
        post_bwd_lines.extend(_emit_triton_op_lines(op, post_bwd.values, mask_name="n_mask", block_name="BLOCK", dim_h_name="total_elems", dim_m_name="total_elems", param_var_map=pvm))
    for op in post_bwd.backward_ops:
        post_bwd_lines.extend(_emit_triton_op_lines(op, post_bwd.values, mask_name="n_mask", block_name="BLOCK", dim_h_name="total_elems", dim_m_name="total_elems", param_var_map=pvm))
    for n in post_dot_names:
        gid = post_bwd.input_grads[n]
        assert gid is not None
        post_bwd_lines.append(f"    tl.store(d_{n}_ptr + offs, _{_var(gid)}, mask=n_mask)")

    # Assemble torch.autograd.Function wrapper
    tiled_kw_names = ["block_m", "block_n", "block_k", "dot_dtype"] if ssa_fn.has_quant_ops else []
    all_args = [a.name for a in ssa_fn.args] + [pvm[p] for p in used_params] + tiled_kw_names
    primary_x = next(a for a in ssa_fn.args if a.is_tensor and a.value.layout == "elem")
    first_w_arg = input_id_to_arg[dequant_map[dot_ops[0].inputs[1]].inputs[0] if dot_ops[0].inputs[1] in dequant_map else dot_ops[0].inputs[1]]

    fw_body: List[str] = []
    if ssa_fn.has_quant_ops:
        fw_body.append(f"        dot_dtype_code = _vane_resolve_dot_dtype_code({primary_x.name}.dtype, dot_dtype)")
    for a in ssa_fn.args:
        if a.is_tensor:
            if a.dtype in ("int4", "u8"):
                fw_body.append(f"        {a.name}_c = {a.name}.contiguous()")
            else:
                fw_body.append(f"        {a.name}_c = {a.name}.contiguous().to(torch.float32)")
    fw_body.append(f"        M, H = {primary_x.name}_c.shape")
    fw_body.append(f"        N = {first_w_arg.name}_c.shape[0]")

    if lhs_is_raw_input:
        fw_body.append(f"        lhs_buf = {input_id_to_arg[lhs_id].name}_c")
    else:
        pre_tensor_args = [a for a in pre_args if a.is_tensor]
        fw_body.append(f"        lhs_buf = torch.empty((M, H), device={primary_x.name}_c.device, dtype=torch.float32)")
        fw_body.append("        BLOCK_H_PRE = triton.next_power_of_2(max(1, H))")
        pre_call = [f"{a.name}_c" for a in pre_tensor_args] + ["lhs_buf"] + [pvm[p] for p in used_params] + ["M", "H"]
        pre_call += [f"{a.name}_c.stride(0)" for a in pre_tensor_args if a.value.layout == "elem"] + ["lhs_buf.stride(0)", "BLOCK_H=BLOCK_H_PRE"]
        fw_body.append(f"        _{cname}_pre_fwd_kernel[(M,)]({', '.join(pre_call)})")

    if ssa_fn.has_quant_ops:
        fw_body.append("        BLOCK_M_T, BLOCK_N_T, BLOCK_K_T = _vane_select_tiled_int4_blocks(M, block_m, block_n, block_k)")
        fw_body.append("        use_tiled_dot = (M >= 16) and (BLOCK_M_T >= 16) and (BLOCK_N_T >= 16) and (BLOCK_K_T >= 32) and ((H % 2) == 0)")
    fw_body.append("        BLOCK_N = 32")
    fw_body.append("        BLOCK_H_DOT = min(128, triton.next_power_of_2(max(1, H)))")
    for dop in dot_ops:
        assert dop.result is not None
        dn = _var(dop.result.id)
        rhs_id = dop.inputs[1]
        if rhs_id in dequant_map:
            dq = dequant_map[rhs_id]
            qn = input_id_to_arg[dq.inputs[0]].name
            sn = input_id_to_arg[dq.inputs[1]].name
            grp = int(dq.attrs.get("group", 32))
            fw_body.append(f"        dot_{dn} = torch.empty((M, N), device={primary_x.name}_c.device, dtype=torch.float32)")
            fw_body.append("        if use_tiled_dot:")
            fw_body.append(
                f"            _vane_dequant_dot_tiled_fwd_kernel[(triton.cdiv(M, BLOCK_M_T), triton.cdiv(N, BLOCK_N_T))]("
                f"lhs_buf, {qn}_c, {sn}_c, dot_{dn}, M, H, N, "
                f"lhs_buf.stride(0), lhs_buf.stride(1), {qn}_c.stride(0), {qn}_c.stride(1), "
                f"{sn}_c.stride(0), {sn}_c.stride(1), dot_{dn}.stride(0), dot_{dn}.stride(1), "
                f"GROUP_SIZE={grp}, BLOCK_M=BLOCK_M_T, BLOCK_N=BLOCK_N_T, BLOCK_K=BLOCK_K_T, DOT_DTYPE_CODE=dot_dtype_code)"
            )
            fw_body.append("        else:")
            fw_body.append(
                f"            _vane_dequant_dot_fwd_kernel[(M, triton.cdiv(N, BLOCK_N))]("
                f"lhs_buf, {qn}_c, {sn}_c, dot_{dn}, M, H, N, "
                f"lhs_buf.stride(0), {qn}_c.stride(0), {sn}_c.stride(0), dot_{dn}.stride(0), "
                f"GROUP_SIZE={grp}, BLOCK_N=BLOCK_N, BLOCK_H=BLOCK_H_DOT)"
            )
        else:
            wn = input_id_to_arg[rhs_id].name
            fw_body.append(f"        dot_{dn} = torch.matmul(lhs_buf, {wn}_c.transpose(0, 1)).contiguous()")

    fw_body.append(f"        out = torch.empty((M, N), device={primary_x.name}_c.device, dtype=torch.float32)")
    fw_body.append("        total_elems = M * N")
    post_call = [f"dot_{n}" for n in post_dot_names] + ["out"] + [pvm[p] for p in used_params] + ["total_elems", "BLOCK=256"]
    fw_body.append(f"        _{cname}_post_fwd_kernel[(triton.cdiv(total_elems, 256),)]({', '.join(post_call)})")
    saved = [f"{a.name}_c" for a in ssa_fn.args if a.is_tensor] + ["lhs_buf"] + [f"dot_{n}" for n in post_dot_names]
    fw_body.append(f"        ctx.save_for_backward({', '.join(saved)})")
    fw_body.append(f"        ctx.params = ({', '.join(pvm[p] for p in used_params)},)" if used_params else "        ctx.params = ()")
    if ssa_fn.has_quant_ops:
        fw_body.append("        ctx.tiled_cfg = (BLOCK_M_T, BLOCK_N_T, BLOCK_K_T, dot_dtype_code)")
    fw_body.append("        return out")

    # Backward wrapper
    bw_body: List[str] = []
    bw_body.append(f"        {', '.join(saved)} = ctx.saved_tensors")
    if used_params:
        bw_body.append(f"        {', '.join(pvm[p] for p in used_params)}, = ctx.params")
    if ssa_fn.has_quant_ops:
        bw_body.append("        BLOCK_M_T, BLOCK_N_T, BLOCK_K_T, dot_dtype_code = ctx.tiled_cfg")
    bw_body.append("        go = grad_out.contiguous().to(torch.float32)")
    bw_body.append(f"        M, H = {primary_x.name}_c.shape")
    bw_body.append(f"        N = {first_w_arg.name}_c.shape[0]")
    bw_body.append("        total_elems = M * N")
    for n in post_dot_names:
        bw_body.append(f"        d_dot_{n} = torch.empty((M, N), device=go.device, dtype=torch.float32)")
    pb_post_call = [f"dot_{n}" for n in post_dot_names] + ["go"] + [f"d_dot_{n}" for n in post_dot_names] + [pvm[p] for p in used_params] + ["total_elems", "BLOCK=256"]
    bw_body.append(f"        _{cname}_post_bwd_kernel[(triton.cdiv(total_elems, 256),)]({', '.join(pb_post_call)})")

    bw_body.append("        d_lhs = torch.zeros((M, H), device=go.device, dtype=torch.float32)")
    if ssa_fn.has_quant_ops:
        bw_body.append("        use_tiled_dot = (M >= 16) and (BLOCK_M_T >= 16) and (BLOCK_N_T >= 16) and (BLOCK_K_T >= 32) and ((H % 2) == 0)")
    bw_body.append("        BLOCK_N = 32")
    bw_body.append("        BLOCK_H_DOT = min(128, triton.next_power_of_2(max(1, H)))")
    dense_w_grads: Dict[str, str] = {}
    for dop in dot_ops:
        assert dop.result is not None
        dn = _var(dop.result.id)
        rhs_id = dop.inputs[1]
        if rhs_id in dequant_map:
            dq = dequant_map[rhs_id]
            qn = input_id_to_arg[dq.inputs[0]].name
            sn = input_id_to_arg[dq.inputs[1]].name
            grp = int(dq.attrs.get("group", 32))
            bw_body.append(f"        d_lhs_part_{dn} = torch.empty((M, H), device=go.device, dtype=torch.float32)")
            bw_body.append("        if use_tiled_dot:")
            bw_body.append(
                f"            _vane_dequant_dot_tiled_bwd_a_kernel[(triton.cdiv(M, BLOCK_M_T), triton.cdiv(H, BLOCK_K_T))]("
                f"d_dot_{dn}, {qn}_c, {sn}_c, d_lhs_part_{dn}, M, H, N, "
                f"d_dot_{dn}.stride(0), d_dot_{dn}.stride(1), {qn}_c.stride(0), {qn}_c.stride(1), "
                f"{sn}_c.stride(0), {sn}_c.stride(1), d_lhs_part_{dn}.stride(0), d_lhs_part_{dn}.stride(1), "
                f"GROUP_SIZE={grp}, BLOCK_M=BLOCK_M_T, BLOCK_N=BLOCK_N_T, BLOCK_K=BLOCK_K_T, DOT_DTYPE_CODE=dot_dtype_code)"
            )
            bw_body.append("        else:")
            bw_body.append(
                f"            _vane_dequant_dot_bwd_a_kernel[(M, triton.cdiv(H, BLOCK_H_DOT))]("
                f"d_dot_{dn}, {qn}_c, {sn}_c, d_lhs_part_{dn}, M, H, N, "
                f"d_dot_{dn}.stride(0), {qn}_c.stride(0), {sn}_c.stride(0), d_lhs_part_{dn}.stride(0), "
                f"GROUP_SIZE={grp}, BLOCK_N=BLOCK_N, BLOCK_H=BLOCK_H_DOT)"
            )
            bw_body.append(f"        d_lhs = d_lhs + d_lhs_part_{dn}")
        else:
            wn = input_id_to_arg[rhs_id].name
            bw_body.append(f"        d_lhs = d_lhs + torch.matmul(d_dot_{dn}, {wn}_c)")
            bw_body.append(f"        d_{wn} = torch.matmul(d_dot_{dn}.transpose(0, 1), lhs_buf)")
            dense_w_grads[wn] = f"d_{wn}"

    pre_grad_map: Dict[str, str] = {}
    if lhs_is_raw_input:
        pre_grad_map[input_id_to_arg[lhs_id].name] = "d_lhs"
    elif pre_bwd is not None:
        pre_tensor_args = [a for a in pre_args if a.is_tensor]
        pre_diff_args = [a for a in pre_args if a.differentiable]
        bw_body.append("        BLOCK_H_PRE = triton.next_power_of_2(max(1, H))")
        for a in pre_diff_args:
            if pre_bwd.needs_batch_reduce.get(a.name, False):
                bw_body.append(f"        d_{a.name}_partial = torch.empty((M, H), device=go.device, dtype=torch.float32)")
            else:
                bw_body.append(f"        d_{a.name} = torch.empty((M, H), device=go.device, dtype=torch.float32)")
        pb_call = [f"{a.name}_c" for a in pre_tensor_args] + ["d_lhs"]
        pb_call += [f"d_{a.name}_partial" if pre_bwd.needs_batch_reduce.get(a.name, False) else f"d_{a.name}" for a in pre_diff_args]
        pb_call += [pvm[p] for p in used_params] + ["M", "H"]
        pb_call += [f"{a.name}_c.stride(0)" for a in pre_tensor_args if a.value.layout == "elem"] + ["d_lhs.stride(0)"]
        pb_call += [f"d_{a.name}_partial.stride(0)" if pre_bwd.needs_batch_reduce.get(a.name, False) else f"d_{a.name}.stride(0)" for a in pre_diff_args]
        pb_call.append("BLOCK_H=BLOCK_H_PRE")
        bw_body.append(f"        _{cname}_pre_bwd_kernel[(M,)]({', '.join(pb_call)})")
        for a in pre_diff_args:
            if pre_bwd.needs_batch_reduce.get(a.name, False):
                bw_body.append(f"        d_{a.name} = d_{a.name}_partial.sum(dim=0)")
            pre_grad_map[a.name] = f"d_{a.name}"

    ret_tuple = []
    for a in ssa_fn.args:
        if a.name in pre_grad_map:
            ret_tuple.append(pre_grad_map[a.name])
        elif a.name in dense_w_grads:
            ret_tuple.append(dense_w_grads[a.name])
        else:
            ret_tuple.append("None")
    for _p in used_params:
        ret_tuple.append("None")
    for _tk in tiled_kw_names:
        ret_tuple.append("None")
    bw_body.append(f"        return ({', '.join(ret_tuple)})")

    py_sig = [f"{a.name}: torch.Tensor" if a.is_tensor else f"{a.name}: float" for a in ssa_fn.args]
    for pn in used_params:
        dv = ssa_fn.scalar_params.get(pn, ssa_fn.params.get(pn, 0.0))
        py_sig.append(f"{pn}: float = {repr(float(dv))}")
    if ssa_fn.has_quant_ops:
        py_sig.extend([
            "block_m: int = 32",
            "block_n: int = 32",
            "block_k: int = 32",
            "dot_dtype: str | None = None",
        ])

    mod_lines = [
        "# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors",
        "# SPDX-License-Identifier: Apache-2.0",
        f'"""Auto-generated by vanec (Vane General SSA -> Zero-TIM Triton + Autograd Emitter).',
        f"Kernel: {ssa_fn.name} (Tiled Tensor-Core Register-Only INT4 Dot + Automatic Reverse-Mode AD)",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "import torch",
        "import triton",
        "import triton.language as tl",
        "",
        f'VANE_KERNEL_NAME = "{ssa_fn.name}"',
        "",
        *pre_code_lines,
        dot_helpers if ssa_fn.has_quant_ops else "",
        "",
        *post_fwd_lines,
        "",
        *post_bwd_lines,
        "",
        f"class _{cname}_Fn(torch.autograd.Function):",
        "    @staticmethod",
        f"    def forward(ctx, {', '.join(all_args)}):",
        *fw_body,
        "",
        "    @staticmethod",
        "    def backward(ctx, grad_out):",
        *bw_body,
        "",
        "",
        f"def {cname}({', '.join(py_sig)}) -> torch.Tensor:",
        f"    return _{cname}_Fn.apply({', '.join([a.name for a in ssa_fn.args] + used_params + tiled_kw_names)})",
        "",
    ]
    return "\n".join(mod_lines)


def emit_tiled_rmsnorm_swiglu_int4_triton(
    kern: KernelIR,
    vc: Optional[VerifyContractIR] = None,
) -> str:
    """Emit tiled Tensor-Core register-only INT4 Triton + Autograd for fused RMSNorm + SwiGLU.

    Dispatches:
      - `M >= 16` (with `BLOCK_M >= 16, BLOCK_N >= 16, BLOCK_K >= 32`):
          1. Single-pass row-parallel RMSNorm (`x_norm`, `inv_rms`)
          2. Fused tiled `tl.dot` SwiGLU kernel loading `[BLOCK_M, BLOCK_K]` activation tiles
             once and unpacking `[BLOCK_N, BLOCK_K // 2]` packed INT4 bytes + group scales
             purely in registers (`dequant_wg_tile`, `dequant_wu_tile` of shape `[BLOCK_K, BLOCK_N]`,
             ZERO global HBM transient weight materialization!), accumulating in FP32!
          3. Matched tiled `tl.dot` frozen-base QLoRA backward (`d_xnorm = d_g @ W_gate + d_u @ W_up`).
      - `M < 16` (e.g. decode `M = 1`): automatic masked row-vectorized decode fallback.
    """
    del vc
    cname = _c_ident(kern.name)
    group_size = int(kern.params.get("G", kern.params.get("GROUP_SIZE", 32)))
    block_n = int(kern.params.get("BLOCK_N", kern.params.get("BLOCK_SIZE", 32)))
    eps = float(kern.params.get("EPS", 1e-6))
    decode_block_n = min(32, max(16, block_n))
    default_block_n = max(16, min(64, 1 << (max(16, min(64, block_n)) - 1).bit_length()))

    return f'''# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""Auto-generated by vanec (Vane Tiled Tensor-Core Register-Only INT4 Triton + Autograd Emitter).

Kernel: {kern.name}
Default GROUP_SIZE={group_size}, EPS={eps}
Provides:
  - Tiled Tensor-Core `tl.dot` fused RMSNorm + register-only INT4 Gate/Up + SwiGLU for `M >= 16`
    (ZERO global HBM transient weight dequantization buffer allocation!)
  - Automatic masked row-vectorized decode fallback for small `M < 16` (e.g. `M = 1`)
  - Exact frozen-base QLoRA reverse-mode Triton backward (`d_x`, `d_gamma`) via `torch.autograd.Function`.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

VANE_KERNEL_NAME = "{kern.name}"
VANE_DEFAULT_GROUP_SIZE = {group_size}
VANE_DEFAULT_EPS = {eps}
VANE_TILED_INT4_ENABLED = True


def _vane_resolve_dot_dtype_code(x_dtype: torch.dtype, dot_dtype: str | None) -> int:
    """Resolve compile-time DOT_DTYPE_CODE (0=fp32-ieee, 1=fp16, 2=bf16) for tiled tl.dot."""
    if dot_dtype is not None:
        key = dot_dtype.strip().lower()
        if key in ("fp16", "float16", "half"):
            return 1
        if key in ("bf16", "bfloat16"):
            return 2
        if key in ("fp32", "float32", "ieee"):
            return 0
        raise ValueError(f"Unsupported dot_dtype={{dot_dtype!r}}; expected 'fp16', 'bf16', or 'fp32'.")
    if x_dtype == torch.float16:
        return 1
    if x_dtype == torch.bfloat16:
        return 2
    return 0


def _vane_select_tiled_blocks(
    M: int,
    block_m: int = 32,
    block_n: int = {default_block_n},
    block_k: int = 32,
) -> tuple[int, int, int]:
    """Select power-of-2 Tensor-Core tile sizes (BLOCK_M >= 16, BLOCK_N >= 16, BLOCK_K >= 32)."""
    bm = max(16, min(64, triton.next_power_of_2(max(16, min(M, int(block_m))))))
    bn = max(16, min(64, triton.next_power_of_2(max(16, int(block_n)))))
    bk = max(32, min(64, triton.next_power_of_2(max(32, int(block_k)))))
    return bm, bn, bk


@triton.jit
def _{cname}_rmsnorm_fwd_kernel(
    x_ptr,
    gamma_ptr,
    xnorm_ptr,
    inv_rms_ptr,
    H,
    stride_xm,
    stride_xnm,
    EPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Single-pass row-parallel FP32 RMSNorm feeding the tiled INT4 SwiGLU kernel."""
    m = tl.program_id(0)
    ss = 0.0
    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        xv = tl.load(x_ptr + m * stride_xm + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        ss += tl.sum(xv * xv, axis=0)
    inv_rms = tl.rsqrt(ss / H + EPS)
    tl.store(inv_rms_ptr + m, inv_rms)
    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        xv = tl.load(x_ptr + m * stride_xm + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        gv = tl.load(gamma_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        tl.store(xnorm_ptr + m * stride_xnm + h_offs, xv * inv_rms * gv, mask=h_mask)


@triton.jit
def _{cname}_tiled_fwd_kernel(
    xnorm_ptr,
    wg_ptr,
    sg_ptr,
    wu_ptr,
    su_ptr,
    out_ptr,
    gate_pre_ptr,
    up_pre_ptr,
    M,
    H,
    N,
    stride_am,
    stride_ak,
    stride_wgn,
    stride_wgk,
    stride_sgn,
    stride_sgk,
    stride_wun,
    stride_wuk,
    stride_sun,
    stride_suk,
    stride_om,
    stride_on,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    DOT_DTYPE_CODE: tl.constexpr,
):
    """Tiled Tensor-Core `tl.dot` fused Gate/Up register-only INT4 unpack + SwiGLU."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    h_bytes = H >> 1

    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_start in range(0, H, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        mask_k = offs_k < H
        # Load [BLOCK_M, BLOCK_K] normalized activation tile ONCE and reuse for Gate + Up
        a_tile = tl.load(
            xnorm_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )

        kb_offs = (k_start >> 1) + tl.arange(0, BLOCK_K // 2)
        kb_mask = kb_offs < h_bytes
        w_mask = mask_n[:, None] & kb_mask[None, :]

        # --- Gate projection: register-only INT4 unpack -> [BLOCK_K, BLOCK_N] ---
        bg = tl.load(
            wg_ptr + offs_n[:, None] * stride_wgn + kb_offs[None, :] * stride_wgk,
            mask=w_mask,
            other=0,
        )
        lo_gu = (bg & 0xF).to(tl.int32)
        hi_gu = ((bg >> 4) & 0xF).to(tl.int32)
        lo_gq = tl.where(lo_gu >= 8, lo_gu - 16, lo_gu).to(tl.float32)
        hi_gq = tl.where(hi_gu >= 8, hi_gu - 16, hi_gu).to(tl.float32)

        # --- Up projection: register-only INT4 unpack -> [BLOCK_K, BLOCK_N] ---
        bu = tl.load(
            wu_ptr + offs_n[:, None] * stride_wun + kb_offs[None, :] * stride_wuk,
            mask=w_mask,
            other=0,
        )
        lo_uu = (bu & 0xF).to(tl.int32)
        hi_uu = ((bu >> 4) & 0xF).to(tl.int32)
        lo_uq = tl.where(lo_uu >= 8, lo_uu - 16, lo_uu).to(tl.float32)
        hi_uq = tl.where(hi_uu >= 8, hi_uu - 16, hi_uu).to(tl.float32)

        if (GROUP_SIZE >= BLOCK_K) and ((GROUP_SIZE % BLOCK_K) == 0):
            grp_idx = k_start // GROUP_SIZE
            sg = tl.load(
                sg_ptr + offs_n[:, None] * stride_sgn + grp_idx * stride_sgk,
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
            su = tl.load(
                su_ptr + offs_n[:, None] * stride_sun + grp_idx * stride_suk,
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
        else:
            grp_offs = (kb_offs << 1) // GROUP_SIZE
            sg = tl.load(
                sg_ptr + offs_n[:, None] * stride_sgn + grp_offs[None, :] * stride_sgk,
                mask=w_mask,
                other=0.0,
            ).to(tl.float32)
            su = tl.load(
                su_ptr + offs_n[:, None] * stride_sun + grp_offs[None, :] * stride_suk,
                mask=w_mask,
                other=0.0,
            ).to(tl.float32)

        dequant_wg_tile = tl.trans(tl.interleave(lo_gq * sg, hi_gq * sg))
        dequant_wu_tile = tl.trans(tl.interleave(lo_uq * su, hi_uq * su))

        if DOT_DTYPE_CODE == 1:
            a_tc = a_tile.to(tl.float16)
            acc_g = tl.dot(a_tc, dequant_wg_tile.to(tl.float16), acc=acc_g)
            acc_u = tl.dot(a_tc, dequant_wu_tile.to(tl.float16), acc=acc_u)
        elif DOT_DTYPE_CODE == 2:
            a_tc = a_tile.to(tl.bfloat16)
            acc_g = tl.dot(a_tc, dequant_wg_tile.to(tl.bfloat16), acc=acc_g)
            acc_u = tl.dot(a_tc, dequant_wu_tile.to(tl.bfloat16), acc=acc_u)
        else:
            a_tc = a_tile.to(tl.float32)
            acc_g = tl.dot(a_tc, dequant_wg_tile.to(tl.float32), acc=acc_g, input_precision="ieee")
            acc_u = tl.dot(a_tc, dequant_wu_tile.to(tl.float32), acc=acc_u, input_precision="ieee")

    sig = tl.sigmoid(acc_g)
    out = (acc_g * sig) * acc_u
    out_mask = mask_m[:, None] & mask_n[None, :]
    out_offs = offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptr + out_offs, out, mask=out_mask)
    tl.store(gate_pre_ptr + out_offs, acc_g, mask=out_mask)
    tl.store(up_pre_ptr + out_offs, acc_u, mask=out_mask)


@triton.jit
def _{cname}_tiled_bwd_dxnorm_kernel(
    dg_ptr,
    du_ptr,
    wg_ptr,
    sg_ptr,
    wu_ptr,
    su_ptr,
    dxn_ptr,
    M,
    H,
    N,
    stride_dm,
    stride_dn,
    stride_wgn,
    stride_wgk,
    stride_sgn,
    stride_sgk,
    stride_wun,
    stride_wuk,
    stride_sun,
    stride_suk,
    stride_xm,
    stride_xk,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    DOT_DTYPE_CODE: tl.constexpr,
):
    """Tiled Tensor-Core `tl.dot` frozen-base INT4 backward: d_xnorm = d_g @ W_gate + d_u @ W_up."""
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    k_start = pid_k * BLOCK_K
    offs_k = k_start + tl.arange(0, BLOCK_K)
    kb_offs = (k_start >> 1) + tl.arange(0, BLOCK_K // 2)
    mask_m = offs_m < M
    mask_k = offs_k < H
    kb_mask = kb_offs < (H >> 1)

    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
    for n_start in range(0, N, BLOCK_N):
        offs_n = n_start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        d_mask = mask_m[:, None] & mask_n[None, :]
        w_mask = mask_n[:, None] & kb_mask[None, :]

        dg_tile = tl.load(
            dg_ptr + offs_m[:, None] * stride_dm + offs_n[None, :] * stride_dn,
            mask=d_mask,
            other=0.0,
        )
        du_tile = tl.load(
            du_ptr + offs_m[:, None] * stride_dm + offs_n[None, :] * stride_dn,
            mask=d_mask,
            other=0.0,
        )

        bg = tl.load(
            wg_ptr + offs_n[:, None] * stride_wgn + kb_offs[None, :] * stride_wgk,
            mask=w_mask,
            other=0,
        )
        lo_gu = (bg & 0xF).to(tl.int32)
        hi_gu = ((bg >> 4) & 0xF).to(tl.int32)
        lo_gq = tl.where(lo_gu >= 8, lo_gu - 16, lo_gu).to(tl.float32)
        hi_gq = tl.where(hi_gu >= 8, hi_gu - 16, hi_gu).to(tl.float32)

        bu = tl.load(
            wu_ptr + offs_n[:, None] * stride_wun + kb_offs[None, :] * stride_wuk,
            mask=w_mask,
            other=0,
        )
        lo_uu = (bu & 0xF).to(tl.int32)
        hi_uu = ((bu >> 4) & 0xF).to(tl.int32)
        lo_uq = tl.where(lo_uu >= 8, lo_uu - 16, lo_uu).to(tl.float32)
        hi_uq = tl.where(hi_uu >= 8, hi_uu - 16, hi_uu).to(tl.float32)

        if (GROUP_SIZE >= BLOCK_K) and ((GROUP_SIZE % BLOCK_K) == 0):
            grp_idx = k_start // GROUP_SIZE
            sg = tl.load(
                sg_ptr + offs_n[:, None] * stride_sgn + grp_idx * stride_sgk,
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
            su = tl.load(
                su_ptr + offs_n[:, None] * stride_sun + grp_idx * stride_suk,
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
        else:
            grp_offs = (kb_offs << 1) // GROUP_SIZE
            sg = tl.load(
                sg_ptr + offs_n[:, None] * stride_sgn + grp_offs[None, :] * stride_sgk,
                mask=w_mask,
                other=0.0,
            ).to(tl.float32)
            su = tl.load(
                su_ptr + offs_n[:, None] * stride_sun + grp_offs[None, :] * stride_suk,
                mask=w_mask,
                other=0.0,
            ).to(tl.float32)

        wg_nk = tl.interleave(lo_gq * sg, hi_gq * sg)
        wu_nk = tl.interleave(lo_uq * su, hi_uq * su)

        if DOT_DTYPE_CODE == 1:
            acc = tl.dot(dg_tile.to(tl.float16), wg_nk.to(tl.float16), acc=acc)
            acc = tl.dot(du_tile.to(tl.float16), wu_nk.to(tl.float16), acc=acc)
        elif DOT_DTYPE_CODE == 2:
            acc = tl.dot(dg_tile.to(tl.bfloat16), wg_nk.to(tl.bfloat16), acc=acc)
            acc = tl.dot(du_tile.to(tl.bfloat16), wu_nk.to(tl.bfloat16), acc=acc)
        else:
            acc = tl.dot(dg_tile.to(tl.float32), wg_nk.to(tl.float32), acc=acc, input_precision="ieee")
            acc = tl.dot(du_tile.to(tl.float32), wu_nk.to(tl.float32), acc=acc, input_precision="ieee")

    tl.store(
        dxn_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
        acc,
        mask=mask_m[:, None] & mask_k[None, :],
    )


@triton.jit
def _{cname}_fwd_kernel(
    x_ptr,
    gamma_ptr,
    wg_ptr,
    sg_ptr,
    wu_ptr,
    su_ptr,
    out_ptr,
    inv_rms_ptr,
    gate_pre_ptr,
    up_pre_ptr,
    M,
    H,
    N,
    stride_xm,
    stride_wgn,
    stride_sgn,
    stride_wun,
    stride_sun,
    stride_om,
    GROUP_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Small-M / decode (M < 16) fused RMSNorm + register-only INT4 SwiGLU fallback."""
    m = tl.program_id(0)
    pid_n = tl.program_id(1)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    ss = 0.0
    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        xv = tl.load(x_ptr + m * stride_xm + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        ss += tl.sum(xv * xv, axis=0)
    inv_rms = tl.rsqrt(ss / H + EPS)
    if pid_n == 0:
        tl.store(inv_rms_ptr + m, inv_rms)

    acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        xv = tl.load(x_ptr + m * stride_xm + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        gv = tl.load(gamma_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        x_norm = xv * inv_rms * gv

        byte_offs = h_offs >> 1
        is_hi = h_offs & 1
        grp_offs = h_offs // GROUP_SIZE
        mask_2d = n_mask[:, None] & h_mask[None, :]

        bg = tl.load(wg_ptr + n_offs[:, None] * stride_wgn + byte_offs[None, :], mask=mask_2d, other=0)
        nib_g = tl.where(is_hi[None, :] == 0, bg & 0xF, (bg >> 4) & 0xF).to(tl.int32)
        qg = tl.where(nib_g >= 8, nib_g - 16, nib_g).to(tl.float32)
        sg = tl.load(sg_ptr + n_offs[:, None] * stride_sgn + grp_offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        acc_g += tl.sum((qg * sg) * x_norm[None, :], axis=1)

        bu = tl.load(wu_ptr + n_offs[:, None] * stride_wun + byte_offs[None, :], mask=mask_2d, other=0)
        nib_u = tl.where(is_hi[None, :] == 0, bu & 0xF, (bu >> 4) & 0xF).to(tl.int32)
        qu = tl.where(nib_u >= 8, nib_u - 16, nib_u).to(tl.float32)
        su = tl.load(su_ptr + n_offs[:, None] * stride_sun + grp_offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        acc_u += tl.sum((qu * su) * x_norm[None, :], axis=1)

    sig = tl.sigmoid(acc_g)
    out = (acc_g * sig) * acc_u
    tl.store(out_ptr + m * stride_om + n_offs, out, mask=n_mask)
    tl.store(gate_pre_ptr + m * stride_om + n_offs, acc_g, mask=n_mask)
    tl.store(up_pre_ptr + m * stride_om + n_offs, acc_u, mask=n_mask)


@triton.jit
def _{cname}_bwd_dxnorm_kernel(
    dg_ptr,
    du_ptr,
    wg_ptr,
    sg_ptr,
    wu_ptr,
    su_ptr,
    dxn_ptr,
    M,
    H,
    N,
    stride_dm,
    stride_wgn,
    stride_sgn,
    stride_wun,
    stride_sun,
    stride_xm,
    GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Small-M / decode (M < 16) row-vectorized INT4 backward fallback."""
    m = tl.program_id(0)
    pid_h = tl.program_id(1)
    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    byte_offs = h_offs >> 1
    is_hi = h_offs & 1
    grp_offs = h_offs // GROUP_SIZE

    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for n_start in range(0, N, BLOCK_N):
        n_offs = n_start + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        mask_2d = n_mask[:, None] & h_mask[None, :]

        dg = tl.load(dg_ptr + m * stride_dm + n_offs, mask=n_mask, other=0.0).to(tl.float32)
        du = tl.load(du_ptr + m * stride_dm + n_offs, mask=n_mask, other=0.0).to(tl.float32)

        bg = tl.load(wg_ptr + n_offs[:, None] * stride_wgn + byte_offs[None, :], mask=mask_2d, other=0)
        nib_g = tl.where(is_hi[None, :] == 0, bg & 0xF, (bg >> 4) & 0xF).to(tl.int32)
        qg = tl.where(nib_g >= 8, nib_g - 16, nib_g).to(tl.float32)
        sg = tl.load(sg_ptr + n_offs[:, None] * stride_sgn + grp_offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)

        bu = tl.load(wu_ptr + n_offs[:, None] * stride_wun + byte_offs[None, :], mask=mask_2d, other=0)
        nib_u = tl.where(is_hi[None, :] == 0, bu & 0xF, (bu >> 4) & 0xF).to(tl.int32)
        qu = tl.where(nib_u >= 8, nib_u - 16, nib_u).to(tl.float32)
        su = tl.load(su_ptr + n_offs[:, None] * stride_sun + grp_offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)

        acc += tl.sum(dg[:, None] * (qg * sg) + du[:, None] * (qu * su), axis=0)

    tl.store(dxn_ptr + m * stride_xm + h_offs, acc, mask=h_mask)


class _{cname}_Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gamma, w_gate_q, s_gate, w_up_q, s_up, group_size, eps, block_m, block_n, block_k, dot_dtype):
        dot_dtype_code = _vane_resolve_dot_dtype_code(x.dtype, dot_dtype)
        x_c = x.contiguous().to(torch.float32)
        gamma_c = gamma.contiguous().to(torch.float32)
        wg_c = w_gate_q.contiguous()
        sg_c = s_gate.contiguous().to(torch.float32)
        wu_c = w_up_q.contiguous()
        su_c = s_up.contiguous().to(torch.float32)

        M, H = x_c.shape
        N = wg_c.shape[0]
        assert H % group_size == 0 and H % 2 == 0, f"H={{H}} must align to group_size={{group_size}}"

        out = torch.empty((M, N), device=x_c.device, dtype=torch.float32)
        inv_rms = torch.empty((M,), device=x_c.device, dtype=torch.float32)
        gate_pre = torch.empty((M, N), device=x_c.device, dtype=torch.float32)
        up_pre = torch.empty((M, N), device=x_c.device, dtype=torch.float32)

        bm, bn, bk = _vane_select_tiled_blocks(M, block_m, block_n, block_k)
        use_tiled = (M >= 16) and (bm >= 16) and (bn >= 16) and (bk >= 32)
        if use_tiled:
            x_norm = torch.empty((M, H), device=x_c.device, dtype=torch.float32)
            block_h_norm = min(1024, triton.next_power_of_2(max(1, H)))
            _{cname}_rmsnorm_fwd_kernel[(M,)](
                x_c, gamma_c, x_norm, inv_rms, H,
                x_c.stride(0), x_norm.stride(0),
                EPS=eps, BLOCK_H=block_h_norm,
            )
            grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
            _{cname}_tiled_fwd_kernel[grid](
                x_norm, wg_c, sg_c, wu_c, su_c,
                out, gate_pre, up_pre,
                M, H, N,
                x_norm.stride(0), x_norm.stride(1),
                wg_c.stride(0), wg_c.stride(1),
                sg_c.stride(0), sg_c.stride(1),
                wu_c.stride(0), wu_c.stride(1),
                su_c.stride(0), su_c.stride(1),
                out.stride(0), out.stride(1),
                GROUP_SIZE=group_size,
                BLOCK_M=bm,
                BLOCK_N=bn,
                BLOCK_K=bk,
                DOT_DTYPE_CODE=dot_dtype_code,
            )
        else:
            BLOCK_N = {decode_block_n}
            BLOCK_H = min(128, triton.next_power_of_2(H))
            grid = (M, triton.cdiv(N, BLOCK_N))
            _{cname}_fwd_kernel[grid](
                x_c, gamma_c, wg_c, sg_c, wu_c, su_c,
                out, inv_rms, gate_pre, up_pre,
                M, H, N,
                x_c.stride(0), wg_c.stride(0), sg_c.stride(0),
                wu_c.stride(0), su_c.stride(0), out.stride(0),
                GROUP_SIZE=group_size, EPS=eps, BLOCK_N=BLOCK_N, BLOCK_H=BLOCK_H,
            )
        ctx.save_for_backward(x_c, gamma_c, wg_c, sg_c, wu_c, su_c, inv_rms, gate_pre, up_pre)
        ctx.meta = (group_size, bm, bn, bk, dot_dtype_code)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x_c, gamma_c, wg_c, sg_c, wu_c, su_c, inv_rms, gate_pre, up_pre = ctx.saved_tensors
        group_size, bm, bn, bk, dot_dtype_code = ctx.meta
        go = grad_out.contiguous().to(torch.float32)
        M, H = x_c.shape
        N = wg_c.shape[0]

        sig = torch.sigmoid(gate_pre)
        d_u = (go * (gate_pre * sig)).contiguous()
        d_g = (go * up_pre * sig * (1.0 + gate_pre * (1.0 - sig))).contiguous()

        d_xnorm = torch.empty((M, H), device=x_c.device, dtype=torch.float32)
        use_tiled = (M >= 16) and (bm >= 16) and (bn >= 16) and (bk >= 32)
        if use_tiled:
            grid = (triton.cdiv(M, bm), triton.cdiv(H, bk))
            _{cname}_tiled_bwd_dxnorm_kernel[grid](
                d_g, d_u, wg_c, sg_c, wu_c, su_c, d_xnorm,
                M, H, N,
                d_g.stride(0), d_g.stride(1),
                wg_c.stride(0), wg_c.stride(1),
                sg_c.stride(0), sg_c.stride(1),
                wu_c.stride(0), wu_c.stride(1),
                su_c.stride(0), su_c.stride(1),
                d_xnorm.stride(0), d_xnorm.stride(1),
                GROUP_SIZE=group_size,
                BLOCK_M=bm,
                BLOCK_N=bn,
                BLOCK_K=bk,
                DOT_DTYPE_CODE=dot_dtype_code,
            )
        else:
            BLOCK_N = 32
            BLOCK_H = min(128, triton.next_power_of_2(H))
            grid = (M, triton.cdiv(H, BLOCK_H))
            _{cname}_bwd_dxnorm_kernel[grid](
                d_g, d_u, wg_c, sg_c, wu_c, su_c, d_xnorm,
                M, H, N,
                d_g.stride(0), wg_c.stride(0), sg_c.stride(0),
                wu_c.stride(0), su_c.stride(0), d_xnorm.stride(0),
                GROUP_SIZE=group_size, BLOCK_N=BLOCK_N, BLOCK_H=BLOCK_H,
            )

        # Exact RMSNorm backward wrt x and gamma
        inv_r = inv_rms[:, None]
        d_gamma = torch.sum(d_xnorm * (x_c * inv_r), dim=0)
        a = d_xnorm * gamma_c[None, :]
        dot_ax = torch.sum(a * x_c, dim=1, keepdim=True)
        d_x = inv_r * a - (inv_r * inv_r * inv_r / float(H)) * dot_ax * x_c
        return d_x, d_gamma, None, None, None, None, None, None, None, None, None, None


def {cname}(
    x: torch.Tensor,
    gamma: torch.Tensor,
    w_gate_q: torch.Tensor,
    s_gate: torch.Tensor,
    w_up_q: torch.Tensor,
    s_up: torch.Tensor,
    group_size: int = VANE_DEFAULT_GROUP_SIZE,
    eps: float = VANE_DEFAULT_EPS,
    block_m: int = 32,
    block_n: int = {default_block_n},
    block_k: int = 32,
    dot_dtype: str | None = None,
) -> torch.Tensor:
    return _{cname}_Fn.apply(
        x, gamma, w_gate_q, s_gate, w_up_q, s_up, group_size, eps, block_m, block_n, block_k, dot_dtype
    )
'''


def emit_general_triton(
    kern: KernelIR,
    sched: Optional[ScheduleIR] = None,
    vc: Optional[VerifyContractIR] = None,
) -> str:
    """Lower arbitrary `KernelIR` -> SSA IR + Reverse-Mode AD -> Triton + PyTorch autograd.Function."""
    ssa_fn = lower_kernel_to_ssa(kern, sched)
    bwd = build_reverse_mode_ad(ssa_fn)
    if ssa_fn.has_matmul_dot:
        return _emit_matmul_dot_triton(ssa_fn, bwd, vc)
    return _emit_row_or_1d_triton(ssa_fn, bwd, vc)


def emit_general_dual(
    kern: KernelIR,
    sched: Optional[ScheduleIR] = None,
    vc: Optional[VerifyContractIR] = None,
) -> tuple[str, str]:
    """Emit synchronized (cuda_source, triton_source) from one lowered SSA + AD graph."""
    cuda_src = emit_general_cuda(kern, sched=sched, vc=vc)
    triton_src = emit_general_triton(kern, sched=sched, vc=vc)
    return cuda_src, triton_src
