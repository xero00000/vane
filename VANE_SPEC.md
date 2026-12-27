# Vane (`.vane` / `vanec`) Language Specification v0.2

**License:** Apache-2.0 (100% Clean-Room Implementation)

---

## 1. Overview & Design Philosophy

In a turbine, a **vane** is the precision blade that guides high-velocity flow directly into the active rotor with zero turbulence. **Vane** (`.vane`) is a Halide-style, strongly-typed Domain-Specific Language for **Sparse MoE Model Topologies**, **Sub-Byte Quantized GPU Kernels**, **5-Tier Asynchronous Hardware Streaming Schedules**, and **Formal Safety & Numerical Contracts**.

Vane cleanly separates four orthogonal concerns in a single source file:

| Block | Role | Lowering Targets |
|---|---|---|
| `arch` | Declarative sparse neural architecture topology (hybrid GQA/MLA/KDA/SWA, MoE/LatentMoE, SharedExpert, LoopCore/mHC, KVBits/TurboKV, LoRA, PLE) | ESE C++ (`llm_build_context::build_<name>()`) |
| `kernel` | Low-level fused tensor, quantization, attention, and linear-recurrence kernel math with explicit codec types and tiles | **Zero-TIM Dual Emitter**: CUDA C++ / inline PTX (inference) **AND** Triton + PyTorch Autograd (training fwd + bwd) |
| `schedule` | First-class 5-tier async streaming lattice (`L0.REG < L0.SMEM < L1.VRAM < L2.PINNED_RAM < L3.NVME_DIRECT`), pinning, eviction policy, prefetch overlap, graph capture, backward mapping | ESE C++ runtime cache descriptors (`gpu_expert_cache`, `io_uring`, CUDA Graphs / Metal ICB / MUSA Graphs) + Triton trainer schedule |
| `verify` | Static safety, numerical error bound, alignment, and hardware memory budget contracts | Static compiler verifier + PTX/SASS 0-spill auditor + **Lean 4 / Lachesis** formal proof obligations |

---

## 2. Lexical Structure

- **Line comments:** `// ...` to end of line.
- **Block comments:** `/* ... */`.
- **Identifiers:** `[A-Za-z_][A-Za-z0-9_]*`
- **Integer literals:** `[0-9]+` (with optional `_` separators).
- **Float literals:** `[0-9]+\.[0-9]+([eE][+-]?[0-9]+)?` or `[0-9]+[eE][+-]?[0-9]+`.
- **Byte-size literals:** `<number>(B|KB|MB|GB|TB|KiB|MiB|GiB|TiB)` (e.g., `2KB`, `8GiB`, `2048B`, `512MiB`).
- **String literals:** `"..."` with standard escapes.
- **Keywords:**
  `arch`, `kernel`, `schedule`, `verify`, `codec`, `for`, `layer`, `in`, `tile`, `step`,
  `shared`, `let`, `return`, `if`, `else`, `true`, `false`, `pin`, `stream`, `prefetch`,
  `overlap`, `graph`, `backward`, `tier_budget`, `cpu_split`, `sync`, `reduce`, `scan`
- **Operators & Punctuation:**
  `->`, `<=`, `>=`, `==`, `!=`, `&&`, `||`, `..`, `+=`, `-=`, `*=`,
  `<`, `>`, `+`, `-`, `*`, `/`, `%`, `=`, `?`, `:`, `|`, `.`, `,`, `;`, `(`, `)`, `{`, `}`, `[`, `]`

---

## 3. Formal EBNF Grammar

```ebnf
program         ::= top_decl* EOF

top_decl        ::= arch_decl
                  | kernel_decl
                  | schedule_decl
                  | verify_decl

(* ---------- Generic Parameters ---------- *)
param_list      ::= '<' param_binding (',' param_binding)* ','? '>'
param_binding   ::= IDENT ('=' expr)?

(* ---------- Types & Shapes ---------- *)
dtype           ::= 'f32' | 'bf16' | 'f16' | 'i32' | 'u8' | 'u32'
                  | 'int4' | 'iq4_xs' | 'iq3_s' | 'turbo3_tcq'
                  | 'kvbits_int4' | 'cptc3_s4' | 'prq_lcg'
                  | IDENT
shape_spec      ::= '[' expr (',' expr)* ']'
type_spec       ::= dtype shape_spec?

(* ---------- 1. Architecture Block ---------- *)
arch_decl       ::= 'arch' IDENT param_list? '{' arch_stmt* '}'

arch_stmt       ::= 'layer' IDENT 'in' expr '..' expr '{' arch_body_stmt* '}'
                  | arch_body_stmt

arch_body_stmt  ::= 'let' IDENT '=' expr ';'?
                  | IDENT ('=' | '+=') expr ';'?
                  | call_expr ';'?

(* ---------- 2. Kernel Block ---------- *)
kernel_decl     ::= 'kernel' IDENT param_list? '(' kernel_arg_list? ')'
                    ('->' type_spec)? '{' kernel_stmt* '}'

kernel_arg_list ::= kernel_arg (',' kernel_arg)* ','?
kernel_arg      ::= IDENT ':' type_spec

kernel_stmt     ::= 'shared' IDENT ':' type_spec ';'?
                  | 'tile' IDENT 'in' expr '..' expr ('step' expr)? '{' kernel_stmt* '}'
                  | 'if' expr '{' kernel_stmt* '}' ('else' '{' kernel_stmt* '}')?
                  | 'let' IDENT (':' type_spec)? '=' expr ';'?
                  | 'sync' '(' ')' ';'?
                  | 'return' expr ';'?
                  | 'backward' '{' kv_stmt* '}'
                  | lvalue ('=' | '+=' | '-=' | '*=') expr ';'?
                  | expr ';'?

lvalue          ::= IDENT ( '[' expr (',' expr)* ']' | '.' IDENT )*
kv_stmt         ::= IDENT '=' expr ';'?

(* ---------- 3. Schedule Block ---------- *)
schedule_decl   ::= 'schedule' IDENT 'for' IDENT '{' sched_stmt* '}'

tier_ref        ::= tier_atom ('(' arg_list? ')')?
tier_atom       ::= ('L0' | 'L1' | 'L2' | 'L3') '.' IDENT

sched_stmt      ::= 'pin' '(' arg_list ')' '->' tier_ref ';'?
                  | 'stream' '(' arg_list ')' '->' tier_chain ';'?
                  | 'prefetch' '(' arg_list ')' ('overlap' expr)? ';'?
                  | 'graph' '(' arg_list ')' '->' expr ';'?
                  | 'backward' '(' arg_list ')' '->' expr ';'?
                  | 'tier_budget' '(' arg_list ')' ';'?
                  | 'cpu_split' '(' expr ')' '->' tier_ref ';'?

tier_chain      ::= tier_ref ( ('->' | '<') tier_ref )*

(* ---------- 4. Verify Block ---------- *)
verify_decl     ::= 'verify' IDENT 'for' IDENT '{' verify_stmt* '}'

verify_stmt     ::= 'no_data_race' ';'?
                  | 'bounds_safe' ';'?
                  | 'barrier_uniform' ';'?
                  | 'zero_register_spill' ';'?
                  | IDENT ('(' arg_list? ')')? (comp_op expr)? ';'?

comp_op         ::= '<=' | '>=' | '==' | '!=' | '<' | '>'

(* ---------- Expressions ---------- *)
expr            ::= ternary_expr
ternary_expr    ::= or_expr ('?' expr ':' expr)?
or_expr         ::= and_expr (('||' | '|') and_expr)*
and_expr        ::= eq_expr ('&&' eq_expr)*
eq_expr         ::= rel_expr (('==' | '!=') rel_expr)*
rel_expr        ::= add_expr (('<' | '>' | '<=' | '>=') add_expr)*
add_expr        ::= mul_expr (('+' | '-') mul_expr)*
mul_expr        ::= unary_expr (('*' | '/' | '%') unary_expr)*
unary_expr      ::= ('-' | '!') unary_expr | postfix_expr
postfix_expr    ::= primary ( '(' arg_list? ')'
                            | '[' expr (',' expr)* ']'
                            | '.' IDENT )*
primary         ::= INT | FLOAT | BYTES | STRING | 'true' | 'false'
                  | IDENT | '(' expr ')' | '[' (expr (',' expr)* ','?)? ']'
arg_list        ::= arg (',' arg)* ','?
arg             ::= (IDENT ('=' | '<=' | '>=' | '==' | '<' | '>'))? expr
```

---

## 4. Type System & Sub-Byte Codec Registry

Vane treats sub-byte block quantization and trellis codecs as first-class types with statically known effective bits-per-value and mandatory block/group alignment constraints:

| Type / Codec | Category | Effective Bits/Val | Group Align | Semantics |
|---|---|---:|---:|---|
| `f32` | Scalar IEEE | 32.0 | 1 | IEEE-754 single precision (canonical accumulator) |
| `bf16` | Scalar Brain Float | 16.0 | 1 | 1-8-7 bfloat16 |
| `f16` | Scalar IEEE Half | 16.0 | 1 | 1-5-10 half precision |
| `i32` / `u32` | Scalar Integer | 32.0 | 1 | 32-bit signed / unsigned integer |
| `u8` | Byte | 8.0 | 1 | Raw packed byte storage |
| `int4` | Group Quant | 4.5* | 32 | Signed 4-bit symmetric `[-8, 7]` packed 2/byte + per-group scale |
| `iq4_xs` | Superblock Quant | 4.25 | 256 | 256-elem non-linear 4-bit superblock (GGUF `IQ4_XS`) |
| `iq3_s` | Superblock Quant | 3.44 | 256 | 256-elem 3-bit grid superblock (GGUF `IQ3_S`) |
| `turbo3_tcq` | KV Trellis Quant | 3.25 | 128 | 128-elem 52-byte TurboKV 3-bit TCQ block (`GGML_TURBO_KV_FORMAT_TURBO3_TCQ`) |
| `kvbits_int4` | Cross-Layer KV Codec | 4.0 | 64 | Shared cross-layer 2 KB/token `int4` code (`r=4096` default, `arXiv:2612.40502`) |
| `cptc3_s4` | Computed Trellis | 3.0 | 256 | Register-only 64B LUT computed permutation trellis (`arXiv:2611.22019`) |
| `prq_lcg` | Implicit Codebook | 2.0 | 16 | Register-only 32-bit LCG `IMAD` implicit codebook (`arXiv:2612.11878`) |

*(Note: `int4` effective bits/val accounts for 4 bits payload + FP16/FP32 group scale amortized over `group_size`.)*

---

## 5. 5-Tier Asynchronous Streaming Lattice

Every `schedule` block operates over a strictly ordered 5-tier physical memory hierarchy:

```
  Rank 0          Rank 1          Rank 2          Rank 3              Rank 4
  L0.REG    <     L0.SMEM   <     L1.VRAM   <     L2.PINNED_RAM   <   L3.NVME_DIRECT
  (~20 TB/s)      (~12 TB/s)      (~0.5-3 TB/s)   (~32-64 GB/s)       (~5-14 GB/s)
```

### Static Verification Rules for Tiers
1. **Directional Streaming (`->`):** Streaming load chains MUST flow strictly from higher rank (slower, larger storage) to lower rank (faster, closer to compute):
   - Valid: `L3.NVME_DIRECT -> L2.PINNED_RAM -> L1.VRAM` or `L2.PINNED_RAM -> L1.VRAM -> L0.SMEM`
   - Invalid (compile error): `L1.VRAM -> L3.NVME_DIRECT` or `L0.SMEM -> L2.PINNED_RAM`
2. **Lattice Ordering (`<`):** Cache hierarchy declarations MUST be strictly ascending in rank:
   - Valid: `L1.VRAM_CACHE(slru) < L2.PINNED_RAM < L3.NVME_DIRECT`
   - Invalid (compile error): `L3.NVME_DIRECT < L1.VRAM`
3. **Analytical Memory Budget Verification:**
   - Computes exact static weight bytes for pinned layers (`attention`, `router`, `norm`, `lora`, `shared_expert`, `ple`, `embeddings`, `lm_head`), active expert cache footprint, and KV cache bytes per token (`kvbits_int4`, `turbo3_tcq`, `mla`, `gqa`, `kda` $O(1)$ recurrent state).
   - Verifies against `tier_budget(...)` and `verify` block limits (`vram_budget <= ...`, `ram_budget <= ...`, `kv_bytes_per_token <= ...`).

---

## 6. Zero-TIM Dual Lowering Contract

A `.vane` `kernel` compiles to **two synchronized artifacts** from one IR:
1. **Inference Artifact (`--target cuda`):** Zero-Python CUDA C++ + inline PTX (`sm_75` / `sm_86` / `sm_89` / `sm_90`) suitable for direct integration into `ESE` (`ggml-cuda`).
2. **Training Artifact (`--target triton`):** Fused Triton kernel + `torch.autograd.Function` providing **both forward and exact backward passes** for `ese-moe-trainer` (QLoRA / full fine-tuning / RLVR).

Both backends enforce the **same reduction precision (`fp32`)**, **same quantization unpack formula**, and **same numerical epsilon**, guaranteeing zero Training-Inference Mismatch (TIM).

---

## 7. Formal Verification (`--verify-lean` & PTX Audit)

When a `verify` block accompanies a `kernel`, `vanec --verify-lean` emits a Lean 4 verification module targeting Apache-2.0 `builtin-pb/Lachesis` PTX formal semantics with concrete theorem obligations:
1. `bounds_safe`: Every global and shared memory address stays within allocated tensor bounds across all `(blockIdx, threadIdx)` in the launch grid.
2. `no_data_race`: Disjoint output writes across threads and strict barrier separation between shared-memory write and read phases.
3. `barrier_uniform`: Every `bar.sync` lies in uniform control flow reached by 100% of active threads in the CTA.
4. `zero_register_spill`: Verified both statically and against real `nvcc --ptx` assembly (`.local` stack allocation = `0` bytes).
5. `fp_error <= eps`: Explicit Higham $\gamma_n$ rounding-error obligation parameterized by kernel reduction length and accumulation dtype.
