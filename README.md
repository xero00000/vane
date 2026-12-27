# Vane (`.vane` / `vanec`)

**ESE's Native Halide-Style Sparse Streaming, Multi-Target GPU Kernel & Formal Verification Compiler**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

In a turbine, a **vane** guides high-velocity flow directly into the active rotor with zero turbulence. **Vane** separates **sparse model/kernel math** from **5-tier hardware streaming schedules** (`L0.REG < L0.SMEM < L1.VRAM < L2.PINNED_RAM < L3.NVME_DIRECT`) and **formal verification contracts**, compiling a single `.vane` source into:

1. **ESE C++ Graph Builders & Live CMake Integration (`--target ese-cpp`, `vanec build`)** — emits compilable `llm_build_context::build_<name>()` C++ code plus drop-in `.cmake` fragments that compile and link directly against ESE's `libllama.so` and `libggml.so` (`gpu_expert_cache`, `LatentMoE`, `MLA`, `PLE`, `KVBits`, `delta_net`, `mhc_loop`).
2. **General AST → SSA / Halide-Tile → Reverse-Mode AD → Zero-TIM Dual GPU Kernels (`--target cuda`, `--target triton`, `--target dual`)** — compiles both flagship specialized kernels (`rmsnorm_swiglu_int4`, `kvbits_cyclic_attn`, `kda_gated_delta`) and **arbitrary user-written `.vane` kernels** into matched 0-spill CUDA C++ / PTX (inference path) **and** Triton + PyTorch `autograd.Function` with automatic symbolic reverse-mode backward passes (training path).
3. **Multi-Vendor Hardware Backends (`--target musa`, `--target metal`, `--target cpu-avx`, `--target all`)** — emits Moore Threads **MUSA** (`.mu` + `musaGraph_t`), Apple Silicon **Metal** (`.metal` + `simd_sum` + ICB metadata), and compilable x86_64 **AVX2/FMA** C++17 with portable scalar fallback.
4. **Live Lean 4 + `builtin-pb/Lachesis` Formal Proofs (`--verify-lean`, `--lake-workspace`)** — audits `nvcc --ptx` for 0 register spills and warp-uniform barriers, emits Lean 4 theorems with exact integer-scaled rational Higham FP32 bounds (zero `sorry`, zero `native_decide`), and machine-checks them live via `lean -DwarningAsError=true` and `lake build`.
5. **One-Command Parity & Compiler-Verified Corpus (`vanec parity`, `python3 -m vane.corpus`)** — runs live CUDA vs. Triton vs. CPU-AVX forward/backward parity + timing benchmarks, and generates 100%-compiler-verified SFT/RLVR `.vane` training datasets.

---

## Quick Start

```bash
# Install editable CLI entry point (`vanec`)
pip install -e .

# 1. Static type, shape, quant-alignment, 5-tier ordering, and VRAM budget check
./vanec check examples/arch/qwen4_exp.vane
./vanec check examples/arch/hy_v4_flash.vane
./vanec check examples/arch/kvbits_native_moe.vane
./vanec check examples/kernels/geglu_rmsnorm_residual.vane

# 2. Emit ESE C++ graph builder OR compile & link directly against a local ESE build
./vanec compile examples/arch/hy_v4_flash.vane --target ese-cpp -o out/build_hy_v4_flash.cpp
./vanec build examples/arch/hy_v4_flash.vane --ese-root /path/to/expert-streaming-engine --run -o out/

# 3. Compile any kernel to ALL targets (CUDA + Triton + MUSA + Metal + CPU-AVX) + live Lean 4 / Lake proofs
./vanec compile examples/kernels/rmsnorm_swiglu_int4.vane --target all --verify-lean --lake-workspace -o out/
./vanec compile examples/kernels/geglu_rmsnorm_residual.vane --target dual --verify-lean -o out/

# 4. Run live GPU/CPU forward + backward numerical parity & latency benchmark
./vanec parity examples/kernels/rmsnorm_swiglu_int4.vane --cpu-avx
./vanec parity examples/kernels/geglu_rmsnorm_residual.vane

# 5. Generate an execution-verified `.vane` training corpus (arch, kernel, schedule, compiler-repair)
python3 -m vane.corpus --count 2500 --output vane_verified_corpus.jsonl --nvcc-sample 96 --lean-sample 48

# 6. Run the full verification suite
python3 -m pytest -s
# With live ESE libllama.so / libggml.so compile + link + execute checks:
ESE_ROOT=/path/to/expert-streaming-engine python3 -m pytest -s
```

---

## Example: Single `.vane` Spec for Architecture + 5-Tier Schedule + Contract

```vane
arch KVBitsNativeMoE<H=2048, L=24, E=64, K=4, INTER=1024, Q=iq4_xs, V=65536> {
  streams = 2
  kv_cache = kvbits_int4(budget=2KB, r=4096, g=256, b=1280)
  lora(rank=32)

  layer l in 0..L {
    x = rmsnorm(x, eps=1e-6)
    x += (l % 4 == 3)
      ? gqa(x, heads=16, kv_heads=4, head_dim=128, kv=kvbits_int4(budget=2KB))
      : kda_recurrent(x, heads=16, head_dim=128, quant=cptc3_s4)
    x += moe_ffn(rmsnorm(x), experts=E, topk=K, inter=INTER, quant=Q, shared_expert=1) + lora(rank=32)
  }

  loop_core(start=16, end=20, max_loops=2, gate=auto, bridge=mhc)
  output = lm_head(rmsnorm(x), vocab=V)
}

schedule ConsumerWorkstation for KVBitsNativeMoE {
  tier_budget(L1.VRAM <= 8GiB, L2.PINNED_RAM <= 32GiB, L3.NVME_DIRECT <= 64GiB)
  pin(attention, router, norm, lora, kv_cache, shared_expert) -> L1.VRAM
  stream(moe_ffn.experts, policy=slru) -> L3.NVME_DIRECT -> L2.PINNED_RAM -> L1.VRAM
  prefetch(layer + 1, overlap=compute, io=io_uring_odirect)
  graph(decode) -> cuda_graph | metal_icb | musa_graph
  backward(lora, router) -> triton_fused(fp32_master, muon)
}

verify KVBitsNativeMoEContract for KVBitsNativeMoE {
  vram_budget <= 8GiB
  ram_budget <= 32GiB
  kv_bytes_per_token <= 2048B
  quant_align(group_size=256)
}
```

---

## Project Layout

- [`VANE_SPEC.md`](VANE_SPEC.md) — Formal EBNF grammar, codec registry, 5-tier lattice, and verification semantics.
- [`vane/`](vane/) — Zero-dependency compiler package:
  - Core frontend & IR: `lexer.py`, `parser.py`, `ast_nodes.py`, `types.py`, `ir.py`, `ssa.py` (Halide tile IR + reverse-mode AD), `verify.py`, `ptx_audit.py`, `parity.py`, `corpus.py`, `cli.py`.
  - Backends (`vane/backends/`): `ese_cpp.py`, `ese_builder.py` (CMake + live ESE linking), `zero_tim.py`, `general_codegen.py`, `multi_target.py` (MUSA / Metal / CPU-AVX), `lachesis_lean.py`, `lean_runner.py` (live Lean 4 / Lake checker).
- [`examples/`](examples/) — Flagship `.vane` architectures (`examples/arch/`), specialized + custom general kernels (`examples/kernels/`), and a 60-record 100%-verified SFT/RLVR corpus sample (`examples/corpus/`).
- [`editors/vscode-vane/`](editors/vscode-vane/) — VS Code TextMate syntax highlighting extension for `.vane`.
- [`.github/workflows/ci.yml`](.github/workflows/ci.yml) — GitHub Actions CI running compiler/CPU-AVX/CMake tests plus live Lean 4 proof verification.
- [`tests/`](tests/) — End-to-end test suite covering parser/IR, static verifier, live ESE `libllama.so`/`libggml.so` linking, live GPU CUDA+Triton forward/backward parity, live AVX2/FMA CPU parity, live Lean 4 + `lake build` proofs, CLI parity/build, and verified corpus generation.

## License

100% clean-room **Apache-2.0**. See [`LICENSE`](LICENSE).
