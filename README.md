# Vane (`.vane` / `vanec`)

**ESE's Native Halide-Style Sparse Streaming & GPU Kernel Domain-Specific Language**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

In a turbine, a **vane** guides high-velocity flow directly into the active rotor with zero turbulence. **Vane** separates **sparse model/kernel math** from **5-tier hardware streaming schedules** (`L0.REG < L0.SMEM < L1.VRAM < L2.PINNED_RAM < L3.NVME_DIRECT`) and **formal verification contracts**, compiling a single `.vane` source into:

1. **ESE C++ Graph Builders (`--target ese-cpp`)** — clean, compilable `llm_build_context::build_<name>()` code using real ESE / `ggml` primitives (`llm_build_norm`, `llm_build_lora_mm`, `llm_build_moe_ffn`, `llm_build_std_moe_ffn`, `llm_lora_touches_any`, `delta_net`, `mhc_loop`, `gpu_expert_cache`, `LatentMoE`, `MLA`, `PLE`, `KVBits`).
2. **Zero-TIM Dual GPU Kernels (`--target cuda`, `--target triton`, `--target dual`)** — compiles `.vane` kernels into **both** runnable CUDA C++ / inline PTX (inference path) **and** numerically matched Triton + PyTorch autograd forward & backward passes (training path), eliminating RL/QLoRA Training-Inference Mismatch (TIM).
3. **Formal Verification (`--verify-lean`)** — emits Lean 4 formal proof obligations targeting Apache-2.0 `builtin-pb/Lachesis` PTX formal semantics plus runs an immediate static PTX/IR safety & 0-spill auditor.

---

## Quick Start

```bash
# 1. Static type, shape, quant-alignment, tier-ordering, and VRAM budget check
./vanec check examples/arch/qwen4_exp.vane
./vanec check examples/arch/hy_v4_flash.vane
./vanec check examples/arch/kvbits_native_moe.vane

# 2. Emit ESE C++ graph builder + streaming schedule descriptor
./vanec compile examples/arch/qwen4_exp.vane --target ese-cpp -o out/build_qwen4_exp.cpp

# 3. Zero-TIM Dual Emission: CUDA C++/PTX + Triton/PyTorch Autograd + Lean 4 Lachesis proofs
./vanec compile examples/kernels/rmsnorm_swiglu_int4.vane --target dual --verify-lean -o out/
./vanec compile examples/kernels/kvbits_cyclic_attn.vane --target dual --verify-lean -o out/
./vanec compile examples/kernels/kda_gated_delta.vane --target dual --verify-lean -o out/

# 4. Run full verification suite (lexer/parser, verifier, g++ ESE syntax check, live GPU parity, Lachesis/PTX audit)
python3 -m pytest -s
# Optional: validate emitted ESE C++ against a local ESE checkout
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
- [`vane/`](vane/) — Zero-dependency compiler package (`lexer.py`, `parser.py`, `ast_nodes.py`, `types.py`, `ir.py`, `verify.py`, `ptx_audit.py`, `cli.py`, and `backends/`).
- [`examples/arch/`](examples/arch/) — Flagship `.vane` architectures (`qwen4_exp.vane`, `hy_v4_flash.vane`, `kvbits_native_moe.vane`).
- [`examples/kernels/`](examples/kernels/) — Flagship `.vane` kernels (`rmsnorm_swiglu_int4.vane`, `kvbits_cyclic_attn.vane`, `kda_gated_delta.vane`).
- [`tests/`](tests/) — End-to-end test suite including real `g++ -fsyntax-only` against ESE headers, live RTX 3060 Ti CUDA + Triton forward/backward numerical parity, and `nvcc --ptx` 0-spill & Lachesis Lean 4 verification.

## License

100% clean-room **Apache-2.0**. See [`LICENSE`](LICENSE).
