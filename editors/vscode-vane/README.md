# Vane (`.vane`) Language Support for Visual Studio Code

Syntax highlighting and editor configuration for the **Vane** (`.vane` / `vanec`) Halide-style sparse streaming and multi-target GPU kernel DSL.

## Features

- Full TextMate grammar (`source.vane`) for `.vane` files:
  - Top-level & control keywords (`arch`, `kernel`, `schedule`, `verify`, `layer`, `tile`, `shared`, `let`, `in`, `step`, `if`, `else`, `return`, `sync`, `backward`)
  - Scheduling directives (`pin`, `stream`, `prefetch`, `overlap`, `graph`, `tier_budget`, `cpu_split`)
  - 5-tier memory lattice symbols (`L0.REG`, `L0.SMEM`, `L1.VRAM`, `L2.PINNED_RAM`, `L3.NVME_DIRECT`)
  - First-class codecs & scalar types (`iq4_xs`, `iq3_s`, `kvbits_int4`, `turbo3_tcq`, `cptc3_s4`, `prq_lcg`, `int4`, `f32`, `bf16`, `f16`, `i32`, `u32`, `u8`)
  - Built-in tensor & architecture ops (`rmsnorm`, `layernorm`, `softmax`, `silu`, `gelu`, `swiglu`, `geglu`, `dequant`, `dot`, `cyclic_slice`, `rope_mean_dot`, `gqa`, `mla`, `kda_recurrent`, `moe_ffn`, `loop_core`, `lm_head`)
  - Byte-unit literals (`8GiB`, `2KB`, `5120B`), scientific-notation floats (`1e-6`), and `//` / `/* ... */` comments
- Bracket matching, auto-closing pairs, and comment toggling (`language-configuration.json`)

## Local Installation

Symlink or copy this directory into your VS Code extensions folder:

```bash
ln -s "$(pwd)/editors/vscode-vane" ~/.vscode/extensions/vane-lang-0.2.0
```

Reload VS Code (`Developer: Reload Window`) and open any `.vane` file.

## License

Apache-2.0
