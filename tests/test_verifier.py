# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for Vane static verifier (symbols, shapes, quant alignment, 5-tier lattice, budgets)."""

from pathlib import Path
import pytest

from vane.ir import lower_to_ir
from vane.parser import parse_file, parse_source
from vane.verify import verify_module

ROOT = Path(__file__).resolve().parent.parent
ALL_EXAMPLES = sorted(list((ROOT / "examples" / "arch").glob("*.vane")) + list((ROOT / "examples" / "kernels").glob("*.vane")))


@pytest.mark.parametrize("vane_path", ALL_EXAMPLES, ids=lambda p: p.name)
def test_all_flagship_examples_verify_cleanly(vane_path: Path):
    mod = lower_to_ir(parse_file(vane_path))
    rep = verify_module(mod)
    assert rep.ok, f"{vane_path.name} failed verification:\n" + "\n".join(str(e) for e in rep.errors)
    if mod.archs:
        for name, est in rep.memory_estimates.items():
            print(f"\n  [VERIFY] {est.summary()}")
            assert est.kv_bytes_per_token > 0


def test_catches_undefined_symbol():
    src = """
arch BadSym<H=2048, L=8, E=16, K=2, INTER=1024, Q=iq4_xs> {
  layer l in 0..L {
    x = rmsnorm(unknown_tensor)
  }
}
"""
    rep = verify_module(lower_to_ir(parse_source(src)))
    assert not rep.ok
    assert any(d.code == "UNDEFINED_SYMBOL" and "unknown_tensor" in d.message for d in rep.errors)


def test_catches_shape_mismatch_in_arch_and_kernel():
    bad_arch = """
arch BadMoE<H=2048, L=8, E=8, K=16, INTER=1024, Q=iq4_xs> {
  layer l in 0..L {
    x += gqa(x, heads=16, kv_heads=5, head_dim=128)
    x += moe_ffn(rmsnorm(x), experts=E, topk=K, inter=INTER, quant=Q)
  }
}
"""
    rep = verify_module(lower_to_ir(parse_source(bad_arch)))
    assert not rep.ok
    codes = [d.code for d in rep.errors]
    assert codes.count("SHAPE_MISMATCH") >= 2

    bad_kernel = """
kernel rmsnorm_swiglu_int4<H=256, N=128, G=32>(
  x: f32[M, 256],
  gamma: f32[128],
  w_gate_q: int4[N, 128],
  s_gate: f32[N, 8],
  w_up_q: int4[N, 64],
  s_up: f32[N, 8]
) -> f32[M, N] {
  let y = swiglu(x, x)
  return y
}
"""
    rep_k = verify_module(lower_to_ir(parse_source(bad_kernel)))
    assert not rep_k.ok
    assert any(d.code == "SHAPE_MISMATCH" for d in rep_k.errors)


def test_catches_misaligned_quant_group():
    src = """
kernel rmsnorm_swiglu_int4<H=300, N=128, G=32>(
  x: f32[M, H],
  gamma: f32[H],
  w_gate_q: int4[N, 150],
  s_gate: f32[N, 10],
  w_up_q: int4[N, 150],
  s_up: f32[N, 10]
) -> f32[M, N] {
  let y = dequant(w_gate_q, s_gate, group=G, codec=int4)
  return y
}
"""
    rep = verify_module(lower_to_ir(parse_source(src)))
    assert not rep.ok
    assert any(d.code == "QUANT_ALIGN_ERROR" for d in rep.errors)


def test_catches_tier_order_violation():
    src_arrow = """
arch Toy<H=1024, L=4, E=16, K=2, INTER=1024, Q=iq4_xs> {
  layer l in 0..L {
    x += moe_ffn(rmsnorm(x), experts=E, topk=K, inter=INTER, quant=Q)
  }
}
schedule BrokenFlow for Toy {
  stream(moe_ffn.experts, policy=slru) -> L1.VRAM -> L3.NVME_DIRECT
}
"""
    rep1 = verify_module(lower_to_ir(parse_source(src_arrow)))
    assert not rep1.ok
    assert any(d.code == "TIER_ORDER_VIOLATION" for d in rep1.errors)

    src_lattice = """
arch Toy<H=1024, L=4, E=16, K=2, INTER=1024, Q=iq4_xs> {
  layer l in 0..L {
    x += moe_ffn(rmsnorm(x), experts=E, topk=K, inter=INTER, quant=Q)
  }
}
schedule BrokenLattice for Toy {
  stream(moe_ffn.experts, policy=slru) -> L3.NVME_DIRECT < L1.VRAM
}
"""
    rep2 = verify_module(lower_to_ir(parse_source(src_lattice)))
    assert not rep2.ok
    assert any(d.code == "TIER_ORDER_VIOLATION" for d in rep2.errors)


def test_catches_vram_budget_overflow_and_kv_overflow():
    src = """
arch BigMoE<H=4096, L=32, E=128, K=8, INTER=1024, Q=iq4_xs, V=128000> {
  kv_cache = kvbits_int4(budget=2KB, r=4096, g=256, b=1280)
  layer l in 0..L {
    x += gqa(x, heads=32, kv_heads=8, head_dim=128, kv=kvbits_int4(budget=2KB))
    x += moe_ffn(rmsnorm(x), experts=E, topk=K, inter=INTER, quant=Q)
  }
}
schedule TightRig for BigMoE {
  tier_budget(L1.VRAM <= 256MiB)
  pin(attention, router, norm) -> L1.VRAM
  stream(moe_ffn.experts, policy=slru) -> L3.NVME_DIRECT -> L2.PINNED_RAM -> L1.VRAM
}
verify TightContract for BigMoE {
  vram_budget <= 256MiB
  kv_bytes_per_token <= 512B
}
"""
    rep = verify_module(lower_to_ir(parse_source(src)))
    assert not rep.ok
    codes = {d.code for d in rep.errors}
    assert "VRAM_BUDGET_EXCEEDED" in codes
    assert "KV_BUDGET_EXCEEDED" in codes


def test_catches_non_uniform_barrier():
    src = """
kernel bad_barrier<H=128>(x: f32[H]) -> f32[H] {
  if H > 64 {
    sync()
  }
  return x
}
verify BadBarContract for bad_barrier {
  barrier_uniform
}
"""
    rep = verify_module(lower_to_ir(parse_source(src)))
    assert not rep.ok
    assert any(d.code == "BARRIER_NON_UNIFORM" for d in rep.errors)
