# Copyright 2026 Vane / Expert Streaming Engine (ESE) Contributors
# SPDX-License-Identifier: Apache-2.0
"""First-class scalar/codec type system and 5-tier async streaming memory lattice."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class CodecSpec:
    name: str
    bits_per_val: float
    group_align: int
    is_quant: bool
    is_kv_codec: bool
    ggml_type: str
    cuda_type: str
    triton_dtype: str
    description: str

    @property
    def bytes_per_val(self) -> float:
        return self.bits_per_val / 8.0


CODEC_REGISTRY: Dict[str, CodecSpec] = {
    "f32": CodecSpec(
        name="f32",
        bits_per_val=32.0,
        group_align=1,
        is_quant=False,
        is_kv_codec=False,
        ggml_type="GGML_TYPE_F32",
        cuda_type="float",
        triton_dtype="tl.float32",
        description="IEEE-754 single precision float",
    ),
    "bf16": CodecSpec(
        name="bf16",
        bits_per_val=16.0,
        group_align=1,
        is_quant=False,
        is_kv_codec=False,
        ggml_type="GGML_TYPE_BF16",
        cuda_type="__nv_bfloat16",
        triton_dtype="tl.bfloat16",
        description="Brain floating point 16-bit",
    ),
    "f16": CodecSpec(
        name="f16",
        bits_per_val=16.0,
        group_align=1,
        is_quant=False,
        is_kv_codec=False,
        ggml_type="GGML_TYPE_F16",
        cuda_type="__half",
        triton_dtype="tl.float16",
        description="IEEE-754 half precision float",
    ),
    "i32": CodecSpec(
        name="i32",
        bits_per_val=32.0,
        group_align=1,
        is_quant=False,
        is_kv_codec=False,
        ggml_type="GGML_TYPE_I32",
        cuda_type="int32_t",
        triton_dtype="tl.int32",
        description="Signed 32-bit integer",
    ),
    "u32": CodecSpec(
        name="u32",
        bits_per_val=32.0,
        group_align=1,
        is_quant=False,
        is_kv_codec=False,
        ggml_type="GGML_TYPE_I32",
        cuda_type="uint32_t",
        triton_dtype="tl.uint32",
        description="Unsigned 32-bit integer",
    ),
    "u8": CodecSpec(
        name="u8",
        bits_per_val=8.0,
        group_align=1,
        is_quant=False,
        is_kv_codec=False,
        ggml_type="GGML_TYPE_I8",
        cuda_type="uint8_t",
        triton_dtype="tl.uint8",
        description="Unsigned 8-bit packed storage byte",
    ),
    "int4": CodecSpec(
        name="int4",
        bits_per_val=4.5,
        group_align=32,
        is_quant=True,
        is_kv_codec=False,
        ggml_type="GGML_TYPE_Q4_0",
        cuda_type="uint8_t",
        triton_dtype="tl.uint8",
        description="Symmetric group-wise signed INT4 (packed 2/byte + scale)",
    ),
    "iq4_xs": CodecSpec(
        name="iq4_xs",
        bits_per_val=4.25,
        group_align=256,
        is_quant=True,
        is_kv_codec=False,
        ggml_type="GGML_TYPE_IQ4_XS",
        cuda_type="uint8_t",
        triton_dtype="tl.uint8",
        description="256-elem non-linear 4-bit superblock quant (GGUF IQ4_XS)",
    ),
    "iq3_s": CodecSpec(
        name="iq3_s",
        bits_per_val=3.44,
        group_align=256,
        is_quant=True,
        is_kv_codec=False,
        ggml_type="GGML_TYPE_IQ3_S",
        cuda_type="uint8_t",
        triton_dtype="tl.uint8",
        description="256-elem 3-bit grid superblock quant (GGUF IQ3_S)",
    ),
    "turbo3_tcq": CodecSpec(
        name="turbo3_tcq",
        bits_per_val=3.25,
        group_align=128,
        is_quant=True,
        is_kv_codec=True,
        ggml_type="GGML_TURBO_KV_FORMAT_TURBO3_TCQ",
        cuda_type="uint8_t",
        triton_dtype="tl.uint8",
        description="TurboKV 3-bit trellis-coded KV cache (52B per 128 elems)",
    ),
    "kvbits_int4": CodecSpec(
        name="kvbits_int4",
        bits_per_val=4.0,
        group_align=64,
        is_quant=True,
        is_kv_codec=True,
        ggml_type="GGML_TYPE_Q4_0",
        cuda_type="uint8_t",
        triton_dtype="tl.uint8",
        description="Clean-room 2KB/token cross-layer shared INT4 KVBits codec (arXiv:2612.40502)",
    ),
    "cptc3_s4": CodecSpec(
        name="cptc3_s4",
        bits_per_val=3.0,
        group_align=256,
        is_quant=True,
        is_kv_codec=False,
        ggml_type="GGML_TYPE_IQ3_S",
        cuda_type="uint8_t",
        triton_dtype="tl.uint8",
        description="Computed Permutation Trellis Coding 3-bit -> INT4 register LUT (arXiv:2611.22019)",
    ),
    "prq_lcg": CodecSpec(
        name="prq_lcg",
        bits_per_val=2.0,
        group_align=16,
        is_quant=True,
        is_kv_codec=False,
        ggml_type="GGML_TYPE_IQ2_XXS",
        cuda_type="uint32_t",
        triton_dtype="tl.uint32",
        description="Pseudo-Random Implicit Codebook LCG IMAD decoder (arXiv:2612.11878)",
    ),
}


@dataclass(frozen=True)
class TierSpec:
    canonical: str
    level: str
    subtier: str
    rank: int  # 0=REG < 1=SMEM < 2=VRAM < 3=PINNED_RAM < 4=NVME_DIRECT
    bandwidth_gb_s: float


TIER_REGISTRY: Dict[Tuple[str, str], TierSpec] = {
    ("L0", "REG"): TierSpec("L0.REG", "L0", "REG", 0, 20000.0),
    ("L0", "SMEM"): TierSpec("L0.SMEM", "L0", "SMEM", 1, 12000.0),
    ("L0", "SRAM"): TierSpec("L0.SMEM", "L0", "SMEM", 1, 12000.0),
    ("L1", "VRAM"): TierSpec("L1.VRAM", "L1", "VRAM", 2, 900.0),
    ("L1", "VRAM_CACHE"): TierSpec("L1.VRAM", "L1", "VRAM", 2, 900.0),
    ("L1", "HBM"): TierSpec("L1.VRAM", "L1", "VRAM", 2, 3000.0),
    ("L2", "PINNED_RAM"): TierSpec("L2.PINNED_RAM", "L2", "PINNED_RAM", 3, 48.0),
    ("L2", "RAM"): TierSpec("L2.PINNED_RAM", "L2", "PINNED_RAM", 3, 48.0),
    ("L3", "NVME_DIRECT"): TierSpec("L3.NVME_DIRECT", "L3", "NVME_DIRECT", 4, 7.0),
    ("L3", "NVME"): TierSpec("L3.NVME_DIRECT", "L3", "NVME_DIRECT", 4, 7.0),
}


def resolve_tier(prefix: str, name: str) -> Optional[TierSpec]:
    return TIER_REGISTRY.get((prefix.upper(), name.upper()))


_BYTE_UNITS: Dict[str, int] = {
    "B": 1,
    "KB": 1024,
    "KiB": 1024,
    "MB": 1024**2,
    "MiB": 1024**2,
    "GB": 1024**3,
    "GiB": 1024**3,
    "TB": 1024**4,
    "TiB": 1024**4,
}

_BYTE_RE = re.compile(r"^([0-9]+(?:\.[0-9]+)?)(TiB|GiB|MiB|KiB|TB|GB|MB|KB|B)$")


def parse_byte_literal(raw: str) -> int:
    m = _BYTE_RE.match(raw)
    if not m:
        raise ValueError(f"Invalid byte literal: {raw!r}")
    num_s, unit = m.groups()
    return int(round(float(num_s) * _BYTE_UNITS[unit]))


def format_bytes(n: float) -> str:
    if n >= 1024**3:
        return f"{n / (1024**3):.2f} GiB"
    if n >= 1024**2:
        return f"{n / (1024**2):.2f} MiB"
    if n >= 1024:
        return f"{n / 1024:.2f} KiB"
    return f"{int(round(n))} B"
