"""Token-to-bitstream coding utilities (Gray coding, interleaving, bit packing)."""

from neuroqr.coding.bitstream import (
    binary_to_gray,
    bits_to_tokens,
    deinterleave_bits,
    gray_to_binary,
    interleave_bits,
    tokens_to_bits,
)

__all__ = [
    "binary_to_gray",
    "gray_to_binary",
    "tokens_to_bits",
    "bits_to_tokens",
    "interleave_bits",
    "deinterleave_bits",
]
