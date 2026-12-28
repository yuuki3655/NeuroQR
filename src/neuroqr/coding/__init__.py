"""Token-to-bitstream coding utilities (Gray coding, interleaving, codebook sorting)."""

from neuroqr.coding.bitstream import (
    binary_to_gray,
    bits_to_tokens,
    deinterleave_bits,
    gray_to_binary,
    interleave_bits,
    tokens_to_bits,
)
from neuroqr.coding.codebook_sort import (
    CodebookMapping,
    compute_binary_tree_mapping,
    compute_pca_1d_mapping,
    expected_single_bit_flip_l2,
)

__all__ = [
    "binary_to_gray",
    "gray_to_binary",
    "tokens_to_bits",
    "bits_to_tokens",
    "interleave_bits",
    "deinterleave_bits",
    "CodebookMapping",
    "compute_pca_1d_mapping",
    "compute_binary_tree_mapping",
    "expected_single_bit_flip_l2",
]
