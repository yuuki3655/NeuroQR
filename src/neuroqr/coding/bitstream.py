"""Conversions between discrete VQ token indices and binary bit arrays."""

from __future__ import annotations

import numpy as np


def binary_to_gray(values: np.ndarray) -> np.ndarray:
    """Convert non-negative integer array from standard binary to Gray code."""
    arr = np.asarray(values, dtype=np.uint32)
    return arr ^ (arr >> np.uint32(1))


def gray_to_binary(values: np.ndarray) -> np.ndarray:
    """Convert Gray-coded unsigned integer array back to standard binary."""
    arr = np.asarray(values, dtype=np.uint32).copy()
    shift = np.uint32(1)
    while shift < 32:
        arr ^= arr >> shift
        shift <<= np.uint32(1)
    return arr


def tokens_to_bits(
    tokens: np.ndarray,
    bits_per_token: int,
    *,
    use_gray_code: bool = False,
) -> np.ndarray:
    """Serialize integer token indices into a 1D uint8 array of {0, 1} bits (MSB-first)."""
    if bits_per_token <= 0 or bits_per_token > 32:
        raise ValueError(f"bits_per_token must be in [1, 32], got {bits_per_token}")

    flat = np.asarray(tokens, dtype=np.uint32).reshape(-1)
    max_val = (1 << bits_per_token) - 1
    if flat.size > 0 and int(flat.max()) > max_val:
        raise ValueError(f"Token value {int(flat.max())} exceeds {bits_per_token}-bit range")

    encoded = binary_to_gray(flat) if use_gray_code else flat
    shifts = np.arange(bits_per_token - 1, -1, -1, dtype=np.uint32)
    bits = ((encoded[:, None] >> shifts[None, :]) & np.uint32(1)).astype(np.uint8)
    return bits.reshape(-1)


def bits_to_tokens(
    bits: np.ndarray,
    bits_per_token: int,
    shape: tuple[int, ...],
    *,
    use_gray_code: bool = False,
) -> np.ndarray:
    """Deserialize a 1D uint8 array of {0, 1} bits (MSB-first) back to integer tokens."""
    if bits_per_token <= 0 or bits_per_token > 32:
        raise ValueError(f"bits_per_token must be in [1, 32], got {bits_per_token}")

    bit_arr = np.asarray(bits, dtype=np.uint8).reshape(-1)
    expected_tokens = int(np.prod(shape))
    expected_bits = expected_tokens * bits_per_token
    if bit_arr.size != expected_bits:
        raise ValueError(f"Expected {expected_bits} bits for shape {shape}, got {bit_arr.size}")

    grouped = bit_arr.reshape(expected_tokens, bits_per_token).astype(np.uint32)
    shifts = np.arange(bits_per_token - 1, -1, -1, dtype=np.uint32)
    values = np.sum(grouped << shifts[None, :], axis=1, dtype=np.uint32)
    decoded = gray_to_binary(values) if use_gray_code else values
    return decoded.astype(np.int64).reshape(shape)


def interleave_bits(bits: np.ndarray, seed: int = 42) -> np.ndarray:
    """Deterministically permute a 1D bit array to spread localized burst errors."""
    bit_arr = np.asarray(bits, dtype=np.uint8).reshape(-1)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(bit_arr.size)
    return bit_arr[perm]


def deinterleave_bits(bits: np.ndarray, seed: int = 42) -> np.ndarray:
    """Invert `interleave_bits` using the same deterministic seed."""
    bit_arr = np.asarray(bits, dtype=np.uint8).reshape(-1)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(bit_arr.size)
    restored = np.empty_like(bit_arr)
    restored[perm] = bit_arr
    return restored
