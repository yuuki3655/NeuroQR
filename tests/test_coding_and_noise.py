"""Unit tests for Phase 1 coding, noise simulation, and quality metrics."""

from __future__ import annotations

import numpy as np
import pytest

from neuroqr.coding import (
    binary_to_gray,
    bits_to_tokens,
    deinterleave_bits,
    gray_to_binary,
    interleave_bits,
    tokens_to_bits,
)
from neuroqr.metrics import bit_error_rate, compute_psnr, compute_ssim, token_error_rate
from neuroqr.noise import inject_bit_flips, inject_spatial_burst


def test_gray_code_roundtrip_and_adjacent_hamming_distance() -> None:
    values = np.arange(0, 1024, dtype=np.uint32)
    gray = binary_to_gray(values)
    restored = gray_to_binary(gray)
    np.testing.assert_array_equal(values, restored)

    # Consecutive Gray codes always differ by exactly 1 bit
    xor_adj = gray[:-1] ^ gray[1:]
    popcounts = np.array([int(x).bit_count() for x in xor_adj])
    np.testing.assert_array_equal(popcounts, np.ones_like(popcounts))


@pytest.mark.parametrize("use_gray_code", [False, True])
def test_tokens_bits_roundtrip(use_gray_code: bool) -> None:
    rng = np.random.default_rng(123)
    tokens = rng.integers(0, 1024, size=(32, 32), dtype=np.int64)
    bits = tokens_to_bits(tokens, bits_per_token=10, use_gray_code=use_gray_code)
    assert bits.shape == (32 * 32 * 10,)
    assert set(np.unique(bits)).issubset({0, 1})

    restored = bits_to_tokens(
        bits, bits_per_token=10, shape=tokens.shape, use_gray_code=use_gray_code
    )
    np.testing.assert_array_equal(tokens, restored)


def test_interleave_roundtrip() -> None:
    rng = np.random.default_rng(7)
    bits = rng.integers(0, 2, size=10_000, dtype=np.uint8)
    shuffled = interleave_bits(bits, seed=99)
    assert not np.array_equal(bits, shuffled)
    restored = deinterleave_bits(shuffled, seed=99)
    np.testing.assert_array_equal(bits, restored)


def test_inject_bit_flips_matches_target_ber() -> None:
    bits = np.zeros(100_000, dtype=np.uint8)
    noisy = inject_bit_flips(bits, ber=0.03, seed=42)
    observed = bit_error_rate(bits, noisy)
    assert abs(observed - 0.03) < 0.003


def test_inject_spatial_burst() -> None:
    grid = np.zeros((64, 64), dtype=np.uint8)
    corrupted = inject_spatial_burst(grid, patch_size=8, num_patches=1, mode="ones", seed=0)
    assert int(corrupted.sum()) == 64


def test_metrics_identical_images() -> None:
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    assert compute_psnr(img, img) == float("inf")
    assert compute_ssim(img, img) == pytest.approx(1.0)
    assert token_error_rate(np.array([1, 2, 3, 4]), np.array([1, 9, 3, 4])) == pytest.approx(0.25)
