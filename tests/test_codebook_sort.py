"""Unit tests for codebook sorting (index assignment) algorithms."""

from __future__ import annotations

import numpy as np

from neuroqr.coding import (
    compute_binary_tree_mapping,
    compute_pca_1d_mapping,
    expected_single_bit_flip_l2,
)


def test_codebook_mappings_are_bijections_and_reduce_flip_distortion() -> None:
    rng = np.random.default_rng(42)
    # Structured 4D Gaussian embeddings with random permutation
    raw = rng.normal(size=(64, 4))
    raw[:, 0] *= 4.0
    raw[:, 1] *= 2.0

    pca_map = compute_pca_1d_mapping(raw)
    tree_map = compute_binary_tree_mapping(raw)

    idx = np.arange(64, dtype=np.int64)
    np.testing.assert_array_equal(pca_map.decode_indices(pca_map.encode_indices(idx)), idx)
    np.testing.assert_array_equal(tree_map.decode_indices(tree_map.encode_indices(idx)), idx)

    d_raw = expected_single_bit_flip_l2(raw)
    d_pca_gray = expected_single_bit_flip_l2(raw, mapping=pca_map, use_gray_code=True)
    d_tree = expected_single_bit_flip_l2(raw, mapping=tree_map)

    assert d_pca_gray < d_raw
    assert d_tree < d_raw
