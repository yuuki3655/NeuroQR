"""Codebook index-assignment (sorting) algorithms to minimize bit-flip distortion."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neuroqr.coding.bitstream import binary_to_gray, gray_to_binary


@dataclass(frozen=True)
class CodebookMapping:
    """Bijection between original codebook indices and noise-resilient sorted indices.

    - `orig_to_new[orig_idx] = new_idx`
    - `new_to_orig[new_idx] = orig_idx`
    """

    orig_to_new: np.ndarray
    new_to_orig: np.ndarray
    method: str

    def encode_indices(self, orig_tokens: np.ndarray) -> np.ndarray:
        """Map original VQ indices to sorted indices."""
        return self.orig_to_new[np.asarray(orig_tokens, dtype=np.int64)]

    def decode_indices(self, new_tokens: np.ndarray) -> np.ndarray:
        """Map sorted indices back to original VQ indices."""
        return self.new_to_orig[np.asarray(new_tokens, dtype=np.int64)]


def _mapping_from_order(new_to_orig: np.ndarray, method: str) -> CodebookMapping:
    order = np.asarray(new_to_orig, dtype=np.int64).reshape(-1)
    orig_to_new = np.empty_like(order)
    orig_to_new[order] = np.arange(order.size, dtype=np.int64)
    return CodebookMapping(orig_to_new=orig_to_new, new_to_orig=order, method=method)


def compute_pca_1d_mapping(embeddings: np.ndarray) -> CodebookMapping:
    """Sort codebook entries along their first principal component (best paired with Gray code)."""
    emb = np.asarray(embeddings, dtype=np.float64)
    centered = emb - emb.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ vt[0]
    order = np.argsort(proj, kind="mergesort")
    return _mapping_from_order(order, method="pca_1d")


def compute_binary_tree_mapping(embeddings: np.ndarray) -> CodebookMapping:
    """Assign binary codewords via recursive balanced PCA bisection.

    At each bit level from MSB to LSB, partitions the remaining codebook vectors
    into two equal halves along the subset's 1st principal component. This aligns
    hypercube Hamming distance with Euclidean distance in embedding space.

    Requires `len(embeddings)` to be a power of 2.
    """
    emb = np.asarray(embeddings, dtype=np.float64)
    n = emb.shape[0]
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Codebook size must be a power of 2 for binary tree mapping, got {n}")

    indices = np.arange(n, dtype=np.int64)
    order = np.empty(n, dtype=np.int64)

    def _partition(sub_idx: np.ndarray, out_start: int) -> None:
        m = sub_idx.size
        if m == 1:
            order[out_start] = sub_idx[0]
            return
        sub_emb = emb[sub_idx]
        centered = sub_emb - sub_emb.mean(axis=0, keepdims=True)
        # First principal axis via SVD on the smaller covariance/matrix
        if m == 2:
            # Deterministic tie-break for leaf pair
            left = sub_idx[:1]
            right = sub_idx[1:]
        else:
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            proj = centered @ vt[0]
            ranked = sub_idx[np.argsort(proj, kind="mergesort")]
            half = m // 2
            left = ranked[:half]
            right = ranked[half:]
        half = m // 2
        _partition(left, out_start)
        _partition(right, out_start + half)

    _partition(indices, 0)
    return _mapping_from_order(order, method="binary_tree_pca")


def expected_single_bit_flip_l2(
    embeddings: np.ndarray,
    *,
    mapping: CodebookMapping | None = None,
    use_gray_code: bool = False,
) -> float:
    """Compute average L2 embedding distortion caused by flipping 1 random bit in a codeword."""
    emb = np.asarray(embeddings, dtype=np.float64)
    n = emb.shape[0]
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Codebook size must be a power of 2, got {n}")
    bits = int(np.log2(n))

    ordered_emb = emb[mapping.new_to_orig] if mapping is not None else emb
    idx = np.arange(n, dtype=np.uint32)
    codewords = binary_to_gray(idx) if use_gray_code else idx

    total_dist = 0.0
    for b in range(bits):
        flipped_cw = codewords ^ np.uint32(1 << b)
        flipped_idx = gray_to_binary(flipped_cw) if use_gray_code else flipped_cw
        diffs = ordered_emb - ordered_emb[flipped_idx.astype(np.int64)]
        total_dist += float(np.mean(np.linalg.norm(diffs, axis=1)))
    return total_dist / bits
