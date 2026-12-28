"""Bit-level and 2D spatial noise injection for Phase 1 simulation."""

from __future__ import annotations

import numpy as np


def inject_bit_flips(
    bits: np.ndarray,
    ber: float,
    *,
    seed: int | None = None,
) -> np.ndarray:
    """Flip each bit independently with probability `ber` (Binary Symmetric Channel)."""
    if not 0.0 <= ber <= 1.0:
        raise ValueError(f"ber must be in [0.0, 1.0], got {ber}")

    bit_arr = np.asarray(bits, dtype=np.uint8)
    if ber == 0.0:
        return bit_arr.copy()

    rng = np.random.default_rng(seed)
    flips = (rng.random(bit_arr.shape) < ber).astype(np.uint8)
    return (bit_arr ^ flips).astype(np.uint8)


def inject_spatial_burst(
    grid: np.ndarray,
    *,
    patch_size: int,
    num_patches: int = 1,
    mode: str = "random",
    seed: int | None = None,
) -> np.ndarray:
    """Corrupt square 2D regions (simulating smudges, glare, or occlusion on a 2D code).

    Args:
        grid: 2D uint8 array of {0, 1} cells.
        patch_size: Side length (in cells) of each corrupted square patch.
        num_patches: Number of patches to place.
        mode: "random" (random 0/1), "ones" (all white/glare), "zeros" (all black/ink smudge),
              or "invert" (bit flip inside patch).
        seed: Optional random seed for reproducibility.
    """
    arr = np.asarray(grid, dtype=np.uint8).copy()
    if arr.ndim != 2:
        raise ValueError(f"grid must be 2D, got shape {arr.shape}")

    h, w = arr.shape
    if patch_size <= 0 or patch_size > min(h, w):
        raise ValueError(f"patch_size {patch_size} out of bounds for grid {arr.shape}")

    rng = np.random.default_rng(seed)
    for _ in range(num_patches):
        y0 = int(rng.integers(0, h - patch_size + 1))
        x0 = int(rng.integers(0, w - patch_size + 1))
        region = arr[y0 : y0 + patch_size, x0 : x0 + patch_size]
        if mode == "random":
            arr[y0 : y0 + patch_size, x0 : x0 + patch_size] = rng.integers(
                0, 2, size=(patch_size, patch_size), dtype=np.uint8
            )
        elif mode == "ones":
            region[:] = 1
        elif mode == "zeros":
            region[:] = 0
        elif mode == "invert":
            region[:] = 1 - region
        else:
            raise ValueError(f"Unsupported burst mode: {mode}")

    return arr
