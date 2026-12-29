"""Encode binary payloads into NeuroQR 2D dot-pattern matrices and PNG images."""

from __future__ import annotations

import numpy as np
from PIL import Image

from neuroqr.code2d.spec import SPEC_V1_231, GridSpec
from neuroqr.coding.bitstream import interleave_bits


def encode_bits_to_grid(
    payload_bits: np.ndarray,
    spec: GridSpec = SPEC_V1_231,
    *,
    use_interleave: bool = True,
    use_whitening: bool = True,
) -> np.ndarray:
    """Pack a 1D `{0, 1}` payload bit array into a 2D `(S, S)` uint8 cell grid (`1`=black).

    Unused trailing data cells (if `len(payload_bits) < spec.capacity_bits`) are filled with
    pseudo-random padding before whitening so the entire code maintains uniform 50/50 density.
    """
    bits = np.asarray(payload_bits, dtype=np.uint8).reshape(-1)
    fixed, data_mask = spec.build_template_and_mask()
    capacity = int(data_mask.sum())
    if bits.size > capacity:
        raise ValueError(
            f"Payload has {bits.size} bits, exceeding {spec.name} capacity ({capacity} bits)"
        )

    # Pad to exact capacity with deterministic zeros, then interleave + whiten across all cells
    full = np.zeros(capacity, dtype=np.uint8)
    full[: bits.size] = bits

    if use_interleave:
        full = interleave_bits(full, seed=spec.interleave_seed)
    if use_whitening:
        full = (full ^ spec.whitening_mask(capacity)).astype(np.uint8)

    grid = fixed.copy()
    grid[data_mask] = full
    return grid


def render_grid_to_image(
    grid: np.ndarray,
    spec: GridSpec = SPEC_V1_231,
    *,
    cell_px: int = 8,
) -> Image.Image:
    """Render a 2D cell grid (`1`=black, `0`=white) to a crisp grayscale PNG PIL Image."""
    if cell_px <= 0:
        raise ValueError(f"cell_px must be positive, got {cell_px}")

    qz = spec.quiet_zone
    padded = np.pad(grid, pad_width=qz, mode="constant", constant_values=0)
    # 0 -> 255 (white), 1 -> 0 (black)
    pixels = np.where(padded == 1, np.uint8(0), np.uint8(255))
    if cell_px > 1:
        pixels = np.repeat(np.repeat(pixels, cell_px, axis=0), cell_px, axis=1)
    return Image.fromarray(pixels, mode="L")
