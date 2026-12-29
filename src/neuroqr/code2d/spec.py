"""NeuroQR v1 2D code layout specification (finders, alignment lattice, whitening mask)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GridSpec:
    """Parameterized 2D code layout with 4 large corner finders and an interior alignment mesh.

    Conventions:
        - Cell values are uint8: `1` = black (dark ink), `0` = white (paper/background).
        - Four `15x15` corner finders (2:2:7:2:2 concentric rings, exact integer center at 7)
          with 2-cell white separator occupy `17x17` at each corner. Top-left finder has a
          `3x3` white center hole for unambiguous 0/90/180/270 degree orientation detection.
        - A regular `mesh_n x mesh_n` lattice of exact-integer control points covers the grid;
          the 4 corners are the finder centers and the remaining `mesh_n^2 - 4` points are
          `5x5` alignment bullseyes surrounded by a 1-cell white separator (`7x7` reserved).
    """

    name: str
    mesh_n: int = 7
    mesh_step: int = 36
    finder_size: int = 15
    finder_margin: int = 2
    align_size: int = 5
    align_margin: int = 1
    quiet_zone: int = 8
    interleave_seed: int = 202601
    mask_seed: int = 202602

    @property
    def finder_center_offset(self) -> int:
        """Exact integer center coordinate (in cell units) of top-left finder."""
        if self.finder_size % 2 == 0:
            raise ValueError(
                f"finder_size must be odd for exact integer center, got {self.finder_size}"
            )
        return self.finder_size // 2  # 7 for 15x15

    @property
    def grid_size(self) -> int:
        """Side length of the active code grid in cells (excluding quiet zone)."""
        return self.finder_size + (self.mesh_n - 1) * self.mesh_step

    @property
    def anchor_coords_1d(self) -> list[int]:
        """Exact integer 1D center coordinates of the `mesh_n` control points along each axis."""
        c0 = self.finder_center_offset
        return [c0 + i * self.mesh_step for i in range(self.mesh_n)]

    @property
    def corner_centers(self) -> np.ndarray:
        """Ideal `(4, 2)` float32 `(x, y)` coordinates of `[TL, TR, BR, BL]` finder centers."""
        c0 = float(self.finder_center_offset)
        c1 = float(self.grid_size - 1 - self.finder_center_offset)
        return np.array(
            [[c0, c0], [c1, c0], [c1, c1], [c0, c1]],
            dtype=np.float32,
        )

    def build_template_and_mask(self) -> tuple[np.ndarray, np.ndarray]:
        """Build `(fixed_grid, data_mask)` of shape `(S, S)`.

        Returns:
            fixed_grid: uint8 array with finder/alignment patterns filled (`1`=black, `0`=white).
            data_mask: bool array where `True` indicates a writable data cell.
        """
        s = self.grid_size
        fixed = np.zeros((s, s), dtype=np.uint8)
        data_mask = np.ones((s, s), dtype=bool)

        f = self.finder_size
        fm = self.finder_margin
        box = f + fm

        corners = [
            (0, 0, True),            # TL (3x3 white center hole)
            (0, s - f, False),       # TR
            (s - f, s - f, False),   # BR
            (s - f, 0, False),       # BL
        ]
        reserve_boxes = [
            (0, box, 0, box),
            (0, box, s - box, s),
            (s - box, s, s - box, s),
            (s - box, s, 0, box),
        ]
        for y0, y1, x0, x1 in reserve_boxes:
            data_mask[y0:y1, x0:x1] = False

        for y0, x0, is_tl in corners:
            fixed[y0 : y0 + f, x0 : x0 + f] = make_finder_pattern(
                size=f, white_center_hole=is_tl
            )

        a = self.align_size
        am = self.align_margin
        half_a = a // 2
        half_res = half_a + am
        bullseye = make_alignment_pattern(size=a)

        coords = self.anchor_coords_1d
        for iy, cy in enumerate(coords):
            for ix, cx in enumerate(coords):
                if (iy in (0, self.mesh_n - 1)) and (ix in (0, self.mesh_n - 1)):
                    continue
                data_mask[
                    cy - half_res : cy + half_res + 1,
                    cx - half_res : cx + half_res + 1,
                ] = False
                fixed[
                    cy - half_a : cy + half_a + 1,
                    cx - half_a : cx + half_a + 1,
                ] = bullseye

        return fixed, data_mask

    @property
    def capacity_bits(self) -> int:
        """Total number of usable data cells (bits) in this grid."""
        _, mask = self.build_template_and_mask()
        return int(mask.sum())

    def whitening_mask(self, n_bits: int) -> np.ndarray:
        """Deterministic pseudo-random bit mask ensuring ~50/50 black/white density."""
        rng = np.random.default_rng(self.mask_seed)
        return rng.integers(0, 2, size=n_bits, dtype=np.uint8)


def make_finder_pattern(size: int = 15, *, white_center_hole: bool = False) -> np.ndarray:
    """Create a `15x15` concentric finder (`2:2:7:2:2`, `1`=black, `0`=white)."""
    if size != 15:
        raise ValueError(f"Currently only size=15 finder is defined, got {size}")
    pat = np.ones((15, 15), dtype=np.uint8)
    pat[2:13, 2:13] = 0
    pat[4:11, 4:11] = 1
    if white_center_hole:
        pat[6:9, 6:9] = 0
    return pat


def make_alignment_pattern(size: int = 5) -> np.ndarray:
    """Create a `5x5` QR-style alignment bullseye (`1`=black, `0`=white)."""
    if size != 5:
        raise ValueError(f"Currently only size=5 alignment pattern is defined, got {size}")
    pat = np.ones((5, 5), dtype=np.uint8)
    pat[1:4, 1:4] = 0
    pat[2, 2] = 1
    return pat


# Predefined standard profiles (7x7 alignment lattice for strong lens barrel distortion resilience)
SPEC_V1_231 = GridSpec(name="v1_231", mesh_n=7, mesh_step=36)  # 231x231 cells, 50,000 data bits
SPEC_V1_303 = GridSpec(name="v1_303", mesh_n=7, mesh_step=48)  # 303x303 cells, 88,448 data bits
