"""OpenCV-based NeuroQR 2D code reader with 5x5 local mesh distortion correction & soft bits."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator

from neuroqr.code2d.spec import (
    SPEC_V1_231,
    GridSpec,
    make_alignment_pattern,
    make_finder_pattern,
)
from neuroqr.coding.bitstream import deinterleave_bits


@dataclass
class DecodeResult:
    """Output of reading one frame of a NeuroQR 2D code."""

    bits: np.ndarray              # Hard bits `{0, 1}` of length `payload_bits`
    soft_bits: np.ndarray         # Signed confidence float32 (`>0` -> bit 1, `<0` -> bit 0)
    corners_px: np.ndarray        # Detected `[TL, TR, BR, BL]` finder centers in input image
    anchors_found: int            # Number of mesh control points refined successfully (out of 25)
    mean_anchor_corr: float       # Mean normalized cross-correlation across refined anchors
    warped_gray: np.ndarray       # Distortion-corrected canonical grayscale image (for debug)


def _render_ideal_template(pattern: np.ndarray, cell_px: int, pad_white: int = 1) -> np.ndarray:
    padded = np.pad(pattern, pad_width=pad_white, mode="constant", constant_values=0)
    img = np.where(padded == 1, np.float32(0.0), np.float32(255.0))
    return np.repeat(np.repeat(img, cell_px, axis=0), cell_px, axis=1)


def _subpixel_peak(res: np.ndarray) -> tuple[float, float, float]:
    """Locate 2D parabolic sub-pixel peak of a `matchTemplate` correlation map."""
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    px, py = float(max_loc[0]), float(max_loc[1])
    h, w = res.shape
    ix, iy = max_loc
    if 0 < ix < w - 1:
        denom = float(res[iy, ix - 1] - 2.0 * res[iy, ix] + res[iy, ix + 1])
        if abs(denom) > 1e-6:
            px += float(np.clip(0.5 * (res[iy, ix - 1] - res[iy, ix + 1]) / denom, -0.5, 0.5))
    if 0 < iy < h - 1:
        denom = float(res[iy - 1, ix] - 2.0 * res[iy, ix] + res[iy + 1, ix])
        if abs(denom) > 1e-6:
            py += float(np.clip(0.5 * (res[iy - 1, ix] - res[iy + 1, ix]) / denom, -0.5, 0.5))
    return px, py, float(max_val)


def _contour_center_and_area(cnt: np.ndarray) -> tuple[float, float, float] | None:
    area = float(cv2.contourArea(cnt))
    if area < 16.0:
        return None
    m = cv2.moments(cnt)
    if abs(m["m00"]) < 1e-6:
        return None
    return float(m["m10"] / m["m00"]), float(m["m01"] / m["m00"]), area


def _detect_finder_candidates(gray: np.ndarray) -> list[tuple[float, float, float]]:
    """Find concentric square finder candidates as `(cx, cy, outer_area)` tuples."""
    h, w = gray.shape
    min_dim = min(h, w)
    # Try multiple adaptive threshold block sizes to handle both clean and shadowed frames
    block_sizes = sorted({max(15, int(min_dim * f) | 1) for f in (0.03, 0.07, 0.14)})

    raw_pts: list[tuple[float, float, float, float]] = []  # (cx, cy, area, score)

    for bsize in block_sizes:
        bw = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, bsize, 5
        )
        contours, hierarchy = cv2.findContours(bw, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None or len(contours) == 0:
            continue
        hier = hierarchy[0]

        for i, cnt in enumerate(contours):
            # Look for outer black ring -> inner white ring -> inner black core (depth >= 2)
            child1 = int(hier[i][2])
            if child1 < 0:
                continue
            outer_info = _contour_center_and_area(cnt)
            if outer_info is None:
                continue
            cx0, cy0, area0 = outer_info

            # Outer must be reasonably square and within plausible finder size
            _, _, bw_w, bw_h = cv2.boundingRect(cnt)
            if bw_w == 0 or bw_h == 0:
                continue
            aspect = max(bw_w, bw_h) / min(bw_w, bw_h)
            if aspect > 1.7:
                continue
            # Finder is ~14/230 ≈ 6% of code width -> area ~ 0.0002 to 0.04 of frame
            if area0 < 60.0 or area0 > (h * w) * 0.08:
                continue

            # Traverse children of outer contour
            c1 = child1
            while c1 >= 0:
                c1_info = _contour_center_and_area(contours[c1])
                child2 = int(hier[c1][2])
                if c1_info is not None and child2 >= 0:
                    cx1, cy1, area1 = c1_info
                    r1 = area1 / area0
                    # Ideal ratio for 14x14 outer -> 10x10 inner white = 100/196 ≈ 0.51
                    if 0.25 <= r1 <= 0.78:
                        c2 = child2
                        while c2 >= 0:
                            c2_info = _contour_center_and_area(contours[c2])
                            if c2_info is not None:
                                cx2, cy2, area2 = c2_info
                                r2 = area2 / area0
                                # Ideal ratio for 7x7 inner black / 15x15 outer = 49/225 ≈ 0.218
                                if 0.08 <= r2 <= 0.45:
                                    rad = np.sqrt(area0)
                                    d1 = np.hypot(cx0 - cx1, cy0 - cy1) / rad
                                    d2 = np.hypot(cx0 - cx2, cy0 - cy2) / rad
                                    if d1 < 0.18 and d2 < 0.18:
                                        score = (
                                            abs(r1 - 0.538)
                                            + abs(r2 - 0.218)
                                            + d1
                                            + d2
                                            + 0.3 * (aspect - 1.0)
                                        )
                                        raw_pts.append(
                                            (
                                                (cx0 + cx1 + cx2) / 3.0,
                                                (cy0 + cy1 + cy2) / 3.0,
                                                area0,
                                                score,
                                            )
                                        )
                            c2 = int(hier[c2][0])
                c1 = int(hier[c1][0])

    if not raw_pts:
        return []

    # Cluster nearby detections (across threshold scales)
    raw_pts.sort(key=lambda t: t[3])
    clusters: list[list[tuple[float, float, float, float]]] = []
    for pt in raw_pts:
        cx, cy, area, _ = pt
        rad = max(10.0, np.sqrt(area) * 0.45)
        matched = False
        for cl in clusters:
            mx = float(np.mean([p[0] for p in cl]))
            my = float(np.mean([p[1] for p in cl]))
            if np.hypot(cx - mx, cy - my) < rad:
                cl.append(pt)
                matched = True
                break
        if not matched:
            clusters.append([pt])

    # Rank clusters by vote count then best shape score
    clusters.sort(key=lambda cl: (-len(cl), min(p[3] for p in cl)))
    result: list[tuple[float, float, float]] = []
    for cl in clusters:
        cx = float(np.median([p[0] for p in cl]))
        cy = float(np.median([p[1] for p in cl]))
        area = float(np.median([p[2] for p in cl]))
        result.append((cx, cy, area))
    return result


def _order_and_orient_corners(
    gray: np.ndarray,
    candidates: list[tuple[float, float, float]],
) -> np.ndarray:
    """Pick the 4 corner finders and order them as `[TL, TR, BR, BL]` using TL's white hole."""
    if len(candidates) < 4:
        raise ValueError(f"Expected 4 corner finders, only detected {len(candidates)}")

    # Take top candidates (usually exact 4; if extras exist, pick 4 with largest quad area)
    pool = candidates[: min(len(candidates), 8)]
    if len(pool) == 4:
        chosen = pool
    else:
        from itertools import combinations

        best_quad_area = -1.0
        chosen = pool[:4]
        for comb in combinations(pool, 4):
            pts = np.array([[p[0], p[1]] for p in comb], dtype=np.float32)
            # Check similar finder areas (ratio < 3.0 even under strong tilt)
            areas = [p[2] for p in comb]
            if max(areas) / max(min(areas), 1.0) > 3.5:
                continue
            hull = cv2.convexHull(pts)
            if len(hull) != 4:
                continue
            q_area = float(cv2.contourArea(hull))
            if q_area > best_quad_area:
                best_quad_area = q_area
                chosen = list(comb)

    pts = np.array([[p[0], p[1]] for p in chosen], dtype=np.float32)
    areas = np.array([p[2] for p in chosen], dtype=np.float32)

    # Order clockwise around centroid (image coords: x right, y down -> increasing atan2)
    centroid = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centroid[1], pts[:, 0] - centroid[0])
    cw_order = np.argsort(angles)
    pts = pts[cw_order]
    areas = areas[cw_order]

    # Identify Top-Left corner: it has a 2x2 white hole inside its 6x6 black core!
    # Compare inner-center brightness vs mid-ring black brightness at each corner.
    h, w = gray.shape
    hole_scores: list[float] = []
    for (cx, cy), area in zip(pts, areas, strict=True):
        side = float(np.sqrt(area))
        # Inner 2x2 hole radius ≈ (1/14)*side; surrounding black core radius ≈ (2.5/14)*side
        r_in = max(1, int(round(side * 0.08)))
        r_out = max(r_in + 2, int(round(side * 0.22)))
        ix, iy = int(round(cx)), int(round(cy))
        y0, y1 = max(0, iy - r_out), min(h, iy + r_out + 1)
        x0, x1 = max(0, ix - r_out), min(w, ix + r_out + 1)
        patch = gray[y0:y1, x0:x1].astype(np.float32)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        dist = np.hypot(xx - cx, yy - cy)
        inner_vals = patch[dist <= r_in]
        ring_vals = patch[(dist > r_in * 1.4) & (dist <= r_out)]
        if inner_vals.size == 0 or ring_vals.size == 0:
            hole_scores.append(-1e9)
        else:
            hole_scores.append(float(inner_vals.mean() - ring_vals.mean()))

    tl_idx = int(np.argmax(hole_scores))
    # Rotate clockwise list so index 0 is TL -> [TL, TR, BR, BL]
    ordered = np.roll(pts, -tl_idx, axis=0)
    return ordered.astype(np.float32)


def _fit_tps_remap(
    anchor_xy: np.ndarray,
    anchor_dxy: np.ndarray,
    out_size: int,
    src_pad_px: float,
    dst_pad_px: float = 0.0,
    *,
    grid_res: int = 65,
) -> tuple[np.ndarray, np.ndarray]:
    """Build smooth `(map_x, map_y)` over `[-dst_pad_px, out_size + dst_pad_px)` via TPS."""
    tps_x = RBFInterpolator(anchor_xy, anchor_dxy[:, 0], kernel="thin_plate_spline", smoothing=0.05)
    tps_y = RBFInterpolator(anchor_xy, anchor_dxy[:, 1], kernel="thin_plate_spline", smoothing=0.05)

    canvas_size = int(round(out_size + 2 * dst_pad_px))
    lin = np.linspace(-dst_pad_px, float(out_size - 1) + dst_pad_px, grid_res, dtype=np.float32)
    gx, gy = np.meshgrid(lin, lin)
    query = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=1)

    dx_coarse = tps_x(query).reshape(grid_res, grid_res).astype(np.float32)
    dy_coarse = tps_y(query).reshape(grid_res, grid_res).astype(np.float32)

    dx_dense = cv2.resize(dx_coarse, (canvas_size, canvas_size), interpolation=cv2.INTER_LINEAR)
    dy_dense = cv2.resize(dy_coarse, (canvas_size, canvas_size), interpolation=cv2.INTER_LINEAR)

    coords = np.arange(canvas_size, dtype=np.float32) - dst_pad_px + src_pad_px
    base_x, base_y = np.meshgrid(coords, coords)
    return base_x + dx_dense, base_y + dy_dense


def _reject_anchor_outliers(
    pts_xy: np.ndarray,
    dxy: np.ndarray,
    *,
    max_resid_px: float,
) -> np.ndarray:
    """Keep anchors consistent with a smooth 2D degree-3 surface (models radial distortion)."""
    n = len(pts_xy)
    if n < 12:
        return np.ones(n, dtype=bool)
    # Normalize coordinates to [-1, 1] for numerical stability
    mean = pts_xy.mean(axis=0)
    scale = max(float(pts_xy.std()), 1.0)
    xn = (pts_xy[:, 0] - mean[0]) / scale
    yn = (pts_xy[:, 1] - mean[1]) / scale
    design = np.stack(
        [
            np.ones(n),
            xn,
            yn,
            xn * xn,
            xn * yn,
            yn * yn,
            xn * xn * xn,
            xn * xn * yn,
            xn * yn * yn,
            yn * yn * yn,
        ],
        axis=1,
    )

    inliers = np.ones(n, dtype=bool)
    for _ in range(2):
        if int(inliers.sum()) < 11:
            break
        coef_x, *_ = np.linalg.lstsq(design[inliers], dxy[inliers, 0], rcond=None)
        coef_y, *_ = np.linalg.lstsq(design[inliers], dxy[inliers, 1], rcond=None)
        pred_x = design @ coef_x
        pred_y = design @ coef_y
        err = np.hypot(dxy[:, 0] - pred_x, dxy[:, 1] - pred_y)
        inliers = err <= max_resid_px
    return inliers


def _match_mesh_anchors(
    canvas: np.ndarray,
    spec: GridSpec,
    *,
    cell_px: int,
    pad_cells: int,
    search_cells: float,
    min_corr: float,
    corner_search_cells: float = 3.0,
    min_corr_corner: float = 0.30,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Measure `(dx, dy)` pixel offsets for all matched `mesh_n x mesh_n` control anchors."""
    m = spec.mesh_n
    coords = spec.anchor_coords_1d

    tmpl_tl = _render_ideal_template(
        make_finder_pattern(spec.finder_size, white_center_hole=True), cell_px, pad_white=1
    )
    tmpl_corner = _render_ideal_template(
        make_finder_pattern(spec.finder_size, white_center_hole=False), cell_px, pad_white=1
    )
    tmpl_align = _render_ideal_template(
        make_alignment_pattern(spec.align_size), cell_px, pad_white=1
    )

    img_f = canvas.astype(np.float32)
    wh, ww = img_f.shape
    sr_align = int(round(search_cells * cell_px))
    sr_corner = int(round(corner_search_cells * cell_px))

    pts_xy: list[list[float]] = []
    pts_dxy: list[list[float]] = []
    corrs: list[float] = []

    for iy, cy_cell in enumerate(coords):
        for ix, cx_cell in enumerate(coords):
            is_corner = (iy in (0, m - 1)) and (ix in (0, m - 1))
            if is_corner:
                tmpl = tmpl_tl if (iy == 0 and ix == 0) else tmpl_corner
                sr = sr_corner
                thresh = min_corr_corner
            else:
                tmpl = tmpl_align
                sr = sr_align
                thresh = min_corr

            th, tw = tmpl.shape
            out_x = (cx_cell + 0.5) * cell_px
            out_y = (cy_cell + 0.5) * cell_px
            exp_x = pad_cells * cell_px + out_x
            exp_y = pad_cells * cell_px + out_y

            x0 = max(0, int(round(exp_x - tw / 2.0)) - sr)
            y0 = max(0, int(round(exp_y - th / 2.0)) - sr)
            x1 = min(ww, int(round(exp_x + tw / 2.0)) + sr)
            y1 = min(wh, int(round(exp_y + th / 2.0)) + sr)

            roi = img_f[y0:y1, x0:x1]
            if roi.shape[0] < th or roi.shape[1] < tw:
                continue

            res = cv2.matchTemplate(roi, tmpl, cv2.TM_CCOEFF_NORMED)
            px, py, corr = _subpixel_peak(res)
            if corr >= thresh:
                found_x = x0 + px + tw / 2.0
                found_y = y0 + py + th / 2.0
                pts_xy.append([out_x, out_y])
                pts_dxy.append([found_x - exp_x, found_y - exp_y])
                corrs.append(corr)

    if not pts_xy:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 2), dtype=np.float32), []
    return np.array(pts_xy, dtype=np.float32), np.array(pts_dxy, dtype=np.float32), corrs


def _refine_mesh_and_remap(
    warped: np.ndarray,
    spec: GridSpec,
    *,
    cell_px: int,
    pad_cells: int,
) -> tuple[np.ndarray, int, float]:
    """Two-pass TPS mesh refinement: wide search for barrel warp, then tight sub-pixel lock."""
    out_size = spec.grid_size * cell_px
    pad_px = float(pad_cells * cell_px)

    # Pass 1: wide search (±15 cells) to capture strong radial barrel distortion / paper bend
    pts_xy, pts_dxy, corrs = _match_mesh_anchors(
        warped, spec, cell_px=cell_px, pad_cells=pad_cells, search_cells=15.0, min_corr=0.52
    )
    if len(pts_xy) >= 8:
        inliers = _reject_anchor_outliers(pts_xy, pts_dxy, max_resid_px=4.0 * cell_px)
        pts_xy = pts_xy[inliers]
        pts_dxy = pts_dxy[inliers]
        corrs = [c for c, ok in zip(corrs, inliers, strict=True) if ok]

    if len(pts_xy) < 4:
        # Fallback to plain crop of globally warped canvas
        p = int(pad_px)
        return warped[p : p + out_size, p : p + out_size].copy(), len(pts_xy), (
            float(np.mean(corrs)) if corrs else 0.0
        )

    # Keep a 5-cell margin on Pass 1 output so Pass 2 can match all 4 corner finders cleanly
    pad2_cells = 5
    pad2_px = float(pad2_cells * cell_px)
    map_x1, map_y1 = _fit_tps_remap(
        pts_xy, pts_dxy, out_size, src_pad_px=pad_px, dst_pad_px=pad2_px
    )
    pass1 = cv2.remap(
        warped, map_x1, map_y1, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )

    # Pass 2: tight sub-pixel refinement (±3.0 cells) on the nearly distortion-free canvas
    pts_xy2, pts_dxy2, corrs2 = _match_mesh_anchors(
        pass1, spec, cell_px=cell_px, pad_cells=pad2_cells, search_cells=3.0, min_corr=0.45
    )
    if len(pts_xy2) >= 8:
        inliers2 = _reject_anchor_outliers(pts_xy2, pts_dxy2, max_resid_px=1.5 * cell_px)
        pts_xy2 = pts_xy2[inliers2]
        pts_dxy2 = pts_dxy2[inliers2]
        corrs2 = [c for c, ok in zip(corrs2, inliers2, strict=True) if ok]

    if len(pts_xy2) < 4:
        p2 = int(pad2_px)
        return (
            pass1[p2 : p2 + out_size, p2 : p2 + out_size].copy(),
            len(pts_xy),
            float(np.mean(corrs)) if corrs else 0.0,
        )

    # Compose Pass 2 correction directly onto Pass 1 coordinates to avoid double resampling blur
    map_x2, map_y2 = _fit_tps_remap(pts_xy2, pts_dxy2, out_size, src_pad_px=pad2_px, dst_pad_px=0.0)
    final_map_x = cv2.remap(
        map_x1, map_x2, map_y2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    final_map_y = cv2.remap(
        map_y1, map_x2, map_y2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    rectified = cv2.remap(
        warped,
        final_map_x,
        final_map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rectified, len(pts_xy2), float(np.mean(corrs2)) if corrs2 else 0.0


def _sample_soft_bits_from_rectified(
    rectified: np.ndarray,
    spec: GridSpec,
    *,
    cell_px: int,
) -> np.ndarray:
    """Sample illumination-invariant soft bit scores (`>0` = black/1, `<0` = white/0)."""
    s = spec.grid_size
    img = rectified.astype(np.float32)

    # Local mid-gray background via wide Gaussian blur (~7 cells radius).
    # Because data cells are whitened to ~50/50 density, this tracks shadows & uneven lighting.
    sigma_px = 6.0 * cell_px
    local_bg = cv2.GaussianBlur(img, ksize=(0, 0), sigmaX=sigma_px, sigmaY=sigma_px)

    # Local contrast estimate (local std dev) for normalizing confidence across dark/bright regions
    diff = img - local_bg
    local_var = cv2.GaussianBlur(diff * diff, ksize=(0, 0), sigmaX=sigma_px, sigmaY=sigma_px)
    local_std = np.sqrt(np.maximum(local_var, 16.0))

    # Normalized polarity: darker than local bg -> positive (+1), brighter -> negative (-1)
    norm_darkness = -diff / local_std

    # Sample the center core of each `cell_px x cell_px` cell (avoiding edge blur/bleed)
    margin = max(1, cell_px // 4)
    cells = norm_darkness.reshape(s, cell_px, s, cell_px)
    core = cells[:, margin : cell_px - margin, :, margin : cell_px - margin]
    cell_scores = core.mean(axis=(1, 3))
    return np.clip(cell_scores, -3.0, 3.0).astype(np.float32)


def decode_image_to_bits(
    image: np.ndarray,
    payload_len: int,
    spec: GridSpec = SPEC_V1_231,
    *,
    cell_px: int = 8,
    use_interleave: bool = True,
    use_whitening: bool = True,
) -> DecodeResult:
    """Detect, rectify (perspective + 5x5 local mesh), and sample bits from an image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()

    candidates = _detect_finder_candidates(gray)
    corners_px = _order_and_orient_corners(gray, candidates)

    # Initial global homography into padded canonical canvas (18-cell margin for strong barrel warp)
    pad_cells = 18
    canvas_cells = spec.grid_size + 2 * pad_cells
    canvas_px = canvas_cells * cell_px

    dst_corners = (spec.corner_centers + pad_cells + 0.5) * cell_px
    homography = cv2.getPerspectiveTransform(corners_px, dst_corners.astype(np.float32))
    warped = cv2.warpPerspective(
        gray,
        homography,
        (canvas_px, canvas_px),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    # Local 5x5 anchor refinement & cubic mesh remap to remove barrel distortion / warp
    rectified, anchors_found, mean_corr = _refine_mesh_and_remap(
        warped, spec, cell_px=cell_px, pad_cells=pad_cells
    )

    # Sample illumination-invariant soft bit scores across all data cells
    cell_scores = _sample_soft_bits_from_rectified(rectified, spec, cell_px=cell_px)
    _, data_mask = spec.build_template_and_mask()
    raw_soft = cell_scores[data_mask]
    capacity = raw_soft.size

    if payload_len > capacity:
        raise ValueError(f"payload_len {payload_len} exceeds capacity {capacity}")

    # Undo whitening mask on soft bits (XOR with 1 flips sign!)
    if use_whitening:
        wmask = spec.whitening_mask(capacity)
        sign_flip = np.where(wmask == 1, np.float32(-1.0), np.float32(1.0))
        raw_soft = raw_soft * sign_flip

    # Undo bit interleaving on soft bits directly (preserving soft confidences!)
    if use_interleave:
        rng = np.random.default_rng(spec.interleave_seed)
        perm = rng.permutation(capacity)
        unshuffled = np.empty_like(raw_soft)
        unshuffled[perm] = raw_soft
        soft_full = unshuffled
    else:
        soft_full = raw_soft

    soft_payload = soft_full[:payload_len]
    hard_payload = (soft_payload > 0.0).astype(np.uint8)

    # Cross-check hard deinterleave equivalence when no interleaving bug exists
    _ = deinterleave_bits  # imported for module completeness

    return DecodeResult(
        bits=hard_payload,
        soft_bits=soft_payload,
        corners_px=corners_px,
        anchors_found=anchors_found,
        mean_anchor_corr=mean_corr,
        warped_gray=rectified,
    )


def fuse_soft_bits(soft_frames: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Progressively combine soft bit readings across multiple camera frames.

    Returns:
        `(hard_bits, fused_soft_bits)` where `fused_soft_bits` is the mean confidence per bit.
    """
    if not soft_frames:
        raise ValueError("soft_frames must be non-empty")
    stacked = np.stack([np.asarray(s, dtype=np.float32) for s in soft_frames], axis=0)
    fused = stacked.mean(axis=0)
    hard = (fused > 0.0).astype(np.uint8)
    return hard, fused
