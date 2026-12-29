"""Realistic optical camera degradation simulator for testing the 2D code OpenCV reader."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraSimConfig:
    """Parameters simulating smartphone camera capture of a printed or screen-displayed 2D code."""

    output_size: int = 2000
    code_scale: float = 0.78          # Fraction of output frame occupied by the code
    rotation_deg: float = 0.0         # In-plane rotation (supports 0..360 deg)
    tilt_x_deg: float = 0.0           # 3D pitch tilt (degrees)
    tilt_y_deg: float = 0.0           # 3D yaw tilt (degrees)
    barrel_k1: float = 0.0            # Radial lens distortion (negative = barrel, e.g. -0.22)
    shadow_strength: float = 0.0      # Diagonal illumination shadow gradient [0.0, 0.7]
    blur_sigma: float = 0.0           # Optical defocus Gaussian blur sigma (px)
    noise_std: float = 0.0            # Camera sensor Gaussian noise std (in [0, 255])
    glare_radius_frac: float = 0.0    # Specular white glare spot radius (fraction of output_size)
    glare_strength: float = 0.0       # Specular glare intensity [0.0, 1.0]
    jpeg_quality: int | None = None   # Optional camera JPEG re-compression quality (e.g. 75)
    seed: int = 42


def _build_3d_homography(
    src_w: int,
    src_h: int,
    dst_size: int,
    *,
    code_scale: float,
    rotation_deg: float,
    tilt_x_deg: float,
    tilt_y_deg: float,
) -> np.ndarray:
    """Project a flat 2D code plane through a virtual 3D pinhole camera."""
    f = float(dst_size) * 1.4
    z_dist = f / code_scale

    # Source corners centered around origin in normalized plane coordinates [-0.5, 0.5]
    rx = np.deg2rad(tilt_x_deg)
    ry = np.deg2rad(tilt_y_deg)
    rz = np.deg2rad(rotation_deg)

    rot_x = np.array(
        [[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]], dtype=np.float64
    )
    rot_y = np.array(
        [[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]], dtype=np.float64
    )
    rot_z = np.array(
        [[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]], dtype=np.float64
    )
    rot = rot_z @ rot_y @ rot_x

    half = float(dst_size) / 2.0
    src_pts = np.array(
        [[0.0, 0.0], [src_w, 0.0], [src_w, src_h], [0.0, src_h]], dtype=np.float32
    )
    plane_pts = np.array(
        [[-half, -half, 0.0], [half, -half, 0.0], [half, half, 0.0], [-half, half, 0.0]],
        dtype=np.float64,
    )

    dst_pts = []
    for pt in plane_pts:
        p3 = rot @ pt
        p3[2] += z_dist
        u = f * (p3[0] / p3[2]) + half
        v = f * (p3[1] / p3[2]) + half
        dst_pts.append([u, v])

    return cv2.getPerspectiveTransform(src_pts, np.array(dst_pts, dtype=np.float32))


def _apply_radial_distortion(img: np.ndarray, k1: float) -> np.ndarray:
    """Apply radial lens distortion (`k1 < 0` produces barrel distortion)."""
    if abs(k1) < 1e-6:
        return img
    h, w = img.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    max_r = min(cx, cy)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx - cx) / max_r
    yn = (yy - cy) / max_r
    r2 = xn * xn + yn * yn
    # Inverse mapping factor: sample from `(1 - k1 * r2)` so negative k1 bulges outward (barrel)
    scale = 1.0 - k1 * r2
    map_x = (xn * scale * max_r + cx).astype(np.float32)
    map_y = (yn * scale * max_r + cy).astype(np.float32)
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderValue=210)


def simulate_camera_capture(code_gray: np.ndarray, cfg: CameraSimConfig) -> np.ndarray:
    """Apply realistic 3D perspective, lens barrel distortion, shadow, glare, blur, and noise."""
    rng = np.random.default_rng(cfg.seed)
    src = code_gray.astype(np.uint8)
    sh, sw = src.shape[:2]

    # 1. 3D perspective & rotation onto textured off-white background (e.g. desk/paper)
    homography = _build_3d_homography(
        sw,
        sh,
        cfg.output_size,
        code_scale=cfg.code_scale,
        rotation_deg=cfg.rotation_deg,
        tilt_x_deg=cfg.tilt_x_deg,
        tilt_y_deg=cfg.tilt_y_deg,
    )
    warped = cv2.warpPerspective(
        src,
        homography,
        (cfg.output_size, cfg.output_size),
        flags=cv2.INTER_AREA if cfg.output_size < sw else cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=205,
    )

    # 2. Lens barrel distortion
    distorted = _apply_radial_distortion(warped, cfg.barrel_k1)

    # 3. Real-world ink/paper dynamic range (black ink ~25, paper ~235)
    frame = distorted.astype(np.float32)
    frame = 22.0 + (frame / 255.0) * 213.0

    # 4. Uneven illumination / diagonal shadow gradient
    if cfg.shadow_strength > 0.0:
        h, w = frame.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        angle = rng.uniform(0.0, 2.0 * np.pi)
        grad = (xx / w - 0.5) * np.cos(angle) + (yy / h - 0.5) * np.sin(angle)
        # Normalize roughly to [0, 1]
        grad_01 = np.clip(grad + 0.5, 0.0, 1.0)
        illum = 1.0 - cfg.shadow_strength * grad_01
        frame *= illum

    # 5. Localized white specular glare spot
    if cfg.glare_radius_frac > 0.0 and cfg.glare_strength > 0.0:
        h, w = frame.shape
        gy = rng.uniform(0.28, 0.72) * h
        gx = rng.uniform(0.28, 0.72) * w
        sigma = cfg.glare_radius_frac * min(h, w)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        spot = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * sigma * sigma))
        frame = frame + cfg.glare_strength * 255.0 * spot

    # 6. Optical defocus blur
    if cfg.blur_sigma > 0.0:
        frame = cv2.GaussianBlur(frame, ksize=(0, 0), sigmaX=cfg.blur_sigma, sigmaY=cfg.blur_sigma)

    # 7. Camera sensor noise
    if cfg.noise_std > 0.0:
        frame = frame + rng.normal(0.0, cfg.noise_std, size=frame.shape).astype(np.float32)

    out = np.clip(frame, 0.0, 255.0).round().astype(np.uint8)

    # 8. Optional camera JPEG compression
    if cfg.jpeg_quality is not None:
        ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg.jpeg_quality)])
        if ok:
            decoded = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
            if decoded is not None:
                out = decoded

    return out
