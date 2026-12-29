"""Unit tests for Phase 2 2D code generation, OpenCV decoding, mesh warp & multi-frame fusion."""

from __future__ import annotations

import numpy as np
import pytest

from neuroqr.code2d import (
    SPEC_V1_231,
    SPEC_V1_303,
    CameraSimConfig,
    decode_image_to_bits,
    encode_bits_to_grid,
    fuse_soft_bits,
    render_grid_to_image,
    simulate_camera_capture,
)
from neuroqr.metrics import bit_error_rate


def test_grid_spec_capacities_and_symmetry() -> None:
    assert SPEC_V1_231.grid_size == 231
    assert SPEC_V1_231.capacity_bits == 50_000
    assert SPEC_V1_231.capacity_bits >= 49_152  # Fits VQ-f8 (64*64*12)

    assert SPEC_V1_303.grid_size == 303
    assert SPEC_V1_303.capacity_bits == 88_448  # ~10.80 KB


def test_clean_roundtrip_zero_ber() -> None:
    rng = np.random.default_rng(1234)
    payload = rng.integers(0, 2, size=49_152, dtype=np.uint8)

    grid = encode_bits_to_grid(payload, SPEC_V1_231)
    img = np.asarray(render_grid_to_image(grid, SPEC_V1_231, cell_px=6), dtype=np.uint8)

    decoded = decode_image_to_bits(img, payload_len=payload.size, spec=SPEC_V1_231)
    assert decoded.anchors_found == 49
    assert bit_error_rate(payload, decoded.bits) == 0.0


@pytest.mark.parametrize("rot_deg", [90.0, 180.0, 270.0, 23.0])
def test_rotation_and_tilt_recovery(rot_deg: float) -> None:
    rng = np.random.default_rng(99)
    payload = rng.integers(0, 2, size=49_152, dtype=np.uint8)
    grid = encode_bits_to_grid(payload, SPEC_V1_231)
    img = np.asarray(render_grid_to_image(grid, SPEC_V1_231, cell_px=8), dtype=np.uint8)

    captured = simulate_camera_capture(
        img,
        CameraSimConfig(
            output_size=2200,
            code_scale=0.72,
            rotation_deg=rot_deg,
            tilt_x_deg=12.0,
            tilt_y_deg=-10.0,
            blur_sigma=0.6,
            noise_std=4.0,
            seed=7,
        ),
    )
    decoded = decode_image_to_bits(captured, payload_len=payload.size, spec=SPEC_V1_231)
    ber = bit_error_rate(payload, decoded.bits)
    assert ber < 0.005, f"BER too high at rotation {rot_deg} deg: {ber:.4f}"


def test_barrel_distortion_shadow_glare_and_multiframe_fusion() -> None:
    rng = np.random.default_rng(555)
    payload = rng.integers(0, 2, size=49_152, dtype=np.uint8)
    grid = encode_bits_to_grid(payload, SPEC_V1_231)
    img = np.asarray(render_grid_to_image(grid, SPEC_V1_231, cell_px=8), dtype=np.uint8)

    # Simulate 5 shaky, noisy, slightly out-of-focus camera frames with moving glare & barrel warp
    soft_frames: list[np.ndarray] = []
    single_bers: list[float] = []
    for f in range(5):
        cap = simulate_camera_capture(
            img,
            CameraSimConfig(
                output_size=1800,
                code_scale=0.74,
                rotation_deg=-8.0 + f * 3.5,
                tilt_x_deg=14.0 - f * 2.0,
                tilt_y_deg=10.0 - f * 2.5,
                barrel_k1=-0.22,
                shadow_strength=0.45,
                blur_sigma=1.1,
                noise_std=14.0,
                glare_radius_frac=0.05,
                glare_strength=0.85,
                jpeg_quality=75,
                seed=100 + f,
            ),
        )
        res = decode_image_to_bits(cap, payload_len=payload.size, spec=SPEC_V1_231)
        single_bers.append(bit_error_rate(payload, res.bits))
        soft_frames.append(res.soft_bits)

    fused_bits, _ = fuse_soft_bits(soft_frames)
    fused_ber = bit_error_rate(payload, fused_bits)

    assert np.mean(single_bers) < 0.05
    assert fused_ber < min(single_bers), (
        f"Fusion ({fused_ber:.4f}) should beat best single frame ({min(single_bers):.4f})"
    )
    assert fused_ber < 0.005
