"""Phase 2: NeuroQR 2D dot-code specification, generator, OpenCV reader & optical simulator."""

from neuroqr.code2d.decoder import DecodeResult, decode_image_to_bits, fuse_soft_bits
from neuroqr.code2d.encoder import encode_bits_to_grid, render_grid_to_image
from neuroqr.code2d.optical_sim import CameraSimConfig, simulate_camera_capture
from neuroqr.code2d.spec import (
    SPEC_V1_231,
    SPEC_V1_303,
    GridSpec,
    make_alignment_pattern,
    make_finder_pattern,
)

__all__ = [
    "GridSpec",
    "SPEC_V1_231",
    "SPEC_V1_303",
    "make_finder_pattern",
    "make_alignment_pattern",
    "encode_bits_to_grid",
    "render_grid_to_image",
    "DecodeResult",
    "decode_image_to_bits",
    "fuse_soft_bits",
    "CameraSimConfig",
    "simulate_camera_capture",
]
