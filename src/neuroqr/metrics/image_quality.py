"""Bit/token error rates and perceptual image reconstruction metrics."""

from __future__ import annotations

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def bit_error_rate(original: np.ndarray, received: np.ndarray) -> float:
    """Compute fraction of mismatched bits between two bit arrays."""
    a = np.asarray(original, dtype=np.uint8).reshape(-1)
    b = np.asarray(received, dtype=np.uint8).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    if a.size == 0:
        return 0.0
    return float(np.mean(a != b))


def token_error_rate(original: np.ndarray, received: np.ndarray) -> float:
    """Compute fraction of mismatched discrete tokens."""
    a = np.asarray(original).reshape(-1)
    b = np.asarray(received).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    if a.size == 0:
        return 0.0
    return float(np.mean(a != b))


def compute_psnr(reference_rgb: np.ndarray, reconstructed_rgb: np.ndarray) -> float:
    """Compute PSNR (dB) between two uint8 HxWx3 RGB images."""
    if np.array_equal(reference_rgb, reconstructed_rgb):
        return float("inf")
    return float(peak_signal_noise_ratio(reference_rgb, reconstructed_rgb, data_range=255))


def compute_ssim(reference_rgb: np.ndarray, reconstructed_rgb: np.ndarray) -> float:
    """Compute SSIM between two uint8 HxWx3 RGB images."""
    return float(
        structural_similarity(
            reference_rgb,
            reconstructed_rgb,
            data_range=255,
            channel_axis=-1,
        )
    )
