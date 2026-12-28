"""Scalar-quantized AutoencoderTiny (TAESD / TAESDXL / TAEF1) codec wrapper."""

from __future__ import annotations

import numpy as np
import torch
from diffusers import AutoencoderTiny
from PIL import Image

from neuroqr.models.base import BaseNeuralCodec


class QuantizedTAESDCodec(BaseNeuralCodec):
    """Ultra-lightweight continuous autoencoder with uniform scalar latent quantization.

    Uses `diffusers.AutoencoderTiny` (~1.2M decoder params / ~5 MB FP32), making it a strong
    candidate for fast offline Android inference.
    """

    def __init__(
        self,
        model: AutoencoderTiny,
        name: str,
        *,
        bits: int = 6,
        latent_min: float = -3.5,
        latent_max: float = 3.5,
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if not 1 <= bits <= 8:
            raise ValueError(f"bits must be in [1, 8], got {bits}")
        if latent_max <= latent_min:
            raise ValueError("latent_max must be greater than latent_min")

        self.model = model.to(device=device, dtype=dtype).eval()
        self.name = name
        self._bits = bits
        self.latent_min = float(latent_min)
        self.latent_max = float(latent_max)
        self.device = torch.device(device)
        self.dtype = dtype

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = "madebyollin/taesdxl",
        *,
        bits: int = 6,
        latent_min: float = -3.5,
        latent_max: float = 3.5,
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
    ) -> QuantizedTAESDCodec:
        model = AutoencoderTiny.from_pretrained(repo_id)
        return cls(
            model=model,
            name=f"{repo_id}@{bits}bit",
            bits=bits,
            latent_min=latent_min,
            latent_max=latent_max,
            device=device,
            dtype=dtype,
        )

    @property
    def codebook_size(self) -> int:
        return 1 << self._bits

    @property
    def bits_per_token(self) -> int:
        return self._bits

    def decoder_param_count(self) -> int:
        return sum(p.numel() for p in self.model.decoder.parameters())

    @torch.inference_mode()
    def encode_latents(self, image: Image.Image) -> np.ndarray:
        """Encode RGB PIL image into raw unquantized latent array `(C, H, W)`."""
        arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device, self.dtype)
        latents = self.model.encode(tensor).latents
        return latents.squeeze(0).float().cpu().numpy()

    def quantize_latents(self, latents: np.ndarray) -> np.ndarray:
        """Uniformly quantize float latents into integer codes in `[0, 2^bits - 1]`."""
        levels = self.codebook_size - 1
        norm = np.clip(
            (latents - self.latent_min) / (self.latent_max - self.latent_min),
            0.0,
            1.0,
        )
        return np.rint(norm * levels).astype(np.int64)

    def dequantize_latents(self, tokens: np.ndarray) -> np.ndarray:
        """Dequantize integer codes back to float latents."""
        levels = self.codebook_size - 1
        tok = np.clip(np.asarray(tokens, dtype=np.float32), 0.0, float(levels))
        return (tok / levels) * (self.latent_max - self.latent_min) + self.latent_min

    def encode(self, image: Image.Image) -> np.ndarray:
        latents = self.encode_latents(image)
        return self.quantize_latents(latents)

    @torch.inference_mode()
    def decode(self, tokens: np.ndarray) -> Image.Image:
        latents = self.dequantize_latents(tokens)
        tensor = torch.from_numpy(latents).unsqueeze(0).to(self.device, self.dtype)
        recon = self.model.decode(tensor).sample
        recon = ((recon.float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
        rgb = recon.squeeze(0).permute(1, 2, 0).cpu().numpy()
        return Image.fromarray(rgb, mode="RGB")
