"""HuggingFace Diffusers VQModel wrapper (VQ-VAE / VQGAN)."""

from __future__ import annotations

import math

import numpy as np
import torch
from diffusers import VQModel
from PIL import Image

from neuroqr.models.base import BaseNeuralCodec


class VQModelCodec(BaseNeuralCodec):
    """Discrete VQ-VAE codec backed by `diffusers.VQModel`."""

    def __init__(
        self,
        model: VQModel,
        name: str,
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.model = model.to(device=device, dtype=dtype).eval()
        self.name = name
        self.device = torch.device(device)
        self.dtype = dtype
        self._codebook_size = int(self.model.config.num_vq_embeddings)
        self._bits_per_token = int(math.ceil(math.log2(self._codebook_size)))

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        *,
        subfolder: str | None = "vqvae",
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
    ) -> VQModelCodec:
        kwargs = {"subfolder": subfolder} if subfolder else {}
        model = VQModel.from_pretrained(repo_id, **kwargs)
        return cls(model=model, name=repo_id, device=device, dtype=dtype)

    @property
    def codebook_size(self) -> int:
        return self._codebook_size

    @property
    def bits_per_token(self) -> int:
        return self._bits_per_token

    @property
    def codebook_embeddings(self) -> np.ndarray:
        """Return codebook weight matrix of shape `(K, D)` as float32 numpy array."""
        return self.model.quantize.embedding.weight.detach().float().cpu().numpy()

    def decoder_param_count(self) -> int:
        """Count parameters required on the decoder side (decoder + post_quant_conv + codebook)."""
        modules = [self.model.decoder, self.model.quantize]
        if self.model.post_quant_conv is not None:
            modules.append(self.model.post_quant_conv)
        return sum(p.numel() for m in modules for p in m.parameters())

    @torch.inference_mode()
    def encode(self, image: Image.Image) -> np.ndarray:
        arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device, self.dtype)

        h = self.model.encoder(tensor)
        if self.model.quant_conv is not None:
            h = self.model.quant_conv(h)
        _, _, info = self.model.quantize(h)
        indices = info[2]
        _, _, lh, lw = h.shape
        return indices.reshape(lh, lw).cpu().numpy().astype(np.int64)

    @torch.inference_mode()
    def decode(self, tokens: np.ndarray) -> Image.Image:
        tok = np.asarray(tokens, dtype=np.int64)
        if tok.ndim != 2:
            raise ValueError(f"Expected 2D token grid, got shape {tok.shape}")
        lh, lw = tok.shape
        # Clamp safely in case codebook_size is non-power-of-2
        tok = np.clip(tok, 0, self._codebook_size - 1)
        idx_tensor = torch.from_numpy(tok.reshape(-1)).to(self.device)
        z_q = self.model.quantize.get_codebook_entry(
            idx_tensor, shape=(1, lh, lw, self.model.quantize.vq_embed_dim)
        )
        if self.model.post_quant_conv is not None:
            z_q = self.model.post_quant_conv(z_q)
        recon = self.model.decoder(z_q)
        recon = ((recon.float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
        rgb = recon.squeeze(0).permute(1, 2, 0).cpu().numpy()
        return Image.fromarray(rgb, mode="RGB")
