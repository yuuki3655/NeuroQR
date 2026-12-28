"""Abstract interface for discrete neural image codecs (VQ-VAE, VQGAN, etc.)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from PIL import Image


class BaseNeuralCodec(ABC):
    """Common interface for Phase 1 discrete token image codecs."""

    @property
    @abstractmethod
    def codebook_size(self) -> int:
        """Number of discrete entries in the codebook."""

    @property
    @abstractmethod
    def bits_per_token(self) -> int:
        """Number of bits required to represent one token index."""

    @abstractmethod
    def encode(self, image: Image.Image) -> np.ndarray:
        """Encode an RGB PIL image into a 2D integer grid of token indices."""

    @abstractmethod
    def decode(self, tokens: np.ndarray) -> Image.Image:
        """Decode a 2D integer grid of token indices back into an RGB PIL image."""
