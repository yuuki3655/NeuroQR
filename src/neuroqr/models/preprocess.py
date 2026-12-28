"""Image preprocessing helpers shared across neural codecs."""

from __future__ import annotations

from PIL import Image, ImageOps


def prepare_square_rgb(image: Image.Image, size: int = 512) -> Image.Image:
    """Apply EXIF orientation, center-crop to square, and Lanczos-resize to `size x size` RGB."""
    img = ImageOps.exif_transpose(image).convert("RGB")
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    cropped = img.crop((left, top, left + side, top + side))
    if cropped.size != (size, size):
        return cropped.resize((size, size), Image.Resampling.LANCZOS)
    return cropped
