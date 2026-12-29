"""Build static assets for the GitHub Pages web demo (`docs/`)."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from neuroqr.code2d import SPEC_V1_231, encode_bits_to_grid, render_grid_to_image
from neuroqr.coding import tokens_to_bits
from neuroqr.models import prepare_square_rgb


def main() -> None:
    docs_dir = Path("docs")
    models_dir = docs_dir / "models"
    assets_dir = docs_dir / "assets"
    models_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy INT8 ONNX models (25.4 MB + 36.9 MB, both < 50 MB GitHub warning threshold)
    onnx_src = Path("outputs/onnx_export")
    enc_src = onnx_src / "neuroqr_vq_encoder_int8.onnx"
    dec_src = onnx_src / "neuroqr_vq_decoder_int8.onnx"
    if not enc_src.exists() or not dec_src.exists():
        raise FileNotFoundError(
            "INT8 ONNX models not found in outputs/onnx_export/. Run scripts/export_onnx.py first."
        )

    shutil.copy2(enc_src, models_dir / enc_src.name)
    shutil.copy2(dec_src, models_dir / dec_src.name)

    # 2. Export bit-exact SPEC_V1_231 tables (perm: uint16[50000], whitening: uint8[50000])
    spec = SPEC_V1_231
    cap = spec.capacity_bits
    assert cap == 50_000, f"Expected 50,000 capacity bits, got {cap}"
    rng = np.random.default_rng(spec.interleave_seed)
    perm = rng.permutation(cap).astype(np.uint16)
    whitening = spec.whitening_mask(cap).astype(np.uint8)
    spec_bin = assets_dir / "spec_v1_231.bin"
    with open(spec_bin, "wb") as f:
        f.write(perm.tobytes())       # 100,000 bytes (uint16 little-endian)
        f.write(whitening.tobytes())  #  50,000 bytes (uint8 {0, 1})

    # 3. Clean EXIF-free 512x512 sample image (Mochi)
    sample_img = prepare_square_rgb(Image.open("data/samples/mochi_dog.jpg"), size=512)
    sample_jpg = assets_dir / "mochi_sample.jpg"
    sample_img.save(sample_jpg, format="JPEG", quality=92, optimize=True)

    # 4. Pre-encode sample image with INT8 ONNX encoder -> tokens + sample NeuroQR PNG
    ref_rgb = np.asarray(sample_img, dtype=np.uint8)
    img_01 = (ref_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, :, :, :]
    enc_sess = ort.InferenceSession(str(enc_src), providers=["CPUExecutionProvider"])
    tokens = enc_sess.run(None, {"image": img_01})[0][0].astype(np.int32)  # (64, 64)
    (assets_dir / "mochi_tokens.bin").write_bytes(tokens.tobytes())

    bits = tokens_to_bits(tokens, bits_per_token=12, use_gray_code=False)
    grid = encode_bits_to_grid(bits, spec=spec, use_interleave=True, use_whitening=True)
    qr_img = render_grid_to_image(grid, spec=spec, cell_px=6)
    qr_png = assets_dir / "mochi_neuroqr_v1.png"
    qr_img.save(qr_png, format="PNG", optimize=True)

    print("Built docs/ static assets:")
    for p in sorted(list(models_dir.glob("*")) + list(assets_dir.glob("*"))):
        print(f"  {p.as_posix():45s} {p.stat().st_size / 1024:8.1f} KB")


if __name__ == "__main__":
    main()
