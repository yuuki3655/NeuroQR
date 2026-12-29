"""Export VQ-f8 (with BinTree-PCA baked into the codebook) to FP32/FP16/INT8 ONNX and benchmark."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import VQModel
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.transformers.float16 import convert_float_to_float16
from PIL import Image

from neuroqr.coding import bits_to_tokens, compute_binary_tree_mapping, tokens_to_bits
from neuroqr.metrics import compute_psnr, compute_ssim
from neuroqr.models import prepare_square_rgb
from neuroqr.noise import inject_bit_flips


class VQEncoderExportWrapper(nn.Module):
    """Self-contained VQ-f8 encoder outputting BinTree-PCA sorted int32 tokens `[1, H/8, W/8]`."""

    def __init__(self, vq: VQModel, sorted_codebook: torch.Tensor) -> None:
        super().__init__()
        self.encoder = vq.encoder
        self.quant_conv = vq.quant_conv
        self.register_buffer("codebook", sorted_codebook.float())
        self.register_buffer("codebook_norm2", (sorted_codebook.float() ** 2).sum(dim=1))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        # Input: float32 [1, 3, H, W] in [0, 1]
        x = image * 2.0 - 1.0
        h = self.encoder(x)
        if self.quant_conv is not None:
            h = self.quant_conv(h)
        _, d, lh, lw = h.shape
        z = h.permute(0, 2, 3, 1).reshape(-1, d)
        z_norm2 = (z * z).sum(dim=1, keepdim=True)
        dist = z_norm2 + self.codebook_norm2.unsqueeze(0) - 2.0 * torch.matmul(z, self.codebook.T)
        indices = torch.argmin(dist, dim=1).to(torch.int32)
        return indices.reshape(1, lh, lw)


class VQDecoderExportWrapper(nn.Module):
    """Self-contained VQ-f8 decoder taking BinTree-PCA sorted int32 tokens `[1, H/8, W/8]`."""

    def __init__(self, vq: VQModel, sorted_codebook: torch.Tensor) -> None:
        super().__init__()
        self.post_quant_conv = vq.post_quant_conv
        self.decoder = vq.decoder
        self.register_buffer("codebook", sorted_codebook.float())

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # Input: int32 [1, lh, lw] in [0, 4095] -> Output: float32 [1, 3, H, W] in [0, 1]
        z_q = F.embedding(tokens.long(), self.codebook).permute(0, 3, 1, 2).contiguous()
        if self.post_quant_conv is not None:
            z_q = self.post_quant_conv(z_q)
        recon = self.decoder(z_q)
        return torch.clamp((recon + 1.0) * 0.5, 0.0, 1.0)


def export_fp32_onnx(
    module: nn.Module,
    dummy_input: torch.Tensor,
    out_path: Path,
    input_name: str,
    output_name: str,
) -> None:
    """Export a PyTorch module into a single self-contained FP32 ONNX file (opset 17)."""
    module.eval().cpu()
    torch.onnx.export(
        module,
        (dummy_input.cpu(),),
        str(out_path),
        input_names=[input_name],
        output_names=[output_name],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    # Ensure everything is packed into one standalone .onnx file (no external data sidecar)
    model = onnx.load(str(out_path))
    onnx.checker.check_model(model)
    onnx.save_model(model, str(out_path), save_as_external_data=False)


def convert_to_fp16(src_fp32: Path, dst_fp16: Path) -> None:
    model = onnx.load(str(src_fp32))
    model_fp16 = convert_float_to_float16(model, keep_io_types=True)
    onnx.save_model(model_fp16, str(dst_fp16), save_as_external_data=False)


def convert_to_int8(src_fp32: Path, dst_int8: Path) -> None:
    quantize_dynamic(
        model_input=str(src_fp32),
        model_output=str(dst_int8),
        weight_type=QuantType.QUInt8,
    )


def run_ort_pair(
    enc_path: Path,
    dec_path: Path,
    img_01: np.ndarray,
    ref_rgb: np.ndarray,
) -> tuple[dict[str, float], Image.Image, Image.Image]:
    """Benchmark an (encoder, decoder) ONNX pair on CPU at BER 0% and BER 3%."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    enc_sess = ort.InferenceSession(
        str(enc_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    dec_sess = ort.InferenceSession(
        str(dec_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )

    # Warm-up
    tokens = enc_sess.run(None, {"image": img_01})[0]
    _ = dec_sess.run(None, {"tokens": tokens})[0]

    t0 = time.perf_counter()
    tokens = enc_sess.run(None, {"image": img_01})[0]
    enc_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    recon_0 = dec_sess.run(None, {"tokens": tokens})[0]
    dec_ms = (time.perf_counter() - t0) * 1000.0

    # Inject 3% BER directly on the already-BinTree-PCA-sorted tokens!
    bits = tokens_to_bits(tokens[0], bits_per_token=12, use_gray_code=False)
    noisy_bits = inject_bit_flips(bits, ber=0.03, seed=42)
    noisy_tok = bits_to_tokens(
        noisy_bits, bits_per_token=12, shape=tokens[0].shape, use_gray_code=False
    ).astype(np.int32)[None, :, :]
    recon_3 = dec_sess.run(None, {"tokens": noisy_tok})[0]

    def _to_rgb(x: np.ndarray) -> np.ndarray:
        return np.clip(np.rint(x[0].transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)

    rgb0 = _to_rgb(recon_0)
    rgb3 = _to_rgb(recon_3)

    stats = {
        "enc_mb": enc_path.stat().st_size / (1024**2),
        "dec_mb": dec_path.stat().st_size / (1024**2),
        "total_mb": (enc_path.stat().st_size + dec_path.stat().st_size) / (1024**2),
        "enc_cpu_ms": enc_ms,
        "dec_cpu_ms": dec_ms,
        "psnr_0pct": compute_psnr(ref_rgb, rgb0),
        "ssim_0pct": compute_ssim(ref_rgb, rgb0),
        "psnr_3pct": compute_psnr(ref_rgb, rgb3),
        "ssim_3pct": compute_ssim(ref_rgb, rgb3),
    }
    return stats, Image.fromarray(rgb0), Image.fromarray(rgb3)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export VQ-f8 BinTree-PCA ONNX models.")
    parser.add_argument("--image", type=Path, default=Path("data/samples/mochi_dog.jpg"))
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/onnx_export"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ref_img = prepare_square_rgb(Image.open(args.image), size=args.size)
    ref_rgb = np.asarray(ref_img, dtype=np.uint8)
    img_01 = (ref_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, :, :, :]

    print("Loading microsoft/vq-diffusion-ithq (vqvae) and computing BinTree-PCA codebook...")
    vq = VQModel.from_pretrained("microsoft/vq-diffusion-ithq", subfolder="vqvae").eval().cpu()
    raw_emb = vq.quantize.embedding.weight.detach().float().cpu().numpy()
    tree_map = compute_binary_tree_mapping(raw_emb)
    sorted_cb = torch.from_numpy(raw_emb[tree_map.new_to_orig]).float()

    enc_mod = VQEncoderExportWrapper(vq, sorted_cb)
    dec_mod = VQDecoderExportWrapper(vq, sorted_cb)

    # Verify PyTorch wrapper outputs match before export
    with torch.inference_mode():
        pt_tok = enc_mod(torch.from_numpy(img_01))
        pt_rec = dec_mod(pt_tok)
        pt_rgb = np.clip(np.rint(pt_rec[0].permute(1, 2, 0).numpy() * 255.0), 0, 255).astype(
            np.uint8
        )
        psnr_pt = compute_psnr(ref_rgb, pt_rgb)
        ssim_pt = compute_ssim(ref_rgb, pt_rgb)
        print(
            f"PyTorch wrapper check: tokens={tuple(pt_tok.shape)}, "
            f"PSNR={psnr_pt:.2f} dB / SSIM={ssim_pt:.3f}"
        )

    # 1. Export FP32 ONNX
    enc_fp32 = args.output_dir / "neuroqr_vq_encoder_fp32.onnx"
    dec_fp32 = args.output_dir / "neuroqr_vq_decoder_fp32.onnx"
    print("Exporting FP32 ONNX (Encoder & Decoder)...")
    export_fp32_onnx(enc_mod, torch.from_numpy(img_01), enc_fp32, "image", "tokens")
    export_fp32_onnx(dec_mod, pt_tok, dec_fp32, "tokens", "image")

    # 2. Convert FP16 ONNX
    enc_fp16 = args.output_dir / "neuroqr_vq_encoder_fp16.onnx"
    dec_fp16 = args.output_dir / "neuroqr_vq_decoder_fp16.onnx"
    print("Converting to FP16 ONNX...")
    convert_to_fp16(enc_fp32, enc_fp16)
    convert_to_fp16(dec_fp32, dec_fp16)

    # 3. Convert INT8 (Dynamic QUInt8) ONNX
    enc_int8 = args.output_dir / "neuroqr_vq_encoder_int8.onnx"
    dec_int8 = args.output_dir / "neuroqr_vq_decoder_int8.onnx"
    print("Quantizing to INT8 (QUInt8) ONNX...")
    convert_to_int8(enc_fp32, enc_int8)
    convert_to_int8(dec_fp32, dec_int8)

    # 4. Benchmark all 3 variants on ONNX Runtime CPU
    variants = [
        ("FP32", enc_fp32, dec_fp32),
        ("FP16", enc_fp16, dec_fp16),
        ("INT8", enc_int8, dec_int8),
    ]
    report: dict[str, dict[str, float]] = {}
    vis_rows: list[tuple[str, dict[str, float], Image.Image, Image.Image]] = []

    print("\n=== ONNX Export & Quantization Benchmark (ONNX Runtime CPU, 512x512) ===")
    print(
        f"{'Variant':7s} | {'Enc MB':>6s} | {'Dec MB':>6s} | {'Tot MB':>6s} | "
        f"{'Enc ms':>7s} | {'Dec ms':>7s} | {'0% PSNR/SSIM':>13s} | {'3% PSNR/SSIM':>13s}"
    )
    print("-" * 88)
    for name, ep, dp in variants:
        stats, img0, img3 = run_ort_pair(ep, dp, img_01, ref_rgb)
        report[name] = stats
        vis_rows.append((name, stats, img0, img3))
        print(
            f"{name:7s} | {stats['enc_mb']:6.1f} | {stats['dec_mb']:6.1f} | "
            f"{stats['total_mb']:6.1f} | {stats['enc_cpu_ms']:7.0f} | "
            f"{stats['dec_cpu_ms']:7.0f} | "
            f"{stats['psnr_0pct']:5.2f} / {stats['ssim_0pct']:.3f} | "
            f"{stats['psnr_3pct']:5.2f} / {stats['ssim_3pct']:.3f}"
        )

    # Save visual comparison grid
    fig, axes = plt.subplots(len(vis_rows), 3, figsize=(9.5, len(vis_rows) * 3.2))
    for r, (name, st, img0, img3) in enumerate(vis_rows):
        axes[r, 0].imshow(ref_img)
        axes[r, 0].set_title(
            f"{name} ({st['enc_mb']:.1f} + {st['dec_mb']:.1f} MB)\nOriginal 512×512",
            fontsize=8.5,
        )
        axes[r, 0].axis("off")

        axes[r, 1].imshow(img0)
        axes[r, 1].set_title(
            f"BER 0% (Clean)\nPSNR {st['psnr_0pct']:.2f} / SSIM {st['ssim_0pct']:.3f}",
            fontsize=8.5,
        )
        axes[r, 1].axis("off")

        axes[r, 2].imshow(img3)
        axes[r, 2].set_title(
            f"BER 3% (No ECC)\nPSNR {st['psnr_3pct']:.2f} / SSIM {st['ssim_3pct']:.3f}",
            fontsize=8.5,
        )
        axes[r, 2].axis("off")

    fig.suptitle(
        "VQ-f8 BinTree-PCA ONNX Quantization Quality Check (FP32 / FP16 / INT8)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(args.output_dir / "onnx_quant_compare.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    with open(args.output_dir / "onnx_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved ONNX models and report to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
