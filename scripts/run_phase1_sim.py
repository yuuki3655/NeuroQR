"""Phase 1 simulation: compare VQ-VAE and quantized TAESD under bit-flip & burst noise."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from neuroqr.coding import (
    CodebookMapping,
    bits_to_tokens,
    compute_binary_tree_mapping,
    compute_pca_1d_mapping,
    deinterleave_bits,
    expected_single_bit_flip_l2,
    interleave_bits,
    tokens_to_bits,
)
from neuroqr.metrics import bit_error_rate, compute_psnr, compute_ssim, token_error_rate
from neuroqr.models import BaseNeuralCodec, QuantizedTAESDCodec, VQModelCodec, prepare_square_rgb
from neuroqr.noise import inject_bit_flips, inject_spatial_burst

DEFAULT_BERS = [0.0, 0.001, 0.005, 0.01, 0.02, 0.03, 0.05, 0.10]
GRID_BERS = [0.0, 0.005, 0.01, 0.03, 0.05, 0.10]


@dataclass
class BerPoint:
    target_ber: float
    observed_ber: float
    ter: float
    psnr: float
    ssim: float
    decode_ms: float


@dataclass
class ExperimentResult:
    label: str
    codec_name: str
    coding_mode: str
    image_size: int
    token_shape: list[int]
    bits_per_token: int
    total_bits: int
    payload_kb: float
    equivalent_grid_side: int
    decoder_params: int
    decoder_fp16_mb: float
    points: list[BerPoint]


def evaluate_ber_sweep(
    codec: BaseNeuralCodec,
    image: Image.Image,
    *,
    label: str,
    coding_mode: str,
    bers: list[float],
    use_gray_code: bool = False,
    mapping: CodebookMapping | None = None,
    seed: int = 42,
) -> tuple[ExperimentResult, dict[float, Image.Image]]:
    """Run encode -> bit-flip noise -> decode sweep across BER levels."""
    ref_rgb = np.asarray(image, dtype=np.uint8)
    raw_tokens = codec.encode(image)
    mapped_tokens = mapping.encode_indices(raw_tokens) if mapping is not None else raw_tokens
    bits = tokens_to_bits(
        mapped_tokens,
        bits_per_token=codec.bits_per_token,
        use_gray_code=use_gray_code,
    )

    # Warm up GPU decoder once
    _ = codec.decode(raw_tokens)

    points: list[BerPoint] = []
    recons: dict[float, Image.Image] = {}

    for i, ber in enumerate(bers):
        noisy_bits = inject_bit_flips(bits, ber=ber, seed=seed + i)
        obs_ber = bit_error_rate(bits, noisy_bits)
        noisy_mapped = bits_to_tokens(
            noisy_bits,
            bits_per_token=codec.bits_per_token,
            shape=raw_tokens.shape,
            use_gray_code=use_gray_code,
        )
        noisy_tokens = (
            mapping.decode_indices(noisy_mapped) if mapping is not None else noisy_mapped
        )
        ter = token_error_rate(raw_tokens, noisy_tokens)

        t0 = time.perf_counter()
        recon_img = codec.decode(noisy_tokens)
        decode_ms = (time.perf_counter() - t0) * 1000.0

        recon_rgb = np.asarray(recon_img, dtype=np.uint8)
        psnr = compute_psnr(ref_rgb, recon_rgb)
        ssim = compute_ssim(ref_rgb, recon_rgb)

        points.append(
            BerPoint(
                target_ber=ber,
                observed_ber=obs_ber,
                ter=ter,
                psnr=psnr,
                ssim=ssim,
                decode_ms=decode_ms,
            )
        )
        if ber in GRID_BERS:
            recons[ber] = recon_img

    decoder_params = codec.decoder_param_count()  # type: ignore[attr-defined]
    total_bits = int(bits.size)
    result = ExperimentResult(
        label=label,
        codec_name=getattr(codec, "name", codec.__class__.__name__),
        coding_mode=coding_mode,
        image_size=image.size[0],
        token_shape=list(raw_tokens.shape),
        bits_per_token=codec.bits_per_token,
        total_bits=total_bits,
        payload_kb=total_bits / 8.0 / 1024.0,
        equivalent_grid_side=int(math.ceil(math.sqrt(total_bits))),
        decoder_params=decoder_params,
        decoder_fp16_mb=(decoder_params * 2) / (1024**2),
        points=points,
    )
    return result, recons


def evaluate_burst_interleaving(
    codec: BaseNeuralCodec,
    image: Image.Image,
    *,
    use_gray_code: bool = True,
    mapping: CodebookMapping | None = None,
    patch_ratio: float = 0.20,
    seed: int = 100,
) -> dict[str, tuple[Image.Image, float, float, float]]:
    """Compare spatial burst corruption (smudge/glare) without vs with bit interleaving."""
    ref_rgb = np.asarray(image, dtype=np.uint8)
    raw_tokens = codec.encode(image)
    mapped_tokens = mapping.encode_indices(raw_tokens) if mapping is not None else raw_tokens
    bits = tokens_to_bits(
        mapped_tokens,
        bits_per_token=codec.bits_per_token,
        use_gray_code=use_gray_code,
    )
    side = int(math.ceil(math.sqrt(bits.size)))
    padded_len = side * side
    patch_size = max(4, int(round(side * patch_ratio)))

    out: dict[str, tuple[Image.Image, float, float, float]] = {}
    for interleaved in (False, True):
        tx_bits = interleave_bits(bits, seed=seed) if interleaved else bits
        padded = np.zeros(padded_len, dtype=np.uint8)
        padded[: bits.size] = tx_bits
        grid = padded.reshape(side, side)

        corrupted_grid = inject_spatial_burst(
            grid,
            patch_size=patch_size,
            num_patches=1,
            mode="ones",
            seed=seed,
        )
        rx_bits = corrupted_grid.reshape(-1)[: bits.size]
        if interleaved:
            rx_bits = deinterleave_bits(rx_bits, seed=seed)

        obs_ber = bit_error_rate(bits, rx_bits)
        rx_mapped = bits_to_tokens(
            rx_bits,
            bits_per_token=codec.bits_per_token,
            shape=raw_tokens.shape,
            use_gray_code=use_gray_code,
        )
        rx_tokens = mapping.decode_indices(rx_mapped) if mapping is not None else rx_mapped
        recon = codec.decode(rx_tokens)
        recon_rgb = np.asarray(recon, dtype=np.uint8)
        key = "interleaved" if interleaved else "no_interleave"
        out[key] = (
            recon,
            obs_ber,
            compute_psnr(ref_rgb, recon_rgb),
            compute_ssim(ref_rgb, recon_rgb),
        )
    return out


def save_comparison_grid(
    reference: Image.Image,
    results: list[ExperimentResult],
    recons_by_label: dict[str, dict[float, Image.Image]],
    out_path: Path,
) -> None:
    """Save a multi-row visual grid: rows = model/coding configs, cols = Reference + BER levels."""
    n_rows = len(results)
    n_cols = 1 + len(GRID_BERS)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.5, n_rows * 2.7))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, res in enumerate(results):
        pt_map = {p.target_ber: p for p in res.points}
        axes[r, 0].imshow(reference)
        axes[r, 0].set_title(
            f"{res.label}\n({res.payload_kb:.1f} KB, {res.equivalent_grid_side}²)",
            fontsize=8,
        )
        axes[r, 0].axis("off")

        for c, ber in enumerate(GRID_BERS, start=1):
            img = recons_by_label[res.label][ber]
            pt = pt_map[ber]
            axes[r, c].imshow(img)
            axes[r, c].set_title(
                f"BER {ber * 100:.1f}%\nPSNR {pt.psnr:.1f} / SSIM {pt.ssim:.2f}",
                fontsize=8,
            )
            axes[r, c].axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_ber_curves(results: list[ExperimentResult], out_path: Path) -> None:
    """Plot PSNR and SSIM vs BER curves for all experiments."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for res in results:
        xs = [p.target_ber * 100.0 for p in res.points]
        psnrs = [p.psnr for p in res.points]
        ssims = [p.ssim for p in res.points]
        ax1.plot(xs, psnrs, marker="o", label=f"{res.label} ({res.payload_kb:.1f}KB)")
        ax2.plot(xs, ssims, marker="o", label=f"{res.label} ({res.payload_kb:.1f}KB)")

    ax1.set_title("PSNR vs Bit Error Rate")
    ax1.set_xlabel("Bit Error Rate (%)")
    ax1.set_ylabel("PSNR (dB)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.set_title("SSIM vs Bit Error Rate")
    ax2.set_xlabel("Bit Error Rate (%)")
    ax2.set_ylabel("SSIM")
    ax2.set_ylim(0.0, 1.0)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_burst_comparison(
    reference: Image.Image,
    burst_results: dict[str, dict[str, tuple[Image.Image, float, float, float]]],
    out_path: Path,
) -> None:
    """Visualize 2D spatial burst smudge recovery without vs with interleaving."""
    labels = list(burst_results.keys())
    fig, axes = plt.subplots(len(labels), 3, figsize=(9, len(labels) * 3.1))
    if len(labels) == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, label in enumerate(labels):
        no_int = burst_results[label]["no_interleave"]
        with_int = burst_results[label]["interleaved"]

        axes[r, 0].imshow(reference)
        axes[r, 0].set_title(f"{label}\nReference", fontsize=9)
        axes[r, 0].axis("off")

        axes[r, 1].imshow(no_int[0])
        axes[r, 1].set_title(
            f"Burst (No Interleave)\nBER {no_int[1] * 100:.1f}% | "
            f"PSNR {no_int[2]:.1f} / SSIM {no_int[3]:.2f}",
            fontsize=8,
        )
        axes[r, 1].axis("off")

        axes[r, 2].imshow(with_int[0])
        axes[r, 2].set_title(
            f"Burst (With Interleave)\nBER {with_int[1] * 100:.1f}% | "
            f"PSNR {with_int[2]:.1f} / SSIM {with_int[3]:.2f}",
            fontsize=8,
        )
        axes[r, 2].axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NeuroQR Phase 1 noise-resilience simulation.")
    parser.add_argument("--image", type=Path, default=Path("data/samples/mochi_dog.jpg"))
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/phase1_mochi"))
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_img = Image.open(args.image)
    ref_img = prepare_square_rgb(raw_img, size=args.size)
    ref_img.save(args.output_dir / "reference.png")

    results: list[ExperimentResult] = []
    recons_by_label: dict[str, dict[float, Image.Image]] = {}
    burst_results: dict[str, dict[str, tuple[Image.Image, float, float, float]]] = {}

    # 1. VQ-VAE (microsoft/vq-diffusion-ithq, f8, 4096 codebook = 12-bit/token, ~6.1 KB)
    print("\n[1/3] Loading VQModel: microsoft/vq-diffusion-ithq ...")
    vq_ithq = VQModelCodec.from_pretrained(
        "microsoft/vq-diffusion-ithq", subfolder="vqvae", device=args.device
    )
    emb_ithq = vq_ithq.codebook_embeddings
    pca_map = compute_pca_1d_mapping(emb_ithq)
    tree_map = compute_binary_tree_mapping(emb_ithq)
    d_raw = expected_single_bit_flip_l2(emb_ithq)
    d_pca = expected_single_bit_flip_l2(emb_ithq, mapping=pca_map, use_gray_code=True)
    d_tree = expected_single_bit_flip_l2(emb_ithq, mapping=tree_map)
    print(
        f"  Codebook 1-bit-flip avg L2: raw={d_raw:.3f} | "
        f"pca1d+gray={d_pca:.3f} | bintree={d_tree:.3f}"
    )

    for label, mode, gray, cmap in [
        ("VQ-f8 Raw Binary", "raw_binary", False, None),
        ("VQ-f8 PCA1D+Gray", "pca1d_gray", True, pca_map),
        ("VQ-f8 BinTree-PCA", "binary_tree_pca", False, tree_map),
    ]:
        res, recons = evaluate_ber_sweep(
            vq_ithq, ref_img, label=label, coding_mode=mode, bers=DEFAULT_BERS,
            use_gray_code=gray, mapping=cmap,
        )
        results.append(res)
        recons_by_label[label] = recons

    burst_results["VQ-f8 BinTree-PCA"] = evaluate_burst_interleaving(
        vq_ithq, ref_img, use_gray_code=False, mapping=tree_map
    )
    del vq_ithq

    # 2. Quantized TAESDXL (4ch, f8, ~1.2M decoder params -> 6-bit = 12.3 KB, 4-bit = 8.2 KB)
    print("\n[2/3] Loading AutoencoderTiny: madebyollin/taesdxl ...")
    taesdxl_6b = QuantizedTAESDCodec.from_pretrained(
        "madebyollin/taesdxl", bits=6, latent_min=-3.5, latent_max=3.5, device=args.device
    )
    lat_stats = taesdxl_6b.encode_latents(ref_img)
    print(
        f"  TAESDXL latent stats: shape={lat_stats.shape}, "
        f"min={lat_stats.min():.2f}, max={lat_stats.max():.2f}, "
        f"p01={np.percentile(lat_stats, 1):.2f}, p99={np.percentile(lat_stats, 99):.2f}"
    )

    for label, mode, gray in [
        ("TAESDXL-6bit Binary", "scalar_binary", False),
        ("TAESDXL-6bit Gray", "scalar_gray", True),
    ]:
        res, recons = evaluate_ber_sweep(
            taesdxl_6b, ref_img, label=label, coding_mode=mode, bers=DEFAULT_BERS,
            use_gray_code=gray,
        )
        results.append(res)
        recons_by_label[label] = recons

    burst_results["TAESDXL-6bit Gray"] = evaluate_burst_interleaving(
        taesdxl_6b, ref_img, use_gray_code=True
    )
    del taesdxl_6b

    # 3. Quantized TAEF1 (16ch FLUX Tiny AutoEncoder, ~1.2M decoder params -> 3-bit = 24.6 KB)
    print("\n[3/3] Loading AutoencoderTiny: madebyollin/taef1 ...")
    taef1_3b = QuantizedTAESDCodec.from_pretrained(
        "madebyollin/taef1", bits=3, latent_min=-3.5, latent_max=3.5, device=args.device
    )
    lat_f1 = taef1_3b.encode_latents(ref_img)
    print(
        f"  TAEF1 latent stats: shape={lat_f1.shape}, "
        f"min={lat_f1.min():.2f}, max={lat_f1.max():.2f}, "
        f"p01={np.percentile(lat_f1, 1):.2f}, p99={np.percentile(lat_f1, 99):.2f}"
    )
    # Use data-appropriate range if p01/p99 differs widely; keep fixed [-3.5, 3.5] or adjust cleanly
    res, recons = evaluate_ber_sweep(
        taef1_3b, ref_img, label="TAEF1-3bit Gray", coding_mode="scalar_gray",
        bers=DEFAULT_BERS, use_gray_code=True,
    )
    results.append(res)
    recons_by_label["TAEF1-3bit Gray"] = recons
    burst_results["TAEF1-3bit Gray"] = evaluate_burst_interleaving(
        taef1_3b, ref_img, use_gray_code=True
    )
    del taef1_3b

    # Print concise summary table
    print("\n=== Phase 1 Simulation Summary ===")
    header = (
        f"{'Label':22s} | {'KB':>5s} | {'Grid':>5s} | {'DecMB':>5s} | "
        f"{'0%':>10s} | {'1%':>10s} | {'3%':>10s} | {'5%':>10s}"
    )
    print(header)
    print("-" * len(header))
    for res in results:
        pm = {p.target_ber: p for p in res.points}
        print(
            f"{res.label:22s} | {res.payload_kb:5.1f} | {res.equivalent_grid_side:4d}² | "
            f"{res.decoder_fp16_mb:5.1f} | "
            f"{pm[0.0].psnr:4.1f}/{pm[0.0].ssim:.2f} | "
            f"{pm[0.01].psnr:4.1f}/{pm[0.01].ssim:.2f} | "
            f"{pm[0.03].psnr:4.1f}/{pm[0.03].ssim:.2f} | "
            f"{pm[0.05].psnr:4.1f}/{pm[0.05].ssim:.2f}"
        )

    # Save visual grids, plots, and JSON report
    save_comparison_grid(ref_img, results, recons_by_label, args.output_dir / "ber_grid.png")
    save_ber_curves(results, args.output_dir / "ber_curves.png")
    save_burst_comparison(ref_img, burst_results, args.output_dir / "burst_interleave.png")

    with open(args.output_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in results], f, indent=2)

    print(f"\nSaved outputs to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
