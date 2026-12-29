"""Fine-grained BER sweep visualizer for VQ-f8 (BinTree-PCA vs Raw Binary)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from neuroqr.coding import (
    bits_to_tokens,
    compute_binary_tree_mapping,
    tokens_to_bits,
)
from neuroqr.metrics import bit_error_rate, compute_psnr, compute_ssim, token_error_rate
from neuroqr.models import VQModelCodec, prepare_square_rgb
from neuroqr.noise import inject_bit_flips


def run_sweep(
    codec: VQModelCodec,
    ref_img: Image.Image,
    bers: list[float],
    *,
    use_bintree: bool,
    seed: int = 42,
) -> list[tuple[float, int, float, float, float, Image.Image]]:
    ref_rgb = np.asarray(ref_img, dtype=np.uint8)
    mapping = compute_binary_tree_mapping(codec.codebook_embeddings) if use_bintree else None
    raw_tokens = codec.encode(ref_img)
    mapped_tokens = mapping.encode_indices(raw_tokens) if mapping is not None else raw_tokens
    bits = tokens_to_bits(mapped_tokens, bits_per_token=codec.bits_per_token, use_gray_code=False)

    records: list[tuple[float, int, float, float, float, Image.Image]] = []
    for i, ber in enumerate(bers):
        noisy_bits = inject_bit_flips(bits, ber=ber, seed=seed + i)
        flipped_count = int(np.sum(bits != noisy_bits))
        obs_ber = bit_error_rate(bits, noisy_bits)
        noisy_mapped = bits_to_tokens(
            noisy_bits,
            bits_per_token=codec.bits_per_token,
            shape=raw_tokens.shape,
            use_gray_code=False,
        )
        noisy_tokens = (
            mapping.decode_indices(noisy_mapped) if mapping is not None else noisy_mapped
        )
        ter = token_error_rate(raw_tokens, noisy_tokens)
        recon = codec.decode(noisy_tokens)
        recon_rgb = np.asarray(recon, dtype=np.uint8)
        psnr = compute_psnr(ref_rgb, recon_rgb)
        ssim = compute_ssim(ref_rgb, recon_rgb)
        records.append((obs_ber, flipped_count, ter, psnr, ssim, recon))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-grained BER sweep for VQ-f8.")
    parser.add_argument("--image", type=Path, default=Path("data/samples/mochi_dog.jpg"))
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--start-pct", type=float, default=3.0)
    parser.add_argument("--end-pct", type=float, default=10.0)
    parser.add_argument("--step-pct", type=float, default=1.0)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/phase1_ber_3_to_10"))
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ref_img = prepare_square_rgb(Image.open(args.image), size=args.size)

    steps = int(round((args.end_pct - args.start_pct) / args.step_pct)) + 1
    sweep_pcts = [args.start_pct + i * args.step_pct for i in range(steps)]
    bers = [0.0] + [p / 100.0 for p in sweep_pcts]

    codec = VQModelCodec.from_pretrained(
        "microsoft/vq-diffusion-ithq", subfolder="vqvae", device=args.device
    )

    bt_records = run_sweep(codec, ref_img, bers, use_bintree=True, seed=42)
    raw_records = run_sweep(codec, ref_img, bers, use_bintree=False, seed=42)

    start_tag = f"{args.start_pct:g}"
    end_tag = f"{args.end_pct:g}"
    step_tag = f"{args.step_pct:g}"

    # 1. Large detail grid for VQ-f8 BinTree-PCA (Original + 0% + sweep)
    tiles: list[tuple[str, Image.Image]] = [("Original\n512×512", ref_img)]
    for target_ber, rec in zip(bers, bt_records, strict=True):
        _, flipped, ter, psnr, ssim, img = rec
        if target_ber == 0.0:
            title = f"BER 0% (Clean)\nPSNR {psnr:.1f} / SSIM {ssim:.2f}"
        else:
            title = (
                f"BER {target_ber * 100:g}% ({flipped:,} bits / TER {ter * 100:.0f}%)\n"
                f"PSNR {psnr:.1f} / SSIM {ssim:.2f}"
            )
        tiles.append((title, img))

    cols = 5
    rows = int(np.ceil(len(tiles) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.5))
    axes_flat = np.asarray(axes).reshape(-1)
    for ax in axes_flat:
        ax.axis("off")
    for ax, (title, img) in zip(axes_flat, tiles, strict=False):
        ax.imshow(img)
        ax.set_title(title, fontsize=9)
    fig.suptitle(
        f"VQ-f8 BinTree-PCA (6.0 KB, No ECC) — BER {start_tag}% to {end_tag}% ({step_tag}% step)",
        fontsize=12,
    )
    fig.tight_layout(h_pad=2.0, rect=(0, 0, 1, 0.96))
    out_bt = args.output_dir / f"vq_bintree_{start_tag}_to_{end_tag}pct.png"
    fig.savefig(out_bt, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    # 2. Side-by-side 2-row comparison: Raw Binary vs BinTree-PCA across sweep
    n_cols = len(sweep_pcts)
    fig2, axes2 = plt.subplots(2, n_cols, figsize=(n_cols * 2.3, 5.8))
    for c, pct in enumerate(sweep_pcts):
        raw_rec = raw_records[c + 1]
        bt_rec = bt_records[c + 1]

        axes2[0, c].imshow(raw_rec[5])
        axes2[0, c].set_title(
            f"Raw | BER {pct:g}%\nPSNR {raw_rec[3]:.1f} / SSIM {raw_rec[4]:.2f}",
            fontsize=8.5,
        )
        axes2[0, c].axis("off")

        axes2[1, c].imshow(bt_rec[5])
        axes2[1, c].set_title(
            f"BinTree | BER {pct:g}%\nPSNR {bt_rec[3]:.1f} / SSIM {bt_rec[4]:.2f}",
            fontsize=8.5,
        )
        axes2[1, c].axis("off")

    fig2.suptitle(
        f"VQ-f8 Raw Binary (top) vs BinTree-PCA (bottom) — BER {start_tag}% to {end_tag}%",
        fontsize=11,
    )
    fig2.tight_layout(h_pad=2.0, rect=(0, 0, 1, 0.94))
    out_cmp = args.output_dir / f"vq_raw_vs_bintree_{start_tag}_to_{end_tag}pct.png"
    fig2.savefig(out_cmp, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig2)

    print(
        f"{'BER':>5s} | {'Flipped':>8s} | {'TER':>6s} | "
        f"{'BinTree PSNR/SSIM':>18s} | {'Raw PSNR/SSIM':>15s}"
    )
    print("-" * 64)
    for target_ber, bt, raw in zip(bers, bt_records, raw_records, strict=True):
        print(
            f"{target_ber * 100:4.0f}% | {bt[1]:8,d} | {bt[2] * 100:5.1f}% | "
            f"{bt[3]:6.2f} dB / {bt[4]:.3f} | {raw[3]:5.2f} dB / {raw[4]:.3f}"
        )
    print(f"\nSaved: {out_bt.resolve()}")
    print(f"Saved: {out_cmp.resolve()}")


if __name__ == "__main__":
    main()
