"""Compare NeuroQR (VQ-f8 BinTree-PCA) against capacity-matched JPEG under clean & noisy bits."""

from __future__ import annotations

import argparse
import io
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFile

from neuroqr.coding import (
    bits_to_tokens,
    compute_binary_tree_mapping,
    tokens_to_bits,
)
from neuroqr.metrics import compute_psnr, compute_ssim
from neuroqr.models import VQModelCodec, prepare_square_rgb
from neuroqr.noise import inject_bit_flips

ImageFile.LOAD_TRUNCATED_IMAGES = True

QR_V40_L_MAX_BYTES = 2953  # Standard QR Code Version 40-L binary capacity
VQ_F8_BYTES = 6144         # 64 * 64 * 12 bits / 8 = 6,144 bytes (6.0 KiB)
COMPARE_BERS = [0.0, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.03]
GRID_BERS = [0.0, 0.0001, 0.001, 0.005, 0.01, 0.03]


@dataclass
class JpegCandidate:
    label: str
    encode_size: int
    quality: int
    num_bytes: int
    payload_offset: int
    data: bytes
    clean_psnr: float
    clean_ssim: float


@dataclass
class NoiseTrialSummary:
    ber: float
    expected_flipped_bits: float
    decode_success_rate: float
    mean_psnr: float | None
    mean_ssim: float | None
    sample_status: str
    sample_psnr: float | None
    sample_ssim: float | None


def encode_jpeg_bytes(image: Image.Image, quality: int) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=quality, optimize=True, subsampling=2)
    return buf.getvalue()


def find_jpeg_sos_payload_offset(jpeg_bytes: bytes) -> int:
    """Return byte offset immediately after the Start-of-Scan (0xFFDA) header."""
    idx = 0
    n = len(jpeg_bytes)
    while idx < n - 1:
        if jpeg_bytes[idx] == 0xFF and jpeg_bytes[idx + 1] == 0xDA:
            if idx + 4 <= n:
                seg_len = int.from_bytes(jpeg_bytes[idx + 2 : idx + 4], "big")
                return min(idx + 2 + seg_len, n)
        idx += 1
    return 0


def decode_jpeg_tolerant(jpeg_bytes: bytes, target_size: int = 512) -> Image.Image | None:
    """Attempt tolerant JPEG decoding (OpenCV first, then PIL with LOAD_TRUNCATED_IMAGES)."""
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is not None and bgr.size > 0:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb, mode="RGB")
        if img.size != (target_size, target_size):
            img = img.resize((target_size, target_size), Image.Resampling.LANCZOS)
        return img

    try:
        img = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
        img.load()
        if img.size != (target_size, target_size):
            img = img.resize((target_size, target_size), Image.Resampling.LANCZOS)
        return img
    except Exception:
        return None


def fit_jpeg_to_budget(
    ref_img: Image.Image,
    max_bytes: int,
    *,
    allowed_sizes: list[int],
    label: str,
) -> JpegCandidate:
    """Find the highest-PSNR JPEG (resolution & quality) fitting within `max_bytes`."""
    ref_rgb = np.asarray(ref_img, dtype=np.uint8)
    best: JpegCandidate | None = None

    for sz in allowed_sizes:
        resized = ref_img if sz == ref_img.size[0] else ref_img.resize(
            (sz, sz), Image.Resampling.LANCZOS
        )
        # Binary search highest quality whose byte size <= max_bytes
        lo, hi = 1, 95
        best_q: int | None = None
        best_bytes: bytes | None = None
        while lo <= hi:
            mid = (lo + hi) // 2
            b = encode_jpeg_bytes(resized, mid)
            if len(b) <= max_bytes:
                best_q = mid
                best_bytes = b
                lo = mid + 1
            else:
                hi = mid - 1

        if best_q is None or best_bytes is None:
            continue

        decoded = decode_jpeg_tolerant(best_bytes, target_size=ref_img.size[0])
        if decoded is None:
            continue
        dec_rgb = np.asarray(decoded, dtype=np.uint8)
        psnr = compute_psnr(ref_rgb, dec_rgb)
        ssim = compute_ssim(ref_rgb, dec_rgb)
        cand = JpegCandidate(
            label=label,
            encode_size=sz,
            quality=best_q,
            num_bytes=len(best_bytes),
            payload_offset=find_jpeg_sos_payload_offset(best_bytes),
            data=best_bytes,
            clean_psnr=psnr,
            clean_ssim=ssim,
        )
        if best is None or cand.clean_psnr > best.clean_psnr:
            best = cand

    if best is None:
        raise RuntimeError(f"Could not fit JPEG within {max_bytes} bytes for sizes {allowed_sizes}")
    return best


def corrupt_jpeg_bytes(
    jpeg_bytes: bytes,
    ber: float,
    *,
    protect_header: bool,
    payload_offset: int,
    seed: int,
) -> bytes:
    """Inject bit flips into either the whole JPEG file or only its entropy scan payload."""
    if ber == 0.0:
        return jpeg_bytes

    raw = np.frombuffer(jpeg_bytes, dtype=np.uint8).copy()
    if protect_header:
        start = payload_offset
        # Also protect trailing 2-byte EOI marker (0xFFD9) if present
        end = len(raw) - 2 if len(raw) >= 2 and raw[-2] == 0xFF and raw[-1] == 0xD9 else len(raw)
        if end <= start:
            return bytes(raw)
        target = raw[start:end]
        bits = np.unpackbits(target)
        noisy_bits = inject_bit_flips(bits, ber=ber, seed=seed)
        raw[start:end] = np.packbits(noisy_bits)
    else:
        bits = np.unpackbits(raw)
        noisy_bits = inject_bit_flips(bits, ber=ber, seed=seed)
        raw = np.packbits(noisy_bits)
    return bytes(raw)


def make_failed_placeholder(size: int = 512, text: str = "DECODE\nFAILED") -> Image.Image:
    """Create a dark red placeholder image when JPEG decoding fails completely."""
    img = Image.new("RGB", (size, size), color=(45, 16, 16))
    draw = ImageDraw.Draw(img)
    draw.rectangle([8, 8, size - 9, size - 9], outline=(220, 60, 60), width=6)
    draw.line([16, 16, size - 16, size - 16], fill=(120, 35, 35), width=4)
    draw.line([16, size - 16, size - 16, 16], fill=(120, 35, 35), width=4)
    draw.text((size // 2 - 42, size // 2 - 18), text, fill=(255, 220, 220))
    return img


def evaluate_jpeg_noise(
    cand: JpegCandidate,
    ref_img: Image.Image,
    *,
    protect_header: bool,
    bers: list[float],
    num_trials: int = 20,
    base_seed: int = 1000,
) -> tuple[list[NoiseTrialSummary], dict[float, Image.Image]]:
    ref_rgb = np.asarray(ref_img, dtype=np.uint8)
    size = ref_img.size[0]
    summaries: list[NoiseTrialSummary] = []
    sample_imgs: dict[float, Image.Image] = {}

    active_bytes = (
        max(0, cand.num_bytes - cand.payload_offset - 2) if protect_header else cand.num_bytes
    )

    for b_idx, ber in enumerate(bers):
        psnrs: list[float] = []
        ssims: list[float] = []
        sample_img: Image.Image | None = None
        sample_psnr: float | None = None
        sample_ssim: float | None = None
        sample_status = "fail"

        trials = 1 if ber == 0.0 else num_trials
        for t in range(trials):
            seed = base_seed + b_idx * 100 + t
            corrupted = corrupt_jpeg_bytes(
                cand.data,
                ber=ber,
                protect_header=protect_header,
                payload_offset=cand.payload_offset,
                seed=seed,
            )
            dec = decode_jpeg_tolerant(corrupted, target_size=size)
            if dec is not None:
                dec_rgb = np.asarray(dec, dtype=np.uint8)
                p = compute_psnr(ref_rgb, dec_rgb)
                s = compute_ssim(ref_rgb, dec_rgb)
                psnrs.append(p)
                ssims.append(s)
                if t == 0:
                    sample_img = dec
                    sample_psnr = p
                    sample_ssim = s
                    sample_status = "ok"
            elif t == 0:
                sample_img = make_failed_placeholder(size)
                sample_status = "fail"

        summaries.append(
            NoiseTrialSummary(
                ber=ber,
                expected_flipped_bits=active_bytes * 8 * ber,
                decode_success_rate=len(psnrs) / trials,
                mean_psnr=float(np.mean(psnrs)) if psnrs else None,
                mean_ssim=float(np.mean(ssims)) if ssims else None,
                sample_status=sample_status,
                sample_psnr=sample_psnr,
                sample_ssim=sample_ssim,
            )
        )
        if ber in GRID_BERS and sample_img is not None:
            sample_imgs[ber] = sample_img

    return summaries, sample_imgs


def evaluate_vq_noise(
    codec: VQModelCodec,
    ref_img: Image.Image,
    *,
    bers: list[float],
    num_trials: int = 5,
    base_seed: int = 1000,
) -> tuple[list[NoiseTrialSummary], dict[float, Image.Image]]:
    ref_rgb = np.asarray(ref_img, dtype=np.uint8)
    mapping = compute_binary_tree_mapping(codec.codebook_embeddings)
    raw_tokens = codec.encode(ref_img)
    mapped_tokens = mapping.encode_indices(raw_tokens)
    bits = tokens_to_bits(mapped_tokens, bits_per_token=codec.bits_per_token, use_gray_code=False)

    summaries: list[NoiseTrialSummary] = []
    sample_imgs: dict[float, Image.Image] = {}

    for b_idx, ber in enumerate(bers):
        psnrs: list[float] = []
        ssims: list[float] = []
        sample_img: Image.Image | None = None
        sample_psnr: float | None = None
        sample_ssim: float | None = None

        trials = 1 if ber == 0.0 else num_trials
        for t in range(trials):
            seed = base_seed + b_idx * 100 + t
            noisy_bits = inject_bit_flips(bits, ber=ber, seed=seed)
            noisy_mapped = bits_to_tokens(
                noisy_bits,
                bits_per_token=codec.bits_per_token,
                shape=raw_tokens.shape,
                use_gray_code=False,
            )
            recon = codec.decode(mapping.decode_indices(noisy_mapped))
            recon_rgb = np.asarray(recon, dtype=np.uint8)
            p = compute_psnr(ref_rgb, recon_rgb)
            s = compute_ssim(ref_rgb, recon_rgb)
            psnrs.append(p)
            ssims.append(s)
            if t == 0:
                sample_img = recon
                sample_psnr = p
                sample_ssim = s

        summaries.append(
            NoiseTrialSummary(
                ber=ber,
                expected_flipped_bits=bits.size * ber,
                decode_success_rate=1.0,
                mean_psnr=float(np.mean(psnrs)),
                mean_ssim=float(np.mean(ssims)),
                sample_status="ok",
                sample_psnr=sample_psnr,
                sample_ssim=sample_ssim,
            )
        )
        if ber in GRID_BERS and sample_img is not None:
            sample_imgs[ber] = sample_img

    return summaries, sample_imgs


def save_clean_comparison(
    ref_img: Image.Image,
    items: list[tuple[str, Image.Image, str]],
    out_path: Path,
) -> None:
    cols = 1 + len(items)
    fig, axes = plt.subplots(1, cols, figsize=(cols * 3.0, 3.4))
    axes[0].imshow(ref_img)
    axes[0].set_title("Original\n512×512 RGB", fontsize=9)
    axes[0].axis("off")

    for i, (title, img, subtitle) in enumerate(items, start=1):
        axes[i].imshow(img)
        axes[i].set_title(f"{title}\n{subtitle}", fontsize=8.5)
        axes[i].axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def save_noise_comparison_grid(
    ref_img: Image.Image,
    rows: list[tuple[str, list[NoiseTrialSummary], dict[float, Image.Image]]],
    out_path: Path,
) -> None:
    n_rows = len(rows)
    n_cols = 1 + len(GRID_BERS)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.5, n_rows * 2.8))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, (row_label, summaries, imgs) in enumerate(rows):
        s_map = {s.ber: s for s in summaries}
        axes[r, 0].imshow(ref_img)
        axes[r, 0].set_title(row_label, fontsize=8.5)
        axes[r, 0].axis("off")

        for c, ber in enumerate(GRID_BERS, start=1):
            st = s_map[ber]
            axes[r, c].imshow(imgs[ber])
            ber_str = f"{ber * 100:.2f}%" if ber < 0.001 and ber > 0 else f"{ber * 100:.1f}%"
            if st.sample_status == "fail":
                sub = f"FAIL (ok {st.decode_success_rate * 100:.0f}%)"
            else:
                assert st.sample_psnr is not None and st.sample_ssim is not None
                sub = (
                    f"PSNR {st.sample_psnr:.1f} / SSIM {st.sample_ssim:.2f}\n"
                    f"(ok {st.decode_success_rate * 100:.0f}%)"
                )
            axes[r, c].set_title(f"BER {ber_str}\n{sub}", fontsize=7.8)
            axes[r, c].axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare NeuroQR vs capacity-matched JPEG.")
    parser.add_argument("--image", type=Path, default=Path("data/samples/mochi_dog.jpg"))
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/phase1_jpeg_compare"))
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ref_img = prepare_square_rgb(Image.open(args.image), size=args.size)

    # Fit JPEG candidates
    jpeg_6kb_512 = fit_jpeg_to_budget(
        ref_img, VQ_F8_BYTES, allowed_sizes=[512], label="JPEG 512² (≤6.0KB)"
    )
    jpeg_qr_512 = fit_jpeg_to_budget(
        ref_img, QR_V40_L_MAX_BYTES, allowed_sizes=[512], label="JPEG 512² (≤2.95KB QR)"
    )
    jpeg_qr_opt = fit_jpeg_to_budget(
        ref_img,
        QR_V40_L_MAX_BYTES,
        allowed_sizes=[128, 160, 192, 224, 256, 320, 384, 512],
        label="JPEG Best-Res (≤2.95KB QR)",
    )

    print("=== Clean (0% BER) Capacity-Matched Candidates ===")
    for c in [jpeg_6kb_512, jpeg_qr_512, jpeg_qr_opt]:
        print(
            f"  {c.label:28s}: {c.encode_size}x{c.encode_size} q={c.quality:2d} | "
            f"{c.num_bytes:4d} B ({c.num_bytes / 1024:.2f} KB) | "
            f"header={c.payload_offset} B | PSNR={c.clean_psnr:.2f} / SSIM={c.clean_ssim:.3f}"
        )

    # Load VQ-f8 BinTree-PCA baseline
    print("\nLoading VQModel: microsoft/vq-diffusion-ithq ...")
    vq = VQModelCodec.from_pretrained(
        "microsoft/vq-diffusion-ithq", subfolder="vqvae", device=args.device
    )
    vq_summaries, vq_imgs = evaluate_vq_noise(vq, ref_img, bers=COMPARE_BERS)
    vq_clean = vq_summaries[0]
    print(
        f"  {'VQ-f8 BinTree-PCA':28s}: 512x512      | "
        f"{VQ_F8_BYTES:4d} B ({VQ_F8_BYTES / 1024:.2f} KB) | "
        f"PSNR={vq_clean.mean_psnr:.2f} / SSIM={vq_clean.mean_ssim:.3f}"
    )

    # Save clean (0% BER) visual comparison
    clean_items = [
        (
            "VQ-f8 BinTree-PCA",
            vq_imgs[0.0],
            f"6.00 KB (6,144 B)\nPSNR {vq_clean.mean_psnr:.1f} / SSIM {vq_clean.mean_ssim:.2f}",
        ),
        (
            f"JPEG 512² (q={jpeg_6kb_512.quality})",
            decode_jpeg_tolerant(jpeg_6kb_512.data, args.size),
            f"{jpeg_6kb_512.num_bytes / 1024:.2f} KB ({jpeg_6kb_512.num_bytes:,} B)\n"
            f"PSNR {jpeg_6kb_512.clean_psnr:.1f} / SSIM {jpeg_6kb_512.clean_ssim:.2f}",
        ),
        (
            f"JPEG 512² QR-Max (q={jpeg_qr_512.quality})",
            decode_jpeg_tolerant(jpeg_qr_512.data, args.size),
            f"{jpeg_qr_512.num_bytes / 1024:.2f} KB ({jpeg_qr_512.num_bytes:,} B)\n"
            f"PSNR {jpeg_qr_512.clean_psnr:.1f} / SSIM {jpeg_qr_512.clean_ssim:.2f}",
        ),
        (
            f"JPEG {jpeg_qr_opt.encode_size}²→512² QR (q={jpeg_qr_opt.quality})",
            decode_jpeg_tolerant(jpeg_qr_opt.data, args.size),
            f"{jpeg_qr_opt.num_bytes / 1024:.2f} KB ({jpeg_qr_opt.num_bytes:,} B)\n"
            f"PSNR {jpeg_qr_opt.clean_psnr:.1f} / SSIM {jpeg_qr_opt.clean_ssim:.2f}",
        ),
    ]
    save_clean_comparison(
        ref_img,
        [(t, img, s) for t, img, s in clean_items if img is not None],
        args.output_dir / "clean_comparison.png",
    )

    # Evaluate JPEG under bit-flip noise
    j6_raw_sum, j6_raw_imgs = evaluate_jpeg_noise(
        jpeg_6kb_512, ref_img, protect_header=False, bers=COMPARE_BERS
    )
    j6_hdr_sum, j6_hdr_imgs = evaluate_jpeg_noise(
        jpeg_6kb_512, ref_img, protect_header=True, bers=COMPARE_BERS
    )
    jqr_hdr_sum, jqr_hdr_imgs = evaluate_jpeg_noise(
        jpeg_qr_opt, ref_img, protect_header=True, bers=COMPARE_BERS
    )

    rows = [
        ("VQ-f8 BinTree-PCA\n(6.00 KB, No ECC)", vq_summaries, vq_imgs),
        (
            f"JPEG 512² q={jpeg_6kb_512.quality}\n"
            f"({jpeg_6kb_512.num_bytes / 1024:.2f} KB, Raw/No ECC)",
            j6_raw_sum,
            j6_raw_imgs,
        ),
        (
            f"JPEG 512² q={jpeg_6kb_512.quality}\n"
            f"({jpeg_6kb_512.num_bytes / 1024:.2f} KB, Header Protected)",
            j6_hdr_sum,
            j6_hdr_imgs,
        ),
        (
            f"JPEG {jpeg_qr_opt.encode_size}²→512² q={jpeg_qr_opt.quality}\n"
            f"({jpeg_qr_opt.num_bytes / 1024:.2f} KB QR, Header Prot.)",
            jqr_hdr_sum,
            jqr_hdr_imgs,
        ),
    ]
    save_noise_comparison_grid(ref_img, rows, args.output_dir / "jpeg_vs_neuroqr_noise.png")

    # Print table
    print("\n=== Bit-Flip Resilience Summary (20-trial avg for JPEG, 5-trial avg for VQ-f8) ===")
    header = (
        f"{'Method':32s} | {'0%':>10s} | {'0.01%':>14s} | "
        f"{'0.1%':>14s} | {'0.5%':>14s} | {'1.0%':>14s} | {'3.0%':>14s}"
    )
    print(header)
    print("-" * len(header))

    def _fmt(s: NoiseTrialSummary) -> str:
        if s.mean_psnr is None:
            return f"FAIL({s.decode_success_rate * 100:3.0f}%)"
        if s.ber == 0.0:
            return f"{s.mean_psnr:4.1f}/{s.mean_ssim:.2f}"
        return f"{s.mean_psnr:4.1f}/{s.mean_ssim:.2f}({s.decode_success_rate * 100:3.0f}%)"

    report: dict[str, object] = {}
    for label, sums, _ in rows:
        flat_label = label.replace("\n", " ")
        sm = {s.ber: s for s in sums}
        print(
            f"{flat_label[:32]:32s} | {_fmt(sm[0.0]):>10s} | {_fmt(sm[0.0001]):>14s} | "
            f"{_fmt(sm[0.001]):>14s} | {_fmt(sm[0.005]):>14s} | "
            f"{_fmt(sm[0.01]):>14s} | {_fmt(sm[0.03]):>14s}"
        )
        report[flat_label] = [asdict(s) for s in sums]

    with open(args.output_dir / "jpeg_compare_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved outputs to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
