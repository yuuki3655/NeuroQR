"""Phase 2 end-to-end demo: Image -> VQ-f8 -> NeuroQR PNG -> Camera Sim -> OpenCV -> VQ-f8."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from neuroqr.code2d import (
    SPEC_V1_231,
    CameraSimConfig,
    decode_image_to_bits,
    encode_bits_to_grid,
    fuse_soft_bits,
    render_grid_to_image,
    simulate_camera_capture,
)
from neuroqr.coding import (
    bits_to_tokens,
    compute_binary_tree_mapping,
    tokens_to_bits,
)
from neuroqr.metrics import bit_error_rate, compute_psnr, compute_ssim
from neuroqr.models import VQModelCodec, prepare_square_rgb


@dataclass
class ScenarioMetrics:
    name: str
    anchors_found: int
    mean_anchor_corr: float
    ber: float
    psnr: float
    ssim: float
    opencv_ms: float
    vq_decode_ms: float


def draw_detected_quad(gray: np.ndarray, corners_px: np.ndarray) -> np.ndarray:
    """Overlay detected finder quadrilateral and TL marker onto a grayscale capture for display."""
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    pts = corners_px.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(
        vis, [pts], isClosed=True, color=(0, 230, 90), thickness=max(3, gray.shape[0] // 250)
    )
    # Highlight Top-Left finder in bright cyan/blue
    tl = tuple(corners_px[0].astype(int))
    cv2.circle(vis, tl, radius=max(10, gray.shape[0] // 55), color=(30, 170, 255), thickness=4)
    return vis


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 end-to-end NeuroQR pipeline.")
    parser.add_argument("--image", type=Path, default=Path("data/samples/mochi_dog.jpg"))
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/phase2_mochi"))
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    spec = SPEC_V1_231

    ref_img = prepare_square_rgb(Image.open(args.image), size=args.size)
    ref_rgb = np.asarray(ref_img, dtype=np.uint8)
    ref_img.save(args.output_dir / "reference.png")

    print("Loading VQModel: microsoft/vq-diffusion-ithq ...")
    codec = VQModelCodec.from_pretrained(
        "microsoft/vq-diffusion-ithq", subfolder="vqvae", device=args.device
    )
    mapping = compute_binary_tree_mapping(codec.codebook_embeddings)

    # 1. Encode image -> VQ tokens -> BinTree-PCA -> 49,152 bits -> NeuroQR v1 PNG
    raw_tokens = codec.encode(ref_img)
    mapped_tokens = mapping.encode_indices(raw_tokens)
    payload_bits = tokens_to_bits(
        mapped_tokens, bits_per_token=codec.bits_per_token, use_gray_code=False
    )
    grid = encode_bits_to_grid(payload_bits, spec=spec, use_interleave=True, use_whitening=True)
    code_pil = render_grid_to_image(grid, spec=spec, cell_px=8)
    code_path = args.output_dir / "mochi_neuroqr_v1.png"
    code_pil.save(code_path)
    code_gray = np.asarray(code_pil, dtype=np.uint8)

    # Warm up VQ decoder once
    _ = codec.decode(raw_tokens)

    print(
        f"Generated {code_path.name}: {code_pil.size[0]}x{code_pil.size[1]} px "
        f"(grid={spec.grid_size}x{spec.grid_size}, {spec.mesh_n}x{spec.mesh_n} anchors, "
        f"payload={payload_bits.size:,}/{spec.capacity_bits:,} bits = "
        f"{payload_bits.size / 8 / 1024:.2f} KB)"
    )

    def _decode_bits_to_img(bits: np.ndarray) -> tuple[Image.Image, float]:
        t0 = time.perf_counter()
        rx_mapped = bits_to_tokens(
            bits, bits_per_token=codec.bits_per_token, shape=raw_tokens.shape, use_gray_code=False
        )
        rx_tokens = mapping.decode_indices(rx_mapped)
        recon = codec.decode(rx_tokens)
        return recon, (time.perf_counter() - t0) * 1000.0

    # 2. Evaluate 4 realistic optical capture scenarios
    scenarios: list[tuple[str, np.ndarray]] = [
        ("1. Clean PNG\n(Direct Read)", code_gray),
        (
            "2. Handheld Tilt\n(18° tilt, 27° rot, JPEG80)",
            simulate_camera_capture(
                code_gray,
                CameraSimConfig(
                    output_size=2000,
                    code_scale=0.75,
                    rotation_deg=27.0,
                    tilt_x_deg=15.0,
                    tilt_y_deg=-12.0,
                    blur_sigma=0.7,
                    noise_std=6.0,
                    jpeg_quality=80,
                    seed=11,
                ),
            ),
        ),
        (
            "3. Barrel + Shadow\n(k1=-0.22, 55% shadow, glare)",
            simulate_camera_capture(
                code_gray,
                CameraSimConfig(
                    output_size=1900,
                    code_scale=0.74,
                    rotation_deg=-12.0,
                    tilt_x_deg=12.0,
                    tilt_y_deg=10.0,
                    barrel_k1=-0.22,
                    shadow_strength=0.55,
                    blur_sigma=0.9,
                    noise_std=10.0,
                    glare_radius_frac=0.055,
                    glare_strength=0.90,
                    jpeg_quality=75,
                    seed=22,
                ),
            ),
        ),
        (
            "4. Tough 1080p Live\n(1150px, blur 1.3, noise 24)",
            simulate_camera_capture(
                code_gray,
                CameraSimConfig(
                    output_size=1150,
                    code_scale=0.78,
                    rotation_deg=6.0,
                    tilt_x_deg=10.0,
                    tilt_y_deg=-8.0,
                    barrel_k1=-0.16,
                    shadow_strength=0.45,
                    blur_sigma=1.3,
                    noise_std=24.0,
                    glare_radius_frac=0.065,
                    glare_strength=0.95,
                    jpeg_quality=65,
                    seed=33,
                ),
            ),
        ),
    ]

    metrics_list: list[ScenarioMetrics] = []
    vis_captures: list[np.ndarray] = []
    vis_recons: list[Image.Image] = []

    for name, cap_img in scenarios:
        t0 = time.perf_counter()
        res = decode_image_to_bits(cap_img, payload_len=payload_bits.size, spec=spec)
        cv_ms = (time.perf_counter() - t0) * 1000.0

        ber = bit_error_rate(payload_bits, res.bits)
        recon_img, vq_ms = _decode_bits_to_img(res.bits)
        recon_rgb = np.asarray(recon_img, dtype=np.uint8)
        psnr = compute_psnr(ref_rgb, recon_rgb)
        ssim = compute_ssim(ref_rgb, recon_rgb)

        metrics_list.append(
            ScenarioMetrics(
                name=name.replace("\n", " "),
                anchors_found=res.anchors_found,
                mean_anchor_corr=res.mean_anchor_corr,
                ber=ber,
                psnr=psnr,
                ssim=ssim,
                opencv_ms=cv_ms,
                vq_decode_ms=vq_ms,
            )
        )
        vis_captures.append(draw_detected_quad(cap_img, res.corners_px))
        vis_recons.append(recon_img)

    # Save Scenario E2E Visual Grid (Top: captured frames, Bottom: reconstructed Mochi)
    n_sc = len(scenarios)
    fig, axes = plt.subplots(2, n_sc, figsize=(n_sc * 3.4, 7.2))
    for c, ((title, _), m, cap_vis, rec_img) in enumerate(
        zip(scenarios, metrics_list, vis_captures, vis_recons, strict=True)
    ):
        axes[0, c].imshow(cap_vis)
        axes[0, c].set_title(
            f"{title}\nAnchors {m.anchors_found}/49 | OpenCV {m.opencv_ms:.0f}ms",
            fontsize=8.5,
        )
        axes[0, c].axis("off")

        axes[1, c].imshow(rec_img)
        axes[1, c].set_title(
            f"BER {m.ber * 100:.2f}% | VQ {m.vq_decode_ms:.0f}ms\n"
            f"PSNR {m.psnr:.1f} dB / SSIM {m.ssim:.2f}",
            fontsize=8.5,
        )
        axes[1, c].axis("off")

    fig.suptitle(
        "Phase 2 End-to-End: Simulated Camera Capture -> OpenCV -> VQ-f8 Decode",
        fontsize=12,
    )
    fig.tight_layout(h_pad=1.8, rect=(0, 0, 1, 0.95))
    fig.savefig(args.output_dir / "e2e_optical_scenarios.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Progressive Multi-Frame Soft-Bit Fusion Demo under harsh live-video conditions
    print("\nRunning 5-frame progressive soft-bit fusion under harsh low-res + blur + glare ...")
    soft_frames: list[np.ndarray] = []
    prog_stages: list[tuple[str, float, float, float, Image.Image]] = []

    for f in range(5):
        cap = simulate_camera_capture(
            code_gray,
            CameraSimConfig(
                output_size=1050,
                code_scale=0.78,
                rotation_deg=-7.0 + f * 3.5,
                tilt_x_deg=11.0 - f * 1.5,
                tilt_y_deg=-9.0 + f * 2.5,
                barrel_k1=-0.16,
                shadow_strength=0.50,
                blur_sigma=1.35,
                noise_std=28.0,
                glare_radius_frac=0.07,
                glare_strength=1.0,
                jpeg_quality=60,
                seed=300 + f,
            ),
        )
        res = decode_image_to_bits(cap, payload_len=payload_bits.size, spec=spec)
        soft_frames.append(res.soft_bits)

        if f + 1 in (1, 2, 3, 5):
            fused_bits, _ = fuse_soft_bits(soft_frames)
            ber = bit_error_rate(payload_bits, fused_bits)
            recon, _ = _decode_bits_to_img(fused_bits)
            rec_rgb = np.asarray(recon, dtype=np.uint8)
            psnr = compute_psnr(ref_rgb, rec_rgb)
            ssim = compute_ssim(ref_rgb, rec_rgb)
            prog_stages.append((f"After {f + 1} Frame(s)", ber, psnr, ssim, recon))

    # Save progressive multi-frame refinement visual
    fig2, axes2 = plt.subplots(1, 1 + len(prog_stages), figsize=((1 + len(prog_stages)) * 3.0, 3.6))
    axes2[0].imshow(ref_img)
    axes2[0].set_title("Original\n512×512", fontsize=9)
    axes2[0].axis("off")
    for idx, (label, ber, psnr, ssim, img) in enumerate(prog_stages, start=1):
        axes2[idx].imshow(img)
        axes2[idx].set_title(
            f"{label}\nBER {ber * 100:.2f}% | PSNR {psnr:.1f} / SSIM {ssim:.2f}",
            fontsize=8.5,
        )
        axes2[idx].axis("off")

    fig2.suptitle(
        "Progressive Multi-Frame Soft-Bit Fusion (Harsh 1050px + Blur + Glare + Noise)",
        fontsize=11,
    )
    fig2.tight_layout(rect=(0, 0, 1, 0.93))
    fig2.savefig(args.output_dir / "multiframe_progressive.png", dpi=150, bbox_inches="tight")
    plt.close(fig2)

    # Print summary tables & save JSON
    print("\n=== Phase 2 End-to-End Scenarios ===")
    print(f"{'Scenario':46s} | {'Anch':>5s} | {'BER':>6s} | {'PSNR/SSIM':>12s} | {'CV ms':>6s}")
    print("-" * 88)
    for m in metrics_list:
        print(
            f"{m.name[:46]:46s} | {m.anchors_found:2d}/49 | {m.ber * 100:5.2f}% | "
            f"{m.psnr:4.1f} / {m.ssim:.2f} | {m.opencv_ms:6.0f}"
        )

    print("\n=== Multi-Frame Soft-Bit Progressive Refinement ===")
    for label, ber, psnr, ssim, _ in prog_stages:
        print(f"  {label:18s}: BER={ber * 100:5.2f}% | PSNR={psnr:5.2f} dB | SSIM={ssim:.3f}")

    summary = {
        "spec": asdict(spec),
        "payload_bits": int(payload_bits.size),
        "scenarios": [asdict(m) for m in metrics_list],
        "progressive_fusion": [
            {"stage": lbl, "ber": ber, "psnr": psnr, "ssim": ssim}
            for lbl, ber, psnr, ssim, _ in prog_stages
        ],
    }
    with open(args.output_dir / "phase2_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved Phase 2 outputs to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
