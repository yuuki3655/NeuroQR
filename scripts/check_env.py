"""Verify local environment: Python, PyTorch, CUDA GPU, OpenCV, and Diffusers."""

from __future__ import annotations

import platform
import sys


def main() -> None:
    print(f"Python:   {sys.version.split()[0]} ({platform.machine()})")

    import cv2
    import diffusers
    import numpy as np
    import torch

    print(f"NumPy:    {np.__version__}")
    print(f"OpenCV:   {cv2.__version__}")
    print(f"Diffusers:{diffusers.__version__}")
    print(f"PyTorch:  {torch.__version__}")
    print(f"CUDA:     available={torch.cuda.is_available()}, version={torch.version.cuda}")

    if torch.cuda.is_available():
        device_idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device_idx)
        vram_gb = props.total_memory / (1024**3)
        print(f"GPU[0]:   {props.name} ({vram_gb:.2f} GiB VRAM, sm_{props.major}{props.minor})")

        # Quick GPU matmul smoke test
        x = torch.randn((256, 256), device="cuda", dtype=torch.float16)
        y = x @ x.T
        torch.cuda.synchronize()
        print(f"GPU test: OK (output shape={tuple(y.shape)}, mean={y.float().mean().item():.4f})")
    else:
        print("WARNING: CUDA is not available. Running on CPU only.")


if __name__ == "__main__":
    main()
