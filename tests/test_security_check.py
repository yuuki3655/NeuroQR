"""Unit tests for pre-commit security scanner and lossless JPEG metadata stripper."""

from __future__ import annotations

import io
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import security_check as sc


def test_detects_local_paths_and_secrets(tmp_path: Path) -> None:
    bad = tmp_path / "leak.py"
    bad.write_text(
        'DATA_DIR = "/home/alice/secret_project"\n'
        'TOKEN = "hf_abcdefghijklmnopqrstuvwxyz123456"\n',
        encoding="utf-8",
    )
    issues = sc.check_file(bad)
    assert any("Local Linux home path" in m for m in issues)
    assert any("HuggingFace token" in m for m in issues)


def test_clean_file_passes(tmp_path: Path) -> None:
    good = tmp_path / "clean.py"
    good.write_text('PATH = "data/samples/mochi_dog.jpg"\n', encoding="utf-8")
    assert sc.check_file(good) == []


def test_lossless_jpeg_metadata_stripping(tmp_path: Path) -> None:
    img = Image.new("RGB", (32, 32), color=(200, 150, 100))
    exif = Image.Exif()
    exif[271] = "TestCamera"
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90, exif=exif)
    with_exif = buf.getvalue()

    dirty_path = tmp_path / "dirty.jpg"
    dirty_path.write_bytes(with_exif)
    assert len(sc.check_file(dirty_path)) > 0

    clean_bytes = sc.strip_jpeg_metadata_lossless(with_exif)
    clean_path = tmp_path / "clean.jpg"
    clean_path.write_bytes(clean_bytes)
    assert sc.check_file(clean_path) == []

    # Verify image still opens cleanly with same dimensions
    with Image.open(clean_path) as reopened:
        assert reopened.size == (32, 32)
