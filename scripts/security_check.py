"""Pre-commit security scanner: blocks secrets, private keys, local paths, and image GPS/EXIF."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

from PIL import ExifTags, Image

# Forbidden filename patterns
FORBIDDEN_FILE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Dotenv / secrets file", re.compile(r"(^|/)\.env(\..+)?$")),
    ("Private key file", re.compile(r"\.(pem|key|p12|pfx|jks)$", re.IGNORECASE)),
    ("SSH private key", re.compile(r"(^|/)id_(rsa|dsa|ecdsa|ed25519)$")),
    ("Credentials JSON", re.compile(r"(credentials|service[-_]?account).*\.json$", re.IGNORECASE)),
]

# Forbidden content patterns in text files
SECRET_AND_PATH_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Private key block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("AWS Access Key ID", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    (
        "GitHub personal access token",
        re.compile(r"\b(ghp_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{20,})\b"),
    ),
    ("HuggingFace token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    (
        "OpenAI/Stripe-like secret key",
        re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}\b"),
    ),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("Slack token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")),
    (
        "Hardcoded secret assignment",
        re.compile(
            r"""(?i)\b(api_?key|secret_?key|access_?token|private_?key|password)\s*[:=]\s*["'][^"']{8,}["']"""
        ),
    ),
    ("Local Linux home path", re.compile(r"(?<![A-Za-z0-9_])/home/[A-Za-z0-9._-]+")),
    ("Local macOS home path", re.compile(r"(?<![A-Za-z0-9_])/Users/[A-Za-z0-9._-]+")),
    ("Local Windows user path", re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+")),
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
SKIP_CONTENT_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".webp",
    ".ico",
    ".pdf",
    ".zip",
    ".gz",
    ".tar",
    ".onnx",
    ".tflite",
    ".pt",
    ".pth",
    ".safetensors",
    ".bin",
    ".lock",
}


def strip_jpeg_metadata_lossless(data: bytes) -> bytes:
    """Losslessly remove EXIF/XMP/COM/APPn metadata segments (keeping JFIF/SOF/DHT/DQT/SOS)."""
    if not data.startswith(b"\xff\xd8"):
        raise ValueError("Not a valid JPEG byte stream")

    out = bytearray(b"\xff\xd8")
    i = 2
    n = len(data)
    while i < n:
        if data[i] != 0xFF:
            raise ValueError(f"Unexpected byte 0x{data[i]:02x} at offset {i}")
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = data[i]
        i += 1

        # Start of Scan (0xDA) -> copy marker + rest of file verbatim (ends at EOI 0xFFD9)
        if marker == 0xDA:
            out.extend(b"\xff\xda")
            out.extend(data[i:])
            break
        # Standalone markers without length (RST0-7, EOI, TEM)
        if marker == 0xD9 or (0xD0 <= marker <= 0xD7) or marker == 0x01:
            out.extend(bytes([0xFF, marker]))
            if marker == 0xD9:
                break
            continue

        if i + 2 > n:
            break
        seg_len = int.from_bytes(data[i : i + 2], "big")
        seg_end = i + seg_len
        if seg_end > n:
            break

        # Drop APP1..APP15 (EXIF, XMP, ICC, MPF, etc.) and COM (0xFE) comments; keep APP0 (JFIF)
        if (0xE1 <= marker <= 0xEF) or marker == 0xFE:
            i = seg_end
            continue

        out.extend(bytes([0xFF, marker]))
        out.extend(data[i:seg_end])
        i = seg_end

    return bytes(out)


def check_image_metadata(path: Path) -> list[str]:
    """Return violations if an image contains GPS, camera EXIF, or XMP metadata."""
    issues: list[str] = []
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo) if exif else {}
            if gps_ifd:
                issues.append(f"{path}: contains GPS location metadata ({len(gps_ifd)} tags)")
            elif exif and len(exif) > 0:
                issues.append(f"{path}: contains EXIF metadata ({len(exif)} tags)")
            if "xmp" in img.info:
                issues.append(f"{path}: contains XMP metadata")
    except Exception as exc:
        issues.append(f"{path}: failed to inspect image metadata ({exc})")
    return issues


def check_file(path: Path) -> list[str]:
    """Run filename, text-content, and image-metadata security checks on a single file."""
    issues: list[str] = []
    posix = path.as_posix()

    # Never scan this scanner script itself for its own regex literals
    if posix.endswith(("scripts/security_check.py", "tests/test_security_check.py")):
        return issues

    for desc, pat in FORBIDDEN_FILE_PATTERNS:
        if pat.search(posix):
            issues.append(f"{path}: forbidden filename ({desc})")

    if not path.is_file():
        return issues

    ext = path.suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        issues.extend(check_image_metadata(path))
        return issues

    if ext in SKIP_CONTENT_EXTENSIONS:
        return issues

    try:
        raw = path.read_bytes()
    except OSError as exc:
        issues.append(f"{path}: unreadable ({exc})")
        return issues

    if b"\x00" in raw[:8192]:
        return issues  # Binary file

    text = raw.decode("utf-8", errors="ignore")
    for line_no, line in enumerate(text.splitlines(), start=1):
        if "security-check: ignore" in line:
            continue
        for desc, pat in SECRET_AND_PATH_PATTERNS:
            if pat.search(line):
                issues.append(f"{path}:{line_no}: matched {desc}")
    return issues


def get_staged_files() -> list[Path]:
    proc = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
        check=True,
        capture_output=True,
        text=True,
    )
    return [Path(line.strip()) for line in proc.stdout.splitlines() if line.strip()]


def get_tracked_files() -> list[Path]:
    proc = subprocess.run(
        ["git", "ls-files"],
        check=True,
        capture_output=True,
        text=True,
    )
    return [Path(line.strip()) for line in proc.stdout.splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description="Scan staged or tracked files for leaks.")
    parser.add_argument("--staged", action="store_true", help="Scan git staged files (pre-commit)")
    parser.add_argument("--all-tracked", action="store_true", help="Scan all git tracked files")
    parser.add_argument("files", nargs="*", type=Path, help="Specific file paths to scan")
    args = parser.parse_args()

    targets: list[Path] = []
    if args.staged:
        targets = get_staged_files()
    elif args.all_tracked:
        targets = get_tracked_files()
    else:
        targets = args.files

    all_issues: list[str] = []
    for path in targets:
        all_issues.extend(check_file(path))

    if all_issues:
        print("SECURITY CHECK FAILED — commit blocked:", file=sys.stderr)
        for item in all_issues:
            print(f"  - {item}", file=sys.stderr)
        print(
            "\nFix the findings above (or add `# security-check: ignore` for intentional false "
            "positives).",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
