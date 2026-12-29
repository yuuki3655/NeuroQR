# NeuroQR — ECC-Free Neural 2D Code (PoC)

[English](#english) | [日本語](#日本語)

---

<a id="english"></a>

## English

**NeuroQR** is a Proof-of-Concept **ECC-free neural 2D code** that packs a **512×512 photo into 6.0 KB** and reconstructs it **completely offline** without Reed-Solomon error correction.

Instead of storing fragile entropy-coded formats like JPEG (which collapse after just ~5 flipped bits without heavy ECC), NeuroQR stores discrete **VQ-VAE latent tokens** ordered via recursive PCA binary-tree partitioning (**BinTree-PCA**). When camera noise, blur, or smudges flip 1%–10%+ of bits, the flipped codewords still land on semantically nearby codebook entries, allowing graceful neural decoding.

* **Live Browser Demo (Zero Backend / Offline-Ready):** [https://yuuki3655.github.io/NeuroQR/](https://yuuki3655.github.io/NeuroQR/)
  * Runs 100% client-side with **ONNX Runtime Web (INT8 WASM)** + **OpenCV.js** + Service Worker offline cache.
  * Includes **Photo → NeuroQR Encoder**, **Interactive Noise/Smudge Lab**, and **Image / Live Camera Multi-Frame Scanner**.

### Key PoC Highlights

| Method (512×512, No ECC) | Payload | BER 0% (PSNR / SSIM) | BER 0.01% (~5 bits) | BER 3.0% (~1,475 bits) |
| --- | ---: | :---: | :---: | :---: |
| **NeuroQR (`VQ-f8 BinTree-PCA`)** | 6.00 KB | 28.1 dB / **0.80** | **28.1 dB / 0.80** | **23.4 dB / 0.67** |
| **JPEG 512² (`q=9`, raw)** | 5.90 KB | 28.5 dB / 0.76 | 9.3 dB / 0.41 | Decode Fail (0%) |
| **JPEG 512² (`q=9`, header protected)** | 5.90 KB | 28.5 dB / 0.76 | 10.7 dB / 0.52 | 11.0 dB / 0.39 |

* **2D Code Layout (`SPEC_V1_231`):** `231×231` cells (`50,000` data bits), four `15×15` corner finders (with a `3×3` white center hole at Top-Left for orientation), a **`7×7` alignment lattice** (49 anchors) with 2-pass Thin-Plate Spline (TPS) mesh rectification, bit interleaving, and XOR whitening.
* **Optical Resilience:** Achieves **0.40% BER** under combined tilt, strong barrel lens distortion (`k1 = -0.22`), 55% shadow gradient, and glare; supports **progressive multi-frame soft-bit fusion** for harsh live-camera conditions.
* **Compact Models:** INT8 quantized VQ-f8 with BinTree-PCA baked directly into the codebook weights (`25.4 MB` encoder + `36.9 MB` decoder).

### Quick Start

```bash
# Install Python dependencies (with ONNX export tools)
uv sync --extra export

# Enable pre-commit security hook (blocks secrets, local paths, and image EXIF/GPS)
git config core.hooksPath .githooks

# Verify GPU environment and run tests
uv run python scripts/check_env.py
uv run pytest

# Launch the static web demo locally (http://localhost:8000/)
python3 -m http.server 8000 --directory docs
```

---

<a id="日本語"></a>

## 日本語

**NeuroQR** は、完全オフライン環境で **512×512 画像をわずか 6.0 KB のドットパターンから復元できる、誤り訂正なしのニューラル2次元コード** の Proof of Concept（PoC）プロジェクトです。詳細は [project_overview_poc_prd.md](./project_overview_poc_prd.md) を参照してください。

従来のリード・ソロモン符号などの数学的な誤り訂正を使わず、**再帰PCA二分木（BinTree-PCA）** でコードブックを並べ替えた **VQ-VAE 潜在トークン列** を直接2次元コードに格納します。読み取り時のノイズや汚れで数%〜10%以上のビット反転が起きても、JPEG のような雪崩崩壊を起こさず、AIデコーダの意味的補完によって自然な画像を復元できます。

* **ブラウザ動作デモ（GitHub Pages / バックエンド不要）:** [https://yuuki3655.github.io/NeuroQR/](https://yuuki3655.github.io/NeuroQR/)
  * `docs/` 以下をそのまま GitHub Pages で公開可能。**ONNX Runtime Web（INT8 WASM）** ＋ **OpenCV.js** ＋ Service Worker キャッシュにより、初回ロード後は機内モード（完全オフライン）でも動作します。

### ビルド・パッケージ管理方針

本プロジェクトでは **Bazel は採用せず**、各プラットフォームの標準ツールを組み合わせています。

* **PC側（Phase 1〜2: 研究・シミュレーション・2Dコード生成・ONNX変換）:** `uv` + `pyproject.toml`（Python 3.12）
* **Webデモ（GitHub Pages Static Demo）:** `docs/`（ビルド不要の静的 HTML / ES Modules + ONNX Runtime Web + OpenCV.js）
* **Android側（Phase 3: オフライン読み取り・推論アプリ）:** `Gradle (Kotlin DSL)`（`android/` 以下に配置予定）

### ディレクトリ構成

```text
NeuroQR/
├── project_overview_poc_prd.md  # PoC PRD
├── pyproject.toml               # Python依存関係・ビルド定義 (uv)
├── .githooks/pre-commit         # 機密キー・ローカルパス・画像EXIF/GPS 混入防止フック
├── docs/                        # GitHub Pages 用 Static Web デモ（Encode / Noise Lab / Camera Scan）
├── src/neuroqr/
│   ├── coding/                  # トークン⇄ビット変換・グレイコード・BinTree-PCA・インターリーブ
│   ├── noise/                   # ビット反転(BSC)・2Dバーストノイズシミュレータ
│   ├── metrics/                 # PSNR / SSIM / BER / TER 評価指標
│   ├── models/                  # VQ-VAE / 量子化TAESD コーデック
│   └── code2d/                  # NeuroQR v1 (231×231 / 7×7 TPSメッシュ補正・ソフトビット融合)
├── scripts/                     # 検証・JPEG比較・ONNX変換・Webアセット生成・セキュリティ検査
├── tests/                       # ユニットテスト
└── android/                     # (Phase 3で追加予定: Kotlin + Gradle)
```

### クイックスタート

```bash
# 依存関係の同期（ONNX変換を含む場合は --extra export）
uv sync --extra export

# セキュリティ pre-commit フックの有効化（機密キー・ローカルパス・画像EXIF/GPSを自動ブロック）
git config core.hooksPath .githooks

# GPU / 環境チェック & テスト実行
uv run python scripts/check_env.py
uv run pytest

# Static Web デモのローカル起動（http://localhost:8000/）
python3 -m http.server 8000 --directory docs
```
