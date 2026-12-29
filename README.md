# NeuroQR — Offline Neural 2D Code (PoC)

完全オフライン環境で高解像度画像を復元できる次世代2次元コードの Proof of Concept（PoC）プロジェクトです。  
詳細は [project_overview_poc_prd.md](./project_overview_poc_prd.md) を参照してください。

* **Interactive Browser Demo (GitHub Pages / Zero Backend):** `https://yuuki3655.github.io/NeuroQR/`  
  （`docs/` 以下をそのまま GitHub Pages で公開可能。ONNX Runtime Web + OpenCV.js + Service Worker により初回ロード後はオフラインでも動作）

## ビルド・パッケージ管理方針

本プロジェクトでは **Bazel は採用せず**、各プラットフォームの標準ツールを組み合わせます。

* **PC側（Phase 1〜2: 研究・シミュレーション・2Dコード生成・ONNX変換）:** `uv` + `pyproject.toml`（Python 3.12）
* **Webデモ（GitHub Pages Static Demo）:** `docs/`（ビルド不要の静的 HTML / ES Modules + ONNX Runtime Web + OpenCV.js）
* **Android側（Phase 3: オフライン読み取り・推論アプリ）:** `Gradle (Kotlin DSL)`（`android/` 以下に配置予定）

## ディレクトリ構成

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

## クイックスタート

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
