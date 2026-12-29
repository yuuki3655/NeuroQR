# NeuroQR — Offline Neural 2D Code (PoC)

完全オフライン環境で高解像度画像を復元できる次世代2次元コードの Proof of Concept（PoC）プロジェクトです。  
詳細は [project_overview_poc_prd.md](./project_overview_poc_prd.md) を参照してください。

## ビルド・パッケージ管理方針

本プロジェクトでは **Bazel は採用せず**、各プラットフォームの標準ツールを組み合わせます。

* **PC側（Phase 1〜2: 研究・シミュレーション・2Dコード生成・モデル変換）:** `uv` + `pyproject.toml`（Python 3.12）
* **Android側（Phase 3: オフライン読み取り・推論アプリ）:** `Gradle (Kotlin DSL)`（`android/` 以下に配置予定）

## ディレクトリ構成

```text
NeuroQR/
├── project_overview_poc_prd.md  # PoC PRD
├── pyproject.toml               # Python依存関係・ビルド定義 (uv)
├── src/neuroqr/
│   ├── coding/                  # トークン⇄ビット変換・グレイコード・インターリーブ
│   ├── noise/                   # ビット反転(BSC)・2Dバーストノイズシミュレータ
│   ├── metrics/                 # PSNR / SSIM / BER / TER 評価指標
│   └── models/                  # VQ-VAE等のモデルインターフェース
├── scripts/                     # 検証・環境チェックスクリプト
├── tests/                       # ユニットテスト
└── android/                     # (Phase 3で追加予定: Kotlin + Gradle)
```

## クイックスタート（Phase 1）

```bash
# 依存関係の同期
uv sync

# GPU / 環境チェック
uv run python scripts/check_env.py

# テスト実行
uv run pytest

# セキュリティ pre-commit フックの有効化（機密キー・ローカルパス・画像EXIF/GPSを自動ブロック）
git config core.hooksPath .githooks
```
