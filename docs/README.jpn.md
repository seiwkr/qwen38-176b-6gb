[English](../README.md) | 日本語 | [中文](README.zh-CN.md)

# Qwen3.8-Flash-Next (176B) on 6GB VRAM

VRAM **6GB 以上**＋RAM **16GB〜64GB 以上**の Windows PC で、176B マルチモーダル MoE モデル **`Qwen3.8-Flash-Next`（Sync-XS）** を動かすための起動ランチャー＆エンジン最適化パッチです（**6GB VRAM＋32GB RAM** で検証済み・大容量 GPU / RAM 環境にも自動スケール対応）。

公式 Sync-Strata アプリの 8GB VRAM 制限を回避し、ローカルに **OpenAI / Anthropic 互換 API（`http://127.0.0.1:8080/v1`）** と **ブラウザ UI** を起動します（最大 256K コンテキスト・画像入力・多言語対応）。

| モード                | コマンド           | VRAM / RAM 目安                                      | 生成（会話 / コード）                     | 読込（長文 4K+）         | 用途                                                                               |
| --------------------- | ------------------ | ---------------------------------------------------- | ----------------------------------------- | ------------------------ | ---------------------------------------------------------------------------------- |
| **標準（64K）** | `start.bat`      | VRAM **5.2〜5.5 GB** / RAM **14〜16 GB** | **30〜45** / **50〜62 tok/s** | **220〜311 tok/s** | **基本はこれ**（`16/8` lookup・動的 VRAM/RAM 制御対応）                    |
| **128K 長文**   | `start.bat 128k` | VRAM **5.5〜5.7 GB** / RAM **15〜18 GB** | **30〜45** / **49〜62 tok/s** | **220〜311 tok/s** | バランス長文向け（`8/4` lookup＋VMM 下書きヘッド退避）                           |
| **256K 長文**   | `start.bat 256k` | VRAM **5.75 GB** / RAM **16〜20 GB+**    | **30〜45** / **49〜62 tok/s** | **217〜311 tok/s** | 128K 超の長文向け（`4/0` lookup・VMM 下書きヘッド退避で2ターン目以降も高速読込） |

> ※ 上表は RTX 3060 6GB＋`build_engine.bat` 適用時の実測（未適用時は約半分／短文・画像読込は 55〜100 tok/s）。
> ※ **補足（動作確認環境）**: **Windows 11 + RAM 32GB + RTX 3060 Laptop (6GB VRAM)** でのみ動作確認しています（他 GPU / RAM 容量への自動スケール処理は実装していますが、実機未検証です）。
> ※ **精度実測（RTX 3060 6GB・パッチ適用）**: **HumanEval Pass@1 `92.7%`（152/164）**・平均 **43.9 tok/s**（[bench_humaneval.py](../scripts/bench_humaneval.py)・エージェント無し 0-shot・`T=0.0`・`reasoning_budget=768`／[結果 JSON](../results/humaneval_sync_xs_summary.json)）。

---

## クイックスタート（3 ステップ）

### 必要環境

- **OS / Python**: Windows 11 / Python 3.10+
- **GPU**: NVIDIA VRAM **6GB 以上**（CUDA 13 対応ドライバ／8GB〜24GB+ 環境ではキャッシュ・KV・MTP 配置を自動最適化）
- **RAM / ストレージ**: RAM **32GB** 推奨（16GB〜64GB+ で常駐エキスパート予算を自動調整）/ 空き **65GB 以上**

### 1. セットアップ（初回のみ）

モデル・エンジン・Vision 構成と必要な Python パッケージを一括取得します。

```powershell
git clone https://github.com/seiwkr/qwen38-176b-6gb.git
cd qwen38-176b-6gb
.\setup.bat
```

### 2. サーバー起動

初回起動のみ最適化データの生成に 2〜3 分かかります。`ready:` と表示されれば起動完了です。コンソールに読込・生成速度ログがリアルタイム表示され、**ウィンドウを閉じる（×）か `Ctrl+C` で停止**します。

```powershell
.\start.bat            # 標準（64K・Vision ON・ログ表示／× で停止）
.\start.bat 128k       # 128K バランス長文モード（8/4 lookup）
.\start.bat 256k       # 256K 長文モード
.\start.bat uncensored # 拒否低減 ON（初回に 480 KB 低歪み Huihui ベクトルを自動取得／128k・256k・bg と併用可）
.\start.bat bg         # バックグラウンド起動（ログは logs/ へ出力）
.\start.bat status     # 状態確認
.\start.bat stop       # 停止（バックグラウンド起動時など）
```

> ※ `start.bat` 先頭の設定行（`MAXCONTEXT` / `UNCENSORED` / `BG` など）を書き換えれば、ダブルクリック起動時の既定値も変更できます。

### 3. 接続して使う

**基本は OpenAI / Anthropic 互換の任意アプリに API を登録するだけ** で使えます（Cline / Continue / Open WebUI / 自作スクリプト等）。

- **API 設定**:
  - **Base URL**: `http://127.0.0.1:8080/v1`
  - **モデル名**: `qwen3.8-flash-next-sync-xs`
  - **API キー**: `local` など任意のダミー値
- **ブラウザ UI**: `http://127.0.0.1:8080/`（画像添付対応）
- **クライアント設定サンプル（必要な場合のみコピーして利用）**:
  - **Codex CLI**: [configs/codex/local.config.toml](../configs/codex/local.config.toml) を `config.toml` として配置し `CODEX_HOME=<そのフォルダ>` で起動
  - **OpenCode**: [configs/opencode/opencode.json](../configs/opencode/opencode.json) を `~/.config/opencode/opencode.json` へコピーして利用（ローカル Strata 設定＋Playwright MCP 込み）

---

## 推奨: パッチ済みエンジンのビルド（速度 1.5〜2 倍）

Visual Studio 2022 Build Tools（C++）＋ CUDA 13 Toolkit があれば、`build_engine.bat` だけでソース取得・パッチ適用・ビルド・配置まで自動完了します（VRAM 約 550 MiB 削減・生成速度 1.5〜2 倍・VMM 下書きヘッド退避による 128K/256K 複数ターン高速プリフィル・極小 1 枠 VRAM フォールバック・区切り対応 2 段階 DRY サンプラー・EOS ガード強化に対応）。

```powershell
.\build_engine.bat check   # 前提ツール・GPU アーキテクチャの確認のみ
.\build_engine.bat         # 自動検出してビルド＆配置（例: .\build_engine.bat 89 でアーキテクチャ指定）
```

---

## 詳細ドキュメント・メモリ配置の内訳

- **手動ビルド・詳細オプション**: [BUILD_ENGINE.md](BUILD_ENGINE.md)
- **実験記録・ベンチマーク全量**: [RESEARCH_NOTE.md](RESEARCH_NOTE.md)

<details>
<summary>GPU VRAM / システム RAM に載る重みの内訳を見る</summary>

- **GPU VRAM（常駐重み 約 2.3 GiB）**: Dense 重み `1.84 GiB`（パッチ適用後）＋出力ヘッド `0.33 GiB`＋MTP 下書き用 Dense `0.11 GiB`。ここに KV キャッシュ（6GB〜8GB 環境の 64K〜256K 時は VRAM に約 `0.15 GiB` のみ常駐し残りを RAM へストリーミング）・状態バッファ（`0.11 GiB`）・CUDA 作業領域・Windows 描画分が加わるため、**最低 6GB VRAM** が必要です。残りの空き VRAM は自動キャッシュに充てて高速化しています。
- **システム RAM / SSD**: 512 エキスパート（`20.5 GB`）は RAM（搭載／空き RAM に応じて自動調整：32GB で 8 GiB、64GB+ で最大 21 GiB 全常駐）＋SSD、PLE（`30.5 GB`）は SSD からオンデマンドで読み込みます。
- **自動スケール・手動制御の箇所（12GB+ VRAM・Lookup・動的 VRAM/RAM）**: [scripts/start_sync_xs_fast.ps1](../scripts/start_sync_xs_fast.ps1) で制御しています。**12GB+ VRAM** 環境では全コンテキスト（64K/128K/256K）で自動的にフル `16/8` lookup が有効になり、64K は KV 全量 VRAM 常駐（`KvResident=0`）になります。手動調整したい場合は引数（`-LookupMaxT` / `-LookupChain` / `-ResidentBudgetGiB` / `-VramReserveMiB`）または環境変数（`STRATA_QL_VRAM_PRESSURE=0` / `STRATA_QL_RAM_ELASTIC=0` / `STRATA_DRY_MULT=0`）で上書き可能です。

</details>

---

## 謝辞・上流との役割分担

本プロジェクトは優れた上流 OSS・公開モデルの成果の上に成り立っています。モデル重みと推論エンジン本体は自作・再配布していません。各開発者の皆さまに深く感謝いたします。

| プロジェクト / 作者                                                                                                                                                                                               | 上流で提供されているもの（そのまま利用）                                               | 本リポジトリでの追加・改造                                                                                                                                                  |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)**（Qwen Team）                                                                                                                        | 176B マルチモーダル MoE ベースモデル本体（512 エキスパート・248K 語彙）                | 枝刈りせずフル構成のまま 6GB VRAM で運用                                                                                                                                    |
| **[Sync-Strata](https://github.com/hiruhiru2005/sync-strata) / [sync-strata-engine](https://github.com/hiruhiru2005/sync-strata-engine) / [Sync-XS](https://huggingface.co/hiru2005/Sync-XS)**（hiruhiru2005） | Windows CUDA 13 ビルド、日本語キャリブレーション済み Sync-XS パック、API サーバー基盤  | 8GB VRAM 制限の CLI 回避、統合 `.bat` ランチャー、6GB 向け差分パッチ（[sync_xs_lab_engine.patch](../patches/sync_xs_lab_engine.patch)）                                    |
| **[Strata](https://github.com/Niko1221/Strata)**（Niko1221）                                                                                                                                                 | VRAM / RAM / SSD の 3 階層オフロード＆KV ストリーミング推論エンジン本体                | 下書きエキスパートの RAM 退避、Dense 量子化（VRAM 約 550 MiB 削減）、VMM 下書きヘッド退避（+146 MiB）、極小 1 枠 VRAM フォールバック、2 段階 DRY サンプラー、EOS ガード強化 |
| **[llama.cpp](https://github.com/ggml-org/llama.cpp)**（ggml-org）                                                                                                                                           | DRY（Don't Repeat Yourself）サンプラー手法および途中 EOS 早出し知見（#19513 / #27756） | 手法を参考に Strata へ区切り対応 2 段階 DRY（`scripts/make_dry_breakers.py`）と単一バッククォート／スペース EOS ガード（`scripts/make_eos_guard.py`）を実装             |
| **[Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)**                                                                                                                                        | Vision 用 `mmproj-F16.gguf`                                                          | `setup.bat` での自動取得と CPU 版 Vision 統合                                                                                                                             |
| **[alesha-pro](https://huggingface.co/alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Strata-GGUF) / [huihui-ai](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated)**                  | 低歪み拒否方向射影ベクトル（`Huihui-Qwen3.8-Flash-Next-refusal-direction-r.gguf`）   | `start.bat uncensored` 初回実行時に自動ダウンロードし、同梱ベクトルと要素単位 AND 合成（`scripts/make_consensus_cvec.py`）して使用 |

## ライセンス

- 本リポジトリのスクリプト・設定・ドキュメント・パッチは [MIT License](../LICENSE) です。
- モデル重みおよび推論エンジン本体は再配布していません。各上流ライセンスに従ってください。
