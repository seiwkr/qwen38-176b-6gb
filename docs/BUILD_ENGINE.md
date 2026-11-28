# パッチ済みエンジンのビルド手順 / Building the Patched Engine

本リポジトリの 6GB VRAM 向け最適化（MTP ホスト退避・Hyper-Connection Q4_0-split・緩い検証・EOS ガード・`-RouterQ8`）は、上流 `sync-strata-engine` への差分パッチ（[patches/sync_xs_lab_engine.patch](../patches/sync_xs_lab_engine.patch)）として提供しています。

## 前提ツール / Prerequisites
- **Git for Windows**
- **Visual Studio 2022 Community / Build Tools**（ワークロード「C++ によるデスクトップ開発」、CMake / Ninja 付属）
- **CUDA Toolkit 13.0 以上**（例: `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0`）

## 方法 1: バッチファイルで自動ビルド（推奨 / Recommended）

リポジトリルートで `build_engine.bat` を実行するだけで、VS 2022・CUDA 13・GPU アーキテクチャを自動検出し、クローン → パッチ適用 → ビルド → 配置まで一括で行います。

```powershell
.\build_engine.bat check        # 前提ツールと GPU アーキテクチャの検出確認のみ
.\build_engine.bat              # 自動検出してビルド＆配置
.\build_engine.bat 89           # GPU アーキテクチャを手動指定する場合（例: RTX 40xx = 89, RTX 30xx = 86）
.\build_engine.bat reconfigure  # CMake を再構成してリビルドする場合
```

完了後、`sync_strata_lab\engine_patched\bin\strata.exe` に配置され、`start.bat`（`256k` / `coder` 含む）が自動的にパッチ済みエンジンを使用します。

## 方法 2: 手動ビルド（x64 Native Tools Command Prompt for VS 2022）

```bat
rem 1. 上流エンジンソースを取得し、パッチ基準コミット (824dc0a) に合わせる
git clone https://github.com/hiruhiru2005/sync-strata-engine.git engine_src
cd engine_src
git checkout 824dc0a

rem 2. 本リポジトリの 6GB 向け差分パッチを適用
git apply --whitespace=nowarn ..\patches\sync_xs_lab_engine.patch

rem 3. CMake 構成＆ビルド（CUDA 13.0 とお使いの GPU アーキテクチャを指定。RTX 3060 は 86）
set "CUDAToolkit_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0"
cmake -B build-cu13 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="%CUDAToolkit_ROOT%\bin\nvcc.exe" -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-cu13 --target strata

rem 4. 成果物を配置（start.bat が自動検出します。CUDA DLL は engine\bin から自動参照されます）
mkdir ..\sync_strata_lab\engine_patched\bin 2>nul
copy /y build-cu13\strata.exe ..\sync_strata_lab\engine_patched\bin\strata.exe
```

## 詳細な起動オプション（PowerShell からフォアグラウンド起動）

```powershell
# 画像入力（Vision）を無効化したい場合
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start_sync_xs_fast.ps1 -NoVision

# さらに VRAM 余裕を作りたい場合（ルーター/Indexer Q8_0 化、純減 -66.3 MiB。パッチ済みエンジン時のみ有効・既定 OFF）
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start_sync_xs_fast.ps1 -MaxContext 262144 -FastPrefill -RouterQ8
```

> 開発者向け: パッチ差分を UTF-8 で再出力する場合は `cmd /c "git -C engine_src diff 824dc0a > patches\sync_xs_lab_engine.patch"` を使用してください（Windows PowerShell 5.1 の `>` は UTF-16LE になるため避けてください）。
