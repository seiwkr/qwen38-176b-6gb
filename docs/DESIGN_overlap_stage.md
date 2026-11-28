# 設計メモ：層ごとの同期の重なり・`stage`・層をまたぐパイプライン（読み取り専用の調査）

2026-11-25。コード変更・サーバー起動・ベンチなし。根拠はすべて `engine_src/` のソースと既存ログ（`sync_strata_lab/sync_xs_8080.engine.log` 末尾の `decode timing` 行）。行番号は `engine_src/` 配下。

## 0. 結論（先に）

1. **`stage` は PLE（n-gram 埋め込み）の行読み**。`ms_host` に積まれるのは `stage_inputs`・`prefetch_rows` の発行・`PleTable::gather_batch`。この表は 28.8 GB（3.2 億行 × 90 B）で、RAM に載らず既定の `--ple-io direct`（SSD のランダム読み）になっている。ログの `stage` は T=2.3 で 2.5 ms、T=3〜4 で 14〜16 ms、コピー窓 T=7.8 で 0.03 ms。**窓の長さではなく、行キャッシュ・先読みを外れた行の数で決まる**。
2. 1 層の流れは「GPU のルーター → ホストへ合図 → 計画 → PCIe コピー ‖ CPU 行 ‖ GPU の VRAM 専門家 → 結合 → 次層の dense」。**専門家の 3 経路は互いに重なっているが、「専門家の相」と「次層の dense」は直列**（次層の入力が今層の結合出力だから、データ依存で外せない）。
3. PCIe 待ち約 10 ms は**ほぼ回線の転送時間そのもの**（下の見積もり）。ホスト関数（flag B）の遅延ではない。縮めるには「計画の前に転送を始める」しかなく、これは既存の `STRATA_QL_PREFETCH` 系の設計だが、Windows では `STRATA_QL_DMA_GPUFLAG=1` が必須で止まっている。
4. 最初にやる実験：**PLE を `--ple-io mmap` にして `stage` を消す**（引数 1 つ。コード変更なし）。

## 1. 1 層（1 検証窓の 1 層分）の実際の順序

GPU 側（グラフ内、`core/verify.cpp`）とホスト側（`Verifier::run` のループ、`core/expert_source.cpp` の dispatch）の対応：

| # | 誰が | 何を | 出典 |
|---|---|---|---|
| 1 | GPU | attention / GDN → ルーター（top-10）→ `doorbell_publish*`（x と ids を mapped メモリへ書き、`seq` を +1） | verify.cpp:2412-2423、elementwise.cu:238 |
| 2 | GPU（別ストリーム） | 共有専門家を `sh_stream` へ fork（ホスト待ちと独立。CUDA は既定で有効） | verify.cpp:376-385, 2452-2470 |
| 3 | ホスト | `while (*seq < want)` で自旋（= **GPU-reach wait**、`ms_wait`） | verify.cpp:3641, 3742 |
| 4 | ホスト | 計画（hit/PCIe/CPU/skip の分類）→ `P.publish`（**flag A**、GPU の plan） | expert_source.cpp:7725 |
| 5 | ホスト | `P.fetch` = PCIe 担当の専門家を `cudaMemcpyAsync`（`--pcie-mode dma`）。**flag B** は `cudaLaunchHostFunc` でコピー完了後に上がる（`STRATA_QL_DMA_GPUFLAG=0` のため） | verify.cpp:4048-4118、expert_source.cpp:7730 |
| 6 | ホスト | CPU 担当の行：活性の量子化 → jobs → `run_split_multi_native`（mode 7 = ONEPHASE、既に有効）→ `*flag = want`（**CPU rows の flag**） | expert_source.cpp:7803-7993、pool.cpp:1424-1450、verify.cpp:3740 |
| 7 | GPU | `wait flag A` → plan を取り込み → VRAM hit の専門家 → `wait flag B` → PCIe 専門家（staging から）→ `wait CPU rows` → 行を mapped から取り込み → 結合 | verify.cpp:2558-2623 |
| 8 | GPU | 結合 → 次層の dense → 次層のルーター（→ 1 に戻る） | — |

**今重なっているもの**：5（PCIe コピー）‖ 6（CPU 計算）‖ 7 の VRAM hit 計算 ‖ 2（共有専門家）。PCIe 比率は `STRATA_QL_PCIE_AUTO`（`pcie-share.json`）が両待ちの釣り合いに寄せている。
**直列のまま**：1→3→4（合図の往復。計画は GPU 側の hit 計算の前提）、4→5（**転送は計画の後**にしか始まらない）、6 の開始（4・5 の後）、7→8（結合が全経路の完了待ち）。

### 診断項目の出どころ（`generate.cpp:19423-19470`）
- `GPU-reach wait` = `ms_wait` = 3 の自旋時間（verify.cpp:3742）。中身は「前層で CPU 行の flag を上げてから、GPU が結合＋dense＋ルーターを終えて ring するまで」＋「CPU が GPU 側の専門家を待った分」。
- `per-layer host` = `ms_pool`（verify.cpp:3743）= 4〜6 の時間。内訳 `plan/actq/jobs/CPU` は `expert_source.cpp:7990-7993`。CPU（pool.run）が大半（12.95 ms）。
- `stage` = `ms_host`（verify.cpp:3501 / 3584 / 3738）。
- `ql lag`（`STRATA_QL_LAG=1`、`ql_lag.hpp`）：GPU 自身が flag で自旋した時間を種類別に数える（A=plan, B=PCIe, rows=CPU）。`PCIe share` は flag B、`CPU rows` は rows の flag（verify_kernels.cu:1333-1342、elementwise.cu:273-281）。`reach − post` が「CPU が GPU を待った分」（generate.cpp:19464-19468）。

### 窓内の時間の合わせ（T=2.3 の窓、43.17 ms、ログ実測）
GPU-reach 18.76（= dense 13.7 + CPU が待った約 4.7）＋ host pool 18.13 ＋ stage 2.47 ＋ draft 4.27。
**CPU は dense の間（約 18 ms = 窓の 43%）遊び、GPU は専門家の相で約 15 ms（37%）遊ぶ**。互いに相手の仕事を待つ交互実行になっている。

### PCIe 待ちの下限（回線の時間）
note 9-3：PCIe 担当は約 5.3 個/層 × 0.86 MB × 48 層 ≒ 218 MB/窓。実効 12.5 GB/s（Gen4 x8、`nvidia-smi` で上限 x16 に対し x8）で **17.5 ms/窓の回線占有**。GPU の hit 計算などと重なって見える待ちが 10〜13 ms。つまり flag B を GPU の kernel（GPUFLAG=1）に替えても、**転送時間の大部分は消えない**。作者の 3080 実測でも GPUFLAG 0/1 で 90.7/90.3 tok/s の差（`sync_strata_lab/launcher/sync_launch.py:490-496`）。

## 2. `stage` の中身と、なぜ長い窓で伸びるか

コード上の経路（非 all-resident = いまの構成）：
- `run()` 冒頭：`stage_inputs`（µs 級）→ 窓の各トークンの PLE 行（16 行/トークン）を `prefetch_rows` で非同期発行（verify.cpp:3466-3478）。`ms_host += ` は 3501。
- 層 0 の **pool が終わった後**に `gather_batch` で全トークン分を回収（verify.cpp:3733-3739）。`*flag = want`（3740）より前なので、**GPU は層 0 の CPU rows 待ちの中でこの読みを待たされる**（GPU が遊ぶ）。層 1 の PLE 用コピーが同じ flag に連動するための配置（コメント verify.cpp:3727-3732）。
- `gather_batch`（kernels/ngram.cpp:596-）：Direct モードは、**窓の全トークンが先読みスロットに一致したときだけ**速い経路（:614-635）。1 トークンでも不一致なら `wait_prefetches` → **全行を再発行して SSD の往復を丸ごと待つ**（:637-646）。先読みスロットは 16 個（`kMaxPrefetch`、ngram.cpp:240）。
- MTP の下書きは、下書きトークンごとに `prefetch_rows` を呼ぶ（core/mtp.cpp:1688-1700）ので下書き窓は当たりやすい。**prompt-lookup / suffix の窓は下書きが MTP を通らず先読みされない**（lookup 16・chain 8 が有効な構成）。行キャッシュ（既定 100 万行 = 約 94 MB、generate.cpp:1010）に当たれば速いが、新しい文脈では外れる。
- 既定が direct のまま：`--ple-io` を渡していない（`scripts/bench_sync_xs_6gb.py:77-117`）。自動 RAM 化（generate.cpp:5275-5310）は表 28.8 GB ＋ エキスパート RAM ＋ 余裕 8 GiB が 31.6 GB に入らず不採用。直読みの起動時プローブは 14.4k〜133k 行/秒でぶれる（最新ログは 14.4k 行/秒で「measures slow」警告）。

**ログとの整合**：T=2.3（MTP 窓）2.47 ms／T=3.07（15.6 ms）／T=4.27（14.3 ms）／T=6.03（6.7 ms）／T=10.1（13.2 ms）／T=7.8 のコピー窓 0.03 ms。長さに比例せず、**新規文脈ほど大きい**。これは行ミスで説明できる（コピー窓は同じ n-gram が行キャッシュに残る）。
**不確かな点**：PLE だけの時間を測る専用カウンタはない（`ms_host` 全体しか見えない）。T=3 で 15 ms は、プローブ値（14k 行/秒）から見ても 48 行で 3〜4 ms のはずで、**SSD が同時に別の読み（RAM 段に載らない専門家ファイル読み）で混んでいる可能性**がある。実験 1 が確認になる。

**隠せるか／消せるか**
- 消す：PLE をページキャッシュ常駐にする（`--ple-io mmap`。ロックなし。空き RAM は約 22 GB、`gather_batch` の mmap 経路は `PrefetchVirtualMemory` で窓分を先に一括ヒントしてから読む、ngram.cpp:654-680）。
- 隠す（コード）：(a) 一部不一致でも一致分は使い、残りだけ発行する、(b) `gather_batch` を pool の後ではなく層 0 のドアベル待ちの自旋中（verify.cpp:3641 の前後）へ移す。隠せるのは層 0 の時間 ＋ pool(0) ＝ 約 1〜1.5 ms まで。SSD の遅延そのものは消えないので、**消す方が効く**。

## 3. 層をまたぐパイプライン

**CPU の行は先行できない**：専門家への入力 x は、今層の結合出力 → 次層の attention の後でしか決まらない（hyper-connection の 4 本の残差ストリームも、混合の入力が前層の出力）。ids を当てても計算に使う x がない。**先行できるのはデータの移動（PCIe コピー）だけ**で、回線は窓の約 56% が空いている。

既存の仕組み（いずれも「ids を先に当てる」側）：

| 仕組み | 何をするか | 現状 |
|---|---|---|
| `STRATA_QL_PREFETCH=m`（+`_MODE`, `_STATS`） | **E0**＝その層の FFN 側 HC 読み＋ルーターを入口の残差 R に当て（mixer 前）、予測した PCIe 専門家 m 個を計画の前にコピー（verify.cpp:1636-1676、expert_source.cpp:6950） | `pf_live` が `ql_dma_gpuflag() && pcie_mode==0` を要求（verify.cpp:3562-3564）。Windows は GPUFLAG=0 固定で **off**（「GPUFLAG=1 は 503」note 9-2） |
| `STRATA_QL_PREDICT_STATS=2` | E0/E1 の的中統計のみ（出力は変えない）。PCIe 専門家の被覆を出す | 未使用 |
| `STRATA_QL_GPU_AHEAD=1`（+`DIRECT_AHEAD=N`） | 今層のルーターの直後に **次層**のルーター重みを今層の MoE 入力に当て、`ql_set_gpu_pred`（verify.cpp:101-105, 3694-3696）。ただし使い道は**ファイル層の先読み**（expert_source.cpp:7445-7449） | 冷たい読みは 0 件（note 9-8）なので効果なし |
| `RouterLookahead`（`STRATA_LOOKAHEAD=0/1`, `_K`, **`STRATA_LOOKAHEAD_STATS=1`**） | CPU スレッドで次層のルーターを今層の入力に当てる（expert_source.cpp:7438-7443、generate.cpp:8346-8375）。**`STATS=1` は recall / precision / 「PCIe 担当のうち何割を当てたか」を 100 窓ごとに出す測定専用**（expert_source.cpp:4040-4061） | 未測定。**層間予測の精度を env だけで測れる** |
| `STRATA_QL_DMA_THREAD` | DMA 投入を別スレッドへ | GPUFLAG=1 が前提で不可 |
| `--adapt-async 1`（使用中） | RAM↔VRAM のスワップを窓の合間に非同期で進める（約 1 個/窓、`adapt wait` 0.06 ms） | 層間の重ねとは別物 |
| `STRATA_COLD_OVERLAP=1`（使用中）、`STRATA_IO_PF_GATE`（既定有効） | ファイル層の冷たい blob を背景で読む／ゲート | 冷たい読み 0 件で無関係 |
| mode 5/7（`STRATA_QL_FUSED_QUANT`／`STRATA_QL_POOL_ONEPHASE=1`） | CPU プールの gate/up→量子化→down を 1 バッチに融合 | **mode 7 が既に有効**（pool.cpp:1424-1450）。追加の余地なし |
| `--pipeline-windows`／`--layer-split` | 段をまたぐ窓の重ね | 複数 GPU 専用。単一 GPU では不可 |

**層 l+1 の転送を層 l の dense の裏で走らせられるか**：予測が当たれば可能。リードは E0 なら「その層の attention 分」（約 0.1〜0.2 ms）、GPU_AHEAD 方式（層 l のルーター直後に l+1 を当てる）なら「層 l の専門家の相＋層 l+1 の attention」（約 0.5 ms）で、1 層分のコピー 0.36 ms（4.5 MB / 12.5 GB/s）を覆える。外れた分は回線を無駄に使うが、回線は 44% しか使われていない。

## 4. `start_sync_xs_fast.ps1` で使っていない設定（効く可能性があるもの）

`build_config`（bench_sync_xs_6gb.py:57-65）と serve の設定 JSON に既にあるものは除く。環境変数はプロセス環境が子へ引き継がれる（serve/server.py:3419-3429 の `child_env`。設定 JSON の `env` に載っているキーだけが上書きされる）ので、スクリプトの前に `$env:` で渡せば効く。引数は現状スクリプトに `-ExtraArgs` がないため 3 行の追加が要る（下記）。

| 設定 | 一行の説明 | env のみ？ |
|---|---|---|
| `--ple-io mmap`（`ram` は容量不足） | PLE 表をページキャッシュ経由に（stage の主因を消す） | 引数（スクリプト 3 行） |
| `--ple-row-cache N`（既定 1,048,576 行） | direct 時の行キャッシュ。例 `8388608`（約 0.75 GB）で外れを減らす | 引数 |
| `STRATA_QL_PCIE_LAYER=1`（`_COLD0`, `_W`） | PCIe 個数を層ごとの miss から決める（全体比率ではなく）。β は lag から学習（expert_source.cpp:6741-6770） | **env** |
| `STRATA_LOOKAHEAD_STATS=1` | 次層ルーターの recall と「PCIe 担当の被覆」を出す測定専用 | **env** |
| `STRATA_QL_PREDICT_STATS=2` | E0/E1 の的中を出す測定専用（GPU に少し負荷） | **env** |
| `STRATA_QL_LAG=1` | 誰が誰を待ったかの診断（`ql lag` 行）。測定時は付ける | **env** |
| `STRATA_QL_HOSTSPLIT=1` | ホスト内訳（plan→publish、fetch 呼び出し、窓末の同期） | **env** |
| `STRATA_FUSE_WAIT=2` | plan の待ちとコピーを 1 kernel に融合（CUDA は Turing 以外 off。層あたり約 2.4 µs 節約の見込みで窓 0.1〜0.3 ms） | **env** |
| `STRATA_QL_PREFETCH=4..6` ＋ `STRATA_QL_DMA_GPUFLAG=1` | E0 先読み。Windows は止まる。**HAGS 無効**（`HwSchMode=1` 実測）を有効にすると挙動が変わる可能性（未検証・再起動要） | env＋OS 設定 |
| `--pcie-mode kernel` | GPU がピン留めメモリを直接読む。flag B もホスト関数も不要だが約 10 GB/s で SM を使う（verify.cpp:446-449 のコメント）。dma より遅い見込み | 引数 |
| `STRATA_QL_ROUTE_KEEP=k` | 全トークンで上位 k 専門家だけ残す（**出力が変わる**＝品質面の別実験） | env |
| `STRATA_QL_TAIL_SKIP_COLD` | 冷たい専門家の skip（冷たい読み 0 件で無関係） | — |

## 5. 変更案（効果の大きい順、最大 4 つ）

**1. PLE をページキャッシュ常駐にして `stage` を消す（まず `--ple-io mmap`、だめなら窓の読みを先行化）**
- 見込み：チャット窓 2.5 → 約 0.3 ms（−2.2 ms/窓、43 ms に対し約 5%：48 → 51 tok/s）。長い窓（T=3〜4、70〜83 ms、stage 14〜16 ms）で −11〜14 ms（T=4.27：42 → 約 50 tok/s、T=3.07：36 → 約 45 tok/s）。コード編集の長い窓は平均 70 に最も近い所なので効きが大きい。
- 根拠：stage は PLE 回収そのもの（§2）。mmap は窓分を一括ヒントしてから読み、温まれば小フォールトのみ。
- リスク：低〜中。初回は読み込みでフォールト待ちが出る（暖機後に解消）。ページキャッシュは専門家の buffered ファイル層と空きを取り合う（空き約 22 GB）。SATA SSD では逆効果という報告（generate.cpp:5347）だが本機は NVMe。
- 工数：引数版 0.5 h。コード版（一致分の再利用＋層 0 の自旋中に移す）3〜4 h、効果は最大約 1.5 ms（SSD 遅延は残る）。

**2. 層ごとの PCIe/CPU 配分：`STRATA_QL_PCIE_LAYER=1`**
- 見込み：0〜2.5 ms/窓。GPU が CPU を待つ 5 ms と CPU が GPU を待つ 4.7 ms が**同時に非ゼロ**＝層ごとに偏りの向きが違う（全体比率 0.70〜0.81 では揃えられない）。層ごとの max の和 − 和の max に相当する分だけ取れ、重なりの上限は小さい方の約 4.7 ms。ヒューリスティクス（w=0.5、β 学習）で拾えるのは 3〜5 割と見て 1.5〜2.5 ms。
- リスク：低（env のみ・逆戻り容易）。悪化もあり得る（β の学習が `PCIE_AUTO` と干渉しないかは未確認）。工数：0.3 h。

**3. PCIe 先読み（次層の PCIe 担当を dense の裏で転送）**
- 経路 A（コードなし）：HAGS を有効化 → `STRATA_QL_DMA_GPUFLAG=1` ＋ `STRATA_QL_PREFETCH=4`。リードが短い（E0＝attention 分 約 0.1〜0.2 ms）ので最大でも約 2〜3 ms。0.5 h ＋ 再起動。起動不能（503・層 1 のタイムアウト）の恐れ。
- 経路 B（コード）：`pf_live` の GPUFLAG 条件（verify.cpp:3562）を外し、host 関数の flag B でも「先読みコピーは同じ copy ストリームで計画前に積まれる」順序で成立するかを確認、予測の供給元を GPU_AHEAD 方式（層 l のルーター直後に l+1、verify.cpp:101-105）に変える。見込み：PCIe 待ち 10 ms × 被覆 c × 0.8、**c ≥ 0.6 なら約 4 ms（2〜6）**に加え、自動比率が PCIe 側へ寄って CPU 待ち 5 ms も一部減る。**c < 0.4 なら中止**。工数 8〜12 h、リスク高（VRAM に空きがなく先読みスロットはキャッシュ枠から、予測外れで回線を浪費、WDDM の待ち合い）。
- 事前判定は env だけ：`STRATA_LOOKAHEAD_STATS=1`（被覆 c を実測）。

**4. 合図の往復の削減（微小）**：`STRATA_FUSE_WAIT=2`（0.1〜0.3 ms）。flag B のホスト関数→ポーリング化は、作者の GPUFLAG 0/1 差が揺れの範囲（90.7/90.3）で、回線時間が主因（§1）なので**優先しない**（期待値 ≒ 0〜1 ms）。

> 参考（今回は見送り）：`STRATA_PLE_*` の他、下書き 4 ms は GPU が窓の専門家待ちで遊ぶ時間と重ねられない（MTP は検証窓の最終隠れ状態に依存し直列）。CPU の活性量子化 0.96 ms/窓を GPU 側の量子化結果の流用に替える案は ≤1 ms で工数に見合わない。

## 6. 最初の 1 実験：`--ple-io mmap`

`scripts/start_sync_xs_fast.ps1` に 3 行足す（コードではなく起動スクリプト）：

```powershell
# param に追加:   [string]$PleIo = ''
# python ブロックの "if r'$DumpRouting':" の直前に追加:
#   if r'$PleIo': a += ['--ple-io', r'$PleIo']
```

実行（ターミナル 1 でサーバー、2 で計測。基準も同じ手順で `-PleIo` なし／`direct` を取る）：

```powershell
# ターミナル 1
$env:STRATA_QL_LAG = '1'
pwsh -NoProfile -File scripts\start_sync_xs_fast.ps1 -PleIo mmap
# ターミナル 2（起動後 /health が loaded になってから）
python scripts\chat_breakdown.py
python scripts\bench_copy_edit.py --port 8080
Select-String sync_strata_lab\sync_xs_8080.engine.log -Pattern 'decode timing' | Select-Object -Last 20 | ForEach-Object { $_.Line -replace '^(.{0,330}).*(stage [0-9.]+).*$','$1 ... $2' }
```

合格条件：`stage` が T=3〜4 の窓で 14 ms → 2 ms 未満、チャット窓で 2.5 → 0.5 ms 未満、7/7 を維持。**ならない場合**（stage が残る）は、PLE ではなく SSD の混雑（専門家のファイル読み）が主因という意味なので、`--ple-row-cache 8388608` を試し、それでも残るなら §5-1 のコード版へ。

env のみの同時 A/B（サーバーを再起動して 1 設定ずつ。`ab_lenient.ps1` と同じ型）：

```powershell
$env:NOPAUSE = '1'
$cfgs = [ordered]@{
  base  = @{}
  pl1   = @{ STRATA_QL_PCIE_LAYER = '1' }                     # 変更案 2
  la    = @{ STRATA_LOOKAHEAD_STATS = '1' }                   # 変更案 3 の事前判定（測定専用。速度は見ない）
  pred2 = @{ STRATA_QL_PREDICT_STATS = '2' }                  # 同上（E0 の的中。測定専用）
  fw2   = @{ STRATA_FUSE_WAIT = '2' }                         # 変更案 4
}
$names = 'STRATA_QL_PCIE_LAYER','STRATA_LOOKAHEAD_STATS','STRATA_QL_PREDICT_STATS','STRATA_FUSE_WAIT','STRATA_QL_LAG'
foreach ($k in $cfgs.Keys) {
  & .\run_user_fast.bat stop *> $null
  Get-Process strata -ErrorAction SilentlyContinue | Stop-Process -Force
  Start-Sleep 5
  foreach ($n in $names) { Remove-Item "Env:$n" -ErrorAction SilentlyContinue }
  $env:STRATA_QL_LAG = '1'
  foreach ($e in $cfgs[$k].GetEnumerator()) { Set-Item "Env:$($e.Key)" $e.Value }
  $root = (Get-Location).Path
  $null = Start-Job -ScriptBlock { param($r) Set-Location $r; $env:NOPAUSE='1'; & .\run_user_fast.bat *> $null } -ArgumentList $root
  $ok = $false
  for ($i = 0; $i -lt 60; $i++) { Start-Sleep 10; try { if ((Invoke-RestMethod http://127.0.0.1:8080/health -TimeoutSec 3).loaded) { $ok = $true; break } } catch {} }
  if (-not $ok) { Write-Output "$k : server did not start"; continue }
  Write-Output "=== $k ==="
  python scripts\chat_breakdown.py
  python scripts\bench_copy_edit.py --port 8080
  Select-String sync_strata_lab\sync_xs_8080.engine.log -Pattern 'ql lag|lookahead stats|ql predict' | Select-Object -Last 4 | ForEach-Object { $_.Line.Substring(0, [Math]::Min(700, $_.Line.Length)) }
}
& .\run_user_fast.bat stop *> $null
```

見るもの：`pl1` は `ql lag` の「GPU が CPU 行を待つ」と「CPU が GPU を待つ」の**両方**が下がるか。`la` は `votes ... covers X of the PCIe share` の X（0.6 以上なら変更案 3 を検討、0.4 未満なら中止）。`pred2` は E0 の被覆。

## 7. 確認できていないこと

- PLE 読みだけの時間を直接測った数字はない（`ms_host` 全体と窓ごとの相関から推定）。
- E0／次層予測の被覆（c）は本リポジトリに記録がなく未測定。§5-3 の ms は c を仮定した式で、実測で置き換える。
- HAGS 有効化で GPUFLAG=1 が通るかは未検証（推測）。
- `STRATA_QL_PCIE_LAYER` の効果量は理論上限（約 4.7 ms）と拾える割合の仮定による。
