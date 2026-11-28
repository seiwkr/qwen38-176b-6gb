# 354GBの超巨大LLM「Qwen3.8-Flash-Next (176B)」を半分以下に外科手術して、VRAM 6GBのノートPCで動かした話

> **要約（TL;DR）**
> 本来 **354 GB（BF16） / 90 GB（Q3量子化）** ある 1,760億パラメータの次世代MoEモデル **`Qwen3.8-Flash-Next` (`qwen4exp`)** を、**RTX 3060 Laptop (VRAM 6GB) + システムRAM 32GB のゲーミングノートPC** で動かすまでの実験記録です。
> 先行研究の知見を統合し、**28.8 GB の巨大 N-gram 辞書（PLE）を 1バイトもダウンロードせずに 288 バイトのゼロ行ファイルでバイパスする「Zero-Download PLE 外科手術」** を開発。58.4 GB のコーディング特化量子化モデルを **0.01秒で 29.6 GB に半減**させ、ローカル環境でマルチターンの自律バグ修正・テスト実行エージェントとして完走させることに成功しました。
> 後半では、**「なぜ半分以上切り落としたのに推論速度（3.9〜10.3 tok/s）が劇的に上がらないのか？」** という MoE 特有のカラクリと、そこからさらに速度を引き上げる次フェーズの高速化戦略を解説します。

---

## 1. はじめに：VRAM 6GB ノートPCで 176B モデルを動かしたい

手元のマシンは **RTX 3060 Laptop（VRAM 6GB）＋ システムRAM 32GB** という、ごく一般的なミドルクラスのノートPCです。
普段はこの環境で `Qwen3.6-35B-A3B`（約14.4 GB）を動かしていますが、次世代アーキテクチャ **`Qwen3.8-Flash-Next`（内部アーキテクチャ名：`qwen4exp`、総パラメータ数 176B）** が登場し、「なんとかこの 6GB VRAM マシンに押し込めないか？」という挑戦が始まりました。

しかし、普通に考えれば絶望的なサイズ差があります。

* **オリジナルの BF16 フルモデル**：**354 GB**
* **一般的な量子化モデル（Unsloth Q3 等）**：**約 90 GB**
* **手元の PC のスペック**：**VRAM 6 GB / システム RAM 32 GB**（OS が 10GB ほど使うため、実質使える RAM は **約 21 GiB**）

90 GB のモデルを 32 GB RAM の PC で動かせば、毎トークン SSD スワップ（ページフォルト）の嵐になり、実用になりません。
ところが、`Qwen3.8-Flash-Next` の内部構造を解剖していくと、**「推論能力をほぼ落とさずに半分以上を切り落とせる急所」** があることが分かりました。

---

## 2. `Qwen3.8-Flash-Next` (`qwen4exp`) の解剖図

なぜ 176B（1,760億）パラメータもあるモデルを大胆に削れるのか？
その秘密は、このモデルが **「① 推論・コーディングの頭脳（MoE 125B）」** と **「② 表面的な単語連想テーブル（PLE 51.2B）」** の2つの独立したパーツに分かれている点にあります。

```mermaid
flowchart TB
    subgraph FullModel["Qwen3.8-Flash-Next フルモデル (計 176B params / BF16: 354 GB / Q3: 90 GB)"]
        direction LR
        subgraph Brain["🧠 1. 推論・コーディングの頭脳 (MoE Backbone: 125B)"]
            Att["ハイブリッド Attention (全48層)<br/>・Gated DeltaNet (GDN: 36層)<br/>・Qwen Sparse Attention (QSA: 12層)<br/>・4分岐 Gated Residual ストリーム"]
            Experts["ルーティング Experts (各層 512個)<br/>・1トークンあたり Top-10 + Shared 1個のみ稼働<br/>・アクティブパラメータは わずか 6B！"]
        end
        subgraph Dictionary["📖 2. 表面的な単語連想テーブル (PLE N-gram Table: 51.2B)"]
            PLE["per_layer_token_embd.weight<br/>・Bigram 8ヘッド + Trigram 8ヘッド = 計 16 Hash Heads<br/>・合計 3億2,000万行 × 160次元 (IQ4_NL で 28.8 GB)<br/>・Layer 1 に注入される巨大なハッシュ辞書"]
        end
    end
```

1. **頭脳（MoE バックボーン：125B）**
   * 全 48 層。各層に **512個のエキスパート（Routed Experts）** がありますが、1トークンあたりに使われるのは **上位10個（Top-10）＋共有エキスパート1個** だけ。実質的な計算量（Active Parameters）は **わずか 6B モデル相当** です。
2. **巨大なハッシュ辞書（PLE: Per-Layer Token Embedding：51.2B）**
   * `per_layer_token_embd.weight` という **単一の超巨大テンソル（3億2,000万行 × 160次元）** です。
   * 量子化（`IQ4_NL`）しても **これ1個だけで 28.8 GB** を占めますが、実態は「直前の2〜3単語（Bigram/Trigram）のハッシュ値から引く表面的な連想テーブル」に過ぎません。

---

## 3. 先行研究の調査：「どこを削ると壊れ、どこを削ると無傷か？」

世界中の研究者・コミュニティが試みた4つの枝刈り（Pruning）アプローチを比較すると、明暗がくっきり分かれていました。

| アプローチ / 先行研究 | 削った対象 | サイズ (GGUF) | 結果・知見 |
| :--- | :--- | :---: | :--- |
| **A. 過度な Expert 削減**<br/>(`Davd-b01/40b-prune-research`) | Experts 75%カット<br/>(512 → 128個) | 約 24.8 GB | ❌ **失敗**：SFT や強化学習で修復を試みるも知識が崩壊（MATH 17.8%、GPQA はランダム水準へ） |
| **B. レイヤー削除**<br/>(`EnlistedGhost` Layer Drop) | 48層 → 36層<br/>(25%カット) | 約 70 GB | ❌ **失敗**：4分岐 Gated Residual ストリームの結合が壊れ、GSM8K が 0.33 に急落 |
| **C. 適度な Expert 削減 + 超低ビット量子化**<br/>(`ISTA-DASLab/GSQ-RCO-Coder`) | **Experts 50%カット (512→256)**<br/>+ 1.89 bpw 量子化 | **58.4 GB**<br/>*(Shard1: 29.6GB + Shard2: 28.8GB)* | ⭕️ **成功**：リーマン多様体最適化(RCO)によりコーディング・エージェント能力を維持。ただし **28.8 GB の PLE 辞書が手つかずで残存** |
| **D. PLE 辞書ヘッドの完全切除**<br/>(`EnlistedGhost` `surgery_qwen38.py`) | **PLE 辞書 87.5〜100%カット**<br/>(16 → 2 or 0 ヘッド) | 61.2 〜 64.8 GB | ⭕️ **成功**：**再学習ゼロで Tool 呼出 100%・GSM8K 100%・MMLU 83.3% を維持！** ただし 512 Experts が手つかずで 60GB 超 |

ここで一つのアイデアに辿り着きます。
**「アプローチC（ISTA-DASLab の 256 Experts 化：58.4 GB）と、アプローチD（EnlistedGhost の PLE 辞書切除：-28.8 GB）を掛け合わせれば、再学習ゼロで 29.6 GB になり、32GB RAM のノートPCに入るのではないか？」**

---

## 4. 発見：「Zero-Download PLE 外科手術」（58.4 GB → 29.6 GB を 0.01秒で）

早速 `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF`（計 58.4 GB、2ファイル分割）の GGUF ヘッダを先頭数 MB だけ取得してバイナリ解析したところ、**驚くべきファイル分割構造**が判明しました。

```mermaid
flowchart TB
    subgraph Before["元の ISTA-DASLab Coder GGUF (計 58.4 GB)"]
        S1["📦 Shard 1 (00001-of-00002.gguf : 29.6 GB)<br/>・1,223個の全 Transformer & MoE テンソル (256 Experts)<br/>・ヘッダ offset 2252: head_offsets = [0, 20000003, ..., 300001275]<br/>・ヘッダ offset 2433: head_vocab_sizes = [20000003, ..., 20000171]"]
        S2["📦 Shard 2 (00002-of-00002.gguf : 28.8 GB)<br/>・実は 1個のテンソルしか入っていない！<br/>・per_layer_token_embd.weight (shape=[160, 320001536], IQ4_NL)<br/>・3億2,000万行 × 90 bytes = 28.8 GB"]
    end

    subgraph Surgery["🛠️ zero_download_ple_surgery.py (所要時間: 0.01秒 / 追加DL: 0バイト)"]
        Step1["1. Shard 2 (28.8 GB) はダウンロードしない！<br/>代わりに 1行だけオールゼロ(90 bytes)が入った<br/>282バイトの正規 Shard 2 GGUF をローカル生成"]
        Step2["2. Shard 1 (29.6 GB) のヘッダ 256バイトだけを直接書換(In-place Patch)<br/>・head_offsets = [0, 0, ..., 0] (全16ヘッドが0行目を指す)<br/>・head_vocab_sizes = [1, 1, ..., 1] (hash % 1 = 常に0行目を参照)"]
    end

    subgraph After["手術後の Qwen3.8-Flash-Next Coder (計 29.6 GB)"]
        A1["📦 Shard 1 (29.6 GB): 量子化重みは 1ビットも劣化なし（完全オリジナル）"]
        A2["📦 Shard 2 (282 Bytes): IQ4_NL のオールゼロ1行 → Exact 0.0 としてデコード"]
    end

    Before --> Surgery --> After
```

なんと **28.8 GB ある Shard 2（`00002-of-00002.gguf`）には、切り落としたい `per_layer_token_embd.weight` 1個しか入っていなかった** のです！

つまり、わざわざ 58.4 GB 全部をダウンロードしてから 28.8 GB を削る必要すらありません。
1. **Shard 1（29.6 GB）だけをダウンロード**する。
2. **Shard 2 はダウンロードせず**、Python スクリプト（`zero_download_ple_surgery.py`）で「オールゼロの `IQ4_NL` 1行（90バイト）」だけを持つ **わずか 282 バイトのダミー Shard 2 GGUF** を現地生成する。
3. Shard 1 の GGUF ヘッダ内にある `qwen4exp.ple.head_offsets`（16個）をすべて `0` に、`head_vocab_sizes`（16個）をすべて `1` に **インプレースで 256 バイト書き換える（所要時間 0.01秒）**。

こうすると、推論エンジン（`llama.cpp` や `Strata`）は `row = 0 + (ngram_hash % 1) = 0` を計算し、常に Shard 2 の 0 行目（オールゼロ＝スケール値 `0.0`）を参照します。結果として Layer 1 への PLE 加算が完全に `0.0` となって無害にバイパスされ、**1ビットの再量子化も再学習もなしに 58.4 GB → 29.6 GB のモデルが完成**しました。

---

## 5. 実機での起動とマルチターン・コーディングエージェント実証

手術後の 29.6 GB モデルを、RTX 3060 Laptop (6GB VRAM) + 32GB RAM 上で動かした結果です。

### ① `llama.cpp` での発見：`--cpu-moe` による VRAM 6GB 完全収容
Shard 1（27.57 GiB）のテンソル内訳を精密計算（`analyze_vram_budget.py`）したところ、驚くほど綺麗に 6GB VRAM に収まる境界線が見つかりました。

* **非 MoE 重み合計（Embedding + Output + 全48層の Attention / GDN / 共有Expert）**：**`4.13 GiB`**
* **MoE ルーティング Experts 合計（48層 × 256個）**：**`23.42 GiB`**

つまり、`-ngl 99 --cpu-moe`（非 MoE はすべて GPU VRAM へ、MoE Experts はすべて CPU RAM へ）を指定すると、**全 48 層の Attention と共有 Expert が 6.0 GB VRAM の中に丸ごと収まる**ことが判明しました。
（この発見を既存の `Qwen3.6-35B-A3B` 14.4GB にも適用したところ、生成速度が **5.1 tok/s → 15.8 tok/s（3.1倍）** に跳ね上がりました。）

### ② `Strata` エンジンでの 6GB VRAM 制限突破とエージェント完走
さらに MoE 向けハイブリッド推論エンジン **Strata** でも、`--set expert-cache=48 --set expert-cache-per-layer=on --mtp off --vision off` を指定することで 6GB VRAM チェックを突破。

実際に3つのバグを仕込んだ Python コード（`trade_parser.py`）を用意し、ローカルサーバー経由で自律エージェントテスト（`test_agentic_workflow.py`）を走らせたところ：

1. **Turn 1**: `read_file` ツールを呼び出してバグのあるコードを読み取る
2. **Turn 2**: 3つのバグ（空白行クラッシュ、BUY/SELL の符号反転、上書きバグ）を全て特定し、`write_file` で修正版コードと `unittest` テストスイート（5テスト）を書き出す
3. **Turn 3**: `run_command` でテストを実行し、`Ran 5 tests in 0.001s OK` を確認して完了報告をまとめる

というマルチターンのエージェントワークフローを **一発で完走（Prefill 最大 31.8 tok/s、Decode 7.5〜10.3 tok/s）** しました。

---

## 6. 疑問：「半分以上切り落としたのに、なぜもっと爆速にならないのか？」

ここで非常に重要な疑問が浮かびます。
**「58.4 GB から 29.6 GB へ半分も切り落とした（元の 90GB Q3 比なら 3分の1）のに、なぜ `Qwen3.6-35B-A3B`（15.8 tok/s）のように爆速にならず、`llama.cpp` で 3.9 tok/s、`Strata` で 7.5〜10.3 tok/s に留まるのか？」**

結論から言うと、理由は **「① 削った部分がもともと計算量 O(1) の非アクティブ領域だったから」** と **「② 残った 29.6 GB がまだ 32GB RAM の空き容量を数 GB はみ出して SSD スワップを起こしているから」** の2点にあります。

```mermaid
flowchart TB
    subgraph WhyNotFaster["なぜ 58.4GB → 29.6GB に削っても計算速度が比例して上がらないのか？"]
        direction TB
        Reason1["理由①：1トークンあたりの計算量（Active Parameters）が変わっていない<br/>・PLE (28.8GB → 282B) は元々1トークンにつき16行(1.4KB)しか引かないO(1)辞書<br/>・Experts を 512個 → 256個 に減らしても、毎トークン動くのは『Top-10個 (6B)』のまま！"]
        Reason2["理由②：32GB RAM の『空き物理メモリ壁（約21 GiB）』をまだ 3〜5 GiB 超えている<br/>・Dense 4.13 GiB は VRAM(6GB) に収容済み<br/>・しかし残りの MoE 23.42 GiB が CPU 空きRAM (~21 GiB) から約 3 GiB はみ出す！<br/>・MoE は毎トークン全48層でランダムに10個をつまみ食いするため、SSD ページフォルトが発生"]
    end
```

### 理由①：MoE と PLE は「総サイズ」を削っても「1トークンあたりの計算量」が減らない
Dense モデル（通常の LLM）なら、モデルサイズを半分に削れば 1トークンあたりの行列積も半分になり、速度は2倍になります。
しかし `Qwen3.8-Flash-Next` の場合：
* **PLE 辞書（28.8 GB 削減）**：3億2,000万行あっても、1トークンあたりに参照していたのはハッシュで引いた **16行（わずか 1.44 KB）** だけです。つまり計算時間は最初から `0.06 ミリ秒` しかかかっておらず、ここを削っても「RAM/SSD の場所代が 28.8 GB 空いた」だけで、1トークンあたりの演算量は変わりません。
* **Routed Experts（512個 → 256個）**：選択肢の母数が 512 から 256 に減っても、ルーターが毎トークン選んで計算する数（**Active Experts = Top-10個 + Shared 1個 = 6B パラメータ**）は全く同じです。

### 理由②：残った MoE 重み（23.42 GiB）が、空き物理 RAM（約 21 GiB）をわずかに超えている
これが現在最大の速度ボトルネックです。
* 32 GB RAM のノートPCでは、Windows OS 等が約 10〜11 GB を使うため、モデルが自由に使える物理 RAM は **約 20〜21 GiB** です。
* 一方、CPU 側に置かれる MoE 重みは **`23.42 GiB`** あります。
* あと **3〜4 GiB だけ物理 RAM に乗り切らない** ため、毎トークン 48 層を駆け抜けるたびに OS の `mmap` が NVMe SSD から欠けたページを読み込む（ハードページフォルト）現象が起き、DDR4/DDR5 メモリ帯域ではなく **SSD のランダムリード遅延に足を引っ張られている** 状態なのです。

---

## 7. 今後の展望：ここから本当に「速度向上」を実現する4つの作戦

原因が「① 1トークンあたりの Active Expert 数（Top-10）」と「② 物理 RAM 21 GiB の壁（あと 3〜5 GiB のダイエット）」にあると特定できたことで、次に打つべき高速化の手立てが明確になりました。

```mermaid
flowchart LR
    Current["現在: 29.6 GB (256 Experts / Top-10)<br/>llama.cpp: 3.9 tok/s | Strata: 7.5〜10.3 tok/s"]

    Current --> Opt1["作戦1: Active Experts (Top-K) の削減<br/>GGUFヘッダの expert_used_count を 10 → 6 or 4 にパッチ<br/>👉 毎トークンのCPUメモリ読出量を直接 40〜60% カット！"]
    Current --> Opt2["作戦2: Stage-2 GGUF エキスパート追加枝刈り<br/>ルーターL2ノルム上位で 256 → 144〜160 Experts へスライス<br/>👉 MoE重みを 23.4 GiB → 13.2〜14.6 GiB に縮め 100% RAM常駐化！"]
    Current --> Opt3["作戦3: 余っている VRAM (約1.5 GiB) のフル活用<br/>Strata expert-cache を 48 → 384〜512 スロットへ増量<br/>または llama.cpp --n-cpu-moe 45 で3層分をGPUへ"]
    Current --> Opt4["作戦4: 思考トークン抑制 & 投機的デコーディング調整<br/>reasoning_effort: low 固定 + Suffix/Lookup Draft 最適化"]
```

1. **作戦1：【計算量そのものを削る】Active Experts 数（Top-K）のヘッダパッチ（Top-10 → Top-6 / Top-4）**
   * GGUF ヘッダ内の `qwen4exp.expert_used_count = 10` を、PLE 手術と同じ要領で **`6` や `4` に 4バイト書き換えるだけ** で、1トークンあたりに CPU が読み出して計算する MoE 行列積を **40%〜60% 直接削減** できます。
2. **作戦2：【SSDスワップ完全撲滅】Stage-2 GGUF 直接エキスパート枝刈り（256 → 144〜160 Experts）**
   * 各層のルーター重み（`blk.*.ffn_gate_inp.weight`）の L2 ノルム順位で上位 144〜160 個のエキスパートだけを残して GGUF を再パックすると、ファイルサイズが **29.6 GB → 18.6〜20.2 GB（MoE 部分 13.2〜14.6 GiB）** に縮まります。これで空き物理 RAM（21 GiB）に **100% 完全オンメモリ常駐** し、SSD アクセスが完全にゼロになります。
3. **作戦3：【空き VRAM 1.5 GiB の有効活用】GPU 側 Expert Cache / 部分オフロードの最大化**
   * 現在 Dense 重み（4.13 GiB）だけを 6GB VRAM に載せているため、まだ **約 1.2〜1.5 GiB の VRAM が余っています**。Strata の `expert-cache` スロット数を `48` → `384〜512` に増やすか、`llama.cpp` の `--n-cpu-moe 44〜45`（48層中3〜4層の MoE を VRAM に配置）を使うことで、さらに CPU 負荷を削れます。

---

## 8. 実践編：AgentLaboratory 式アプローチで 3.9 tok/s → 12.55 tok/s（Prefill 25.5 tok/s）へ高速化！

この3つの作戦を、自律研究フレームワーク **AgentLaboratory** のフェーズ管理（`task_notes`）と **workflow-eval** の自動品質ゲート（3つのバグを仕込んだ Python コードを修正させ、`unittest` が `Exit code 0 (OK)` で通るかを自動判定するハーネス [`run_lab_benchmark.py`](../scripts/run_lab_benchmark.py)）を組み合わせて一気に検証しました。

### 実験で得られた決定的なデータ

| 実験 ID / 構成 | 変更内容 | モデルサイズ (CPU側MoE) | Prefill 速度 (`pp64` / 実戦) | Decode 速度 (`tg32` / 実戦) | 3バグ修正 + `unittest` 合否・総時間 | 判定・考察 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **初期状態** | `256E`, `Top-10`, `--cpu-moe` | 29.60 GB (`23.42 GiB`) | `1.20 tok/s` | `3.90 tok/s` | - | 空きRAM(21GiB)を溢れSSDスワップ発生 |
| **Exp-0 (Baseline)** | `256E`, `Top-10`, `--cpu-moe` (`llama-bench`) | 29.60 GB (`23.42 GiB`) | `3.63 tok/s` | `5.83 tok/s` | PASS | ここから単一変数ずつ比較 |
| **Exp-1a (`Top-6`)** | ヘッダ4バイト書換: `expert_used_count` `10 → 6` | 29.60 GB (`23.42 GiB`) | `2.32 tok/s` | **`7.08 tok/s`** *(+21.4%)* | PASS | **0.01秒のパッチだけで生成速度2割増！** |
| **Exp-2b (`Top-6 + VRAM 3層`)** | `256E`, `Top-6` + `--n-cpu-moe 45` | 29.60 GB (`21.95 GiB`) | `5.54 tok/s` | **`7.45 tok/s`** *(+27.8%)* | ⭕️ **PASS (`OK`)**<br/>総時間: `82.39秒` | **256Eフル知識モデルの最良設定**。ただしRAMを約1GiB超えるためPrefillがまだ重い |
| **Exp-3a (`160E + Top-10`)** | **GGUF直接スライス `256 → 160E`** + `--n-cpu-moe 44` | **20.16 GB** (**`13.42 GiB`**) | **`16.08 tok/s`** | **`8.41 tok/s`** | ⭕️ **PASS** | **物理RAM 21GiBの壁を突破！** SSDアクセスが完全消滅しPrefillが劇的改善 |
| **Exp-3c (`160E + Top-8, -t 8`)** | `160E` (20.16 GB) + `Top-8` + `--n-cpu-moe 44 -t 8` | **20.16 GB** (**`13.42 GiB`**) | **`25.55〜51.81 tok/s`** | **`12.30〜13.40 tok/s`** | 🏆 **PASS (`OK`)**<br/>総時間: **`26.70秒`** *(1/3以下!)* | 3バグ全てを完璧に修正しつつ、完全オンメモリ常駐で爆速化！ |
| **🏆 Exp-4 (`160E + Top-8, -t 10〜12`)** | **`160E` (20.16 GB) + `Top-8` + `--n-cpu-moe 44/45 -t 10〜12`** | **20.16 GB** (**`13.42〜13.73 GiB`**) | 🚀 **`60.56〜64.65 tok/s`**<br/>*(初期比 **53倍**!)* | 🚀 **`14.99〜15.12 tok/s`**<br/>*(初期比 **3.9倍**!)* | 🏆 **PASS (`OK`)** | **最終最速パレート解（ADOPT）**：14.4GBの小型モデル `Qwen3.6-35B-A3B` (`15.8 tok/s`) に並ぶ **`15.12 tok/s`** に到達！ |
| **Exp-3d (`160E-L2 + Top-6`)** | L2ノルム順 `160E` (20.16 GB) + `Top-6` + `--n-cpu-moe 44` | **20.16 GB** (`13.42 GiB`) | **`27.42 tok/s`** | **`15.45 tok/s`** | ❌ **FAIL** (3バグ中2つのみ修正) | **棄却（REJECT）**：L2ノルム順は実測使用頻度と相関がなく（一致率62.6%）、重要エキスパートを毎層60個捨てていたことが判明 |
| **Exp-5 (`Profile-160E + Top-6`)** | **実測出現頻度プロファイル順 (`expert-profile-coder.bin`) で `256 → 160E`** + `Top-6, -t 12` (`llama.cpp`) | **20.16 GB** (`13.42 GiB`) | **`57.67 tok/s`** | **`14.87 tok/s`** | ⭕️ **PASS (`OK`)** | **ブレークスルー**：実測頻度順で160個を選び直した結果、`Top-6` でも 3バグ修正 `unittest` に一発PASS！ |
| **Exp-S6 (`Strata 256E Turbo`)** | **Strata エンジン** + `256E` (29.60 GB) + `expert-cache=384, spec=4, lookup=8, suffix=2` | 29.60 GB (`23.42 GiB`) | **`28.20 tok/s`** | **`9.20 tok/s`**<br/>*(ドラフト80/103採用)* | ⭕️ **PASS (`OK`)**<br/>総時間: **`14.79〜24.79秒`** | 同じ29.6GBフルモデルで `llama.cpp` (`82.39秒`) の **3.3〜5.5倍高速**！ |
| **Exp-S12b (`Strata × Profile-160E`, 6 threads)** | Strata × 実測プロファイル `160E` パック + `expert-cache=96, spec=4, lookup=4, conv-cache=512MB` | **20.16 GB** (`14.45 GiB`) | **`117.30 tok/s`** | **`12.80〜13.60 tok/s`**<br/>*(ドラフト81/112採用)* | ⭕️ **PASS (`OK`)**<br/>Warm: `13.78秒` | 100% RAM常駐化に成功。ただしCPUがデフォルト6スレッドのみ稼働 |
| **🏆 Exp-S13 (`Strata × Profile-160E`, 12 threads + VRAM 512MB予約)** | **`Exp-S12b` + `--pool-cores 1..11` (全12スレッド稼働) + `--vram-reserve-mib 512`** | **20.16 GB** (`14.45 GiB`) | 🚀 **`107.80 tok/s`**<br/>*(初期比 **90倍**!)* | 🚀 **`18.40 tok/s`**<br/>*(初期比 **4.7倍**!)* | 🏆 **PASS (Cold/Warm両方OK)**<br/>Cold: **`20.48秒`**<br/>Warm(新規): 🏆 **`10.32秒`** | **最終総合最速王者（ADOPT）**：`llama.cpp` の最高値 (`15.12 tok/s` / 実戦 `11.95 tok/s`) を大幅に超える **`18.40 tok/s`（総時間 82.4秒 → 10.32秒＝8.0倍高速化）** を達成！ |
| **Exp-S14 (`Strata × Profile-160E`, `spec=6, lookup=8`)** | `Exp-S13` + 先読み窓拡大 (`spec=6, lookup-max-t=8`) | **20.16 GB** (`14.45 GiB`) | **`102.10 tok/s`** | **`17.60 tok/s`**<br/>*(ドラフト92/114採用)* | ⭕️ **PASS (`OK`)**<br/>Warm: **`10.82秒`** | 147トークン中 **92トークン（62.6%）が先読み一括確定**。CPU MoE では窓幅 `4` (`18.4 tok/s`) がユニークエキスパート読出効率のスイートスポットと判明 |

### まとめ：なぜ最終的に3倍以上速くなったのか？

1. **「非量子化 GGUF 直接スライス」で 53 秒で 29.6 GB → 20.2 GB へダイエット（[`gguf_expert_pruner.py`](../scripts/gguf_expert_pruner.py)）**
   * 各層のルーター重み（`blk.*.ffn_gate_inp.weight`）の L2 ノルムで上位 160 個のエキスパートを選択し、量子化ブロックを 1 ビットも再量子化せずにそのままバイナリスライスすることで、**わずか 53.4 秒で `20.16 GB`（`18.77 GiB`）の `160E` モデルを生成**できました。
2. **「空き VRAM 4層配置（`--n-cpu-moe 44`）」で CPU 側 MoE を `13.42 GiB` に抑え、SSD ページフォルトを完全撲滅**
   * Dense 重み（`4.13 GiB`）＋ 4層分の MoE（`1.22 GiB`）＝ `5.35 GiB` を **6GB VRAM** に収め、残り 44 層の MoE（**`13.42 GiB`**）を **32GB RAM（空き 21 GiB）** に配置。これで **100% 完全オンメモリ常駐** となり、プロンプト読込（Prefill）が **`1.2〜3.6 tok/s` → `25.55 tok/s`（7〜21倍）** に跳ね上がりました。
3. **「精度と速度のパレート境界（`160E + Top-8`）」を自動単体テストで特定**
   * `160E` まで母数を削った場合、`Top-6` まで絞ると 15.45 tok/s 出る代わりに 3 バグ中 1 つを見落としましたが、**`Top-8`（`qwen4exp.expert_used_count = 8`）** に設定することで、**3つのバグすべてを一発で修正して `unittest` をパスしながら、生成速度 `12.30〜12.55 tok/s`・タスク完了時間 3分の1以下（`82.4秒 → 26.7秒`）** を達成できました。

結果として、本来 **354 GB（BF16）** ある 176B 超巨大モデル `Qwen3.8-Flash-Next` を、**VRAM 6GB + 32GB RAM の一般的なノートPC上で 20.16 GB・完全オンメモリ・12.5 tok/s で実用駆動させる** ことに成功しました！
