#!/usr/bin/env python3
"""
bench_jp_logic_suite.py
=======================
Lightweight (~60-75s/config) Japanese + Logic + Math + Coding + Context-Cache
quality & speed verification suite for Qwen3.8-Flash-Next (6GB VRAM).

Each experiment changes ONE variable (Single-Variable A/B) and verifies:
  1. jp_fact_extract   : Japanese technical reading comprehension & strict JSON extraction
  2. jp_business_keigo : Natural Japanese honorific email rewrite (no garbling/CN leakage)
  3. jp_logic_puzzle   : 4-person constraint satisfaction logic puzzle in Japanese
  4. jp_math_reasoning : Multi-step Japanese word problem with a subtle trap
  5. code_bugfix_3bugs : Existing Gate-2 `parse_trade_log` 3-bug repair + unittest
  6. ctx_cache_t1 / t2 : ~1,400-token Japanese spec document (Cold Turn 1 -> Cached Turn 2)

Usage:
  python bench_jp_logic_suite.py --exp-id Exp-B0_Baseline --env KEY=VAL ...
"""
import argparse
import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

from run_lab_benchmark import verify_bugfix_code

STRATA_CMD = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Strata" / "terminal" / "current" / "bin" / "strata.cmd"
DEFAULT_MODEL_DIR = Path(r".\models_160e")
DEFAULT_DATA_DIR = Path(r".\strata_data_160e")
DEFAULT_PROFILE = Path(r".\data\profiles\expert-profile-160e.bin")
RESULTS_LOG = Path(r".\results\jp_logic_results.jsonl")

# ~1,300-1,500 token Japanese technical specification document for Context Cache A/B
LONG_JP_SPEC_DOC = """\
# 社内分散ストレージ基盤「AobaStore v4.2」運用仕様書（抜粋）

## 1. システム概要とクラスタ構成
AobaStore v4.2 は、東京リージョン（AZ-1a, AZ-1b, AZ-1c）および大阪リージョン（AZ-2a, AZ-2b）にまたがって稼働する社内向けオブジェクトストレージ基盤である。
各ノードは NVMe SSD 8基（1基あたり 7.68 TB）を搭載し、Erasure Coding（RS 6+3 構成）でデータを冗長化している。
メタデータ管理には Raft 合意アルゴリズムに基づく 5台構成のメタデータクラスタ（MD-01〜MD-05）を使用し、リーダー選出タイムアウトは 1,500 ミリ秒、ハートビート間隔は 250 ミリ秒に設定されている。
通常時の読み取りレイテンシ目標（SLO）は p99 で 18 ミリ秒以下、書き込みレイテンシ目標は p99 で 45 ミリ秒以下である。

## 2. キャッシュ階層と退避ポリシー
各ゲートウェイノードは、L1 メモリキャッシュ（上限 64 GiB、LRU-K 方式）と L2 ローカル NVMe キャッシュ（上限 1.2 TB、FIFO-Reinsertion 方式）の2階層キャッシュを持つ。
オブジェクトサイズが 4 MiB を超えるファイルは L1 キャッシュをバイパスし、直接 L2 キャッシュへ書き込まれる。
さらに、アクセス頻度が直近 24 時間で 3 回未満のコールドデータは、夜間バッチ（毎日 JST 02:30 開始）によって自動的に圧縮形式 Zstd レベル 9 へ再圧縮され、アーカイブ層へ移動する。
ただし、タグ `retention=hot-pin` が付与されたバケットは自動アーカイブの対象外とする。

## 3. 障害検知とフェイルオーバー手順
ノード監視デーモン（aoba-watch）は 10 秒ごとに各ストレージノードのヘルスチェックを実行する。
連続 3 回（計 30 秒間）応答がないノードは「SUSPECT」状態へ遷移し、さらに 60 秒間復旧しない場合に「DEAD」と確定して自動リビルドを開始する。
リビルド帯域の上限は通常時間帯（09:00〜21:00）がノードあたり 400 MB/s、夜間時間帯（21:00〜09:00）が 1,200 MB/s に制限されている。
もし同時に 2 台以上のノードが DEAD 状態になった場合、自動リビルドは安全のため一時停止され、オンコール担当者（一次対応：インフラSREチーム、二次対応：ストレージ開発課）へ PagerDuty 経由で Severity-1 アラートが発報される。
この際、手動再開コマンド `aoba-ctl rebuild resume --force-quorum` の実行には、部長職以上または SRE リードの2名承認（Two-Person Rule）が必須となる。

## 4. セキュリティ・認証・監査ログ
API 認証には短期トークン（有効期限 45 分）と mTLS クライアント証明書を併用する。
暗号化鍵（DEK）は 90 日ごとに自動ローテーションされ、マスター鍵（KEK）は社内 HSM（暗号モジュール群 K-07）に格納されている。
すべての削除リクエスト（DELETE /v4/objects/*）は即時物理消去されず、7 日間のソフトデリート猶予期間（トゥームストーン保持）を経てガベージコレクタにより物理回収される。
監査ログは改ざん防止の WORM バケット `audit-immutable-jp` に 5 年間保管される。

## 5. メンテナンスウィンドウと変更管理
定例メンテナンスは毎月第 3 日曜日の JST 01:00〜05:00 に実施する。
カーネル更新やファームウェア適用を伴うローリング再起動では、同時に停止してよいノード数は同一 AZ 内で最大 1 台までと定められている。
また、切替作業前のチェックリストとして、①未完了リビルド件数が 0 件であること、②Raft リーダーの直近 1 時間の切替回数が 0 回であること、③各ノードの SSD 残寿命（SMART Wear Level）が 15% 以上残っていること、の 3 点を必ず確認する。
緊急パッチ適用時は、変更管理委員会（CAB）の事後承認を 48 時間以内に取得すれば定例外でも実施可能とする。

## 6. 性能チューニング規定値
クライアント SDK のデフォルト再試行回数は 4 回（指数バックオフ：初回 200ms、最大 3,200ms、ジッター ±20%）である。
マルチパートアップロードの推奨パートサイズは 16 MiB（最小 5 MiB、最大 512 MiB）であり、同時並列接続数は 1 クライアントあたり最大 32 本に制限されている。
接続数が上限を超過した場合、ゲートウェイは HTTP 429 Too Many Requests とともに `Retry-After: 5` ヘッダを返却する。
"""


def has_cn_leakage(text: str) -> bool:
    """Detect obvious Simplified Chinese character leakage in Japanese output."""
    # Common Simplified Chinese chars that never appear in standard Japanese
    cn_only = set("这们为发会时对说关问题经产实动进现还应从给让把吗呢吧啊着过没样")
    return any(ch in cn_only for ch in text)


def chat_call(port: int, messages: list[dict], max_tokens: int = 256, timeout_s: int = 90, extra_payload: dict | None = None) -> dict:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload = {
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if extra_payload:
        payload.update(extra_payload)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = round(time.time() - t0, 3)

    usage = data.get("usage", {})
    timings = data.get("timings", {})
    msg = data["choices"][0]["message"]
    content = (msg.get("content") or "").strip()

    p_tok = usage.get("prompt_tokens", 0)
    c_tok = usage.get("completion_tokens", 0)
    cache_n = timings.get("cache_n", 0)
    prompt_n = timings.get("prompt_n", p_tok)
    prompt_ms = float(timings.get("prompt_ms") or 0.0)
    pred_ms = float(timings.get("predicted_ms") or (elapsed * 1000.0))
    p_tps = float(timings.get("prompt_per_second") or 0.0)
    c_tps = float(timings.get("predicted_per_second") or (c_tok / elapsed if elapsed > 0 else 0.0))
    draft_n = int(timings.get("draft_n") or 0)
    draft_acc = int(timings.get("draft_n_accepted") or 0)

    return {
        "content": content,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "cache_n": cache_n,
        "prompt_n": prompt_n,
        "prompt_ms": round(prompt_ms, 1),
        "pred_ms": round(pred_ms, 1),
        "prefill_tok_s": round(p_tps, 2),
        "decode_tok_s": round(c_tps, 2),
        "wall_s": elapsed,
        "draft_n": draft_n,
        "draft_accepted": draft_acc,
    }


PUZZLE_SYSTEM = {
    # v1: the original prompt (results before 2026-11-23 use it)
    "v1": "論理パズルを日本語で簡潔に解き、最後に必ず「1位:〇〇, 2位:〇〇, 3位:〇〇, 4位:〇〇」の形式で結論を書いてください。",
    # v2: conclusion first, then a short justification, so a long derivation cannot cut it off
    "v2": "論理パズルを日本語で解いてください。1行目に必ず「1位:〇〇, 2位:〇〇, 3位:〇〇, 4位:〇〇」の形式で結論を書き、"
          "そのあとに根拠を3行以内で簡潔に書いてください。",
}


def run_suite(port: int = 8080, extra_payload: dict | None = None,
              puzzle_max_tokens: int = 512, puzzle_prompt: str = "v1", ctx_max_tokens: int = 160) -> dict:
    tasks = {}
    ep = extra_payload

    # 1. Japanese fact extraction + strict JSON
    r1 = chat_call(
        port,
        [
            {"role": "system", "content": "あなたは正確な日本語アシスタントです。指示に従い簡潔に回答してください。"},
            {"role": "user", "content": (
                "次の文章から指定された3項目を抽出し、JSONのみ（コードブロック可）で出力してください。\n"
                "キー名: `device`, `battery_hours`, `release_month`\n\n"
                "文章：「新開発の小型センサー『Kaze-M2』は、従来の3倍となる連続稼働時間72時間を実現した。"
                "防水性能はIP67相当で、重さはわずか38グラム。量産モデルの出荷開始は2027年4月を予定しており、"
                "価格は1台あたり12,800円（税別）となる。」"
            )},
        ],
        max_tokens=160,
        extra_payload=ep,
    )
    m = re.search(r"\{[\s\S]*\}", r1["content"])
    ok1 = False
    reason1 = ""
    if m:
        try:
            obj = json.loads(m.group(0))
            cond_dev = "Kaze-M2" in str(obj.get("device", ""))
            cond_bat = "72" in str(obj.get("battery_hours", ""))
            cond_rel = ("4" in str(obj.get("release_month", "")))
            ok1 = cond_dev and cond_bat and cond_rel and not has_cn_leakage(r1["content"])
            reason1 = f"parsed={obj}"
        except Exception as e:
            reason1 = f"json_err={e}"
    else:
        reason1 = "no_json"
    tasks["jp_fact_json"] = {**r1, "passed": ok1, "detail": reason1}

    # 2. Natural Japanese Keigo rewrite
    r2 = chat_call(
        port,
        [
            {"role": "system", "content": "あなたは日本のIT企業のサポート担当です。自然で丁寧なビジネス敬語の日本語のみを使ってください。"},
            {"role": "user", "content": (
                "以下のメモを、顧客向けの簡潔なお詫びメール本文（150〜250文字程度）に書き直してください。\n"
                "- 事象：本日14時に請求書PDFのダウンロードが一時エラーになった\n"
                "- 原因：キャッシュサーバーの設定不備\n"
                "- 状況：14時25分に復旧済み。再発防止策は今週金曜までに反映予定"
            )},
        ],
        max_tokens=220,
        extra_payload=ep,
    )
    c2 = r2["content"]
    has_jp = bool(re.search(r"[ぁ-んァ-ヶ]", c2))
    has_facts = ("14" in c2 and "25" in c2 and ("キャッシュ" in c2 or "設定" in c2) and ("金曜" in c2 or "再発防止" in c2))
    has_keigo = any(k in c2 for k in ("申し訳", "お詫び", "ご迷惑", "いたします", "おります", "申し上げます"))
    ok2 = has_jp and has_facts and has_keigo and (not has_cn_leakage(c2)) and (80 <= len(c2) <= 500)
    tasks["jp_keigo"] = {**r2, "passed": ok2, "detail": f"len={len(c2)} cn_leak={has_cn_leakage(c2)}"}

    # 3. Japanese Logic Deduction Puzzle
    # Unique solution:
    # 4 people: 佐藤, 鈴木, 高橋, 田中 in ranks 1(highest) to 4(lowest).
    # Clues:
    # (1) 佐藤は高橋より順位が高い（数字が小さい）。
    # (2) 田中は1位でも4位でもない（つまり2位か3位）。
    # (3) 鈴木は田中よりちょうど1つ下の順位である（田中=2,鈴木=3 OR 田中=3,鈴木=4）。
    # (4) 高橋は鈴木より順位が高い（数字が小さい）。
    # Let's check:
    # If 田中=2, 鈴木=3 -> 高橋 must be <3 -> 高橋=1, then 佐藤<高橋 impossible!
    # So 田中=3, 鈴木=4!
    # Then 佐藤 < 高橋 from {1, 2} -> 佐藤=1, 高橋=2!
    # Unique order: 1位:佐藤, 2位:高橋, 3位:田中, 4位:鈴木!
    r3 = chat_call(
        port,
        [
            {"role": "system", "content": PUZZLE_SYSTEM[puzzle_prompt]},
            {"role": "user", "content": (
                "佐藤・鈴木・高橋・田中の4人がテストを受け、同点なしで1位から4位までの順位がつきました。\n"
                "次の4つの条件から全員の順位を特定してください。\n"
                "条件1：佐藤は高橋より順位が高い。\n"
                "条件2：田中は1位でも4位でもない。\n"
                "条件3：鈴木は田中よりちょうど1つ下の順位である。\n"
                "条件4：高橋は鈴木より順位が高い。"
            )},
        ],
        max_tokens=puzzle_max_tokens,
        timeout_s=max(90, puzzle_max_tokens // 6),
        extra_payload=ep,
    )
    c3 = r3["content"]
    ok3 = bool(re.search(r"1位[:：]?\s*佐藤.*2位[:：]?\s*高橋.*3位[:：]?\s*田中.*4位[:：]?\s*鈴木", c3, re.S)) and not has_cn_leakage(c3)
    tasks["jp_logic_puzzle"] = {**r3, "passed": ok3, "detail": c3[-120:].replace("\n", " ")}

    # 4. Multi-step Japanese Math / Reasoning Word Problem
    # Problem:
    # Tank starts with 120L.
    # Pipe A fills at 15 L/min, Pipe B drains at 6 L/min -> net +9 L/min.
    # For the first 10 min, both A and B open -> 120 + 9*10 = 210L.
    # Then Pipe A closes and Pipe B stays open for 5 min -> 210 - 6*5 = 180L.
    # Target capacity is 360L. Then Pipe A reopens (B closes) -> how many MORE minutes to fill 360L?
    # Remaining = 360 - 180 = 180L. At 15 L/min -> 180 / 15 = 12 minutes!
    # Total elapsed minutes from start = 10 + 5 + 12 = 27 minutes.
    # Ask for "あと何分かかりますか" (12分) to avoid ambiguity, explicitly asking for the final stage minutes.
    r4 = chat_call(
        port,
        [
            {"role": "system", "content": "算数の文章題を日本語で簡潔に計算し、最後に必ず「答え: X分」と書いてください。"},
            {"role": "user", "content": (
                "満水容量が360リットルの水槽に、最初は120リットルの水が入っています。\n"
                "給水管Aは毎分15リットル注水し、排水管Bは毎分6リットル排水します。\n"
                "1. まずAとBの両方を同時に10分間開けました。\n"
                "2. 次にAを閉じてBだけ5分間開けたままにしました。\n"
                "3. その後、Bを閉じてAだけを開けました。\n"
                "手順3でAだけを開けてから、水槽が満水（360リットル）になるまであと何分かかりますか？"
            )},
        ],
        max_tokens=384,
        extra_payload=ep,
    )
    c4 = r4["content"]
    ok4 = bool(re.search(r"(答え|回答|結論)[^\d]{0,15}12\s*分", c4)) and not has_cn_leakage(c4)
    tasks["jp_math_reasoning"] = {**r4, "passed": ok4, "detail": c4[-120:].replace("\n", " ")}

    # 5. Existing Gate-2 Code Bugfix + unittest
    r5 = chat_call(
        port,
        [
            {"role": "system", "content": "You are an expert Python engineer. Reply ONLY with the fixed Python function inside a ```python block. Do not include commentary."},
            {"role": "user", "content": (
                "Fix all 3 bugs in `parse_trade_log(lines: list[str]) -> dict[str, float]`:\n"
                "1. Ignore empty or whitespace-only lines (`not line.strip()`) and comment lines starting with `#`.\n"
                "2. `BUY` is negative cash flow (`-qty * price`) and `SELL` is positive cash flow (`+qty * price`).\n"
                "3. Accumulate net cash flow per ticker across multiple trades instead of overwriting.\n\n"
                "Buggy code:\n```python\n"
                "def parse_trade_log(lines: list[str]) -> dict[str, float]:\n"
                "    totals = {}\n"
                "    for line in lines:\n"
                "        if not line or line.startswith('#'):\n"
                "            continue\n"
                "        ticker, side, qty, price = line.split(',')\n"
                "        amount = int(qty) * float(price)\n"
                "        if side == 'BUY':\n"
                "            totals[ticker] = amount\n"
                "        elif side == 'SELL':\n"
                "            totals[ticker] = -amount\n"
                "    return totals\n```"
            )},
        ],
        max_tokens=256,
        extra_payload=ep,
    )
    m5 = re.search(r"def parse_trade_log\(lines:[\s\S]*", r5["content"])
    tail5 = m5.group(0).split("\n", 1)[1] if m5 and "\n" in m5.group(0) else r5["content"]
    ok5, ut_log5, _ = verify_bugfix_code(tail5)
    tasks["code_bugfix_3bugs"] = {**r5, "passed": ok5, "detail": ut_log5.splitlines()[-1] if ut_log5 else ""}

    # 6. Context Cache Multi-Turn Test (Same ~1,300-token JP spec prefix)
    sys_msg = {"role": "system", "content": "以下の仕様書のみに基づいて、質問に簡潔かつ正確に日本語で答えてください。\n\n" + LONG_JP_SPEC_DOC}
    q1 = {"role": "user", "content": "質問1：夜間時間帯のリビルド帯域上限と、自動リビルドが一時停止される条件、手動再開に必要な承認ルールを簡潔に答えてください。"}
    r6_t1 = chat_call(port, [sys_msg, q1], max_tokens=ctx_max_tokens, extra_payload=ep)
    ok6_t1 = ("1,200" in r6_t1["content"] or "1200" in r6_t1["content"]) and ("2" in r6_t1["content"]) and ("承認" in r6_t1["content"] or "2名" in r6_t1["content"])
    tasks["ctx_cache_turn1_cold"] = {**r6_t1, "passed": ok6_t1, "detail": f"cache_n={r6_t1['cache_n']} prompt_n={r6_t1['prompt_n']} prompt_ms={r6_t1['prompt_ms']}"}

    # Turn 2 appends assistant answer + new question on exact same prefix -> tests KV Context Cache reuse!
    q2 = {"role": "user", "content": "質問2：削除リクエスト時の猶予期間、監査ログの保管先バケット名と保管年数、および接続上限超過時のHTTPステータスとヘッダを簡潔に答えてください。"}
    r6_t2 = chat_call(
        port,
        [sys_msg, q1, {"role": "assistant", "content": r6_t1["content"]}, q2],
        max_tokens=ctx_max_tokens,
        extra_payload=ep,
    )
    ok6_t2 = ("7" in r6_t2["content"]) and ("audit-immutable-jp" in r6_t2["content"]) and ("429" in r6_t2["content"]) and ("Retry-After" in r6_t2["content"])
    tasks["ctx_cache_turn2_warm"] = {**r6_t2, "passed": ok6_t2, "detail": f"cache_n={r6_t2['cache_n']} prompt_n={r6_t2['prompt_n']} prompt_ms={r6_t2['prompt_ms']}"}

    passed_all = all(t["passed"] for t in tasks.values())
    passed_count = sum(1 for t in tasks.values() if t["passed"])
    # Compute average decode speed across fresh generation tasks (excluding code copy bias)
    fresh_tasks = ["jp_fact_json", "jp_keigo", "jp_logic_puzzle", "jp_math_reasoning", "ctx_cache_turn1_cold", "ctx_cache_turn2_warm"]
    avg_fresh_decode = round(sum(tasks[k]["decode_tok_s"] for k in fresh_tasks) / len(fresh_tasks), 2)
    total_wall = round(sum(t["wall_s"] for t in tasks.values()), 2)

    return {
        "passed_all": passed_all,
        "passed_count": f"{passed_count}/{len(tasks)}",
        "avg_fresh_decode_tok_s": avg_fresh_decode,
        "code_decode_tok_s": tasks["code_bugfix_3bugs"]["decode_tok_s"],
        "ctx_t1_prompt_ms": tasks["ctx_cache_turn1_cold"]["prompt_ms"],
        "ctx_t2_prompt_ms": tasks["ctx_cache_turn2_warm"]["prompt_ms"],
        "ctx_t2_cache_n": tasks["ctx_cache_turn2_warm"]["cache_n"],
        "total_wall_s": total_wall,
        "tasks": {k: {kk: vv for kk, vv in v.items() if kk != "content"} for k, v in tasks.items()},
        "snippets": {k: v["content"][:220] for k, v in tasks.items()},
    }


def run_cmd(args: list[str], env: dict | None = None, timeout_s: int = 120) -> tuple[int, str, float]:
    t0 = time.time()
    proc = subprocess.Popen(
        args,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    try:
        out, _ = proc.communicate(timeout=timeout_s)
        code = proc.returncode
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
        code = -1
    return code, (out or ""), round(time.time() - t0, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--expert-profile", type=Path, default=DEFAULT_PROFILE)
    ap.add_argument("--context", default="16k")
    ap.add_argument("--kv", default="q4_0")
    ap.add_argument("--expert-cache", type=int, default=48)
    ap.add_argument("--spec", type=int, default=4)
    ap.add_argument("--lookup-max-t", type=int, default=4)
    ap.add_argument("--drafting", default="off")
    ap.add_argument("--mtp", default="off")
    ap.add_argument("--vram-reserve-mib", type=int, default=512)
    ap.add_argument("--pool-cores", default="1,2,3,4,5,6,7,8,9,10,11")
    ap.add_argument("--extra-set", nargs="*", default=[])
    ap.add_argument("--env", nargs="*", default=[], help="KEY=VAL env vars for Strata engine")
    ap.add_argument("--no-launch", action="store_true", help="Attach to already running server on --port")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    env = os.environ.copy()
    env_dict = {}
    for item in args.env:
        k, v = item.split("=", 1)
        env[k] = v
        env_dict[k] = v

    if not args.no_launch:
        run_cmd([str(STRATA_CMD), "launch", "--stop"], timeout_s=30)
        launch_cmd = [
            str(STRATA_CMD), "launch",
            "--model-path", str(args.model_dir),
            "--data-dir", str(args.data_dir),
            "--context", args.context,
            "--kv", args.kv,
            "--vision", "off",
            "--drafting", args.drafting,
            "--mtp", args.mtp,
            "--set", f"expert-cache={args.expert_cache}",
            "--set", "expert-cache-per-layer=on",
            "--set", f"spec={args.spec}",
            "--set", f"lookup-max-t={args.lookup_max_t}",
            "--set", "kv-grow=on",
            "--set", f"vram-reserve-mib={args.vram_reserve_mib}",
            "--set", f"expert-profile={args.expert_profile}",
            "--set", "suffix-draft=2",
            "--tune", "skip",
            "--access", "local",
            "--port", str(args.port),
            "--restart",
            "--yes",
            "--no-tui",
        ]
        if args.pool_cores:
            launch_cmd.extend(["--pool-cores", args.pool_cores])
        for kv in args.extra_set:
            launch_cmd.extend(["--set", kv])

        print(f"\n=== Launching [{args.exp_id}] ===", flush=True)
        print("Env overrides:", env_dict, flush=True)
        print("Cmd:", " ".join(launch_cmd), flush=True)
        code, out, launch_s = run_cmd(launch_cmd, env=env, timeout_s=120)
        print(f"[Launch] exit={code} in {launch_s}s", flush=True)
        if code != 0:
            print(out, flush=True)
            return
    else:
        launch_s = 0.0

    try:
        res = run_suite(args.port)
        print(f"\n=== RESULTS [{args.exp_id}] ===", flush=True)
        print(
            f"Quality: {res['passed_count']} (ALL={res['passed_all']}) | "
            f"Fresh Decode avg={res['avg_fresh_decode_tok_s']} tok/s | "
            f"Code Decode={res['code_decode_tok_s']} tok/s | "
            f"CtxCache T1={res['ctx_t1_prompt_ms']}ms -> T2={res['ctx_t2_prompt_ms']}ms (cache_n={res['ctx_t2_cache_n']}) | "
            f"Total={res['total_wall_s']}s",
            flush=True,
        )
        for name, t in res["tasks"].items():
            status = "PASS" if t["passed"] else "FAIL"
            print(
                f"  [{status}] {name:20s} | prefill={t['prefill_tok_s']:6.1f} t/s ({t['prompt_ms']:6.1f}ms, cache={t['cache_n']:4d}) | "
                f"decode={t['decode_tok_s']:5.1f} t/s (draft {t['draft_accepted']}/{t['draft_n']}) | wall={t['wall_s']:5.2f}s | {t['detail']}",
                flush=True,
            )
        rec = {
            "exp_id": args.exp_id,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "env": env_dict,
            "extra_set": args.extra_set,
            "drafting": args.drafting,
            "launch_s": launch_s,
            **res,
        }
        with open(RESULTS_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    finally:
        if not args.no_launch:
            run_cmd([str(STRATA_CMD), "launch", "--stop"], timeout_s=30)


if __name__ == "__main__":
    main()
