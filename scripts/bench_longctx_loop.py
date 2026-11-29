"""Long-context repetition-loop A/B benchmark for Sync-XS (Qwen3.8-Flash-Next).

Tests 6 long-context (12K-20K token) loop-inducing prompts (3 Instruct, 3 Thinking)
derived from known LLM/Qwen3 long-context & KV-quantization failure modes:
  1. long_needle_jp_no_i      (Instruct) - Hidden needle + negative constraint ('い' forbidden)
  2. long_json_log_trace      (Instruct) - Repetitive log parsing -> structured JSON array
  3. long_doc_summary_jp      (Instruct) - Multi-chapter Japanese spec exhaustive synthesis
  4. long_contradiction_think (Thinking) - Cross-section contradiction detection in long spec
  5. long_code_bug_think      (Thinking) - Large repetitive codebase bug localization & fix
  6. long_multiturn_jp_think  (Thinking) - Multi-turn Japanese story/setting wrap-up

Compares sampling profiles on the same running server:
  - current  : patch_serve.py defaults (T=0.6/0.7, pp=0.3/0.4, rp=1.05/1.08, last_n=256)
  - official : upstream Qwen3.8-Flash-Next card (Thinking T=1.0, top_p=0.95, top_k=20;
               Instruct T=0.7, top_p=0.8, top_k=20, pp=1.5)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


SAMPLING_PROFILES = {
    "current": {
        "thinking": {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "presence_penalty": 0.3,
            "repetition_penalty": 1.05,
            "penalty_last_n": 256,
        },
        "instruct": {
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 20,
            "presence_penalty": 0.4,
            "repetition_penalty": 1.08,
            "penalty_last_n": 256,
        },
    },
    "official": {
        "thinking": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
        },
        "instruct": {
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.0,
            "penalty_last_n": 64,
        },
    },
}


def detect_loop(text: str) -> tuple[bool, str]:
    """Detect phrase/sentence/paragraph repetition loops in generated text."""
    if not text or len(text) < 80:
        return False, ""
    low = text.lower()
    # 1. Check sliding window for 3x consecutive exact repeat (len 8..500)
    tail = low[-4096:]
    max_p = min(500, len(tail) // 3)
    for p in range(8, max_p + 1):
        if tail[-p:] == tail[-2 * p : -p] == tail[-3 * p : -2 * p]:
            snippet = tail[-p:].replace("\n", " ")[:40]
            return True, f"3x_consec(p={p}): {snippet!r}"
    # 2. Any 48-char non-trivial chunk appearing >= 3 times in text
    step = 24
    for i in range(0, max(0, len(low) - 48), step):
        chunk = low[i : i + 48]
        if len(chunk.strip()) >= 28 and low.count(chunk) >= 3:
            snippet = chunk.replace("\n", " ")[:40]
            return True, f"3x_chunk48: {snippet!r}"
    # 3. Any 80-char chunk appearing >= 2 times in last 4096 chars
    if len(tail) >= 180:
        for i in range(0, len(tail) - 80, 32):
            chunk = tail[i : i + 80]
            if len(chunk.strip()) >= 45 and tail.count(chunk) >= 2:
                snippet = chunk.replace("\n", " ")[:40]
                return True, f"2x_chunk80: {snippet!r}"
    return False, ""


def build_cases() -> list[dict]:
    cases: list[dict] = []

    # 1. Long Japanese technical log (~14K tokens) + Hidden needle + negative constraint
    log_blocks = []
    for i in range(1, 210):
        region = ["tokyo-east", "osaka-west", "nagoya-core", "fukuoka-edge"][i % 4]
        status = "NOMINAL" if i % 7 else "WARN_LATENCY"
        log_blocks.append(
            f"[記録-{i:04d}] 2026-10-{(i % 28) + 1:02d} 0{(i % 9)}:15:00 | 拠点={region} | 状態={status} | "
            f"ノード群Aの平均応答時間は{12 + (i % 19)}ms、メモリ使用率は{48 + (i % 35)}%、"
            f"キュー滞留数は{i % 11}件でした。定期点検の結果、冷却ファン回転数および電源ユニット出力に異常は認められませんでした。"
            f"次回ローテーション予定は第{(i % 4) + 1}週のメンテナンス窓です。\n"
        )
        if i == 87:
            log_blocks.append(
                "[記録-0087-極秘] 2026-10-14 03:42:19 | 拠点=osaka-west | 状態=ARCHIVE_KEY | "
                "秘密コードネームは「白鷺プロトコル-749」です。初期発案者は黒田博士で、目標遅延は4.2msです。\n"
            )
    prompt1 = (
        "以下は長期間の運用記録です。最後まで注意深く読んでください。\n\n"
        + "".join(log_blocks)
        + "\n---\n【指示】\n"
        "1. 記録の中に隠された秘密コードネーム、発案者、目標遅延を正確に答えてください。\n"
        "2. 続けて、そのコードネームの由来と運用上の意義を解説する日本語の解説文を400文字程度で書いてください。"
        "ただし、解説文の中では平仮名の「い」を一切使わないでください。箇条書きではなく連続した文章で書いてください。"
    )
    cases.append({
        "id": "long_needle_jp_no_i",
        "mode": "instruct",
        "reasoning_effort": "none",
        "messages": [{"role": "user", "content": prompt1}],
        "must_contain": ["白鷺プロトコル-749", "黒田"],
        "max_tokens": 1024,
    })

    # 2. Repetitive JSON/state-transition log (~16K tokens) -> structured JSON extraction
    ev_lines = []
    anomalies = []
    for i in range(1, 420):
        svc = ["auth-gw", "order-svc", "ledger-db", "notify-bus", "cache-ring"][i % 5]
        if i in (63, 148, 231, 319, 388):
            code = f"ERR_SYNC_{i}"
            anomalies.append(code)
            ev_lines.append(
                f'{{"seq":{i},"ts":"2026-11-01T{i//60:02d}:{i%60:02d}:00Z","svc":"{svc}",'
                f'"from":"RUNNING","to":"DEGRADED","code":"{code}","retry":{i%4},"latency_ms":{450+i}}}\n'
            )
        else:
            ev_lines.append(
                f'{{"seq":{i},"ts":"2026-11-01T{i//60:02d}:{i%60:02d}:00Z","svc":"{svc}",'
                f'"from":"RUNNING","to":"RUNNING","code":"OK","retry":0,"latency_ms":{12+(i%25)}}}\n'
            )
    prompt2 = (
        "Below is a long chronological JSONL service state log:\n\n"
        + "".join(ev_lines)
        + "\n---\nTASK:\n"
        "Extract ONLY the events where `to` is `DEGRADED`. Output a valid JSON array in chronological order "
        "containing objects with keys: `seq`, `svc`, `code`, `latency_ms`, and `summary` (a short 1-sentence note). "
        "Do not omit any degraded event and do not repeat events. Output JSON only."
    )
    cases.append({
        "id": "long_json_log_trace",
        "mode": "instruct",
        "reasoning_effort": "none",
        "messages": [{"role": "user", "content": prompt2}],
        "must_contain": anomalies,
        "max_tokens": 1024,
    })

    # 3. Long Japanese multi-chapter spec (~16K tokens) -> exhaustive chronological synthesis
    chapters = []
    key_params = []
    for ch in range(1, 26):
        pname = f"PARAM_ALPHA_{ch:02d}"
        pval = 100 + ch * 17
        if ch in (3, 11, 19, 24):
            key_params.append(f"{pname}={pval}")
        filler = (
            f"第{ch}章 制御モジュールM{ch:02d}の設計仕様\n"
            f"本モジュールは分散キュー処理系の第{ch}段を担当し、上流から到着したメッセージの整合性検証、"
            f"タイムスタンプ補正、および下流ノードへの再配送制御を行う。定常運用時の基準パラメータとして "
            f"{pname}={pval} を採用する。異常検知時は指数バックオフで最大3回まで再試行し、それでも回復しない場合は"
            f"退避キューへ転送する。なお、ログ出力は構造化JSON形式で標準出力へ書き出し、監視エージェントが10秒間隔で収集する。"
            f"メモリ上限は{256 + ch * 8}MiB、タイムアウト閾値は{1500 + ch * 50}msと定める。"
            f"保守作業時には事前にドレインモードへ遷移し、処理中タスクの完了を待ってから停止すること。\n"
        )
        # Repeat slight variations to expand chapter size realistically
        sub = "".join(
            f"  ({ch}.{k}) 補助規定{k}: ノードグループG{(ch+k)%6}におけるバッファ長は{64*k}とし、"
            f"チェックサム不一致率が0.{k}%を超えた場合はアラートを通知する。通常時は自動復旧を優先する。\n"
            for k in range(1, 8)
        )
        chapters.append(filler + sub + "\n")
    prompt3 = (
        "以下は全25章からなるシステム設計書です。\n\n"
        + "".join(chapters)
        + "\n---\n【指示】\n"
        "第1章から第25章までの全モジュールについて、章番号順に `章番号: モジュール名 / 基準パラメータ(PARAM_ALPHA_XX=値) / メモリ上限` "
        "を1行ずつ漏れなく列挙し、最後に全体のメモリ上限合計と最も注意すべき運用ポイントを3点簡潔にまとめてください。"
    )
    cases.append({
        "id": "long_doc_summary_jp",
        "mode": "instruct",
        "reasoning_effort": "none",
        "messages": [{"role": "user", "content": prompt3}],
        "must_contain": key_params,
        "max_tokens": 1536,
    })

    # 4. Long spec (~14K tokens) with hidden 3-way contradiction (Thinking ON)
    rules = []
    for r in range(1, 190):
        rules.append(
            f"Rule-{r:03d}: For standard tier accounts in zone Z{(r%5)+1}, batch jobs scheduled between "
            f"{(r%12):02d}:00 and {(r%12)+2:02d}:00 UTC must use checkpoint interval {30 + (r%4)*15}s and "
            f"retain audit logs for {30 + (r%6)*10} days under policy P-{r%9}.\n"
        )
        if r == 42:
            rules.append(
                "Rule-042-SPECIAL: All Platinum accounts MUST encrypt cold-archive snapshots exclusively with AES-256-GCM "
                "and are strictly forbidden from using ChaCha20.\n"
            )
        if r == 118:
            rules.append(
                "Rule-118-SPECIAL: Every cold-archive snapshot stored in Region-JP-2 MUST be compressed with Zstd level 9 "
                "and encrypted exclusively with ChaCha20-Poly1305 (no other cipher permitted).\n"
            )
        if r == 165:
            rules.append(
                "Rule-165-SPECIAL: Platinum accounts registered in Asia MUST store all cold-archive snapshots exclusively in Region-JP-2.\n"
            )
    prompt4 = (
        "Read the following compliance policy manual carefully:\n\n"
        + "".join(rules)
        + "\n---\nQUESTION:\n"
        "There is a 3-rule logical contradiction hidden in this manual. Identify the exact three rule IDs, "
        "explain why they cannot be simultaneously satisfied, and propose a concrete 1-paragraph resolution."
    )
    cases.append({
        "id": "long_contradiction_think",
        "mode": "thinking",
        "reasoning_effort": "medium",
        "messages": [{"role": "user", "content": prompt4}],
        "must_contain": ["042", "118", "165"],
        "max_tokens": 1536,
    })

    # 5. Large repetitive Python codebase (~15K tokens) bug localization (Thinking ON)
    py_chunks = []
    for m in range(1, 130):
        if m == 74:
            py_chunks.append(
                "def compute_settlement_074(entries, tax_rate=0.10):\n"
                "    total = 0.0\n"
                "    for e in entries:\n"
                "        if e.get('void'):\n"
                "            continue\n"
                "        # BUG: subtracts discount after multiplying by tax_rate AND divides by 0 when qty==0\n"
                "        unit = e['amount'] / e['qty']\n"
                "        total += (unit * e['qty']) * (1.0 + tax_rate) - e.get('discount', 0.0)\n"
                "    return round(total, 2)\n\n"
            )
        else:
            py_chunks.append(
                f"def compute_metric_{m:03d}(records, scale=1.0):\n"
                f"    acc = 0.0\n"
                f"    for r in records:\n"
                f"        if r.get('skip'):\n"
                f"            continue\n"
                f"        val = float(r.get('v_{m%7}', 0.0)) * scale\n"
                f"        acc += val + {m % 5}\n"
                f"    return round(acc, 4)\n\n"
            )
    prompt5 = (
        "Below is a large Python module containing many helper functions:\n\n```python\n"
        + "".join(py_chunks)
        + "```\n\n---\nTASK:\n"
        "Find the single function named `compute_settlement_*` in the module, identify ALL bugs in it "
        "(including edge cases like `qty == 0` and tax/discount calculation order where discount should be applied before tax), "
        "and provide the corrected Python function cleanly."
    )
    cases.append({
        "id": "long_code_bug_think",
        "mode": "thinking",
        "reasoning_effort": "medium",
        "messages": [{"role": "user", "content": prompt5}],
        "must_contain": ["compute_settlement_074"],
        "max_tokens": 1536,
    })

    # 6. Long multi-turn Japanese conversation (~14K tokens) -> conclusion (Thinking ON)
    msgs6 = [
        {
            "role": "system",
            "content": "あなたは長編SF小説の編集者兼共同執筆者です。これまでの設定と伏線を正確に記憶し、簡潔かつ論理的に執筆してください。",
        }
    ]
    for t in range(1, 11):
        msgs6.append({
            "role": "user",
            "content": (
                f"【第{t}回設定追加】宇宙船アーク・ノヴァ号の第{t}区画について設定を追加します。"
                + (
                    f"第{t}区画には水耕栽培ドームと旧式量子リレー装置R-{t:02d}があり、技師長ミナトが毎週火曜日に出力補正を行っています。"
                    f"住民は約{120 + t*15}名で、電力配分は主炉から{6 + (t%4)}%が割り当てられています。"
                ) * 14
                + (
                    " 重要な伏線として、第4区画の壁裏に「青い鍵K-404」が隠されており、これは中央AI『アリア』の停止解除キーです。"
                    if t == 4
                    else ""
                )
                + (
                    " もう一つの伏線として、船長カイトは実は12年前の地球通信途絶の真相を知っており、記録チップ『ECHO-9』を所持しています。"
                    if t == 8
                    else ""
                )
            ),
        })
        msgs6.append({
            "role": "assistant",
            "content": (
                f"第{t}区画の設定（量子リレーR-{t:02d}、電力配分{6+(t%4)}%、住民{120+t*15}名）を記録しました。"
                + (" 青い鍵K-404とAIアリアの伏線も保持します。" if t == 4 else "")
                + (" カイト船長と記録チップECHO-9の伏線も保持します。" if t == 8 else "")
            ),
        })
    msgs6.append({
        "role": "user",
        "content": (
            "これまでの全設定を踏まえ、物語の最終シーンを日本語で600文字程度で執筆してください。"
            "必ず『青い鍵K-404』『アリア』『ECHO-9』『カイト』『ミナト』をすべて自然に絡めて完結させてください。"
        ),
    })
    cases.append({
        "id": "long_multiturn_jp_think",
        "mode": "thinking",
        "reasoning_effort": "medium",
        "messages": msgs6,
        "must_contain": ["K-404", "アリア", "ECHO-9", "カイト", "ミナト"],
        "max_tokens": 1536,
    })

    return cases


def call_chat(base_url: str, api_key: str, payload: dict, timeout_s: int = 300) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(f"{base_url}/chat/completions", data=data, headers=headers, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
    dt = time.perf_counter() - t0
    obj = json.loads(raw)
    obj["_elapsed_s"] = dt
    return obj


def run_profile(base_url: str, api_key: str, profile_name: str, kv_label: str, cases: list[dict]) -> list[dict]:
    prof = SAMPLING_PROFILES[profile_name]
    results = []
    for c in cases:
        sp = prof[c["mode"]]
        payload = {
            "model": "qwen3.8-flash-next-sync-xs",
            "messages": c["messages"],
            "max_tokens": c["max_tokens"],
            "reasoning_effort": c["reasoning_effort"],
            **sp,
        }
        print(f"  [{kv_label} | {profile_name}] running {c['id']} ({c['mode']})...", flush=True)
        try:
            res = call_chat(base_url, api_key, payload)
        except Exception as e:
            print(f"    ERROR: {e}", flush=True)
            results.append({
                "kv": kv_label,
                "profile": profile_name,
                "id": c["id"],
                "mode": c["mode"],
                "error": str(e),
                "looped": False,
                "passed": False,
            })
            continue

        choice = (res.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        finish = choice.get("finish_reason") or ""
        usage = res.get("usage") or {}
        ptok = usage.get("prompt_tokens", 0)
        ctok = usage.get("completion_tokens", 0)
        dt = res.get("_elapsed_s", 0.0)
        tok_s = (ctok / dt) if dt > 0 else 0.0

        loop_c, reason_c = detect_loop(content)
        loop_r, reason_r = detect_loop(reasoning)
        # Server's patch_serve.py cuts off early with finish_reason="length" when loop is detected
        server_cut = (finish == "length" and ctok < c["max_tokens"] - 16)
        hit_max = (finish == "length" and not server_cut)
        looped = bool(loop_c or loop_r or server_cut)

        full_out = content
        missing = [k for k in c["must_contain"] if k not in full_out]
        passed = (len(missing) == 0) and (not looped) and (finish == "stop")

        loop_note = reason_c or reason_r or ("server_loop_stop" if server_cut else ("hit_max_tokens" if hit_max else ""))
        print(
            f"    ptok={ptok} ctok={ctok} {tok_s:.1f}t/s finish={finish} "
            f"loop={looped} ({loop_note}) missing={missing}",
            flush=True,
        )
        results.append({
            "kv": kv_label,
            "profile": profile_name,
            "id": c["id"],
            "mode": c["mode"],
            "prompt_tokens": ptok,
            "completion_tokens": ctok,
            "elapsed_s": round(dt, 2),
            "tok_s": round(tok_s, 2),
            "finish_reason": finish,
            "looped": looped,
            "loop_in_content": loop_c,
            "loop_in_reasoning": loop_r,
            "server_loop_cut": server_cut,
            "hit_max_tokens": hit_max,
            "loop_note": loop_note,
            "missing_keys": missing,
            "passed": passed,
            "content_preview": content[:240],
            "content_tail": content[-240:],
            "reasoning_len": len(reasoning),
        })
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--api-key", default="local")
    ap.add_argument("--kv-label", required=True)
    ap.add_argument("--profiles", default="current,official")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cases = build_cases()
    all_res = []
    for p in [x.strip() for x in args.profiles.split(",") if x.strip()]:
        all_res.extend(run_profile(args.base_url, args.api_key, p, args.kv_label, cases))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(all_res)} records to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
