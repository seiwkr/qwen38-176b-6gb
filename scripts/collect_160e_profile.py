"""Collect balanced JP/EN/reasoning/code routing profile from Sync-XS and synthesize top-160 expert IDs per layer."""
from __future__ import annotations

import argparse
import json
import struct
import time
import urllib.request
from pathlib import Path
import numpy as np

BASE = "http://127.0.0.1:8080/v1/chat/completions"
HEADERS = {"Content-Type": "application/json", "Authorization": "Bearer local"}

PROMPTS = [
    # Japanese everyday / common sense / advice (avoid overfitting to car-wash exact text)
    ("jp_cs_1", "雨の日に傘をささずに外に出たら濡れてしまいました。次に同じ失敗をしないための対策を3つ簡潔に教えてください。"),
    ("jp_cs_2", "冷蔵庫の牛乳が賞味期限切れかどうか確認したいのですが、見た目や匂い以外に気をつける点はありますか？"),
    ("jp_cs_3", "取引先に会議の日程変更をお願いする丁寧なビジネスメールの文面を作成してください。"),
    ("jp_cs_4", "日本の四季の特徴と、それぞれに合った季節の食べ物や行事をわかりやすく紹介してください。"),
    ("jp_cs_5", "自宅から最寄り駅まで徒歩5分ですが、大きなスーツケースを2つ持って空港へ向かいます。タクシーを使うべきか歩くべきか判断基準を整理してください。"),
    ("jp_cs_6", "AIと人間の協働が今後の働き方をどう変えるか、メリットと課題の両面から400字程度で論じてください。"),
    # Japanese logic & math
    ("jp_logic_1", "太郎・花子・次郎の3人が競争しました。太郎は次郎より速く、花子は太郎より速かったです。順位を1位から順に答えてください。"),
    ("jp_math_1", "定価2400円の商品を25%引きで購入し、さらに消費税10%がかかるとき、支払額はいくらになりますか？途中式も示してください。"),
    ("jp_logic_2", "ある箱に赤い玉が3個、青い玉が5個入っています。見ずに2個同時に取り出すとき、両方とも赤い玉である確率を求めてください。"),
    # Japanese technical / summary
    ("jp_tech_1", "HTTPとHTTPSの違い、およびTLSハンドシェイクの基本的な流れを初心者にもわかるように説明してください。"),
    ("jp_tech_2", "データベースのインデックス（B-Tree）が検索を高速化する仕組みと、インデックスを張りすぎるデメリットを説明してください。"),
    # English reasoning & general knowledge
    ("en_reason_1", "Explain why ships made of heavy steel can float on water while a small solid steel ball sinks. Keep it clear and concise."),
    ("en_reason_2", "A farmer has 17 sheep and all but 9 run away. How many sheep are left? Explain briefly."),
    ("en_tech_1", "Compare TCP and UDP in terms of reliability, ordering, congestion control, and typical real-world use cases."),
    # Coding (Python / JS / SQL / debugging)
    ("code_py_1", "Write a Python function `merge_intervals(intervals)` that merges overlapping intervals and includes unit tests."),
    ("code_py_2", "Find the bug in this Python code and fix it:\ndef avg(nums):\n    return sum(nums) / len(nums)\nExplain edge cases and add type hints."),
    ("code_js_1", "Write a clean JavaScript debounce function with TypeScript-style JSDoc comments and explain how it works."),
    ("code_sql_1", "Write a SQL query to find the top 3 departments with the highest average salary from tables `employees(id, name, dept_id, salary)` and `departments(id, name)`."),
]


def run_prompts() -> None:
    for pid, text in PROMPTS:
        body = {
            "model": "qwen3.8-flash-next-sync-xs",
            "messages": [{"role": "user", "content": text}],
            "max_tokens": 256,
            "reasoning_effort": "none",
            "temperature": 0.7,
            "top_p": 0.85,
            "top_k": 20,
            "presence_penalty": 0.3,
        }
        req = urllib.request.Request(BASE, data=json.dumps(body, ensure_ascii=False).encode("utf-8"), headers=HEADERS)
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=120) as r:
            res = json.loads(r.read().decode("utf-8"))
        ct = res["usage"]["completion_tokens"]
        print(f"  [{pid}] ctok={ct} ({ct / max(0.01, time.perf_counter() - t0):.1f} tok/s)", flush=True)


def parse_routing_dump(path: Path, n_layers: int = 48, n_experts: int = 512) -> np.ndarray:
    counts = np.zeros((n_layers, n_experts), dtype=np.float64)
    raw = path.read_bytes()
    off = 0
    n = len(raw)
    recs = 0
    while off + 8 <= n:
        layer, k = struct.unpack_from("<ii", raw, off)
        off += 8
        need = k * 8
        if k <= 0 or k > 64 or off + need > n:
            break
        ids = struct.unpack_from(f"<{k}i", raw, off)
        off += k * 4
        weights = struct.unpack_from(f"<{k}f", raw, off)
        off += k * 4
        if 0 <= layer < n_layers:
            for eid, w in zip(ids, weights):
                if 0 <= eid < n_experts:
                    # Unit weight when verify window writes 0.0
                    counts[layer, eid] += float(w) if w > 0.0 else 1.0
        recs += 1
    print(f"Parsed {recs} routing records from {path} (total hits={counts.sum():.0f})", flush=True)
    return counts


def read_upstream_profile(path: Path, n_layers: int = 48, n_experts: int = 512) -> np.ndarray:
    """Read Strata STRP expert-profile-*.bin -> per-layer normalized score in [0, 1]."""
    raw = path.read_bytes()
    assert raw[:4] == b"STRP", f"bad magic: {raw[:4]!r}"
    ver, nl, ne, want, n_ranked = struct.unpack_from("<5I", raw, 4)
    assert ver == 1 and nl == n_layers and ne == n_experts, f"profile mismatch: v{ver} {nl}x{ne}"
    scores = np.zeros((n_layers, n_experts), dtype=np.float64)
    off = 24
    per_layer_rank = np.zeros(n_layers, dtype=np.int32)
    for _ in range(n_ranked):
        if off + 4 > len(raw):
            break
        l, e = struct.unpack_from("<HH", raw, off)
        off += 4
        if 0 <= l < n_layers and 0 <= e < n_experts:
            r = per_layer_rank[l]
            scores[l, e] = 1.0 - (r / float(n_experts))
            per_layer_rank[l] += 1
    return scores


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--routing-dump", required=True)
    ap.add_argument("--upstream-profile", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--keep", type=int, default=160)
    ap.add_argument("--skip-run", action="store_true")
    args = ap.parse_args()

    if not args.skip_run:
        run_prompts()

    counts = parse_routing_dump(Path(args.routing_dump))
    up_scores = read_upstream_profile(Path(args.upstream_profile))

    # Normalize local JP+EN+code counts per layer (log1p to prevent a single repetitive token from dominating)
    local_scores = np.zeros_like(counts)
    for l in range(48):
        v = np.log1p(counts[l])
        mx = v.max()
        if mx > 0:
            local_scores[l] = v / mx

    # Hybrid score: 65% balanced JP+EN+code measured routing + 35% upstream broad benchmark prior
    hybrid = 0.65 * local_scores + 0.35 * up_scores
    top_ids = []
    coverage = []
    for l in range(48):
        order = np.argsort(-hybrid[l])[: args.keep]
        sel = sorted(int(x) for x in order)
        top_ids.append(sel)
        tot = counts[l].sum()
        cov = counts[l, sel].sum() / tot if tot > 0 else 0.0
        coverage.append(cov)

    out = {
        "n_layers": 48,
        "orig_experts": 512,
        "keep_experts": args.keep,
        "avg_local_hit_coverage": round(float(np.mean(coverage)), 4),
        "min_local_hit_coverage": round(float(np.min(coverage)), 4),
        "top_ids": top_ids,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"Saved top-{args.keep} balanced expert IDs to {args.out_json} "
        f"(avg local coverage={out['avg_local_hit_coverage']*100:.1f}%, min={out['min_local_hit_coverage']*100:.1f}%)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
