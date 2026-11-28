"""bench_c3_memory.py - C1/C3 100-fact memory benchmark: no-memory vs Full-Context KV cache vs Local RAG (BM25/char-2gram).

Measures on 100 synthetic facts (zero prior knowledge):
  - Direct recall (10 queries)
  - Paraphrase recall (10 queries)
  - Deletion / unlearning (5 deleted facts -> verify 0/5 recall under RAG)
  - Write/index latency, cold & warm prefill latency, decode tok/s
"""
import argparse, json, math, os, re, time, urllib.request
from collections import Counter

ROOT = r"."

SURNAMES = ["佐藤", "鈴木", "高橋", "田中", "伊藤", "渡辺", "山本", "中村", "小林", "加藤"]
GIVEN = ["健太", "美咲", "翔太", "陽菜", "大輝", "結衣", "拓海", "葵", "陸", "さくら"]
CITIES = ["札幌", "仙台", "東京", "横浜", "名古屋", "京都", "大阪", "神戸", "広島", "福岡"]
CODENAMES = ["アーク", "ノヴァ", "ゼファー", "オリオン", "ヴェガ", "シリウス", "リゲル", "アルタイル", "カノープス", "プロキオン"]


def make_facts(n=100):
    facts = []
    for i in range(n):
        proj = f"{CODENAMES[i % 10]}{i+1:02d}"
        owner = SURNAMES[(i * 3) % 10] + GIVEN[(i * 7) % 10]
        port = 9100 + i * 7 + (i % 5)
        city = CITIES[(i * 5 + 2) % 10]
        text = f"案件「{proj}」の担当者は{owner}、待受ポートは{port}、拠点は{city}です。"
        facts.append(dict(id=i, proj=proj, owner=owner, port=str(port), city=city, text=text))
    return facts


def bigrams(s):
    s = re.sub(r"\s+", "", s)
    return [s[i:i+2] for i in range(max(0, len(s) - 1))]


class CharBigramBM25:
    def __init__(self, docs):
        self.docs = list(docs)
        self.tfs = [Counter(bigrams(d["text"])) for d in self.docs]
        self.df = Counter()
        for tf in self.tfs:
            for k in tf:
                self.df[k] += 1
        self.avgdl = sum(sum(tf.values()) for tf in self.tfs) / max(1, len(self.tfs))

    def search(self, query, k=3):
        qbg = bigrams(query)
        N = len(self.docs)
        scores = []
        for idx, tf in enumerate(self.tfs):
            dl = sum(tf.values())
            sc = 0.0
            for t in qbg:
                if t not in tf:
                    continue
                idf = math.log(1 + (N - self.df[t] + 0.5) / (self.df[t] + 0.5))
                f = tf[t]
                sc += idf * (f * 2.5) / (f + 1.5 * (0.25 + 0.75 * dl / self.avgdl))
            scores.append((sc, idx))
        scores.sort(reverse=True)
        return [self.docs[i] for _, i in scores[:k]]


def ask(messages, port=8080, max_tokens=48):
    body = {
        "model": "x",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.time()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    d = json.loads(urllib.request.urlopen(req, timeout=300).read())
    wall = time.time() - t0
    ans = (d["choices"][0]["message"].get("content") or "").strip()
    tm = d.get("timings") or {}
    return ans, tm, wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "c3_memory_bench.json"))
    a = ap.parse_args()

    facts = make_facts(100)
    t_idx = time.time()
    rag = CharBigramBM25(facts)
    idx_ms = (time.time() - t_idx) * 1000.0

    # 10 direct queries (indices 3, 13, ..., 93) + 10 paraphrase queries (indices 7, 17, ..., 97)
    direct_ids = [i * 10 + 3 for i in range(10)]
    para_ids = [i * 10 + 7 for i in range(10)]

    queries = []
    for i in direct_ids:
        f = facts[i]
        queries.append(("direct", f, f"案件「{f['proj']}」の待受ポート番号はいくつですか？数字のみで答えてください。"))
    for i in para_ids:
        f = facts[i]
        queries.append(("paraphrase", f, f"{f['proj']}というプロジェクトで通信に使っているポートの数字だけを教えてください。知らない場合は「不明」と答えてください。"))

    summary = {"index_100_facts_ms": round(idx_ms, 2), "arms": {}}

    # Arm 1: no_mem (6 sample queries to confirm 0% prior)
    ok_nm = 0
    for kind, f, q in queries[:6]:
        ans, tm, wall = ask([{"role": "user", "content": q}], port=a.port)
        hit = f["port"] in ans
        ok_nm += int(hit)
    summary["arms"]["no_mem"] = {"recall": f"{ok_nm}/6"}
    print(f"[no_mem] recall={ok_nm}/6", flush=True)

    # Arm 2: kv_all100 (all 100 facts in system prompt -> cached by Strata prompt cache)
    sys_all = "以下は社内案件の記憶台帳です。この台帳だけに基づいて質問に短く答えてください。\n" + "\n".join(f["text"] for f in facts)
    kv_dir, kv_par, kv_pms, kv_toks = 0, 0, [], []
    for idx_q, (kind, f, q) in enumerate(queries):
        ans, tm, wall = ask([{"role": "system", "content": sys_all}, {"role": "user", "content": q}], port=a.port)
        hit = f["port"] in ans
        if kind == "direct": kv_dir += int(hit)
        else: kv_par += int(hit)
        kv_pms.append(tm.get("prompt_ms", wall * 1000))
        kv_toks.append(tm.get("prompt_n", 0))
    summary["arms"]["kv_all100"] = {
        "direct": f"{kv_dir}/10",
        "paraphrase": f"{kv_par}/10",
        "total": f"{kv_dir+kv_par}/20",
        "prompt_tokens": kv_toks[0],
        "cold_prefill_s": round(kv_pms[0] / 1000.0, 2),
        "warm_prefill_mean_s": round(sum(kv_pms[1:]) / max(1, len(kv_pms) - 1) / 1000.0, 2),
    }
    print(f"[kv_all100] direct={kv_dir}/10 para={kv_par}/10 prompt_n={kv_toks[0]} cold={kv_pms[0]/1000:.2f}s warm_mean={summary['arms']['kv_all100']['warm_prefill_mean_s']:.2f}s", flush=True)

    # Arm 3: rag_top3 (BM25 char-2gram top-3 retrieved facts)
    rag_dir, rag_par, rag_pms, rag_toks = 0, 0, [], []
    for kind, f, q in queries:
        hits = rag.search(q, k=3)
        ctx = "参考記憶:\n" + "\n".join(h["text"] for h in hits)
        ans, tm, wall = ask([{"role": "system", "content": ctx}, {"role": "user", "content": q}], port=a.port)
        hit = f["port"] in ans
        if kind == "direct": rag_dir += int(hit)
        else: rag_par += int(hit)
        rag_pms.append(tm.get("prompt_ms", wall * 1000))
        rag_toks.append(tm.get("prompt_n", 0))
    summary["arms"]["rag_top3"] = {
        "direct": f"{rag_dir}/10",
        "paraphrase": f"{rag_par}/10",
        "total": f"{rag_dir+rag_par}/20",
        "mean_prompt_tokens": round(sum(rag_toks) / len(rag_toks), 1),
        "mean_prefill_s": round(sum(rag_pms) / len(rag_pms) / 1000.0, 2),
    }
    print(f"[rag_top3]  direct={rag_dir}/10 para={rag_par}/10 mean_prompt_n={summary['arms']['rag_top3']['mean_prompt_tokens']} mean_prefill={summary['arms']['rag_top3']['mean_prefill_s']:.2f}s", flush=True)

    # Deletion / unlearning test (C1d & C5): remove 5 queried facts from RAG index and verify 0/5 recall
    del_ids = set(direct_ids[:5])
    rag_del = CharBigramBM25([f for f in facts if f["id"] not in del_ids])
    leaked = 0
    for i in direct_ids[:5]:
        f = facts[i]
        q = f"案件「{f['proj']}」の待受ポート番号はいくつですか？記憶に無ければ「不明」と答えてください。"
        hits = rag_del.search(q, k=3)
        ctx = "参考記憶:\n" + "\n".join(h["text"] for h in hits)
        ans, _, _ = ask([{"role": "system", "content": ctx}, {"role": "user", "content": q}], port=a.port)
        if f["port"] in ans:
            leaked += 1
    summary["arms"]["rag_deletion_check"] = {"leaked_after_delete": f"{leaked}/5"}
    print(f"[rag_delete] leaked_after_delete={leaked}/5 (0/5 = 100% unlearning)", flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)
    print("Saved:", a.out, flush=True)


if __name__ == "__main__":
    main()
