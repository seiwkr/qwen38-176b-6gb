import json, sys
from pathlib import Path
p = Path(__file__).resolve().parent.parent / "results" / "chat_breakdown.jsonl"
last = json.loads(p.read_text(encoding="utf-8").strip().splitlines()[-1])
rows = last["rows"]; w = sum(r["windows"] for r in rows) or 1
tok = sum(r["tokens"] for r in rows)
print(json.dumps({"tag": sys.argv[1] if len(sys.argv) > 1 else "", "chat_tok_per_win": round(tok / w, 3),
                  "chat_tok_s": round(sum(r["tok_s"] for r in rows) / len(rows), 1), "ms_win": round(sum(r["ms"] * r["windows"] for r in rows) / w, 1)}))
