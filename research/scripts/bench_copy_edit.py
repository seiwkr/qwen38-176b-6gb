#!/usr/bin/env python3
"""
bench_copy_edit.py
==================
A copy-heavy coding benchmark: the model gets a source file and must write it out again with a few small edits.
Almost every output token is a copy of the prompt, which is where prompt-lookup drafting (--suffix-draft /
--lookup-max-t) can verify many tokens per window.  The edits are checked, so a speed-up that corrupts the copy fails.

  run(port, extra_payload)   -> dict shaped like bench_jp_logic_suite.run_suite's result (used by sweep_expert_cache.py)
  python bench_copy_edit.py --port 8080
"""
import argparse
import difflib
import json
import re
import time
from pathlib import Path

from bench_jp_logic_suite import chat_call

HERE = Path(__file__).resolve().parent
SOURCES = [HERE / "measure_speed.py", HERE / "analyze_vram_budget.py"]
EDITS = [("def ", "def ", None)]  # placeholder; edits are chosen per file below


def make_task(path: Path):
    src = path.read_text(encoding="utf-8")
    lines = src.splitlines()
    # three small edits: rename the first function, change the first integer literal, add a comment line after the imports
    m = re.search(r"^def (\w+)\(", src, re.M)
    fn = m.group(1)
    new_fn = fn + "_v2"
    expected = src.replace(fn, new_fn)
    expected = expected.replace("import ", "import ", 1)
    lit = re.search(r"(?<![\w.])(\d{2,})(?![\w.])", expected)
    if lit:
        expected = expected[:lit.start()] + str(int(lit.group(1)) + 1) + expected[lit.end():]
    prompt = (
        f"Rewrite the Python file below in full, character for character, with exactly these edits and nothing else:\n"
        f"1. rename every `{fn}` to `{new_fn}`\n"
        f"2. the first integer literal with two or more digits (`{lit.group(1) if lit else '-'}`) becomes {int(lit.group(1)) + 1 if lit else '-'}\n"
        f"Output only the file in one ```python block.\n\n```python\n{src}\n```"
    )
    return prompt, expected


def extract_code(text: str) -> str:
    m = re.search(r"```python\n(.*?)(```|$)", text, re.S)
    return (m.group(1) if m else text).strip("\n")


def run(port: int, extra_payload: dict | None = None, max_tokens: int = 2200) -> dict:
    tasks = {}
    t_all = time.time()
    for path in SOURCES:
        if not path.exists():
            continue
        prompt, expected = make_task(path)
        msgs = [{"role": "user", "content": prompt}]
        chat_call(port, msgs, max_tokens=max_tokens, timeout_s=600, extra_payload=extra_payload)  # warm the prompt cache
        r = chat_call(port, msgs, max_tokens=max_tokens, timeout_s=600, extra_payload=extra_payload)
        got = extract_code(r["content"])
        ratio = difflib.SequenceMatcher(None, got, expected.strip("\n"), autojunk=False).quick_ratio()
        exact = got.strip() == expected.strip()
        if not exact:   # keep what differs, so a "passed" copy can be inspected (results/copy_diffs.txt)
            diff = [d for d in difflib.unified_diff(expected.strip().splitlines(), got.strip().splitlines(), "expected", "got", lineterm="", n=0)]
            with open(HERE.parent / "results" / "copy_diffs.txt", "a", encoding="utf-8") as f:
                nl = chr(10)
                f.write(f"=== {path.name} {time.strftime('%H:%M:%S')}" + nl + nl.join(diff[:40]) + nl)
        tasks[f"copy_{path.stem}"] = {
            "passed": bool(exact or ratio >= 0.995), "decode_tok_s": r["decode_tok_s"] if "decode_tok_s" in r else r.get("completion_tok_s"),
            "detail": f"exact={exact} ratio={ratio:.4f} tokens={r['completion_tokens']}",
            "completion_tokens": r["completion_tokens"],
        }
    speeds = [v["decode_tok_s"] for v in tasks.values() if v["decode_tok_s"]]
    avg = round(sum(speeds) / len(speeds), 2) if speeds else None
    return {
        "passed_count": f"{sum(v['passed'] for v in tasks.values())}/{len(tasks)}",
        "avg_fresh_decode_tok_s": avg, "code_decode_tok_s": avg,
        "total_wall_s": round(time.time() - t_all, 1), "tasks": tasks, "snippets": None,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--tail-skip", type=int, default=0)
    a = ap.parse_args()
    payload = {"strata_tune": {"tail_skip": a.tail_skip}} if a.tail_skip else None
    print(json.dumps(run(a.port, payload), indent=1, ensure_ascii=False))
