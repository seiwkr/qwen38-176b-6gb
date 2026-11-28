"""make_edit_tasks.py - synthetic single-edit tasks from this repo's own Python files (no downloads), for the stop-position study (G2).
Each task: a ~40-line snippet + an instruction that needs exactly ONE SEARCH/REPLACE block.  The expected stop point is after that block."""
import glob, json, random, re, os
random.seed(11)
ROOT = r"."
files = [f for f in glob.glob(ROOT + r"\scripts\*.py") if os.path.getsize(f) > 2500]
muts = [
  ("定数を変える", lambda l: re.sub(r"\b(\d{2,4})\b", lambda m: str(int(m.group(1)) + 7), l, count=1) if re.search(r"\b\d{2,4}\b", l) else None,
   "{loc}行目の数値を、元の値に 7 を足した値に書き換えてください。"),
  ("変数名を変える", lambda l: re.sub(r"\b(data|rows|result|out|path|name|text|args)\b", lambda m: m.group(1) + "_x", l, count=1) if re.search(r"\b(data|rows|result|out|path|name|text|args)\b", l) else None,
   "{loc}行目にある変数名 `{old}` を `{new}` に改名してください（その行だけでよい）。"),
]
tasks = []
for i in range(80):
    f = random.choice(files); lines = open(f, encoding="utf-8", errors="ignore").read().split("\n")
    if len(lines) < 60: continue
    s = random.randint(0, len(lines) - 45); seg = lines[s:s + 40]
    for k in random.sample(range(len(seg)), len(seg)):
        line = seg[k]
        if not line.strip() or line.strip().startswith(("#", '"""', "'''")): continue
        name, fn, tmpl = random.choice(muts)
        new = fn(line)
        if new is None or new == line: continue
        old_tok = re.search(r"\b(data|rows|result|out|path|name|text|args)\b", line)
        ins = tmpl.format(loc=s + k + 1, old=old_tok.group(1) if old_tok else "", new=(old_tok.group(1) + "_x") if old_tok else "")
        code = "\n".join(seg)
        prompt = (f"次のコードを修正してください。\n\n## 指示\n{ins}\n\n## コード（{os.path.basename(f)}）\n```\n{code}\n```\n\n"
                  "## 出力形式\n修正は、次の形式の編集ブロック1つだけで答えてください。説明は不要です。SEARCH は元のコードと一字一句同じにし、1〜3行にしてください。\n"
                  "<<<<<<< SEARCH\n（元のコード）\n=======\n（置き換えたコード）\n>>>>>>> REPLACE\n")
        tasks.append({"id": f"edit{len(tasks):04d}", "tag": "edit", "prompt": prompt, "expected_old": line, "expected_new": new})
        break
os.makedirs(ROOT + r"\data\selfgen", exist_ok=True)
with open(ROOT + r"\data\selfgen\tasks_edit.jsonl", "w", encoding="utf-8") as fo:
    for t in tasks: fo.write(json.dumps(t, ensure_ascii=False) + "\n")
print(len(tasks), "edit tasks")
