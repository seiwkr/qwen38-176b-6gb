"""元モデル Qwen/Qwen3.8-Flash-Next (BF16, 335 GiB) を models_orig/ に再開可能でダウンロードする。
curl.exe -C - で途中再開。4 並列。再実行すれば残りだけ続きを落とす。"""
import concurrent.futures, json, subprocess, urllib.request
from pathlib import Path

REPO = "Qwen/Qwen3.8-Flash-Next"
DEST = Path(r".\models_orig\Qwen3.8-Flash-Next")

def listing():
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}/tree/main") as r:
        return [(s["path"], s.get("size", 0)) for s in json.load(r) if s["type"] == "file"]

def fetch(item):
    path, size = item
    dest = DEST / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == size:
        return path, "skip"
    for _ in range(30):
        rc = subprocess.run(["curl.exe", "-sL", "-C", "-", "--retry", "5", "-o", str(dest),
                             f"https://huggingface.co/{REPO}/resolve/main/{path}"]).returncode
        if rc == 0 and dest.stat().st_size == size:
            return path, "ok"
    return path, "FAILED"

if __name__ == "__main__":
    import os
    prio = [x for x in os.environ.get("PRIORITY", "").split(",") if x]   # shard numbers fetched first, e.g. PRIORITY=00002,00003
    items = sorted(listing(), key=lambda x: (not any(f"model-{n}-of-" in x[0] for n in prio), x[1]))
    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        for p, st in ex.map(fetch, items):
            print(st, p, flush=True)
    print("DONE", flush=True)
