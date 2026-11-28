"""Inspect the 496 native dense tensors in Sync-common GGUF to see their ggml types and VRAM sizes."""
import collections, sys
sys.path.insert(0, r".\strata_pack_meta")
from gguf_reader import GGUFFile

path = r".\sync_strata_lab\models\sync-shared\native-gguf\Qwen3.8-Flash-Next-Sync-common.gguf"
g = GGUFFile(path)
by_kind = collections.Counter()
by_type = collections.Counter()
print("attrs:", [k for k in dir(g.tensors[0]) if not k.startswith("_")])
for info in g.tensors:
    name = info.name
    if "per_layer_token_embd" in name or "token_embd" in name or "exps" in name:
        continue
    tname = str(info.type_name)
    nb = info.expected_bytes() if callable(info.expected_bytes) else info.expected_bytes
    suf = ".".join(name.split(".")[2:]) if name.startswith("blk.") else name
    by_kind[(suf, tname)] += nb
    by_type[tname] += nb

print("=== By tensor suffix & type ===")
for (suf, tname), v in by_kind.most_common(25):
    print(f"  {suf:35s} {tname:8s} {v/1048576:8.1f} MiB")
print("\n=== Total by type (excl. embd/PLE/exps) ===")
for tname, v in by_type.most_common():
    print(f"  {tname:10s} {v/1048576:8.1f} MiB")
print(f"  TOTAL: {sum(by_type.values())/1048576:.1f} MiB")
