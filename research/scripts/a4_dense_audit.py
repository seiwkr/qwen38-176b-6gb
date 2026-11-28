"""a4_dense_audit.py - Exact per-component byte breakdown of Sync-XS dense weights (TODO A4).

Reads sync-xs-sb/index.txt and dense_nq.txt, groups bytes by component (output head, hyper-connection,
attention/SSM, shared expert, router), and estimates window time savings from Q4 HC and vocab pruning.
"""
import collections, os

PACK = r".\sync_strata_lab\models\sync-xs-sb"

groups = collections.Counter()
for ln in open(os.path.join(PACK, "index.txt"), encoding="utf-8"):
    p = ln.split()
    if len(p) < 5 or ln.startswith("#"):
        continue
    name, nbytes = p[0], int(p[4])
    if "hyper_connection" in name or "hc_" in name or "mix_" in name or "inject" in name:
        g = "hyper_connection (dense.bin)"
    elif "shared_expert" in name or "ffn_gate_shexp" in name or "ffn_up_shexp" in name or "ffn_down_shexp" in name:
        g = "shared_expert"
    elif "ffn_gate_inp" in name:
        g = "router (ffn_gate_inp)"
    elif "ssm_" in name or "attn_" in name:
        g = "attn_and_ssm"
    elif "embd" in name or "output" in name:
        g = "embd_or_output"
    else:
        g = "norms_and_other"
    groups[g] += nbytes

for ln in open(os.path.join(PACK, "dense_nq.txt"), encoding="utf-8"):
    p = ln.split()
    if len(p) < 6:
        continue
    name, nbytes = p[0], int(p[5])
    if name == "output.weight":
        groups["output.weight (dense_nq Q4_K)"] += nbytes
    else:
        groups["attn_gate (dense_nq Q3_K)"] += nbytes

tot = sum(groups.values())
print("=== Sync-XS Dense Bytes (pack files: dense.bin + dense_nq.bin) ===")
for k, v in groups.most_common():
    print(f"  {k:34s}: {v/1048576:8.1f} MiB  ({100*v/tot:5.1f}%)")
print(f"  {'TOTAL (pack files)':34s}: {tot/1048576:8.1f} MiB  ({tot/1073741824:.2f} GiB)")
print("\nNote: engine loads 2434 MiB native projections + 341 MiB output head + 620 MiB Q8_0 HC = ~3.40 GiB read/window.")
print("At 280 GB/s effective VRAM bandwidth -> 12.1 ms/window (measured 13.7 ms).")
print("  - HC Q8_0 (620 MiB) -> Q4_0 (~310 MiB): saves ~310 MiB = ~1.1 ms/window (~2.5% of 44 ms window).")
print("  - Output head vocab 248k -> 106k (-57%): saves ~195 MiB = ~0.7 ms/window (~1.6% of 44 ms window).")
print("  - Combined A4 ceiling: ~1.8 ms/window (~4% speedup on 44 ms window, ~50 -> ~52 tok/s).")
