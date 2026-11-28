"""probe_eos.py - what the head input looks like where the model stops (research TODO G2).  Reads data/hdump/h1.bin + meta.jsonl."""
import json, struct, sys, numpy as np
D = r".\data\hdump"
REC = 4 + 12 + 5120
raw = np.fromfile(D + r"\h1.bin", dtype=np.uint8)
n = raw.size // REC
raw = raw[: n * REC].reshape(n, REC)
tok = raw[:, :4].copy().view("<i4").ravel()
lg = raw[:, 4:16].copy().view("<f4").reshape(n, 3)          # l_out, l_eos0, l_eos1
H = raw[:, 16:].copy().view("<f2").reshape(n, 2560).astype(np.float32)
meta = [json.loads(l) for l in open(D + r"\meta.jsonl", encoding="utf-8")]
EOS = {248044, 248046}
print("rows", n, "requests", len(meta))
ok = bad = 0
for m in meta:
    if m["finish"] == "stop":
        last = m["end_row"] - 1
        if tok[last] in EOS: ok += 1
        else: bad += 1
print("finish=stop requests whose LAST row's token is EOS:", ok, "of", ok + bad)
# where is EOS chosen / how far is EOS from the chosen token elsewhere
eos_rows = np.where(np.isin(tok, list(EOS)))[0]
print("rows with EOS chosen:", len(eos_rows))
gap = lg[:, 0] - np.maximum(lg[:, 1], lg[:, 2])               # chosen logit minus best EOS logit (0 where EOS chosen)
print("gap (chosen - EOS) over all rows: median %.2f  p5 %.2f  p95 %.2f" % tuple(np.percentile(gap, [50, 5, 95])))

# ---- loops: the first position where the generated stream starts repeating an earlier span (>= L tokens) for good ----
L = 24
loops = []
for mi, m in enumerate(meta):
    g0 = m["end_row"] - m["tokens"]                       # generated rows are the last `tokens` rows
    t = tok[g0:m["end_row"]]
    start = None
    seen = {}
    for p in range(len(t) - L):
        key = tuple(t[p:p + L])
        if key in seen and p - seen[key] >= 4:
            # the repeat must run to the end of the output (a loop), not a coincidence
            q = seen[key]; k = 0
            while p + k < len(t) and t[p + k] == t[q + k % max(1, p - q)] and k < 400: k += 1
            if p + k >= len(t) - 3: start = p; break
        seen.setdefault(key, p)
    loops.append(start)
nl = sum(1 for s in loops if s is not None)
print(f"requests that end in a loop (>= {L}-token exact repeat running to the end): {nl} of {len(meta)}")
for mi, (m, s) in enumerate(zip(meta, loops)):
    if s is not None: print(f"  {m['id']:12s} think={m['think']!s:5s} tokens={m['tokens']:4d} loop starts at generated token {s}  finish={m['finish']}")
np.save(D + r"\loops.npy", np.array([-1 if s is None else s for s in loops]))
