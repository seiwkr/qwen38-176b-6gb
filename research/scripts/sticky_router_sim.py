"""Window-sticky routing simulated on real router inputs (research note 9-25/9-26).
Reads a STRATA_DUMP_X file (layer, n_tok, k, ids, x fp16), the router weights from the Sync-XS pack's dense.bin, checks the
router formula (top-10 of x@W, weights = softmax of the selected logits), then biases the logits of experts already chosen
by earlier rows of the same window by +delta and reports: mean |U| per window, mean gate-weight TV distortion, expert swaps."""
import struct, sys, numpy as np
PACK = r".\sync_strata_lab\models\sync-xs-sb"
H, NE, K = 2560, 512, 10
def router_weights():
    W = {}
    with open(PACK + r"\index.txt") as f, open(PACK + r"\dense.bin", "rb") as d:
        for ln in f:
            p = ln.split()
            if len(p) > 8 and p[0].endswith(".ffn_gate_inp.weight"):
                l = int(p[0].split(".")[1]); off, n = int(p[3]), int(p[4])
                d.seek(off); a = np.frombuffer(d.read(n), dtype="<u2").astype(np.uint32) << 16
                W[l] = a.view(np.float32).reshape(NE, H)   # row e = expert e's router vector (checked below)
    return W
def read_dump(path, maxrec=10**9):
    b = open(path, "rb").read(); off = 0; out = []
    while off + 12 <= len(b) and len(out) < maxrec:
        l, n, k = struct.unpack_from("<iii", b, off); off += 12
        ids = np.frombuffer(b, "<i4", n * k, off).reshape(n, k); off += 4 * n * k
        x = np.frombuffer(b, "<f2", n * H, off).reshape(n, H).astype(np.float32); off += 2 * n * H
        out.append((l, ids, x))
    return out
def topk(z, k=K):
    idx = np.argpartition(-z, k - 1, axis=-1)[..., :k]
    v = np.take_along_axis(z, idx, -1); o = np.argsort(-v, -1)
    return np.take_along_axis(idx, o, -1), np.take_along_axis(v, o, -1)
def softmax(v): e = np.exp(v - v.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)
if __name__ == "__main__":
    W = router_weights(); recs = read_dump(sys.argv[1])
    ok = tot = 0
    for l, ids, x in recs[:200]:
        i2, _ = topk(x @ W[l].T); ok += sum(set(a) == set(b) for a, b in zip(i2, ids)); tot += len(ids)
    print(f"router check: top-10 sets equal for {ok}/{tot} rows"); 
    for delta in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        U = D = S = n_w = 0
        for l, ids, x in recs:
            if len(ids) < 2: continue
            z = x @ W[l].T; seen = np.zeros(NE, bool); prev = []
            for t in range(len(ids)):
                zt = z[t] + delta * seen
                i0, v0 = topk(z[t]); i1, v1 = topk(zt); g0 = np.zeros(NE); g1 = np.zeros(NE)
                g0[i0] = softmax(v0); g1[i1] = softmax(z[t][i1])   # new weights from the ORIGINAL logits of the new set
                g1[i1] = g1[i1] / g1[i1].sum() if False else softmax(z[t][i1])
                D += 0.5 * np.abs(g0 - g1).sum(); S += K - len(set(i0) & set(i1))
                seen[i1] = True; prev.append(i1)
            U += len(set(np.concatenate(prev))); n_w += 1; 
        rows = sum(len(r[1]) for r in recs if len(r[1]) >= 2)
        print(f"delta={delta:3.1f}: mean |U| per window {U/n_w:5.1f}   swaps/row {S/rows:4.2f}   gate TV/row {D/rows:5.3f}")
