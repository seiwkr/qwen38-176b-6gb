"""probe_stop.py - fit a rank-1-free EOS row edit from the head-input dump (research TODO G2; note 9-37).

Data: data/hdump/h2.bin + meta_edit.jsonl (edit tasks, think ON, T=0.6).  For each request:
  generated rows = the last `tokens` rows; row r's chosen token is out[r]; row r+1 consumes it.
  stop point = the first '>>>>>>> REPLACE' in the CONTENT part (after </think>); rows after the token that ends it should stop.
Model: the new EOS logit at a row = max(l_eos0, l_eos1) + dw . h   (h = the head's input row; dw = the edit of the EOS row, 2,560 values).
A row 'stops' when new EOS logit > l_out (the chosen token's logit).  Fit dw by weighted logistic loss on z = (l_eos - l_out) + dw.h,
positives = should stop, negatives = should not.  Report the stop rate on held-out requests, and false stops per 1,000 negative rows."""
import json, sys, os, numpy as np, torch
sys.path.insert(0, r".\strata_pack_meta")
from strata_tokenizer import Tokenizer
D = r".\data\hdump"
TD = "./sync_strata_lab/models/sync-shared/tokenizer/"
_v = json.load(open(TD + "vocab.json", encoding="utf-8")); _toks = [None] * len(_v)
for _t, _i in _v.items(): _toks[_i] = _t
_cfg = json.load(open(TD + "tokenizer.json", encoding="utf-8"))
tk = Tokenizer(_toks, open(TD + "merges.txt", encoding="utf-8").read().split(chr(10)), json.load(open(TD + "token_type.json")), _cfg["pre"], _cfg.get("special_ids"))
REC = 4 + 12 + 5120
raw = np.fromfile(D + r"\h2.bin", dtype=np.uint8); n = raw.size // REC; raw = raw[: n * REC].reshape(n, REC)
tok = raw[:, :4].copy().view("<i4").ravel(); lg = raw[:, 4:16].copy().view("<f4").reshape(n, 3)
H = raw[:, 16:].copy().view("<f2").reshape(n, 2560).astype(np.float32)
meta = [json.loads(l) for l in open(D + r"\meta_edit.jsonl", encoding="utf-8")]
meta = [m for m in meta if m["end_row"] <= n]
EOS = (248044, 248046)
lab = np.full(n, -1, np.int8)      # -1 unused, 0 negative, 1 should stop
req = np.full(n, -1, np.int32)
THINK_END = None
for mi, m in enumerate(meta):
    g0 = m["end_row"] - m["tokens"]; ids = [int(x) for x in tok[g0:m["end_row"]]]
    req[g0:m["end_row"]] = mi
    # content start = after the </think> token(s)
    text_ids = ids
    full = tk.decode(ids)
    ci = full.find("</think>")
    marker = ">>>>>>> REPLACE"
    k = None
    lo, hi = 0, len(ids)
    if full.find(marker, max(ci, 0)) < 0: lab[g0:m["end_row"]] = 0; continue   # never produced a block in the content: all negative (unused for positives)
    while lo < hi:                     # smallest k such that decode(ids[:k]) holds the marker after </think>
        mid = (lo + hi) // 2
        if tk.decode(ids[:mid]).find(marker, max(ci, 0)) >= 0: hi = mid
        else: lo = mid + 1
    k = lo
    g = g0 + k - 1                      # row whose chosen token ends the marker
    lab[g0:g + 1] = 0
    PN = int(os.environ.get('PROBE_POSN', '100000'))
    lab[g + 1:min(m["end_row"], g + 1 + PN)] = 1         # rows from the next one: the answer is complete (first PN of them)
    lab[g + 1 + PN:m["end_row"]] = -1
    meta[mi]["stop_row"] = int(g + 1); meta[mi]["after"] = int(m["end_row"] - (g + 1))
print("requests", len(meta), "with a content block:", sum("stop_row" in m for m in meta))
print("mean rows after the first complete block:", np.mean([m.get("after", 0) for m in meta if "stop_row" in m]).round(1))
isE = np.isin(tok, EOS)
mask = lab >= 0
pos = mask & (lab == 1); neg = mask & (lab == 0)
leos = lg[:, 1:3].max(1); gap0 = leos - lg[:, 0]                 # EOS logit minus chosen logit (chosen==EOS gives >= 0)
print("rows: positives %d, negatives %d" % (pos.sum(), neg.sum()))
print("baseline: EOS wins at %.1f%% of positive rows, %.2f%% of negative rows" % (100 * (gap0[pos] > 0).mean(), 100 * (gap0[neg] > 0).mean()))
print("gap EOS-chosen at positive rows: median %.2f  p10 %.2f  p90 %.2f" % tuple(np.percentile(gap0[pos], [50, 10, 90])))
# split by request
rq = np.array(sorted(set(req[mask])))
rng = np.random.RandomState(0); rng.shuffle(rq); cut = int(0.7 * len(rq)); tr_r = set(rq[:cut]); te_r = set(rq[cut:])
tr = mask & np.isin(req, list(tr_r)); te = mask & np.isin(req, list(te_r))
Xtr = torch.tensor(H[tr]); ytr = torch.tensor(lab[tr], dtype=torch.float32); g0t = torch.tensor(gap0[tr])
w = torch.zeros(2560, requires_grad=True)
wt = torch.where(ytr == 1, torch.tensor(1.0), torch.tensor(float((ytr == 1).sum()) / max(1.0, float((ytr == 0).sum())) * 5))   # false stops are 5x costlier per class mass
for lam in (1e-1, 1e-2, 1e-3):
    w = torch.zeros(2560, requires_grad=True); opt = torch.optim.Adam([w], lr=0.02)
    for it in range(400):
        z = g0t + Xtr @ w
        loss = (wt * torch.nn.functional.softplus(torch.where(ytr == 1, -z, z))).mean() + lam * (w ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    dw = w.detach().numpy()
    zt = gap0 + H @ dw
    def rep(sel, nm):
        p = sel & (lab == 1); q = sel & (lab == 0)
        print(f"  lam={lam:g} {nm}: stops at {100*(zt[p]>0).mean():5.1f}% of positive rows (baseline {100*(gap0[p]>0).mean():.1f}%);  false stops {1000*(zt[q]>0).mean():.2f} per 1000 negative rows (baseline {1000*(gap0[q]>0).mean():.2f})")
    rep(tr, "train"); rep(te, "TEST ")
    np.save(D + rf"\dw_lam{lam:g}.npy", dw)

# ---- operating points: scale the edit (dw*s) and look at TEST stop rate vs false stops per 1000 negative rows ----
for lam in (1e-2, 1e-3):
    dw = np.load(D + rf"\dw_lam{lam:g}.npy")
    zt0 = gap0 + H @ dw - H @ dw   # placeholder to keep shapes
    print(f"lambda {lam:g}: scale -> stop% on held-out positives | false stops per 1000 held-out negatives | per-request P(any false stop) for 1000 rows")
    for sc in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        zt = gap0 + sc * (H @ dw)
        p = te & (lab == 1); q = te & (lab == 0)
        fs = (zt[q] > 0).mean()
        print(f"   x{sc:4.2f}: {100*(zt[p]>0).mean():5.1f}% | {1000*fs:6.2f} | {100*(1-(1-fs)**1000):5.1f}%")
