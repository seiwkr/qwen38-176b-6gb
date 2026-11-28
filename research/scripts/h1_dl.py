"""h1_dl.py - layer output error of the Sync-XS pack vs BF16 (research H1): D = ||y_pack - y_bf16||^2 / ||y_bf16||^2 over the routed output,
same routing (the router on the dumped x).  Also: the share of the error energy a low-rank linear map x -> dy explains (held-out)."""
import sys, time, numpy as np, torch
sys.path.insert(0, ".")
import pack_decode as P, router_eval as R, sticky_router_sim as S
layer = int(sys.argv[1]); maxrows = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
dev = "cuda"
W = torch.from_numpy(S.router_weights()[layer])
recs = [r for r in S.read_dump(r".\data\xdump\x1.bin") if r[0] == layer]
X = torch.from_numpy(np.concatenate([r[2] for r in recs]))[:maxrows]; N = X.shape[0]
gu, dn = R.layer_tensors(layer)
t0 = time.time(); Eb = R.all_expert_outputs(X, gu, dn); print(f"layer {layer}: {N} rows; BF16 expert outputs {time.time()-t0:.0f}s", flush=True)
Xd = X.to(dev).half()
Ep = torch.empty(512, N, 2560, dtype=torch.float16)
t0 = time.time()
for e in range(512):
    g, u, d = P.decode_expert(layer, e)
    gt, ut, dt = (torch.from_numpy(a).to(dev).half() for a in (g, u, d))
    a = torch.nn.functional.silu(Xd @ gt.T) * (Xd @ ut.T)
    Ep[e] = (a @ dt.T).cpu()
    if e % 128 == 127: print(f"  decoded+applied {e+1} experts {time.time()-t0:.0f}s", flush=True)
z = X @ W.T
idx, w = R.route(z)
rows = torch.arange(N)
y_ref = R.combine(Eb, idx, w, rows); y_pk = R.combine(Ep, idx, w, rows)
D = ((y_pk - y_ref) ** 2).sum() / (y_ref ** 2).sum()
cosv = torch.nn.functional.cosine_similarity(y_pk, y_ref, dim=1).mean()
print(f"layer {layer}: D = {D.item():.4f}   mean cosine(y_pack, y_bf16) = {cosv.item():.4f}   (routed output only)")
# per-expert error vs K (how the error depends on the expert's bits)
errs = []
for e in range(0, 512, 8):
    num = ((Ep[e].float() - Eb[e].float()) ** 2).sum(); den = (Eb[e].float() ** 2).sum()
    errs.append((P.KS[(layer, e)][0], float(num / den)))
import collections
byk = collections.defaultdict(list)
for k, v in errs: byk[k].append(v)
print("expert output rel. error by Kg:", {k: round(float(np.mean(v)), 3) for k, v in sorted(byk.items())})
# low-rank explainability of dy = y_pack - y_ref from x (ridge on train rows, reduced rank by SVD of the fitted map, test rows)
dy = (y_pk - y_ref).float(); Xf = X.float()
ntr = int(0.7 * N); tr = slice(0, ntr); te = slice(ntr, N)
lam = 1e-1 * (Xf[tr] ** 2).sum() / Xf.shape[1]
A = torch.linalg.solve(Xf[tr].T @ Xf[tr] + lam * torch.eye(2560), Xf[tr].T @ dy[tr])       # [2560, 2560]
Uu, Ss, Vv = torch.linalg.svd(A)
tot = (dy[te] ** 2).sum()
for r in (0, 8, 32, 64, 128, 2560):
    Ar = (Uu[:, :r] * Ss[:r]) @ Vv[:r] if r else torch.zeros_like(A)
    res = ((dy[te] - Xf[te] @ Ar) ** 2).sum()
    print(f"  rank {r:4d}: held-out error energy explained {100*(1-res/tot).item():5.1f}%")
