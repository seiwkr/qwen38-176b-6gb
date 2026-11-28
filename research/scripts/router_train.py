"""Stateless router fine-tune for window locality (research note 9-27/9-28).  The engine is NOT changed: only the pack's router
weight (ffn_gate_inp, BF16 [512, 2560]) would be replaced.

  z'(x)  = x W^T + x A B + b            (A: 2560 x r, B: r x 512, b: 512; W frozen)   -> low-rank + bias, init = original router
  y'(x)  = sum_{e in top10(z')} softmax(z'_top10)_e E_e(x)      (E_e from the BF16 experts, frozen)
  loss   = ||y' - y_ref||^2 / ||y_ref||^2  +  lam * U_soft / 10         (y_ref = original router's output)
  U_soft = sum_e [ 1 - prod_{t in window} (1 - p_t(e)) ],  p_t(e) = min(1, 10 * softmax(z'_t / tau)_e)   (expected union size)
Selection is discrete: the gradient flows through the gate weights and through U_soft.  Held-out windows are scored with the
true top-10: mean |U| per window and D.
Usage: python scripts/router_train.py LAYER [--lam 0.05 --rank 16 --steps 400 --tau 1.0]
"""
import argparse, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import sticky_router_sim as S
import router_eval as R

ap = argparse.ArgumentParser()
ap.add_argument("layer", type=int)
ap.add_argument("--lam", type=float, default=0.05)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--steps", type=int, default=400)
ap.add_argument("--tau", type=float, default=1.0)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--max-rows", type=int, default=3000)
ap.add_argument("--dump", default=r".\data\xdump\x1.bin")
a = ap.parse_args()
torch.manual_seed(0)
dev = "cuda"

W = torch.from_numpy(S.router_weights()[a.layer]).to(dev)               # [512, 2560]
recs = [r for r in S.read_dump(a.dump) if r[0] == a.layer and len(r[1]) >= 2]
X = torch.from_numpy(np.concatenate([r[2] for r in recs]))[: a.max_rows]
lens = [len(r[1]) for r in recs]
starts = np.cumsum([0] + lens)[:-1]
N = X.shape[0]
wins = [(int(s), int(min(n, N - s))) for s, n in zip(starts, lens) if s < N]
gu, dn = R.layer_tensors(a.layer)
t0 = time.time()
E = R.all_expert_outputs(X, gu, dn)                                      # [512, N, 2560] fp16 (CPU)
print(f"E computed in {time.time()-t0:.0f}s, {N} rows, {len(wins)} windows", flush=True)
Xd = X.to(dev)
z0 = Xd @ W.T
i0, w0 = R.route(z0.cpu())
rows_all = torch.arange(N)
y0 = R.combine(E, i0, w0, rows_all).to(dev)                              # reference output
ntrain = int(0.7 * len(wins))
train, test = wins[:ntrain], wins[ntrain:]

A = torch.nn.Parameter(torch.randn(2560, a.rank, device=dev) * 0.01)
B = torch.nn.Parameter(torch.zeros(a.rank, 512, device=dev))
bias = torch.nn.Parameter(torch.zeros(512, device=dev))
opt = torch.optim.Adam([A, B, bias], lr=a.lr)


def logits(rows):
    x = Xd[rows]
    return x @ W.T + (x @ A) @ B + bias


def gather_E(idx, rows):
    # E[idx[n, j], rows[n]] -> [n, k, 2560] on the GPU
    r = rows.cpu()
    out = E[idx.cpu(), r.unsqueeze(1)]
    return out.to(dev).float()


def step_loss(batch):
    rows = torch.cat([torch.arange(s, s + n) for s, n in batch])
    z = logits(rows.to(dev))
    idx = torch.topk(z, 10, dim=-1).indices
    w = torch.softmax(torch.gather(z, -1, idx), -1)
    y = (w.unsqueeze(-1) * gather_E(idx, rows)).sum(1)
    d = ((y - y0[rows.to(dev)]) ** 2).sum() / (y0[rows.to(dev)] ** 2).sum()
    p = torch.clamp(10 * torch.softmax(z / a.tau, -1), max=1.0)
    off = 0; u = 0.0
    for s, n in batch:
        pw = p[off:off + n]; off += n
        u = u + (1 - torch.prod(1 - pw, dim=0)).sum()
    u = u / len(batch)
    return d, u


@torch.no_grad()
def evaluate(ws):
    rows = torch.cat([torch.arange(s, s + n) for s, n in ws])
    z = logits(rows.to(dev)); idx = torch.topk(z, 10, dim=-1).indices
    w = torch.softmax(torch.gather(z, -1, idx), -1)
    y = (w.unsqueeze(-1) * gather_E(idx, rows)).sum(1)
    d = ((y - y0[rows.to(dev)]) ** 2).sum() / (y0[rows.to(dev)] ** 2).sum()
    off = 0; U = 0
    for s, n in ws:
        U += len(set(idx[off:off + n].flatten().tolist())); off += n
    return d.item(), U / len(ws)


print("held-out before:  D=%.4f  |U|=%.1f" % evaluate(test), flush=True)
for it in range(a.steps):
    batch = [train[i] for i in np.random.randint(0, len(train), 24)]
    d, u = step_loss(batch)
    loss = d + a.lam * u / 10
    opt.zero_grad(); loss.backward(); opt.step()
    if (it + 1) % 100 == 0:
        print(f"step {it+1}: D={d.item():.4f}  Usoft={u.item():.1f}   held-out D=%.4f |U|=%.1f" % evaluate(test), flush=True)
print("held-out after:   D=%.4f  |U|=%.1f   (lam=%g rank=%d)" % (*evaluate(test), a.lam, a.rank))
