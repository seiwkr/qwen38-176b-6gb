"""h6_oracle_check.py - Test whether picking a better subset of k experts (H6 router distillation) can beat naive top-k.

For each layer (using BF16 experts on dumped x1.bin), compares:
  1. Naive top-k by router logit (Un_k, unnormalized softmax weights = STRATA_ROUTE_TAIL_SKIP)
  2. Oracle top-k by actual contribution norm ||w_j * E_j(x)||^2 within the top-10 set
  3. Oracle per-expert static norm-weighted ranking (z_e + alpha * log(||E_e||_rms)) -- achievable with ZERO runtime cost via router bias
  4. Rank-wise energy share: fraction of sum_j ||w_j * E_j(x)||^2 at each router rank j = 0..9

Decision rule (pre-registered):
  - If Oracle subset cuts D_unnorm(k=4 or k=2) by >= 30%, H6 router retraining has real headroom -> train distilled router.
  - If < 15%, expert contributions are genuinely flat/orthogonal -> router retraining cannot compress k=10 -> k=2..4; pivot to H5.
"""
import os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import pack_decode as P
import router_eval as R
import sticky_router_sim as S


@torch.no_grad()
def check_layer(layer, X_np, W_np, dev="cuda"):
    X = torch.from_numpy(X_np)
    N = X.shape[0]
    W = torch.from_numpy(W_np)
    z = X @ W.T
    topv, idx = torch.topk(z, 10, dim=-1, sorted=True)
    w10 = torch.softmax(topv, dim=-1)

    idx_np = idx.numpy()
    by_exp = [[] for _ in range(P.NE)]
    for r in range(N):
        for j in range(10):
            by_exp[idx_np[r, j]].append((r, j))

    gu, dn = R.layer_tensors(layer)
    Xd = X.to(dev).half()
    E_bf16 = torch.zeros(N, 10, P.H, dtype=torch.float16)

    for e in range(P.NE):
        pairs = by_exp[e]
        if not pairs:
            continue
        rows_e = torch.tensor([p[0] for p in pairs], dtype=torch.long)
        ranks_e = torch.tensor([p[1] for p in pairs], dtype=torch.long)
        xe = Xd[rows_e]
        g_bf = R.bf16_to_f32(gu[e].reshape(-1)).view(1280, 2560).to(dev).half()
        d_bf = R.bf16_to_f32(dn[e].reshape(-1)).view(2560, 640).to(dev).half()
        h = xe @ g_bf.T
        a = torch.nn.functional.silu(h[:, :640]) * h[:, 640:]
        E_bf16[rows_e, ranks_e] = (a @ d_bf.T).cpu()

    # Weighted expert vectors: C[n, j, :] = w10[n, j] * E_bf16[n, j, :]
    w10_d = w10.to(dev).float()
    ref_sq = 0.0
    naive_sq = {k: 0.0 for k in (6, 4, 2)}
    oracle_sq = {k: 0.0 for k in (6, 4, 2)}
    rank_energy = torch.zeros(10, device=dev)
    exp_rms_by_rank = torch.zeros(10, device=dev)

    bs = 256
    for s in range(0, N, bs):
        e_end = min(N, s + bs)
        eb = E_bf16[s:e_end].to(dev).float()             # [B, 10, H]
        wb = w10_d[s:e_end]                              # [B, 10]
        C = wb.unsqueeze(-1) * eb                        # [B, 10, H]
        y_ref = C.sum(dim=1)                             # [B, H]
        ref_sq += float((y_ref ** 2).sum().item())

        c_norm2 = (C ** 2).sum(dim=-1)                   # [B, 10]
        e_norm2 = (eb ** 2).sum(dim=-1)                  # [B, 10]
        rank_energy += c_norm2.sum(dim=0)
        exp_rms_by_rank += torch.sqrt(e_norm2 / P.H).sum(dim=0)

        # Sort by contribution energy descending
        ord_idx = torch.argsort(c_norm2, dim=-1, descending=True)  # [B, 10]
        C_sorted = torch.gather(C, 1, ord_idx.unsqueeze(-1).expand_as(C))

        for k in (6, 4, 2):
            yn = C[:, :k, :].sum(dim=1)
            yo = C_sorted[:, :k, :].sum(dim=1)
            naive_sq[k] += float(((yn - y_ref) ** 2).sum().item())
            oracle_sq[k] += float(((yo - y_ref) ** 2).sum().item())

    re = (rank_energy / rank_energy.sum()).cpu().numpy()
    er = (exp_rms_by_rank / N).cpu().numpy()
    print(f"\n=== Layer {layer} (N={N}) ===")
    print("  rank 0..9 energy share:", " ".join(f"{v:.3f}" for v in re))
    print("  rank 0..9 expert RMS:  ", " ".join(f"{v:.3f}" for v in er))
    for k in (6, 4, 2):
        dn_v = naive_sq[k] / ref_sq
        do_v = oracle_sq[k] / ref_sq
        red = 100.0 * (1.0 - do_v / dn_v)
        print(f"  k={k}: naive D={dn_v:.4f}  oracle-top10-subset D={do_v:.4f}  (reduction: {red:+.1f}%)")


def main():
    dump = r".\data\xdump\x1.bin"
    W_all = S.router_weights()
    recs = S.read_dump(dump)
    layers = [12, 24, 28]
    by_layer = {l: [] for l in layers}
    for r in recs:
        if r[0] in by_layer:
            by_layer[r[0]].append(r[2])
    for l in layers:
        X_np = np.concatenate(by_layer[l], axis=0)[:1500]
        check_layer(l, X_np, W_all[l])


if __name__ == "__main__":
    main()
