"""h1b_h6_sweep.py - Fast GPU-accelerated layer-wise quantization damage (H1b) and top-k truncation / reweighting lower bound (H6).

Computes expert outputs ONLY on the rows where each expert is actually selected in top-10, and decodes QuantLab bih3 R1Q2
experts on GPU (vectorized circular bitstream + 128x128 Hadamard matmul).

Records per layer:
  - D_pack:     ||y_pack(k=10) - y_bf16(k=10)||^2 / ||y_bf16(k=10)||^2
  - cos_pack:   mean cosine(y_pack(k=10), y_bf16(k=10))
  - y_rms:      RMS of y_bf16(k=10) (routed output energy scale)
  - k_mean_tr:  traffic-weighted mean (2*Kg + Kd)/3 (bit-rate proxy)
  - D_topk[k]:  ||y_bf16(k) - y_bf16(10)||^2 / ||y_bf16(10)||^2  for k in (8, 6, 4, 2), with softmax renorm
  - D_opt[k]:   oracle per-row optimal linear reweighting of the same top-k BF16 experts (lower bound for weight-only tuning)
  - D_pk_k[k]:  ||y_pack(k) - y_bf16(10)||^2 / ||y_bf16(10)||^2  (combined quant + top-k error)
  - w_mass[k]:  mean sum of original top-10 softmax weights captured by top-k

Usage:
  python scripts/h1b_h6_sweep.py --layers 0,12,24 --max-rows 1500
  python scripts/h1b_h6_sweep.py --all --max-rows 1500 --out results/h1b_h6_48layers.json
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import pack_decode as P
import router_eval as R
import sticky_router_sim as S


def make_hadamard_128(dev="cuda"):
    H = torch.ones(1, 1, dtype=torch.float32)
    for _ in range(7):
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return (H / np.sqrt(128.0)).to(dev)


class GpuPackDecoder:
    def __init__(self, dev="cuda"):
        self.dev = dev
        self.table = torch.from_numpy(P.state_table()).to(dev)   # [32768, 4] float32
        self.H128 = make_hadamard_128(dev)                       # [128, 128] float32
        self.signs_2560 = torch.from_numpy(P.SIGNS[2560]).to(dev)
        self.signs_640 = torch.from_numpy(P.SIGNS[640]).to(dev)
        self.k_meta = {}
        t_idx = torch.arange(32, dtype=torch.long)
        self.t_prev8 = ((t_idx + 31) & 31).to(dev)
        self.t_cur8 = t_idx.to(dev)
        for K in range(2, 15):
            if K == 8:
                continue
            off = (31 - t_idx) * K
            b = (off >> 3).to(dev)
            sh = (off & 7).to(dev)
            self.k_meta[K] = (b, sh)

    def decode_matrix(self, blob_u8, codes_off, row_bytes, rows, ncols, K, sc_matrix_off, lo, step):
        nb = ncols // 128
        codes_np = np.ascontiguousarray(blob_u8[codes_off:codes_off + rows * row_bytes]).reshape(rows, nb, 4 * K)
        codes = torch.from_numpy(codes_np).to(self.dev, non_blocking=True)
        if K == 8:
            c32 = codes.to(torch.int32)
            st = ((c32[..., self.t_prev8] << 8) | c32[..., self.t_cur8]) & 0x7FFF
        else:
            b, sh = self.k_meta[K]
            ext = torch.cat([codes, codes[..., :4]], dim=-1).to(torch.int64)
            v = ext[..., b] | (ext[..., b + 1] << 8) | (ext[..., b + 2] << 16) | (ext[..., b + 3] << 24)
            st = (v >> sh) & 0x7FFF

        vals = self.table[st.long()]                             # [rows, nb, 32, 4]

        p = sc_matrix_off
        rb_np = np.ascontiguousarray(blob_u8[p:p + rows * 2]).view(np.float16)
        cs_np = np.ascontiguousarray(blob_u8[p + rows * 2:p + rows * 2 + nb * 2]).view(np.float16)
        qb = (nb + 3) // 4
        q_np = np.ascontiguousarray(blob_u8[p + rows * 2 + nb * 2:p + rows * 2 + nb * 2 + rows * qb]).reshape(rows, qb)

        rowbase = torch.from_numpy(rb_np).to(self.dev).float()
        colscale = torch.from_numpy(cs_np).to(self.dev).float()
        q = torch.from_numpy(q_np).to(self.dev).long()
        nb_idx = torch.arange(nb, device=self.dev)
        qq = (q[:, nb_idx >> 2] >> (2 * (nb_idx & 3))) & 3       # [rows, nb]
        p2 = (2.0 ** (lo + torch.arange(4, device=self.dev, dtype=torch.float32) * step))
        scale = rowbase[:, None, None, None] * colscale[None, :, None, None] * p2[qq][:, :, None, None]

        w_rot = (vals * scale).reshape(rows, nb, 128)
        w_hn = torch.matmul(w_rot, self.H128).reshape(rows, ncols)
        signs = self.signs_2560 if ncols == 2560 else self.signs_640
        return (w_hn * signs[None, :]).half()

    def decode_expert(self, layer, e, off):
        kg, kd = P.KS[(layer, e)]
        lay = P.blob_layout(kg, kd)
        blob = P.mm()[off:off + lay["size"]]
        lo = P.R1[layer]
        g = self.decode_matrix(blob, 0, lay["gu_row"], P.FF, P.H, kg, lay["sc_off"], lo[0], lo[1])
        u = self.decode_matrix(blob, lay["up_off"], lay["gu_row"], P.FF, P.H, kg, lay["sc_off"] + lay["g"], lo[2], lo[3])
        d = self.decode_matrix(blob, lay["down_off"], lay["d_row"], P.H, P.FF, kd, lay["sc_off"] + 2 * lay["g"], lo[4], lo[5])
        return g, u, d


def precompute_expert_offsets(layer):
    offs = [0] * P.NE
    o = P.OFFS[layer]
    for e in range(P.NE):
        offs[e] = o
        kg, kd = P.KS[(layer, e)]
        o += P.blob_layout(kg, kd)["size"]
    return offs


@torch.no_grad()
def eval_layer(layer, X_np, W_np, decoder, dev="cuda", skip_pack=False):
    t0 = time.time()
    X = torch.from_numpy(X_np)
    N = X.shape[0]
    W = torch.from_numpy(W_np)
    z = X @ W.T                                          # [N, 512]
    topv, idx = torch.topk(z, 10, dim=-1, sorted=True)   # [N, 10]
    w10 = torch.softmax(topv, dim=-1)                    # [N, 10]

    idx_np = idx.numpy()
    by_exp = [[] for _ in range(P.NE)]
    for r in range(N):
        for j in range(10):
            by_exp[idx_np[r, j]].append((r, j))

    k_sum = 0.0
    for e in range(P.NE):
        cnt = len(by_exp[e])
        if cnt:
            kg, kd = P.KS[(layer, e)]
            k_sum += cnt * (2.0 * kg + kd) / 3.0
    k_mean_tr = k_sum / (N * 10)

    gu, dn = R.layer_tensors(layer)
    Xd = X.to(dev).half()
    E_bf16 = torch.zeros(N, 10, P.H, dtype=torch.float16)
    E_pack = None if skip_pack else torch.zeros(N, 10, P.H, dtype=torch.float16)
    offs = None if skip_pack else precompute_expert_offsets(layer)

    used_experts = 0
    for e in range(P.NE):
        pairs = by_exp[e]
        if not pairs:
            continue
        used_experts += 1
        rows_e = torch.tensor([p[0] for p in pairs], dtype=torch.long)
        ranks_e = torch.tensor([p[1] for p in pairs], dtype=torch.long)
        xe = Xd[rows_e]                                  # [m, 2560]

        g_bf = R.bf16_to_f32(gu[e].reshape(-1)).view(1280, 2560).to(dev).half()
        d_bf = R.bf16_to_f32(dn[e].reshape(-1)).view(2560, 640).to(dev).half()
        h = xe @ g_bf.T
        a = torch.nn.functional.silu(h[:, :640]) * h[:, 640:]
        E_bf16[rows_e, ranks_e] = (a @ d_bf.T).cpu()

        if not skip_pack:
            gt, ut, dt = decoder.decode_expert(layer, e, offs[e])
            ap = torch.nn.functional.silu(xe @ gt.T) * (xe @ ut.T)
            E_pack[rows_e, ranks_e] = (ap @ dt.T).cpu()

    w10_d = w10.to(dev).float()
    topv_d = topv.to(dev).float()
    ks = (8, 6, 4, 2)

    ref_sq = 0.0
    pk_err_sq = 0.0
    cos_sum = 0.0
    topk_err_sq = {k: 0.0 for k in ks}
    unnorm_err_sq = {k: 0.0 for k in ks}
    opt_err_sq = {k: 0.0 for k in ks}
    pk_k_err_sq = {k: 0.0 for k in ks}
    pk_unnorm_err_sq = {k: 0.0 for k in ks}
    w_mass = {k: float(w10[:, :k].sum(dim=-1).mean().item()) for k in ks}

    bs = 256
    for s in range(0, N, bs):
        e_end = min(N, s + bs)
        eb = E_bf16[s:e_end].to(dev).float()
        wb = w10_d[s:e_end]
        tv = topv_d[s:e_end]
        y_ref = (wb.unsqueeze(-1) * eb).sum(dim=1)
        ref_sq += float((y_ref ** 2).sum().item())

        if not skip_pack:
            ep = E_pack[s:e_end].to(dev).float()
            y_pk = (wb.unsqueeze(-1) * ep).sum(dim=1)
            pk_err_sq += float(((y_pk - y_ref) ** 2).sum().item())
            cos_sum += float(torch.nn.functional.cosine_similarity(y_pk, y_ref, dim=1).sum().item())

        for k in ks:
            wk = torch.softmax(tv[:, :k], dim=-1)
            eb_k = eb[:, :k, :]
            yk = (wk.unsqueeze(-1) * eb_k).sum(dim=1)
            topk_err_sq[k] += float(((yk - y_ref) ** 2).sum().item())

            # Unnormalized top-k (keep original top-10 softmax weights w10[:, :k] without renormalizing)
            yu = (wb[:, :k].unsqueeze(-1) * eb_k).sum(dim=1)
            unnorm_err_sq[k] += float(((yu - y_ref) ** 2).sum().item())

            G = torch.bmm(eb_k, eb_k.transpose(1, 2))
            rhs = torch.bmm(eb_k, y_ref.unsqueeze(-1))
            eye = torch.eye(k, device=dev).unsqueeze(0) * 1e-4
            c = torch.linalg.solve(G + eye, rhs)
            y_opt = (c * eb_k).sum(dim=1)
            opt_err_sq[k] += float(((y_opt - y_ref) ** 2).sum().item())

            if not skip_pack:
                ep_k = ep[:, :k, :]
                ypk_k = (wk.unsqueeze(-1) * ep_k).sum(dim=1)
                pk_k_err_sq[k] += float(((ypk_k - y_ref) ** 2).sum().item())
                ypk_u = (wb[:, :k].unsqueeze(-1) * ep_k).sum(dim=1)
                pk_unnorm_err_sq[k] += float(((ypk_u - y_ref) ** 2).sum().item())

    return dict(
        layer=layer,
        rows=N,
        used_experts=used_experts,
        k_mean_tr=round(k_mean_tr, 3),
        y_rms=round(float(np.sqrt(ref_sq / (N * P.H))), 5),
        D_pack=None if skip_pack else round(pk_err_sq / ref_sq, 5),
        cos_pack=None if skip_pack else round(cos_sum / N, 5),
        D_topk={str(k): round(topk_err_sq[k] / ref_sq, 5) for k in ks},
        D_unnorm={str(k): round(unnorm_err_sq[k] / ref_sq, 5) for k in ks},
        D_opt={str(k): round(opt_err_sq[k] / ref_sq, 5) for k in ks},
        D_pk_k=None if skip_pack else {str(k): round(pk_k_err_sq[k] / ref_sq, 5) for k in ks},
        D_pk_u=None if skip_pack else {str(k): round(pk_unnorm_err_sq[k] / ref_sq, 5) for k in ks},
        w_mass={str(k): round(w_mass[k], 4) for k in ks},
        sec=round(time.time() - t0, 1),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0,12,24")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--max-rows", type=int, default=1500)
    ap.add_argument("--dump", default=r".\data\xdump\x1.bin")
    ap.add_argument("--out", default="")
    ap.add_argument("--skip-pack", action="store_true")
    a = ap.parse_args()

    layers = list(range(48)) if a.all else [int(x) for x in a.layers.split(",")]
    W_all = S.router_weights()
    t_load = time.time()
    recs = S.read_dump(a.dump)
    by_layer = {l: [] for l in layers}
    for r in recs:
        if r[0] in by_layer:
            by_layer[r[0]].append(r[2])
    decoder = None if a.skip_pack else GpuPackDecoder("cuda")
    print(f"loaded dump in {time.time()-t_load:.1f}s; evaluating {len(layers)} layers (max_rows={a.max_rows})", flush=True)

    results = []
    if a.out and os.path.exists(a.out):
        try:
            results = json.load(open(a.out))
            done = {r["layer"] for r in results}
            print(f"resuming from {a.out}: {len(done)} layers already done", flush=True)
        except Exception:
            done = set()
    else:
        done = set()

    print("layer  rows  k_tr  D_pack   cos   | Un_k8   Un_k6   Un_k4   Un_k2  | Opt_k6  Opt_k4 | PkU_k6  PkU_k4 | sec", flush=True)
    for l in layers:
        if l in done:
            continue
        X_np = np.concatenate(by_layer[l], axis=0)[:a.max_rows]
        r = eval_layer(l, X_np, W_all[l], decoder, skip_pack=a.skip_pack)
        results.append(r)
        dp = f"{r['D_pack']:.4f}" if r["D_pack"] is not None else "   -  "
        cp = f"{r['cos_pack']:.3f}" if r["cos_pack"] is not None else "  -  "
        pk6 = f"{r['D_pk_u']['6']:.4f}" if r["D_pk_u"] else "   -  "
        pk4 = f"{r['D_pk_u']['4']:.4f}" if r["D_pk_u"] else "   -  "
        print(
            f"{l:5d} {r['rows']:5d} {r['k_mean_tr']:5.2f}  {dp}  {cp} | "
            f"{r['D_unnorm']['8']:.4f}  {r['D_unnorm']['6']:.4f}  {r['D_unnorm']['4']:.4f}  {r['D_unnorm']['2']:.4f} | "
            f"{r['D_opt']['6']:.4f}  {r['D_opt']['4']:.4f} | {pk6}  {pk4} | {r['sec']:4.1f}",
            flush=True,
        )
        if a.out:
            os.makedirs(os.path.dirname(a.out), exist_ok=True)
            results_sorted = sorted(results, key=lambda x: x["layer"])
            with open(a.out, "w", encoding="utf-8") as f:
                json.dump(results_sorted, f, indent=2)


if __name__ == "__main__":
    main()
