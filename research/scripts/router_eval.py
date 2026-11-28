"""Output-space distortion of window-sticky routing, from the BF16 experts (research note 9-27).

  y_ref(x)  = sum_{e in top10(z)}      softmax(z_top10)_e   * E_e(x)          E_e(x) = down_e( silu(gate_e x) * up_e x )
  y_new(x)  = sum_{e in top10(z+bias)} softmax(z_new_top10) * E_e(x)         (z = x @ W^T, the router; bias = +delta for experts the
                                                                               window's earlier rows already picked)
  D = ||y_new - y_ref||^2 / ||y_ref||^2     (routed part only; the shared expert is added unchanged in the model)

Needs, for the layer: BF16 gate_up_proj [512,1280,2560] and down_proj [512,2560,640] (gate rows first, then up: "gate_up" is
the concatenation [gate; up] along dim 1), the router weight (taken from the Sync-XS pack, exact BF16), and the x dump.
Usage:  python scripts/router_eval.py LAYER [--dump data/xdump/x1.bin] [--max-rows 1500]
"""
import argparse, json, os, struct, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import sticky_router_sim as S

MODEL = r".\models_orig\Qwen3.8-Flash-Next"


def load_bf16(shard, name):
    """Memory-map one BF16 tensor of a safetensors shard -> (uint16 memmap, shape)."""
    path = os.path.join(MODEL, shard)
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    t = h[name]
    assert t["dtype"] == "BF16", t["dtype"]
    a, b = t["data_offsets"]
    mm = np.memmap(path, dtype="<u2", mode="r", offset=8 + n + a, shape=(int(np.prod(t["shape"])),))
    return mm.reshape(t["shape"])


def bf16_to_f32(u16):
    return (torch.from_numpy(np.ascontiguousarray(u16).astype(np.int32)) << 16).view(torch.float32)


def layer_tensors(layer):
    ix = json.load(open(os.path.join(MODEL, "model.safetensors.index.json")))["weight_map"]
    pre = f"model.language_model.layers.{layer}.mlp.experts."
    gu = load_bf16(ix[pre + "gate_up_proj"], pre + "gate_up_proj")
    dn = load_bf16(ix[pre + "down_proj"], pre + "down_proj")
    return gu, dn


@torch.no_grad()
def all_expert_outputs(X, gu, dn, dev="cuda", chunk=32):
    """E[e, n, :] for every expert e and row n (fp16 on the CPU)."""
    N = X.shape[0]
    E = torch.empty(gu.shape[0], N, 2560, dtype=torch.float16)
    Xd = X.to(dev).half()
    for e0 in range(0, gu.shape[0], chunk):
        g = bf16_to_f32(gu[e0:e0 + chunk].reshape(-1)).view(-1, 1280, 2560).to(dev).half()
        d = bf16_to_f32(dn[e0:e0 + chunk].reshape(-1)).view(-1, 2560, 640).to(dev).half()
        h = torch.einsum("nh,efh->enf", Xd, g)                       # [e, N, 1280]
        a = torch.nn.functional.silu(h[..., :640]) * h[..., 640:]
        E[e0:e0 + chunk] = torch.einsum("enf,ehf->enh", a, d).cpu()
    return E


def route(z, bias=None, k=10):
    zz = z if bias is None else z + bias
    idx = torch.topk(zz, k, dim=-1).indices
    w = torch.softmax(torch.gather(z, -1, idx), -1)               # weights from the ORIGINAL logits of the chosen set
    return idx, w


def combine(E, idx, w, rows):
    # E: [512, N, 2560]; idx,w: [N, k]
    out = torch.zeros(len(rows), 2560)
    for j in range(idx.shape[1]):
        out += w[:, j:j + 1].float() * E[idx[:, j], rows].float()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("layer", type=int)
    ap.add_argument("--dump", default=r".\data\xdump\x1.bin")
    ap.add_argument("--max-rows", type=int, default=1500)
    ap.add_argument("--anchor", action="store_true", help="bias toward row 0 of the window only (parallel-friendly)")
    a = ap.parse_args()
    W = torch.from_numpy(S.router_weights()[a.layer])
    recs = [r for r in S.read_dump(a.dump) if r[0] == a.layer and len(r[1]) >= 2]
    X = torch.from_numpy(np.concatenate([r[2] for r in recs]))[: a.max_rows]
    lens = [len(r[1]) for r in recs]
    N = X.shape[0]
    starts = np.cumsum([0] + lens)[:-1]
    print(f"layer {a.layer}: {len(recs)} windows, {N} rows")
    gu, dn = layer_tensors(a.layer)
    E = all_expert_outputs(X, gu, dn)
    z = X @ W.T
    i0, w0 = route(z)
    rows = torch.arange(N)
    y0 = combine(E, i0, w0, rows)
    print("delta   |U|/win   swaps/row   gateTV/row   D=||dy||^2/||y||^2")
    for delta in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        seen_total = 0; tv = 0; sw = 0; Ysum = 0
        idx_all = torch.empty_like(i0); w_all = torch.empty_like(w0)
        U = 0; nw = 0
        for s, n in zip(starts, lens):
            seen = torch.zeros(512)
            used = set()
            for t in range(n):
                r = s + t
                if r >= N: break
                i1, ww = route(z[r:r + 1], bias=delta * seen)
                idx_all[r] = i1[0]; w_all[r] = ww[0]
                if not (a.anchor and t > 0): seen[i1[0]] = 1.0
                used |= set(i1[0].tolist())
                sw += 10 - len(set(i0[r].tolist()) & set(i1[0].tolist()))
                g0 = torch.zeros(512); g0[i0[r]] = w0[r]; g1 = torch.zeros(512); g1[i1[0]] = ww[0]
                tv += 0.5 * (g0 - g1).abs().sum().item()
            U += len(used); nw += 1
        y1 = combine(E, idx_all, w_all, rows)
        D = ((y1 - y0) ** 2).sum() / (y0 ** 2).sum()
        print(f"{delta:4.1f}   {U/nw:7.1f}   {sw/N:8.2f}   {tv/N:9.3f}   {D.item():.4f}")
