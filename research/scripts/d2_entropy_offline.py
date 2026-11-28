"""d2_entropy_offline.py - Exact full-vocab entropy of thinking vs answer tokens (TODO D2 step 1).

Uses real hidden states dumped during thinking-ON T=0.6 edit tasks (data/hdump/h2.bin + meta_edit.jsonl)
and the exact Q4_K output head from sync-xs-sb/dense_nq.bin (248,320 x 2,560), plus compares Q4_K head vs BF16 lm_head.
"""
import json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, r".\strata_pack_meta")
sys.path.insert(0, r".\scripts")
from strata_quants import _q4_k
from strata_tokenizer import Tokenizer
import router_eval as R

ROOT = r"."
D = os.path.join(ROOT, "data", "hdump")
TD = os.path.join(ROOT, "sync_strata_lab", "models", "sync-shared", "tokenizer")
HEAD_PATH = os.path.join(ROOT, "sync_strata_lab", "models", "sync-xs-sb", "dense_nq.bin")
V = 248320
H_DIM = 2560
ROW_BYTES = 1440  # 10 Q4_K superblocks x 144 bytes


def load_rows_split(n_think=3000, n_ans=1500):
    _v = json.load(open(os.path.join(TD, "vocab.json"), encoding="utf-8"))
    _toks = [None] * len(_v)
    for _t, _i in _v.items():
        _toks[_i] = _t
    _cfg = json.load(open(os.path.join(TD, "tokenizer.json"), encoding="utf-8"))
    tk = Tokenizer(
        _toks,
        open(os.path.join(TD, "merges.txt"), encoding="utf-8").read().split("\n"),
        json.load(open(os.path.join(TD, "token_type.json"))),
        _cfg["pre"],
        _cfg.get("special_ids"),
    )
    REC = 4 + 12 + 5120
    raw = np.fromfile(os.path.join(D, "h2.bin"), dtype=np.uint8)
    n = raw.size // REC
    raw = raw[: n * REC].reshape(n, REC)
    tok = raw[:, :4].copy().view("<i4").ravel()
    H = raw[:, 16:].copy().view("<f2").reshape(n, H_DIM)
    meta = [json.loads(l) for l in open(os.path.join(D, "meta_edit.jsonl"), encoding="utf-8")]
    meta = [m for m in meta if m["end_row"] <= n]

    think_idx, ans_idx = [], []
    for m in meta:
        g0 = m["end_row"] - m["tokens"]
        ids = [int(x) for x in tok[g0:m["end_row"]]]
        full = tk.decode(ids)
        ci = full.find("</think>")
        if ci < 0:
            think_idx.extend(range(g0, m["end_row"]))
            continue
        lo, hi = 0, len(ids)
        while lo < hi:
            mid = (lo + hi) // 2
            if tk.decode(ids[:mid]).find("</think>") >= 0:
                hi = mid
            else:
                lo = mid + 1
        split = g0 + lo
        think_idx.extend(range(g0, min(split, m["end_row"])))
        ans_idx.extend(range(min(split, m["end_row"]), m["end_row"]))

    rng = np.random.default_rng(0)
    ti = rng.choice(think_idx, size=min(n_think, len(think_idx)), replace=False)
    ai = rng.choice(ans_idx, size=min(n_ans, len(ans_idx)), replace=False)
    print(f"Total rows in h2.bin: think={len(think_idx)}, ans={len(ans_idx)}; sampled {len(ti)} think + {len(ai)} ans", flush=True)
    return H[ti].astype(np.float32), H[ai].astype(np.float32), tok[ti], tok[ai]


@torch.no_grad()
def compute_stats_streamed(X_np, head_mm, dev="cuda", v_chunk=8192):
    """Exact full-vocab softmax entropy, top1 prob, and argmax using streamed log-sum-exp over V=248,320."""
    X = torch.from_numpy(X_np).to(dev).half()  # [N, 2560]
    N = X.shape[0]
    # Pass 1: find max logit per row and argmax
    max_val = torch.full((N,), -1e9, device=dev, dtype=torch.float32)
    argmax_id = torch.zeros((N,), device=dev, dtype=torch.long)

    # Cache decoded weight chunks? 248320*2560*2 = 1.27 GB fits in CPU RAM, decode once!
    t0 = time.time()
    W_cpu = torch.empty((V, H_DIM), dtype=torch.float16)
    for v0 in range(0, V, v_chunk):
        v1 = min(V, v0 + v_chunk)
        buf = np.ascontiguousarray(head_mm[v0 * ROW_BYTES : v1 * ROW_BYTES]).reshape(-1, 144)
        w = _q4_k(buf).reshape(v1 - v0, H_DIM)
        W_cpu[v0:v1] = torch.from_numpy(w).half()
    print(f"Decoded Q4_K output head ({V}x{H_DIM}) in {time.time()-t0:.1f}s", flush=True)

    # Compute logits in batches of N_bs x v_chunk
    H_nats = torch.zeros(N, device=dev, dtype=torch.float32)
    top1_p = torch.zeros(N, device=dev, dtype=torch.float32)
    top5_p = torch.zeros(N, device=dev, dtype=torch.float32)

    n_bs = 512
    for s in range(0, N, n_bs):
        e = min(N, s + n_bs)
        xb = X[s:e]  # [B, 2560]
        B = e - s
        logits = torch.empty((B, V), device=dev, dtype=torch.float16)
        for v0 in range(0, V, v_chunk):
            v1 = min(V, v0 + v_chunk)
            wc = W_cpu[v0:v1].to(dev, non_blocking=True)
            logits[:, v0:v1] = xb @ wc.T
        lf = logits.float()
        probs = torch.softmax(lf, dim=-1)
        # Entropy: -sum p log p
        logp = torch.log_softmax(lf, dim=-1)
        H_nats[s:e] = -(probs * logp).sum(dim=-1)
        tp5, ti5 = torch.topk(probs, 5, dim=-1)
        top1_p[s:e] = tp5[:, 0]
        top5_p[s:e] = tp5.sum(dim=-1)
        argmax_id[s:e] = ti5[:, 0]
        del logits, lf, probs, logp

    return H_nats.cpu().numpy(), top1_p.cpu().numpy(), top5_p.cpu().numpy(), argmax_id.cpu().numpy(), W_cpu


@torch.no_grad()
def compare_q4k_vs_bf16_head(X_np, W_q4k_cpu, dev="cuda", v_chunk=8192):
    ix = json.load(open(os.path.join(R.MODEL, "model.safetensors.index.json")))["weight_map"]
    head_bf = R.load_bf16(ix["lm_head.weight"], "lm_head.weight")  # [248320, 2560]
    X = torch.from_numpy(X_np[:500]).to(dev).half()
    N = X.shape[0]
    l_q4 = torch.empty((N, V), device=dev, dtype=torch.float16)
    l_bf = torch.empty((N, V), device=dev, dtype=torch.float16)
    for v0 in range(0, V, v_chunk):
        v1 = min(V, v0 + v_chunk)
        l_q4[:, v0:v1] = X @ W_q4k_cpu[v0:v1].to(dev).T
        wb = R.bf16_to_f32(head_bf[v0:v1].reshape(-1)).view(v1 - v0, H_DIM).to(dev).half()
        l_bf[:, v0:v1] = X @ wb.T
    p_bf = torch.softmax(l_bf.float(), dim=-1)
    lp_bf = torch.log_softmax(l_bf.float(), dim=-1)
    lp_q4 = torch.log_softmax(l_q4.float(), dim=-1)
    kl = (p_bf * (lp_bf - lp_q4)).sum(dim=-1).mean().item()
    agree = (l_bf.argmax(dim=-1) == l_q4.argmax(dim=-1)).float().mean().item()
    print(f"Output head Q4_K vs BF16 (N={N}): top-1 agreement={100*agree:.2f}%, mean KL(BF16||Q4_K)={kl:.4f} nats", flush=True)


def report(name, H_nats, top1, top5):
    H_bits = H_nats / np.log(2.0)
    print(
        f"{name:10s} (N={len(H_nats):4d}): "
        f"mean H={H_bits.mean():.3f} bits ({H_nats.mean():.3f} nats), median H={np.median(H_bits):.3f} bits | "
        f"mean top1={top1.mean():.3f} | "
        f"top1>=0.99: {100*(top1>=0.99).mean():4.1f}%  >=0.95: {100*(top1>=0.95).mean():4.1f}%  "
        f">=0.90: {100*(top1>=0.90).mean():4.1f}%  <0.50: {100*(top1<0.50).mean():4.1f}% | "
        f"top5_mass={top5.mean():.3f}",
        flush=True,
    )


def main():
    X_th, X_an, _, _ = load_rows_split(3000, 1500)
    head_mm = np.memmap(HEAD_PATH, dtype=np.uint8, mode="r")
    X_all = np.concatenate([X_th, X_an], axis=0)
    H_nats, top1, top5, _, W_cpu = compute_stats_streamed(X_all, head_mm)
    nt = len(X_th)
    report("THINKING", H_nats[:nt], top1[:nt], top5[:nt])
    report("ANSWER", H_nats[nt:], top1[nt:], top5[nt:])
    report("ALL", H_nats, top1, top5)
    compare_q4k_vs_bf16_head(X_th, W_cpu)


if __name__ == "__main__":
    main()
