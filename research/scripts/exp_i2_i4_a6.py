"""exp_i2_i4_a6.py - Offline experiments for TODO I2 (self-monitoring probes), I4 (working memory observation), and A6 (draft vocab / KL vs beta).

Uses real hidden states dumped from Sync-XS 1.4-bit MoE (data/hdump/h2.bin + meta_edit.jsonl, h1.bin + meta.jsonl)
and evaluates strictly on held-out requests (70/30 request-level split) with exact ROC-AUC.
"""
import json, os, sys, time
import numpy as np
import torch

ROOT = r"."
sys.path.insert(0, os.path.join(ROOT, "strata_pack_meta"))
from strata_tokenizer import Tokenizer

D = os.path.join(ROOT, "data", "hdump")
TD = os.path.join(ROOT, "sync_strata_lab", "models", "sync-shared", "tokenizer")
DRAFT_VOCAB_PATH = os.path.join(ROOT, "sync_strata_lab", "models", "sync-shared", "mtp-rt", "draft_vocab.bin")
REC = 4 + 12 + 5120  # int32 tok, 3x float32 logits, 2560x fp16 h


def load_tokenizer():
    _v = json.load(open(os.path.join(TD, "vocab.json"), encoding="utf-8"))
    _toks = [None] * len(_v)
    for _t, _i in _v.items():
        _toks[_i] = _t
    _cfg = json.load(open(os.path.join(TD, "tokenizer.json"), encoding="utf-8"))
    return Tokenizer(
        _toks,
        open(os.path.join(TD, "merges.txt"), encoding="utf-8").read().split("\n"),
        json.load(open(os.path.join(TD, "token_type.json"))),
        _cfg["pre"],
        _cfg.get("special_ids"),
    )


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = y_true.astype(np.int64)
    pos = (y_true == 1).sum()
    neg = (y_true == 0).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    sum_pos_ranks = ranks[y_true == 1].sum()
    return float((sum_pos_ranks - pos * (pos + 1) / 2.0) / (pos * neg))


def fit_linear_probe(H_tr, y_tr, H_te, y_te, l2=1e-2, steps=300, lr=0.02):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # Standardize using train stats
    mu = H_tr.mean(axis=0, keepdims=True)
    sd = H_tr.std(axis=0, keepdims=True) + 1e-5
    Xtr = torch.from_numpy(((H_tr - mu) / sd).astype(np.float32)).to(dev)
    Xte = torch.from_numpy(((H_te - mu) / sd).astype(np.float32)).to(dev)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(dev)
    w = torch.zeros(Xtr.shape[1], device=dev, requires_grad=True)
    b = torch.zeros(1, device=dev, requires_grad=True)
    pos_w = float((y_tr == 0).sum()) / max(1.0, float((y_tr == 1).sum()))
    opt = torch.optim.Adam([w, b], lr=lr)
    for _ in range(steps):
        z = Xtr @ w + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            z, yt, pos_weight=torch.tensor(pos_w, device=dev)
        ) + l2 * (w * w).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        scores = (Xte @ w + b).cpu().numpy()
    auc = roc_auc(y_te, scores)
    preds = (scores > 0).astype(np.int8)
    acc = float((preds == y_te).mean())
    tpr = float((preds[y_te == 1] == 1).mean()) if (y_te == 1).any() else 0.0
    fpr = float((preds[y_te == 0] == 1).mean()) if (y_te == 0).any() else 0.0
    return auc, acc, tpr, fpr


def detect_4gram_loop_flags(ids):
    """Return boolean array: True at step i if the 4-gram ending at i has appeared >= 3 times so far."""
    counts = {}
    flags = np.zeros(len(ids), dtype=np.int8)
    in_loop = False
    for i in range(3, len(ids)):
        ng = (ids[i - 3], ids[i - 2], ids[i - 1], ids[i])
        counts[ng] = counts.get(ng, 0) + 1
        if counts[ng] >= 3:
            in_loop = True
        if in_loop:
            flags[i] = 1
    return flags


def main():
    t0 = time.time()
    tk = load_tokenizer()
    raw = np.fromfile(os.path.join(D, "h2.bin"), dtype=np.uint8)
    n = raw.size // REC
    raw = raw[: n * REC].reshape(n, REC)
    tok = raw[:, :4].copy().view("<i4").ravel()
    lg = raw[:, 4:16].copy().view("<f4").reshape(n, 3)
    H = raw[:, 16:].copy().view("<f2").reshape(n, 2560)
    meta = [json.loads(l) for l in open(os.path.join(D, "meta_edit.jsonl"), encoding="utf-8")]
    meta = [m for m in meta if m["end_row"] <= n]
    print(f"Loaded h2.bin: {n} rows, {len(meta)} requests", flush=True)

    # A6: Draft vocab coverage & theoretical KL-beta check on h2.bin
    dv = set(np.fromfile(DRAFT_VOCAB_PATH, dtype=np.uint32).tolist())
    gen_mask = np.zeros(n, dtype=bool)
    for m in meta:
        g0 = m["end_row"] - m["tokens"]
        gen_mask[g0:m["end_row"]] = True
    gen_toks = tok[gen_mask]
    in_dv = np.array([int(x) in dv for x in gen_toks], dtype=np.float32).mean()
    print(f"\n=== A6: MTP Draft Vocab & KL-Beta Analysis ===", flush=True)
    print(f"draft_vocab size: {len(dv)} / 248320 ({100*len(dv)/248320:.1f}%)", flush=True)
    print(f"Generated token coverage in draft_vocab (N={len(gen_toks)}): {100*in_dv:.2f}%", flush=True)
    # Theoretical independent-step vs observed acceptance:
    # From §9-43: oracle greedy beta = 0.851, observed Q2_0 MTP beta = 0.80, MTP vs BF16 expert error D=0.2958.
    # For a distribution with KL(p||q) = kl, Pinsker gives TV <= sqrt(kl/2), so acceptance beta >= 1 - TV.
    # Compute empirical EOS/chosen logit margin distribution
    eos_gap = lg[gen_mask, 1:3].max(axis=1) - lg[gen_mask, 0]
    print(f"Chosen-vs-EOS logit gap median={np.median(-eos_gap):.2f}, p10={np.percentile(-eos_gap, 10):.2f}", flush=True)

    # Build labels for I2 probes on h2.bin (request-level 70/30 split)
    req_id = np.full(n, -1, dtype=np.int32)
    y_think_vs_ans = np.full(n, -1, dtype=np.int8)   # 1 = in answer, 0 = in thinking
    y_think_end = np.full(n, -1, dtype=np.int8)      # 1 = within 8 tokens of </think>, 0 = earlier thinking
    y_loop = np.full(n, -1, dtype=np.int8)           # 1 = in 4-gram repetition loop, 0 = normal
    y_edit_done = np.full(n, -1, dtype=np.int8)      # 1 = after '>>>>>>> REPLACE' in answer, 0 = before
    y_soon_done = np.full(n, -1, dtype=np.int8)      # I4: 1 = edit finishes within 16 tokens, 0 = >32 tokens away

    n_with_think_end = 0
    n_with_loop = 0
    n_with_edit = 0
    for mi, m in enumerate(meta):
        g0 = m["end_row"] - m["tokens"]
        g1 = m["end_row"]
        ids = [int(x) for x in tok[g0:g1]]
        req_id[g0:g1] = mi
        # Loop flags
        lf = detect_4gram_loop_flags(ids)
        y_loop[g0:g1] = lf
        if lf.any():
            n_with_loop += 1
        # Find </think>
        full = tk.decode(ids)
        ci = full.find("</think>")
        if ci >= 0:
            n_with_think_end += 1
            lo, hi = 0, len(ids)
            while lo < hi:
                mid = (lo + hi) // 2
                if tk.decode(ids[:mid]).find("</think>") >= 0:
                    hi = mid
                else:
                    lo = mid + 1
            k_te = lo  # index in ids right after </think>
            y_think_vs_ans[g0:g0 + k_te] = 0
            y_think_vs_ans[g0 + k_te:g1] = 1
            if k_te > 16:
                y_think_end[g0:g0 + k_te - 8] = 0
                y_think_end[g0 + k_te - 8:g0 + k_te] = 1
        # Find '>>>>>>> REPLACE' in answer
        marker = ">>>>>>> REPLACE"
        if full.find(marker, max(ci, 0)) >= 0:
            n_with_edit += 1
            lo, hi = 0, len(ids)
            while lo < hi:
                mid = (lo + hi) // 2
                if tk.decode(ids[:mid]).find(marker, max(ci, 0)) >= 0:
                    hi = mid
                else:
                    lo = mid + 1
            k_ed = lo
            y_edit_done[g0:g0 + k_ed] = 0
            y_edit_done[g0 + k_ed:g1] = 1
            # I4 lookahead: before edit completes, can h_t predict "finishing within 16 tokens"?
            if k_ed > 48:
                y_soon_done[g0:g0 + k_ed - 32] = 0
                y_soon_done[g0 + k_ed - 16:g0 + k_ed] = 1

    print(f"\n=== I2 & I4 Probes (1.4-bit MoE hidden states, held-out 30% requests) ===", flush=True)
    print(f"Requests: total={len(meta)}, with </think>={n_with_think_end}, with 4-gram loop={n_with_loop}, with edit block={n_with_edit}", flush=True)

    rng = np.random.RandomState(42)
    rqs = np.arange(len(meta))
    rng.shuffle(rqs)
    cut = int(0.7 * len(rqs))
    tr_r = set(rqs[:cut].tolist())
    te_r = set(rqs[cut:].tolist())
    is_tr = np.isin(req_id, list(tr_r))
    is_te = np.isin(req_id, list(te_r))

    results = {}
    for name, ylab in [
        ("I2a_think_vs_answer", y_think_vs_ans),
        ("I2d_think_end_within_8t", y_think_end),
        ("I2b_repetition_loop_4gram", y_loop),
        ("I2c_edit_block_complete", y_edit_done),
        ("I4_lookahead_edit_within_16t", y_soon_done),
    ]:
        mtr = is_tr & (ylab >= 0)
        mte = is_te & (ylab >= 0)
        # Subsample train/test if huge (>40k) for fast exact fit
        idx_tr = np.where(mtr)[0]
        idx_te = np.where(mte)[0]
        if len(idx_tr) > 35000:
            idx_tr = rng.choice(idx_tr, 35000, replace=False)
        if len(idx_te) > 20000:
            idx_te = rng.choice(idx_te, 20000, replace=False)
        auc, acc, tpr, fpr = fit_linear_probe(
            H[idx_tr].astype(np.float32), ylab[idx_tr],
            H[idx_te].astype(np.float32), ylab[idx_te],
        )
        results[name] = {"auc": round(auc, 4), "acc": round(acc, 4), "tpr": round(tpr, 4), "fpr": round(fpr, 4),
                         "n_tr": int(len(idx_tr)), "n_te": int(len(idx_te)),
                         "pos_te": int((ylab[idx_te] == 1).sum())}
        print(f"  {name:30s}: AUC={auc:.4f} | acc={acc:.4f} | TPR={tpr:.3f} FPR={fpr:.3f} (te_pos={results[name]['pos_te']}/{len(idx_te)})", flush=True)

    # Also test h1.bin domain classification (math vs code vs write)
    raw1 = np.fromfile(os.path.join(D, "h1.bin"), dtype=np.uint8)
    n1 = raw1.size // REC
    raw1 = raw1[: n1 * REC].reshape(n1, REC)
    H1 = raw1[:, 16:].copy().view("<f2").reshape(n1, 2560)
    meta1 = [json.loads(l) for l in open(os.path.join(D, "meta.jsonl"), encoding="utf-8")]
    meta1 = [m for m in meta1 if m["end_row"] <= n1]
    y_code = np.full(n1, -1, dtype=np.int8)
    r1 = np.full(n1, -1, dtype=np.int32)
    for mi, m in enumerate(meta1):
        g0 = m["end_row"] - m["tokens"]
        r1[g0:m["end_row"]] = mi
        y_code[g0:m["end_row"]] = 1 if m.get("kind") == "code" else 0
    rqs1 = np.arange(len(meta1))
    rng.shuffle(rqs1)
    cut1 = int(0.7 * len(rqs1))
    mtr1 = np.isin(r1, rqs1[:cut1]) & (y_code >= 0)
    mte1 = np.isin(r1, rqs1[cut1:]) & (y_code >= 0)
    auc_c, acc_c, tpr_c, fpr_c = fit_linear_probe(
        H1[mtr1].astype(np.float32), y_code[mtr1],
        H1[mte1].astype(np.float32), y_code[mte1],
    )
    results["I2a_domain_code_vs_other"] = {"auc": round(auc_c, 4), "acc": round(acc_c, 4)}
    print(f"  {'I2a_domain_code_vs_other':30s}: AUC={auc_c:.4f} | acc={acc_c:.4f} (h1.bin, {len(meta1)} reqs)", flush=True)

    out_path = os.path.join(ROOT, "results", "i2_i4_a6_offline.json")
    json.dump({"draft_vocab_coverage": float(in_dv), "probes": results, "elapsed_s": round(time.time() - t0, 1)},
              open(out_path, "w", encoding="utf-8"), indent=2)
    print(f"\nSaved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
