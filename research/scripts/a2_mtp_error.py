"""a2_mtp_error.py - Measure Q2_0 (S2) MTP routed-expert output error vs BF16 MTP (TODO A2).

Blob layout (engine_src/include/strata/kernels/cpu/expert.hpp):
  O_GU_CODES  = 0           (2 * 640 * 640 = 819,200 B; gate/up interleaved by row: 2*r=gate, 2*r+1=up)
  O_D_CODES   = 819,200     (2560 * 160    = 409,600 B)
  O_GU_SCALES = 1,228,800   (2 * 640 * 40 * 2 = 102,400 B, fp16)
  O_D_SCALES  = 1,331,200   (2560 * 10 * 2    = 51,200 B, fp16)
"""
import json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, r".\scripts")
import router_eval as R

ROOT = r"."
MTP = os.path.join(ROOT, "sync_strata_lab", "models", "sync-shared", "mtp-rt")
HDUMP = os.path.join(ROOT, "data", "hdump", "h2.bin")
H, FF, NE = 2560, 640, 512
EXPERT_BYTES = 1382400
O_D_CODES = 2 * FF * 640
O_GU_SCALES = O_D_CODES + H * 160
O_D_SCALES = O_GU_SCALES + 2 * FF * 40 * 2


def decode_s2_plane(codes_u8, scales_u8, rows, cols):
    nb = cols // 64
    c = np.ascontiguousarray(codes_u8).reshape(rows, nb, 16)
    q = np.empty((rows, nb, 64), dtype=np.float32)
    for t in range(4):
        q[:, :, t::4] = ((c >> (2 * t)) & 3).astype(np.float32) - 1.0
    sc = np.ascontiguousarray(scales_u8).view(np.float16).astype(np.float32).reshape(rows, nb, 1)
    return (q * sc).reshape(rows, cols)


def decode_s2_expert(blob, interleaved=True):
    gu = decode_s2_plane(blob[:O_D_CODES], blob[O_GU_SCALES:O_D_SCALES], 2 * FF, H)
    d = decode_s2_plane(blob[O_D_CODES:O_GU_SCALES], blob[O_D_SCALES:EXPERT_BYTES], H, FF)
    if interleaved:
        return gu[0::2], gu[1::2], d
    return gu[:FF], gu[FF:], d


@torch.no_grad()
def main():
    t0 = time.time()
    with open(os.path.join(MTP, "dense.bin"), "rb") as f:
        f.seek(40304640)
        w_u16 = np.frombuffer(f.read(2621440), dtype="<u2")
    W = (w_u16.astype(np.uint32) << 16).view(np.float32).reshape(NE, H)

    REC = 4 + 12 + 5120
    raw = np.fromfile(HDUMP, dtype=np.uint8, count=REC * 3000).reshape(-1, REC)
    X_np = raw[:1500, 16:].copy().view("<f2").reshape(1500, H).astype(np.float32)
    X = torch.from_numpy(X_np)
    N = X.shape[0]

    ix = json.load(open(os.path.join(R.MODEL, "model.safetensors.index.json")))["weight_map"]
    gu_bf = R.load_bf16(ix["mtp.layers.0.mlp.experts.gate_up_proj"], "mtp.layers.0.mlp.experts.gate_up_proj")
    dn_bf = R.load_bf16(ix["mtp.layers.0.mlp.experts.down_proj"], "mtp.layers.0.mlp.experts.down_proj")
    exp_mm = np.memmap(os.path.join(MTP, "experts.bin"), dtype=np.uint8, mode="r")

    # Auto-verify interleaved vs contiguous on expert 0
    g0_bf = R.bf16_to_f32(gu_bf[0].reshape(-1)).view(1280, H)[:FF].flatten()
    gi, _, _ = decode_s2_expert(exp_mm[:EXPERT_BYTES], interleaved=True)
    gc, _, _ = decode_s2_expert(exp_mm[:EXPERT_BYTES], interleaved=False)
    ci = torch.nn.functional.cosine_similarity(torch.from_numpy(gi.flatten()), g0_bf, dim=0).item()
    cc = torch.nn.functional.cosine_similarity(torch.from_numpy(gc.flatten()), g0_bf, dim=0).item()
    interleaved = ci >= cc
    print(f"Layout check expert 0: interleaved cos={ci:.4f}, contiguous cos={cc:.4f} -> using interleaved={interleaved}", flush=True)

    z = X @ torch.from_numpy(W).T
    topv, idx = torch.topk(z, 10, dim=-1, sorted=True)
    w10 = torch.softmax(topv, dim=-1)
    idx_np = idx.numpy()
    by_exp = [[] for _ in range(NE)]
    for r in range(N):
        for j in range(10):
            by_exp[idx_np[r, j]].append((r, j))

    dev = "cuda"
    Xd = X.to(dev).half()
    E_bf = torch.zeros(N, 10, H, dtype=torch.float16)
    E_q2 = torch.zeros(N, 10, H, dtype=torch.float16)

    cos_w = []
    for e in range(NE):
        pairs = by_exp[e]
        if not pairs:
            continue
        rows_e = torch.tensor([p[0] for p in pairs], dtype=torch.long)
        ranks_e = torch.tensor([p[1] for p in pairs], dtype=torch.long)
        xe = Xd[rows_e]

        g_b = R.bf16_to_f32(gu_bf[e].reshape(-1)).view(1280, H).to(dev).half()
        d_b = R.bf16_to_f32(dn_bf[e].reshape(-1)).view(H, FF).to(dev).half()
        hb = xe @ g_b.T
        ab = torch.nn.functional.silu(hb[:, :FF]) * hb[:, FF:]
        E_bf[rows_e, ranks_e] = (ab @ d_b.T).cpu()

        off = e * EXPERT_BYTES
        gq, uq, dq = decode_s2_expert(exp_mm[off : off + EXPERT_BYTES], interleaved=interleaved)
        gt = torch.from_numpy(gq).to(dev).half()
        ut = torch.from_numpy(uq).to(dev).half()
        dt = torch.from_numpy(dq).to(dev).half()
        aq = torch.nn.functional.silu(xe @ gt.T) * (xe @ ut.T)
        E_q2[rows_e, ranks_e] = (aq @ dt.T).cpu()

        if e % 32 == 0:
            c = torch.nn.functional.cosine_similarity(gt.float().flatten(), g_b[:FF].float().flatten(), dim=0).item()
            cos_w.append(c)

    w10_d = w10.to(dev).float()
    ref_sq, err_sq, cos_sum = 0.0, 0.0, 0.0
    for s in range(0, N, 256):
        e_end = min(N, s + 256)
        eb = E_bf[s:e_end].to(dev).float()
        eq = E_q2[s:e_end].to(dev).float()
        wb = w10_d[s:e_end]
        yb = (wb.unsqueeze(-1) * eb).sum(dim=1)
        yq = (wb.unsqueeze(-1) * eq).sum(dim=1)
        ref_sq += float((yb ** 2).sum().item())
        err_sq += float(((yq - yb) ** 2).sum().item())
        cos_sum += float(torch.nn.functional.cosine_similarity(yq, yb, dim=1).sum().item())

    D = err_sq / ref_sq
    print(f"MTP Q2_0 (S2) vs BF16 (N={N}, {time.time()-t0:.1f}s):")
    print(f"  weight cosine (gate, 16 experts): {np.mean(cos_w):.4f} (min={np.min(cos_w):.4f}, max={np.max(cos_w):.4f})")
    print(f"  routed output D = {D:.4f}, mean output cosine = {cos_sum/N:.4f}")


if __name__ == "__main__":
    main()
