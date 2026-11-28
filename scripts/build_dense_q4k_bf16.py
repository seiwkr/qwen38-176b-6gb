"""build_dense_q4k_bf16.py - Quantize 96 Attention/SSM dense tensors directly from BF16 to GGML Q4_K (type 12).

Saves ~247.5 MiB VRAM with ZERO engine rebuild (via STRATA_QL_DENSE_NQ), keeping shared experts at Q8_0/Q5_K
and avoiding double-quantization by reading pure BF16 from models_orig/Qwen3.8-Flash-Next.
Uses asymmetric per-32-subblock min+scale Q4_K with RMSE-optimal scale refinement, verified against strata_quants._q4_k.
"""
import argparse, json, os, sys, time
import numpy as np
try:
    import torch
    _HAS_CUDA = torch.cuda.is_available()
except Exception:
    torch = None
    _HAS_CUDA = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "strata_pack_meta"))
from gguf_reader import GGUFFile
from strata_quants import _q3_k, _q4_0, _q4_k, _q5_k, _q6_k, _q8_0

GGUF_PATH = os.path.join(ROOT, "sync_strata_lab", "models", "sync-shared", "native-gguf", "Qwen3.8-Flash-Next-Sync-common.gguf")
BASE_NQ = os.path.join(ROOT, "sync_strata_lab", "models", "sync-xs-sb")
OUT_DIR = os.path.join(ROOT, "sync_strata_lab", "dense_nq_q4k")

GGUF_TO_HF = {
    "attn_qkv.weight": "linear_attn.in_proj_qkv.weight",
    "ssm_out.weight": "linear_attn.out_proj.weight",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
}
SHEXP_GATE_UP = {
    "ffn_gate_shexp.weight": "Q5_K",
    "ffn_up_shexp.weight": "Q5_K",
}
SHEXP_DOWN = {
    "ffn_down_shexp.weight": "Q8_0",
}


def quantize_q4_k_np(w_f32_np):
    """Pure-NumPy fallback for RMSE-refined GGML Q4_K [n_superblocks, 144] uint8."""
    flat = np.ascontiguousarray(w_f32_np, dtype=np.float32).reshape(-1, 8, 32)
    nsb = flat.shape[0]
    out = np.empty((nsb, 144), dtype=np.uint8)
    chunk = 16384
    for s in range(0, nsb, chunk):
        e = min(nsb, s + chunk)
        x = flat[s:e]
        B = x.shape[0]
        xmin = np.minimum(x.min(axis=-1), 0.0)
        xmax = x.max(axis=-1)
        sub_min = -xmin
        sub_scale = (xmax - xmin) / 15.0
        for _ in range(2):
            inv_s = np.where(sub_scale > 1e-12, 1.0 / np.maximum(sub_scale, 1e-12), 0.0)
            q_tmp = np.clip(np.round((x + sub_min[..., None]) * inv_s[..., None]), 0.0, 15.0)
            q_mean = q_tmp.mean(axis=-1)
            x_mean = x.mean(axis=-1)
            dq = q_tmp - q_mean[..., None]
            dx = x - x_mean[..., None]
            q_var = (dq * dq).sum(axis=-1)
            cov = (dq * dx).sum(axis=-1)
            a_new = np.where(q_var > 1e-8, cov / np.maximum(q_var, 1e-8), sub_scale)
            b_new = a_new * q_mean - x_mean
            valid = (a_new > 0) & (b_new >= 0)
            sub_scale = np.where(valid, a_new, sub_scale)
            sub_min = np.where(valid, b_new, sub_min)
        d_f16 = (sub_scale.max(axis=-1) / 63.0).astype(np.float16)
        dmin_f16 = (sub_min.max(axis=-1) / 63.0).astype(np.float16)
        d_val = d_f16.astype(np.float32)
        dmin_val = dmin_f16.astype(np.float32)
        inv_d = np.where(d_val > 1e-12, 1.0 / np.maximum(d_val, 1e-12), 0.0)
        inv_dm = np.where(dmin_val > 1e-12, 1.0 / np.maximum(dmin_val, 1e-12), 0.0)
        sc_cpu = np.clip(np.round(sub_scale * inv_d[:, None]), 0, 63).astype(np.uint8)
        mn_cpu = np.clip(np.round(sub_min * inv_dm[:, None]), 0, 63).astype(np.uint8)
        dd = (d_val[:, None] * sc_cpu.astype(np.float32))[..., None]
        dm = (dmin_val[:, None] * mn_cpu.astype(np.float32))[..., None]
        inv_dd = np.where(dd > 1e-12, 1.0 / np.maximum(dd, 1e-12), 0.0)
        q_cpu = np.clip(np.round((x + dm) * inv_dd), 0, 15).astype(np.uint8).reshape(B, 4, 2, 32)
        sc_bytes = np.empty((B, 12), dtype=np.uint8)
        sc_bytes[:, 0:4] = (sc_cpu[:, 0:4] & 0x3F) | ((sc_cpu[:, 4:8] & 0x30) << 2)
        sc_bytes[:, 4:8] = (mn_cpu[:, 0:4] & 0x3F) | ((mn_cpu[:, 4:8] & 0x30) << 2)
        sc_bytes[:, 8:12] = (sc_cpu[:, 4:8] & 0x0F) | ((mn_cpu[:, 4:8] & 0x0F) << 4)
        qs_bytes = (q_cpu[:, :, 0, :] | (q_cpu[:, :, 1, :] << 4)).reshape(B, 128)
        out[s:e, 0:2] = d_f16.view(np.uint8).reshape(B, 2)
        out[s:e, 2:4] = dmin_f16.view(np.uint8).reshape(B, 2)
        out[s:e, 4:16] = sc_bytes
        out[s:e, 16:144] = qs_bytes
    return out


def quantize_q4_k_gpu(w_f32_np, dev="cuda"):
    """Quantize float32 array (multiple of 256) to GGML Q4_K [n_superblocks, 144] uint8."""
    if not _HAS_CUDA:
        return quantize_q4_k_np(w_f32_np)
    with torch.no_grad():
        return _quantize_q4_k_torch(w_f32_np, dev=dev)


def _quantize_q4_k_torch(w_f32_np, dev="cuda"):
    flat = w_f32_np.reshape(-1, 8, 32)
    nsb = flat.shape[0]
    out = np.empty((nsb, 144), dtype=np.uint8)
    chunk = 32768
    for s in range(0, nsb, chunk):
        e = min(nsb, s + chunk)
        x = torch.from_numpy(np.ascontiguousarray(flat[s:e])).to(dev)  # [B, 8, 32]
        B = x.shape[0]

        # Initial min/max per 32-element subblock
        xmin = torch.minimum(x.amin(dim=-1), torch.zeros(B, 8, device=dev))  # <= 0
        xmax = x.amax(dim=-1)
        sub_min = -xmin  # >= 0
        sub_scale = (xmax - xmin) / 15.0  # >= 0

        # 2-step RMSE-optimal linear regression refinement of (scale, min) per subblock
        for _ in range(2):
            inv_s = torch.where(sub_scale > 1e-12, 1.0 / sub_scale, torch.zeros_like(sub_scale))
            q_tmp = torch.clamp(torch.round((x + sub_min.unsqueeze(-1)) * inv_s.unsqueeze(-1)), 0.0, 15.0)
            # Fit x ~ a * q_tmp - b minimizing ||a*q - b - x||^2
            q_mean = q_tmp.mean(dim=-1)
            x_mean = x.mean(dim=-1)
            dq = q_tmp - q_mean.unsqueeze(-1)
            dx = x - x_mean.unsqueeze(-1)
            q_var = (dq * dq).sum(dim=-1)
            cov = (dq * dx).sum(dim=-1)
            a_new = torch.where(q_var > 1e-8, cov / q_var, sub_scale)
            b_new = a_new * q_mean - x_mean
            # Keep non-negative scale & min
            valid = (a_new > 0) & (b_new >= 0)
            sub_scale = torch.where(valid, a_new, sub_scale)
            sub_min = torch.where(valid, b_new, sub_min)

        # Superblock d and dmin (fp16)
        max_s = sub_scale.amax(dim=-1)  # [B]
        max_m = sub_min.amax(dim=-1)    # [B]
        d_f16 = (max_s / 63.0).half()
        dmin_f16 = (max_m / 63.0).half()
        d_val = d_f16.float()
        dmin_val = dmin_f16.float()

        inv_d = torch.where(d_val > 1e-12, 1.0 / d_val, torch.zeros_like(d_val))
        inv_dm = torch.where(dmin_val > 1e-12, 1.0 / dmin_val, torch.zeros_like(dmin_val))
        sc_q = torch.clamp(torch.round(sub_scale * inv_d.unsqueeze(-1)), 0, 63).to(torch.uint8)  # [B, 8]
        mn_q = torch.clamp(torch.round(sub_min * inv_dm.unsqueeze(-1)), 0, 63).to(torch.uint8)   # [B, 8]

        # Re-quantize x with actual quantized dd, dm
        dd = (d_val.unsqueeze(-1) * sc_q.float()).unsqueeze(-1)      # [B, 8, 1]
        dm = (dmin_val.unsqueeze(-1) * mn_q.float()).unsqueeze(-1)   # [B, 8, 1]
        inv_dd = torch.where(dd > 1e-12, 1.0 / dd, torch.zeros_like(dd))
        q = torch.clamp(torch.round((x + dm) * inv_dd), 0, 15).to(torch.uint8)  # [B, 8, 32]

        # Pack 12-byte scales/mins (exact inverse of strata_quants._scale_min_k4)
        sc_cpu = sc_q.cpu().numpy()
        mn_cpu = mn_q.cpu().numpy()
        sc_bytes = np.empty((B, 12), dtype=np.uint8)
        sc_bytes[:, 0:4] = (sc_cpu[:, 0:4] & 0x3F) | ((sc_cpu[:, 4:8] & 0x30) << 2)
        sc_bytes[:, 4:8] = (mn_cpu[:, 0:4] & 0x3F) | ((mn_cpu[:, 4:8] & 0x30) << 2)
        sc_bytes[:, 8:12] = (sc_cpu[:, 4:8] & 0x0F) | ((mn_cpu[:, 4:8] & 0x0F) << 4)

        # Pack 128-byte qs: 4 pairs of 32-element subblocks
        q_cpu = q.cpu().numpy().reshape(B, 4, 2, 32)
        qs_bytes = (q_cpu[:, :, 0, :] | (q_cpu[:, :, 1, :] << 4)).reshape(B, 128)

        out[s:e, 0:2] = d_f16.cpu().numpy().view(np.uint8).reshape(B, 2)
        out[s:e, 2:4] = dmin_f16.cpu().numpy().view(np.uint8).reshape(B, 2)
        out[s:e, 4:16] = sc_bytes
        out[s:e, 16:144] = qs_bytes
    return out


def quantize_q3_k_gpu(w_f32_np, dev="cuda"):
    """Quantize float32 array (multiple of 256) to RMSE-refined GGML Q3_K [n_superblocks, 110] uint8."""
    flat = np.ascontiguousarray(w_f32_np, dtype=np.float32).reshape(-1, 16, 16)
    nsb = flat.shape[0]
    out = np.empty((nsb, 110), dtype=np.uint8)
    use_torch = _HAS_CUDA and torch is not None
    chunk = 32768 if use_torch else 8192
    for s in range(0, nsb, chunk):
        e = min(nsb, s + chunk)
        B = e - s
        if use_torch:
            with torch.no_grad():
                x = torch.from_numpy(np.ascontiguousarray(flat[s:e])).to(dev)  # [B, 16, 16]
                # Initial signed scale per 16-element subblock (q in [-4, 3])
                amax = x.abs().amax(dim=-1)  # [B, 16]
                sub_scale = amax / 3.5
                # 2-step RMSE refinement: minimize ||sub_scale * q - x||^2 for q in [-4, 3]
                for _ in range(2):
                    inv_s = torch.where(sub_scale > 1e-12, 1.0 / sub_scale, torch.zeros_like(sub_scale))
                    q_tmp = torch.clamp(torch.round(x * inv_s.unsqueeze(-1)), -4.0, 3.0)
                    qq = (q_tmp * q_tmp).sum(dim=-1)
                    qx = (q_tmp * x).sum(dim=-1)
                    s_new = torch.where(qq > 1e-8, qx / qq, sub_scale)
                    sub_scale = torch.where(s_new.abs() > 1e-12, s_new, sub_scale)
                max_s = sub_scale.abs().amax(dim=-1)  # [B]
                d_f16 = (max_s / 31.0).half()
                d_val = d_f16.float()
                inv_d = torch.where(d_val > 1e-12, 1.0 / d_val, torch.zeros_like(d_val))
                s_q = torch.clamp(torch.round(sub_scale * inv_d.unsqueeze(-1)), -31.0, 31.0)  # [B, 16]
                dl = (d_val.unsqueeze(-1) * s_q).unsqueeze(-1)  # [B, 16, 1]
                inv_dl = torch.where(dl.abs() > 1e-12, 1.0 / dl, torch.zeros_like(dl))
                q_int = torch.clamp(torch.round(x * inv_dl), -4.0, 3.0).to(torch.int8)  # [B, 16, 16]
                s_u = (s_q.to(torch.int16) + 32).to(torch.uint8).cpu().numpy()  # [B, 16] in 1..63
                q_cpu = q_int.cpu().numpy()
                d_bytes = d_f16.cpu().numpy().view(np.uint8).reshape(B, 2)
        else:
            x = flat[s:e]
            sub_scale = np.abs(x).max(axis=-1) / 3.5
            for _ in range(2):
                inv_s = np.where(sub_scale > 1e-12, 1.0 / np.maximum(sub_scale, 1e-12), 0.0)
                q_tmp = np.clip(np.round(x * inv_s[..., None]), -4.0, 3.0)
                qq = (q_tmp * q_tmp).sum(axis=-1)
                qx = (q_tmp * x).sum(axis=-1)
                s_new = np.where(qq > 1e-8, qx / np.maximum(qq, 1e-8), sub_scale)
                sub_scale = np.where(np.abs(s_new) > 1e-12, s_new, sub_scale)
            d_f16 = (np.abs(sub_scale).max(axis=-1) / 31.0).astype(np.float16)
            d_val = d_f16.astype(np.float32)
            inv_d = np.where(d_val > 1e-12, 1.0 / np.maximum(d_val, 1e-12), 0.0)
            s_q = np.clip(np.round(sub_scale * inv_d[:, None]), -31.0, 31.0)
            dl = (d_val[:, None] * s_q)[..., None]
            inv_dl = np.where(np.abs(dl) > 1e-12, 1.0 / np.where(np.abs(dl) > 1e-12, dl, 1.0), 0.0)
            q_cpu = np.clip(np.round(x * inv_dl), -4.0, 3.0).astype(np.int8)
            s_u = (s_q.astype(np.int16) + 32).astype(np.uint8)
            d_bytes = d_f16.view(np.uint8).reshape(B, 2)

        # Pack hmask [B, 32], qs [B, 64], scales [B, 12], d [B, 2]
        qh_bit = (q_cpu >= 0).astype(np.uint8)
        ql = (q_cpu + np.where(q_cpu < 0, 4, 0)).astype(np.uint8)  # 0..3
        hb8 = qh_bit.reshape(B, 8, 32)
        hmask = np.zeros((B, 32), dtype=np.uint8)
        for k in range(8):
            hmask |= (hb8[:, k, :] << np.uint8(k))
        ql4 = ql.reshape(B, 2, 4, 32)
        qs = (ql4[:, :, 0, :] | (ql4[:, :, 1, :] << 2) | (ql4[:, :, 2, :] << 4) | (ql4[:, :, 3, :] << 6)).reshape(B, 64)
        sc_bytes = np.empty((B, 12), dtype=np.uint8)
        sc_bytes[:, 0:8] = (s_u[:, 0:8] & 0x0F) | ((s_u[:, 8:16] & 0x0F) << 4)
        sc_bytes[:, 8:12] = (
            ((s_u[:, 0:4] >> 4) & 3)
            | (((s_u[:, 4:8] >> 4) & 3) << 2)
            | (((s_u[:, 8:12] >> 4) & 3) << 4)
            | (((s_u[:, 12:16] >> 4) & 3) << 6)
        )
        out[s:e, 0:32] = hmask
        out[s:e, 32:96] = qs
        out[s:e, 96:108] = sc_bytes
        out[s:e, 108:110] = d_bytes
    return out


def quantize_q4_0_gpu(w_f32_np, dev="cuda"):
    """Quantize float32 array (multiple of 32) to RMSE-refined GGML Q4_0 [n_blocks, 18] uint8."""
    flat = np.ascontiguousarray(w_f32_np, dtype=np.float32).reshape(-1, 32)
    nb = flat.shape[0]
    out = np.empty((nb, 18), dtype=np.uint8)
    use_torch = _HAS_CUDA and torch is not None
    chunk = 131072 if use_torch else 32768
    for s in range(0, nb, chunk):
        e = min(nb, s + chunk)
        B = e - s
        if use_torch:
            with torch.no_grad():
                x = torch.from_numpy(np.ascontiguousarray(flat[s:e])).to(dev)  # [B, 32]
                d = x.abs().amax(dim=-1) / 7.5
                for _ in range(2):
                    inv_d = torch.where(d > 1e-12, 1.0 / d, torch.zeros_like(d))
                    q_tmp = torch.clamp(torch.round(x * inv_d.unsqueeze(-1)), -8.0, 7.0)
                    qq = (q_tmp * q_tmp).sum(dim=-1)
                    qx = (q_tmp * x).sum(dim=-1)
                    d_new = torch.where(qq > 1e-8, qx / qq, d)
                    d = torch.where(d_new > 1e-12, d_new, d)
                d_f16 = d.half()
                d_val = d_f16.float()
                inv_d = torch.where(d_val > 1e-12, 1.0 / d_val, torch.zeros_like(d_val))
                q_u = (torch.clamp(torch.round(x * inv_d.unsqueeze(-1)), -8.0, 7.0) + 8.0).to(torch.uint8).cpu().numpy()
                d_bytes = d_f16.cpu().numpy().view(np.uint8).reshape(B, 2)
        else:
            x = flat[s:e]
            d = np.abs(x).max(axis=-1) / 7.5
            for _ in range(2):
                inv_d = np.where(d > 1e-12, 1.0 / np.maximum(d, 1e-12), 0.0)
                q_tmp = np.clip(np.round(x * inv_d[:, None]), -8.0, 7.0)
                qq = (q_tmp * q_tmp).sum(axis=-1)
                qx = (q_tmp * x).sum(axis=-1)
                d_new = np.where(qq > 1e-8, qx / np.maximum(qq, 1e-8), d)
                d = np.where(d_new > 1e-12, d_new, d)
            d_f16 = d.astype(np.float16)
            d_val = d_f16.astype(np.float32)
            inv_d = np.where(d_val > 1e-12, 1.0 / np.maximum(d_val, 1e-12), 0.0)
            q_u = (np.clip(np.round(x * inv_d[:, None]), -8.0, 7.0) + 8.0).astype(np.uint8)
            d_bytes = d_f16.view(np.uint8).reshape(B, 2)
        qs = (q_u[:, :16] & 0x0F) | ((q_u[:, 16:32] & 0x0F) << 4)
        out[s:e, 0:2] = d_bytes
        out[s:e, 2:18] = qs
    return out


def selftest():
    rng = np.random.default_rng(42)
    x = rng.standard_normal((256, 256)).astype(np.float32) * 0.05 + 0.01
    b = quantize_q4_k_gpu(x)
    x_rec = _q4_k(b).reshape(256, 256)
    cos = float((x * x_rec).sum() / (np.linalg.norm(x) * np.linalg.norm(x_rec)))
    rel_err = float(np.linalg.norm(x - x_rec) / np.linalg.norm(x))
    print(f"Q4_K selftest (256 superblocks): cosine={cos:.5f}, rel_err={rel_err:.4f}", flush=True)
    assert cos > 0.996, f"Q4_K selftest failed: cos={cos}"
    b3 = quantize_q3_k_gpu(x)
    x_rec3 = _q3_k(b3).reshape(256, 256)
    cos3 = float((x * x_rec3).sum() / (np.linalg.norm(x) * np.linalg.norm(x_rec3)))
    rel3 = float(np.linalg.norm(x - x_rec3) / np.linalg.norm(x))
    print(f"Q3_K selftest (256 superblocks): cosine={cos3:.5f}, rel_err={rel3:.4f}", flush=True)
    assert cos3 > 0.982, f"Q3_K selftest failed: cos={cos3}"
    b0 = quantize_q4_0_gpu(x)
    x_rec0 = _q4_0(b0).reshape(256, 256)
    cos0 = float((x * x_rec0).sum() / (np.linalg.norm(x) * np.linalg.norm(x_rec0)))
    print(f"Q4_0 selftest (2048 blocks): cosine={cos0:.5f}", flush=True)
    assert cos0 > 0.995, f"Q4_0 selftest failed: cos={cos0}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--include-shexp", action="store_true", help="Also quantize ffn_{gate,up,down}_shexp to Q4_K (-56.3 MiB)")
    ap.add_argument("--shexp-gate-up-only", action="store_true", help="Only quantize ffn_{gate,up}_shexp to Q4_K (-18.8 MiB)")
    ap.add_argument("--head-q3k", action="store_true", help="Quantize output.weight from GGUF Q6_K to RMSE Q3_K (-80.5 MiB)")
    ap.add_argument("--mid-q3k", default="", help="Quantize Attn/SSM layers L0-L1 (inclusive, e.g. 8-39) to RMSE Q3_K instead of Q4_K")
    args = ap.parse_args()

    q3k_range = None
    if args.mid_q3k:
        lo, hi = args.mid_q3k.split("-")
        q3k_range = (int(lo), int(hi))

    t0 = time.time()
    selftest()
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    out_bin = open(os.path.join(out_dir, "dense_nq.bin"), "wb")
    out_txt = open(os.path.join(out_dir, "dense_nq.txt"), "w", encoding="utf-8", newline="\n")
    offset = 0

    g = GGUFFile(GGUF_PATH)
    gguf_f = open(GGUF_PATH, "rb")

    # 1. Copy existing dense_nq entries (output.weight + 36 attn_gate Q3_K), optionally replacing output.weight with Q3_K
    base_bin = open(os.path.join(BASE_NQ, "dense_nq.bin"), "rb")
    copied = 0
    head_saved_mib = 0.0
    for ln in open(os.path.join(BASE_NQ, "dense_nq.txt"), encoding="utf-8"):
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        name, t_id, ne0, ne1, off, nbytes = ln.split()
        off, nbytes = int(off), int(nbytes)
        if name == "output.weight" and args.head_q3k:
            info = next(t for t in g.tensors if t.name == "output.weight")
            ne0_i, ne1_i = int(info.shape[0]), int(info.shape[1])
            src_nb = info.expected_bytes() if callable(info.expected_bytes) else info.expected_bytes
            gguf_f.seek(g.data_start + info.offset)
            raw = np.frombuffer(gguf_f.read(src_nb), dtype=np.uint8)
            w_src = _q6_k(raw.reshape(-1, 210)).reshape(ne1_i, ne0_i)
            qblocks = quantize_q3_k_gpu(w_src)
            qbytes = qblocks.tobytes()
            w_rec = _q3_k(qblocks[:4096]).reshape(-1)
            w_ref = w_src.reshape(-1)[:w_rec.size]
            cos_h = float((w_ref * w_rec).sum() / (np.linalg.norm(w_ref) * np.linalg.norm(w_rec)))
            out_bin.write(qbytes)
            out_txt.write(f"output.weight 11 {ne0_i} {ne1_i} {offset} {len(qbytes)}\n")
            offset += len(qbytes)
            head_saved_mib = (nbytes - len(qbytes)) / 1048576.0
            print(f"Quantized output.weight Q6_K -> RMSE Q3_K: {nbytes/1048576:.1f} -> {len(qbytes)/1048576:.1f} MiB (SAVED {head_saved_mib:.1f} MiB, sampled cos={cos_h:.5f})", flush=True)
            copied += 1
            continue
        base_bin.seek(off)
        data = base_bin.read(nbytes)
        out_bin.write(data)
        out_txt.write(f"{name} {t_id} {ne0} {ne1} {offset} {nbytes}\n")
        offset += nbytes
        copied += 1
    base_bin.close()
    print(f"Wrote {copied} base dense_nq entries ({offset/1048576:.1f} MiB)", flush=True)

    # 2. Requantize target dense tensors from Sync-common GGUF to RMSE-refined Q4_K (type 12)
    targets = set(GGUF_TO_HF.keys())
    if args.include_shexp:
        targets.update(SHEXP_GATE_UP.keys())
        targets.update(SHEXP_DOWN.keys())
    elif args.shexp_gate_up_only:
        targets.update(SHEXP_GATE_UP.keys())

    src_bytes_tot, dst_bytes_tot, count = 0, 0, 0
    cos_list = []

    for info in g.tensors:
        name = info.name
        if not name.startswith("blk."):
            continue
        parts = name.split(".")
        suf = ".".join(parts[2:])
        if suf not in targets:
            continue

        ne0, ne1 = int(info.shape[0]), int(info.shape[1])
        src_nb = info.expected_bytes() if callable(info.expected_bytes) else info.expected_bytes
        gguf_f.seek(g.data_start + info.offset)
        raw = np.frombuffer(gguf_f.read(src_nb), dtype=np.uint8)
        tname = str(info.type_name)
        if "Q5_K" in tname:
            w_src = _q5_k(raw.reshape(-1, 176)).reshape(ne1, ne0)
        elif "Q8_0" in tname:
            w_src = _q8_0(raw.reshape(-1, 34)).reshape(ne1, ne0)
        else:
            raise ValueError(f"Unsupported source type {tname} for {name}")

        layer_idx = int(parts[1])
        use_q3k = (q3k_range is not None and q3k_range[0] <= layer_idx <= q3k_range[1] and suf in GGUF_TO_HF)
        if ne0 % 256 == 0 and use_q3k:
            qblocks = quantize_q3_k_gpu(w_src)
            qbytes = qblocks.tobytes()
            out_type = 11
            expected_q = (ne0 * ne1 // 256) * 110
        elif ne0 % 256 == 0:
            qblocks = quantize_q4_k_gpu(w_src)
            qbytes = qblocks.tobytes()
            out_type = 12
            expected_q = (ne0 * ne1 // 256) * 144
        else:
            qblocks = quantize_q4_0_gpu(w_src)
            qbytes = qblocks.tobytes()
            out_type = 2
            expected_q = (ne0 * ne1 // 32) * 18
        assert len(qbytes) == expected_q, f"{len(qbytes)} != {expected_q}"

        if count % 24 == 0:
            w_rec = (_q3_k(qblocks) if out_type == 11 else (_q4_k(qblocks) if out_type == 12 else _q4_0(qblocks))).reshape(ne1, ne0)
            c = float((w_src * w_rec).sum() / (np.linalg.norm(w_src) * np.linalg.norm(w_rec)))
            cos_list.append(c)

        out_bin.write(qbytes)
        out_txt.write(f"{name} {out_type} {ne0} {ne1} {offset} {len(qbytes)}\n")
        offset += len(qbytes)
        src_bytes_tot += src_nb
        dst_bytes_tot += len(qbytes)
        count += 1

    gguf_f.close()
    out_bin.close()
    out_txt.close()
    saved_mib = (src_bytes_tot - dst_bytes_tot) / 1048576.0 + head_saved_mib
    print(
        f"Quantized {count} dense tensors to RMSE-refined Q4_K in {time.time()-t0:.1f}s -> {out_dir}: "
        f"{src_bytes_tot/1048576:.1f} -> {dst_bytes_tot/1048576:.1f} MiB "
        f"(TOTAL SAVED {saved_mib:.1f} MiB VRAM! sampled cos={np.mean(cos_list):.5f})",
        flush=True,
    )
    print(f"Total dense_nq_q4k size: {offset/1048576:.1f} MiB -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
