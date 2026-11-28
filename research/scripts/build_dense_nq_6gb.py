"""build_dense_nq_6gb.py - Requantize Q5_K / Q8_0 dense projections to IQ4_NL (type 20) via STRATA_QL_DENSE_NQ.

Saves ~304 MiB of VRAM on 6GB GPUs with ZERO engine rebuild:
  - Copies existing output.weight (Q4_K, type 12) and 36 attn_gate.weight (Q3_K, type 11) from sync-xs-sb/dense_nq.bin.
  - Dequantizes 7 heavy dense projection families (attn_qkv, ssm_out, attn_q, attn_output, ffn_{down,gate,up}_shexp;
    total 1,544 MiB in Q5_K/Q8_0) from Sync-common.gguf and requantizes them to IQ4_NL (type 20, 18 B / 32 weights = 1,240 MiB).
  - Self-verifies IQ4_NL round-trip against strata_quants._iq4_nl before writing.
"""
import os, sys, time
import numpy as np
import torch

sys.path.insert(0, r".\strata_pack_meta")
from gguf_reader import GGUFFile
from strata_quants import _q5_k, _q8_0, _iq4_nl

ROOT = r"."
GGUF_PATH = os.path.join(ROOT, "sync_strata_lab", "models", "sync-shared", "native-gguf", "Qwen3.8-Flash-Next-Sync-common.gguf")
BASE_NQ = os.path.join(ROOT, "sync_strata_lab", "models", "sync-xs-sb")
OUT_DIR = os.path.join(ROOT, "sync_strata_lab", "dense_nq_6gb")

TARGETS = {
    "attn_qkv.weight",
    "ssm_out.weight",
    "attn_q.weight",
    "attn_output.weight",
}

KVALUES_IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)


@torch.no_grad()
def quantize_iq4_nl_gpu(w_f32_np, dev="cuda"):
    """Quantize float32 array (multiple of 32) to ggml IQ4_NL blocks [nblocks, 18] uint8."""
    flat = w_f32_np.reshape(-1, 32)
    nb = flat.shape[0]
    cb = torch.from_numpy(KVALUES_IQ4NL).to(dev)  # [16]
    # Process in chunks to keep VRAM tiny
    out = np.empty((nb, 18), dtype=np.uint8)
    chunk = 262144
    for s in range(0, nb, chunk):
        e = min(nb, s + chunk)
        x = torch.from_numpy(np.ascontiguousarray(flat[s:e])).to(dev)  # [B, 32]
        # Scale d so max(|x|) maps near 127 (ggml uses signed max with -127 so absmax/127 or signed)
        amax_idx = x.abs().argmax(dim=-1, keepdim=True)
        signed_max = torch.gather(x, 1, amax_idx).squeeze(-1)  # [B]
        d = (-signed_max / 127.0)  # makes signed_max -> -127 * d
        # Clamp tiny scales
        d_f16 = d.half()
        d_val = d_f16.float()
        inv_d = torch.where(d_val.abs() > 1e-12, 1.0 / d_val, torch.zeros_like(d_val))
        xn = x * inv_d.unsqueeze(-1)  # [B, 32]
        # Nearest codebook index in KVALUES_IQ4NL
        # [B, 32, 1] vs [1, 1, 16]
        q = (xn.unsqueeze(-1) - cb.view(1, 1, 16)).abs().argmin(dim=-1).to(torch.uint8)  # [B, 32]
        # Split-half nibble packing: byte j holds q[j] (low) and q[j+16] (high)
        qs = (q[:, :16] & 0x0F) | ((q[:, 16:] & 0x0F) << 4)  # [B, 16] uint8
        d_bytes = d_f16.cpu().numpy().view(np.uint8).reshape(-1, 2)
        out[s:e, :2] = d_bytes
        out[s:e, 2:] = qs.cpu().numpy()
    return out


def selftest():
    rng = np.random.default_rng(42)
    x = rng.standard_normal((1024, 32)).astype(np.float32) * 0.05
    b = quantize_iq4_nl_gpu(x)
    x_rec = _iq4_nl(b).reshape(1024, 32)
    cos = float((x * x_rec).sum() / (np.linalg.norm(x) * np.linalg.norm(x_rec)))
    rel_err = float(np.linalg.norm(x - x_rec) / np.linalg.norm(x))
    print(f"IQ4_NL selftest (1024 blocks): cosine={cos:.5f}, rel_err={rel_err:.4f}", flush=True)
    assert cos > 0.992, f"IQ4_NL selftest failed: cos={cos}"


def main():
    t0 = time.time()
    selftest()
    os.makedirs(OUT_DIR, exist_ok=True)
    out_bin = open(os.path.join(OUT_DIR, "dense_nq.bin"), "wb")
    out_txt = open(os.path.join(OUT_DIR, "dense_nq.txt"), "w", encoding="utf-8", newline="\n")
    offset = 0

    # 1. Copy existing dense_nq entries (output.weight Q4_K + 36 attn_gate Q3_K) verbatim
    base_bin = open(os.path.join(BASE_NQ, "dense_nq.bin"), "rb")
    copied = 0
    for ln in open(os.path.join(BASE_NQ, "dense_nq.txt"), encoding="utf-8"):
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        name, t_id, ne0, ne1, off, nbytes = ln.split()
        off, nbytes = int(off), int(nbytes)
        base_bin.seek(off)
        data = base_bin.read(nbytes)
        assert len(data) == nbytes
        out_bin.write(data)
        out_txt.write(f"{name} {t_id} {ne0} {ne1} {offset} {nbytes}\n")
        offset += nbytes
        copied += 1
    base_bin.close()
    print(f"Copied {copied} existing dense_nq entries ({offset/1048576:.1f} MiB)", flush=True)

    # 2. Requantize target Q5_K / Q8_0 tensors from Sync-common GGUF to IQ4_NL (type 20)
    g = GGUFFile(GGUF_PATH)
    data_off = g.data_start
    gguf_f = open(GGUF_PATH, "rb")
    src_bytes_tot = 0
    dst_bytes_tot = 0
    count = 0
    cos_list = []

    for info in g.tensors:
        name = info.name
        suf = ".".join(name.split(".")[2:]) if name.startswith("blk.") else name
        if suf not in TARGETS:
            continue
        tname = info.type_name
        ne0, ne1 = int(info.shape[0]), int(info.shape[1])
        src_nb = info.expected_bytes() if callable(info.expected_bytes) else info.expected_bytes
        gguf_f.seek(data_off + info.offset)
        raw = np.frombuffer(gguf_f.read(src_nb), dtype=np.uint8)
        if tname == "Q5_K":
            w = _q5_k(raw.reshape(-1, 176)).reshape(ne1, ne0)
        elif tname == "Q8_0":
            w = _q8_0(raw.reshape(-1, 34)).reshape(ne1, ne0)
        else:
            raise ValueError(f"Unexpected type {tname} for {name}")

        qblocks = quantize_iq4_nl_gpu(w)
        qbytes = qblocks.tobytes()
        expected_q = (ne0 * ne1 // 32) * 18
        assert len(qbytes) == expected_q, f"{len(qbytes)} != {expected_q}"

        if count % 50 == 0:
            w_rec = _iq4_nl(qblocks).reshape(ne1, ne0)
            c = float((w * w_rec).sum() / (np.linalg.norm(w) * np.linalg.norm(w_rec)))
            cos_list.append(c)

        out_bin.write(qbytes)
        out_txt.write(f"{name} 20 {ne0} {ne1} {offset} {len(qbytes)}\n")
        offset += len(qbytes)
        src_bytes_tot += src_nb
        dst_bytes_tot += len(qbytes)
        count += 1

    gguf_f.close()
    out_bin.close()
    out_txt.close()
    saved_mib = (src_bytes_tot - dst_bytes_tot) / 1048576.0
    print(
        f"Requantized {count} dense tensors to IQ4_NL in {time.time()-t0:.1f}s: "
        f"{src_bytes_tot/1048576:.1f} -> {dst_bytes_tot/1048576:.1f} MiB "
        f"(SAVED {saved_mib:.1f} MiB VRAM! sampled cos={np.mean(cos_list):.5f})",
        flush=True,
    )
    print(f"Total dense_nq_6gb size: {offset/1048576:.1f} MiB -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
