"""Build a high-precision 160-expert Strata native pack (Q4_K gate/up + IQ4_NL down, 4.50 bpw) directly from BF16.

Output pack layout (sync_strata_lab/models/sync-160e-q4k):
  - dense.bin          : copied from sync-xs-sb with all 48 router tensors (blk.L.ffn_gate_inp.weight)
                         sliced from 512x2560 -> 160x2560 BF16 according to top160_balanced_ids.json
  - index.txt          : updated offsets/bytes/shapes for dense.bin (n_expert=160)
  - experts.bin        : 48 layers x 160 experts x 2,764,800 B = 21,233,664,000 B (19.775 GiB)
                         each blob = [gate Q4_K (921,600 B) | up Q4_K (921,600 B) | down IQ4_NL (921,600 B)]
  - native_experts.txt : strata native experts v3 (gu_type=12 Q4_K, d_type=20 IQ4_NL, n_expert=160)
  - expert-profile-160e.bin : valid 48x160 Strata expert profile for GPU cache pre-filling
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from build_dense_q4k_bf16 import quantize_q4_k_gpu  # noqa: E402

KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)


def quantize_iq4_nl_gpu(w_f32_np: np.ndarray, dev: str = "cuda") -> np.ndarray:
    """Quantize float32 array (last dim multiple of 32) to GGML IQ4_NL [n_blocks, 18] uint8 with 2-step RMSE refinement."""
    use_cuda = (dev == "cuda") and torch.cuda.is_available()
    d = "cuda" if use_cuda else "cpu"
    flat = np.ascontiguousarray(w_f32_np, dtype=np.float32).reshape(-1, 32)
    nb = flat.shape[0]
    out = np.empty((nb, 18), dtype=np.uint8)
    kv = torch.tensor(KVALUES_IQ4NL, device=d, dtype=torch.float32)  # [16]
    # Midpoints between adjacent kvalues for fast nearest-neighbor lookup
    mids = 0.5 * (kv[:-1] + kv[1:])  # [15]

    chunk = 131072
    with torch.no_grad():
        for s in range(0, nb, chunk):
            e = min(nb, s + chunk)
            x = torch.from_numpy(flat[s:e]).to(d)  # [B, 32]
            B = x.shape[0]
            # Initial scale from max abs value (match ggml convention: amax / -127)
            amax = x.abs().amax(dim=-1)  # [B]
            # Signed max (like ggml quantize_row_iq4_nl_ref)
            idx_max = x.abs().argmax(dim=-1, keepdim=True)
            vmax = x.gather(-1, idx_max).squeeze(-1)  # [B]
            scale = torch.where(amax > 1e-12, vmax / -127.0, torch.zeros_like(amax))

            # 2-step RMSE refinement of scale `d` minimizing ||d * kv[q] - x||^2
            for _ in range(2):
                inv_d = torch.where(scale.abs() > 1e-12, 1.0 / scale, torch.zeros_like(scale))
                xn = x * inv_d.unsqueeze(-1)  # [B, 32]
                q = torch.bucketize(xn, mids)  # [B, 32] in 0..15
                qv = kv[q]  # [B, 32]
                denom = (qv * qv).sum(dim=-1)
                numer = (qv * x).sum(dim=-1)
                new_d = torch.where(denom > 1e-8, numer / denom, scale)
                scale = new_d

            d_f16 = scale.half()
            d_val = d_f16.float()
            inv_d = torch.where(d_val.abs() > 1e-12, 1.0 / d_val, torch.zeros_like(d_val))
            xn = x * inv_d.unsqueeze(-1)
            q = torch.bucketize(xn, mids).to(torch.uint8)  # [B, 32] in 0..15

            # Pack: qs[j] = q[j] | (q[j+16] << 4) for j in 0..15
            qs = (q[:, :16] | (q[:, 16:] << 4)).cpu().numpy()
            out[s:e, 0:2] = d_f16.cpu().numpy().view(np.uint8).reshape(B, 2)
            out[s:e, 2:18] = qs
    return out


def dequant_iq4_nl_sample(blocks: np.ndarray) -> np.ndarray:
    d = blocks[:, 0:2].view(np.float16).astype(np.float32)
    qs = blocks[:, 2:18]
    lo = KVALUES_IQ4NL[qs & 0x0F]
    hi = KVALUES_IQ4NL[qs >> 4]
    return np.concatenate([lo, hi], axis=-1) * d


def read_safetensor_rows(path: Path, key: str, expert_ids: list[int]) -> np.ndarray:
    """Read only selected expert slices along axis 0 from a BF16 safetensors file -> float32."""
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        info = hdr[key]
        shape = info["shape"]
        assert info["dtype"] == "BF16", f"expected BF16, got {info['dtype']}"
        off0 = 8 + hdr_len + info["data_offsets"][0]
        row_elems = int(np.prod(shape[1:]))
        row_bytes = row_elems * 2
        out = np.empty((len(expert_ids), *shape[1:]), dtype=np.float32)
        for i, eid in enumerate(expert_ids):
            f.seek(off0 + eid * row_bytes)
            raw = f.read(row_bytes)
            u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
            out[i] = u16.view(np.float32).reshape(shape[1:])
    return out


def build_dense_160e(src_pack: Path, dst_pack: Path, top_ids: list[list[int]]) -> None:
    """Copy dense.bin & index.txt from sync-xs-sb, slicing all 48 router weights to 160 experts."""
    src_idx_lines = (src_pack / "index.txt").read_text(encoding="utf-8").splitlines()
    src_dense = open(src_pack / "dense.bin", "rb")
    dst_dense = open(dst_pack / "dense.bin", "wb")

    align = 64
    cur_off = 0
    new_lines = []
    n_tensors = 0

    for line in src_idx_lines:
        if not line.strip() or line.startswith("#"):
            new_lines.append(line)
            continue
        parts = line.split()
        name = parts[0]
        kind = int(parts[2])
        # Format: name file kind off_a bytes_a off_b bytes_b d0 d1 ...
        off_a, bytes_a = int(parts[3]), int(parts[4])
        off_b, bytes_b = int(parts[5]), int(parts[6])
        n_tensors += 1

        if kind == 0:
            # Served natively from GGUF; keep current pool offset marker, 0 bytes
            parts[5] = str(cur_off)
            new_lines.append(" ".join(parts))
            continue

        assert off_a == off_b and bytes_a == bytes_b, f"unexpected dual offset on {name}"
        src_dense.seek(off_a)
        raw = src_dense.read(bytes_a)

        m = re.match(r"^blk\.(\d+)\.ffn_gate_inp\.weight$", name)
        if m:
            layer = int(m.group(1))
            assert kind == 4 and bytes_a == 512 * 2560 * 2, f"unexpected router {name}: kind={kind} bytes={bytes_a}"
            arr = np.frombuffer(raw, dtype=np.uint16).reshape(512, 2560)
            sliced = np.ascontiguousarray(arr[top_ids[layer]])
            raw = sliced.tobytes()
            parts[7] = "2560"
            parts[8] = str(len(top_ids[layer]))

        # Align write offset to 64 bytes
        pad = (align - (cur_off % align)) % align
        if pad:
            dst_dense.write(b"\x00" * pad)
            cur_off += pad
        dst_dense.write(raw)
        nbytes = len(raw)
        parts[3] = str(cur_off)
        parts[4] = str(nbytes)
        parts[5] = str(cur_off)
        parts[6] = str(nbytes)
        cur_off += nbytes
        new_lines.append(" ".join(parts))

    src_dense.close()
    dst_dense.close()

    # Update header lines
    new_lines[0] = "# strata pack index v3 -- generated by build_160e_q4k_iq4nl.py (native 160E Q4_K/IQ4_NL)"
    new_lines[1] = f"# align {align} pool {cur_off} tensors {n_tensors}"
    (dst_pack / "index.txt").write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    for extra in ("conversions.json", "compat-bf16.json"):
        if (src_pack / extra).exists():
            shutil.copy2(src_pack / extra, dst_pack / extra)
    print(f"Built dense.bin ({cur_off / 1e9:.3f} GB) and index.txt ({n_tensors} tensors, routers sliced to 160)", flush=True)


def write_profile_160e(out_path: Path, n_layers: int = 48, n_experts: int = 160) -> None:
    """Write a valid STRP v1 48x160 Strata expert profile (magic + hdr + uint16 pairs + int32 table)."""
    pairs = []
    table = [-1] * (n_layers * n_experts)
    rank = 0
    for e in range(n_experts):
        for l in range(n_layers):
            pairs.append((l, e))
            table[l * n_experts + e] = rank
            rank += 1
    hdr = b"STRP" + struct.pack("<5I", 1, n_layers, n_experts, len(pairs), len(pairs))
    pair_bytes = b"".join(struct.pack("<HH", l, e) for l, e in pairs)
    tbl_bytes = struct.pack(f"<{len(table)}i", *table)
    out_path.write_bytes(hdr + pair_bytes + tbl_bytes)
    print(f"Wrote STRP v1 160E expert profile: {out_path}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-ids", default=str(ROOT / "data" / "top160_balanced_ids.json"))
    ap.add_argument("--bf16-dir", default=str(ROOT / "models_orig" / "Qwen3.8-Flash-Next"))
    ap.add_argument("--src-pack", default=str(ROOT / "sync_strata_lab" / "models" / "sync-xs-sb"))
    ap.add_argument("--out-pack", default=str(ROOT / "sync_strata_lab" / "models" / "sync-160e-q4k"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    prof = json.loads(Path(args.top_ids).read_text(encoding="utf-8"))
    top_ids: list[list[int]] = prof["top_ids"]
    n_layers = len(top_ids)
    n_exp = len(top_ids[0])
    assert n_layers == 48 and n_exp == 160

    dst_pack = Path(args.out_pack)
    dst_pack.mkdir(parents=True, exist_ok=True)
    build_dense_160e(Path(args.src_pack), dst_pack, top_ids)

    bf16_dir = Path(args.bf16_dir)
    wm = json.loads((bf16_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]

    # Blob sizes: gate Q4_K (921,600) + up Q4_K (921,600) + down IQ4_NL (921,600) = 2,764,800 B
    gate_bytes = 640 * (2560 // 256) * 144
    up_bytes = gate_bytes
    down_bytes = 2560 * (640 // 32) * 18
    blob_bytes = gate_bytes + up_bytes + down_bytes
    assert blob_bytes == 2_764_800
    layer_bytes = n_exp * blob_bytes
    total_bytes = n_layers * layer_bytes

    exp_bin_path = dst_pack / "experts.bin"
    native_lines = [
        f"# strata native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard] "
        f"(n_expert {n_exp}, total {total_bytes}; direct BF16 Q4_K/IQ4_NL)"
    ]

    with open(exp_bin_path, "wb") as ef:
        for l in range(n_layers):
            lt0 = time.perf_counter()
            eids = top_ids[l]
            k_gu = f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"
            k_dn = f"model.language_model.layers.{l}.mlp.experts.down_proj"
            gu = read_safetensor_rows(bf16_dir / wm[k_gu], k_gu, eids)  # [160, 1280, 2560]
            dn = read_safetensor_rows(bf16_dir / wm[k_dn], k_dn, eids)  # [160, 2560, 640]

            gate_w = np.ascontiguousarray(gu[:, :640, :])
            up_w = np.ascontiguousarray(gu[:, 640:, :])
            del gu

            q_gate = quantize_q4_k_gpu(gate_w).reshape(n_exp, gate_bytes)
            q_up = quantize_q4_k_gpu(up_w).reshape(n_exp, up_bytes)
            q_dn = quantize_iq4_nl_gpu(dn).reshape(n_exp, down_bytes)

            if l == 0:
                # Sanity check IQ4_NL cosine on expert 0 down_proj
                dec = dequant_iq4_nl_sample(q_dn[0].reshape(-1, 18)).reshape(-1)
                ref = dn[0].reshape(-1)
                cos = float(np.dot(dec, ref) / (np.linalg.norm(dec) * np.linalg.norm(ref) + 1e-12))
                print(f"  [sanity] L0 E0 down IQ4_NL cosine vs BF16 = {cos:.6f}", flush=True)
                assert cos > 0.990, f"IQ4_NL sanity check failed: cos={cos}"

            del gate_w, up_w, dn
            # Interleave [gate | up | down] per expert and write whole layer at once
            layer_buf = np.concatenate([q_gate, q_up, q_dn], axis=1)
            assert layer_buf.shape == (n_exp, blob_bytes)
            ef.write(layer_buf.tobytes())
            native_lines.append(f"{l} 12 20 {l * layer_bytes} {blob_bytes} 0 0 0")
            if (l + 1) % 4 == 0 or l == 0:
                dt = time.perf_counter() - lt0
                el = time.perf_counter() - t0
                eta = (el / (l + 1)) * (n_layers - l - 1)
                print(f"  layer {l:2d}/47 done ({dt:.1f}s, elapsed {el:.0f}s, ETA {eta:.0f}s)", flush=True)

    (dst_pack / "native_experts.txt").write_text("\n".join(native_lines) + "\n", encoding="utf-8")
    write_profile_160e(dst_pack / "expert-profile-160e.bin", n_layers=n_layers, n_experts=n_exp)
    print(f"DONE! Built 160E Q4_K/IQ4_NL pack at {dst_pack} in {time.perf_counter() - t0:.1f}s ({total_bytes / 2**30:.3f} GiB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
