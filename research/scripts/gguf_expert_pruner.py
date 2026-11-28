#!/usr/bin/env python3
"""
gguf_expert_pruner.py
=====================
Stage-2 GGUF->GGUF Expert Pruning for Qwen3.8-Flash-Next Coder (256 -> K experts).

Why this script exists:
  - Stage 1 (`zero_download_ple_surgery.py`) eliminated the 28.8 GB PLE N-gram table
    (58.4 GB -> 29.6 GB) and proved Qwen3.8-Flash-Next runs on this laptop (RTX 3060 6GB + 32GB RAM).
  - However, 29.6 GB (with 23.42 GiB of MoE weights) is still ~3 GiB larger than the laptop's
    free physical RAM (~21 GiB), causing OS page faults on SSD.
  - This script performs byte-verbatim GGUF->GGUF expert pruning on Shard 1:
    For each of the 48 layers, it ranks the 256 experts by the L2 norm of their router gate vector
    (`blk.L.ffn_gate_inp.weight`, BF16 [2560, 256]), selects the top K experts (e.g. K=160 or K=144),
    and slices:
      * `blk.L.ffn_gate_inp.weight` ([2560, 256] -> [2560, K])
      * `blk.L.ffn_down_exps.weight` ([640, 2560, 256] -> [640, 2560, K])
      * `blk.L.ffn_gate_exps.weight` ([2560, 640, 256] -> [2560, 640, K])
      * `blk.L.ffn_up_exps.weight`   ([2560, 640, 256] -> [2560, 640, K])
    without dequantizing a single byte (supporting custom quant types including Q2_0 = enum 42)!
"""
import argparse
import re
import struct
import time
from pathlib import Path
import numpy as np
from gguf import GGUFReader

ALIGN = 32


def load_raw_reader(path: Path):
    def noop_build_tensors(self, start_offs, fields):
        self.tensors = []
        self.first_tensor_info_offset = fields[0].offset if fields else start_offs
        for field in fields:
            _name_len, name_data, _n_dims, dims, raw_dtype, offset_tensor = field.parts
            tensor_name = str(bytes(name_data), encoding="utf-8")
            self.tensors.append((tensor_name, [int(d) for d in dims], int(raw_dtype[0]), int(offset_tensor[0])))
        self.data_offset = start_offs

    GGUFReader._build_tensors = noop_build_tensors
    return GGUFReader(path)


def compute_tensor_sizes(r, file_size: int):
    ts = sorted(r.tensors, key=lambda x: x[3])
    total_payload = file_size - r.data_offset
    sizes = {}
    for i, (name, dims, dt, off) in enumerate(ts):
        next_off = ts[i + 1][3] if i + 1 < len(ts) else total_payload
        sizes[name] = next_off - off
    return sizes


def is_prunable_moe_tensor(name: str, dims: list[int]) -> tuple[bool, int | None]:
    m = re.match(r"^blk\.(\d+)\.(ffn_(?:down|gate|up)_exps|ffn_gate_inp)\.weight$", name)
    if not m:
        return False, None
    lay = int(m.group(1))
    if len(dims) == 3 and dims[2] == 256 and "_exps." in name:
        return True, lay
    if len(dims) == 2 and dims[1] == 256 and name.endswith(".ffn_gate_inp.weight"):
        return True, lay
    return False, None


def rank_experts_by_strata_profile(profile_path: Path, keep_k: int) -> dict[int, np.ndarray]:
    """Return {layer_idx: sorted 1D array of K kept expert indices} ranked by Strata's empirical expert-profile-coder.bin!"""
    b = profile_path.read_bytes()
    magic, ver, n_layers, n_exp, n0, _ = struct.unpack("<4s5I", b[:24])
    assert magic == b"STRP" and n_layers == 48 and n_exp == 256
    # Array 0 is ordered from hottest (rank 0) to coldest (rank 12287)
    u16 = np.frombuffer(b[24:24 + n0 * 4], dtype=np.uint16).reshape(n0, 2)
    per_layer_ranked = {lay: [] for lay in range(n_layers)}
    for lay_u16, exp_u16 in u16:
        lay = int(lay_u16)
        if len(per_layer_ranked[lay]) < keep_k:
            per_layer_ranked[lay].append(int(exp_u16))
    return {lay: np.sort(np.array(exps, dtype=np.int64)) for lay, exps in per_layer_ranked.items()}


def rank_experts_per_layer(r, file_path: Path, keep_k: int) -> dict[int, np.ndarray]:
    """Return {layer_idx: sorted 1D array of K kept expert indices} ranked by router gate L2 norm."""
    kept = {}
    with open(file_path, "rb") as f:
        for name, dims, dt, off in r.tensors:
            m = re.match(r"^blk\.(\d+)\.ffn_gate_inp\.weight$", name)
            if not m:
                continue
            lay = int(m.group(1))
            n_embd, n_exp = dims[0], dims[1]
            f.seek(r.data_offset + off)
            raw = np.frombuffer(f.read(n_embd * n_exp * 2), dtype=np.uint16)
            fp32 = (raw.astype(np.uint32) << 16).view(np.float32).reshape(n_exp, n_embd)
            norms = np.linalg.norm(fp32, axis=1)
            # Keep top K indices, sorted in ascending order to preserve relative order
            top_k = np.sort(np.argsort(norms)[::-1][:keep_k])
            kept[lay] = top_k
    return kept


def patch_kv_uint32(buf: bytearray, key_name: str, new_val: int):
    key_bytes = key_name.encode("utf-8")
    pattern = struct.pack("<Q", len(key_bytes)) + key_bytes + struct.pack("<I", 4)
    idx = buf.find(pattern)
    if idx < 0:
        raise RuntimeError(f"Could not find UINT32 key {key_name} in GGUF KV section")
    val_off = idx + len(pattern)
    struct.pack_into("<I", buf, val_off, new_val)


def write_pruned_gguf(r, input_path: Path, output_path: Path, sizes: dict[str, int], kept_map: dict[int, np.ndarray], k: int):
    t0 = time.time()
    with open(input_path, "rb") as fin:
        kv_prefix = bytearray(fin.read(r.first_tensor_info_offset))

    patch_kv_uint32(kv_prefix, "qwen4exp.expert_count", k)

    # Plan new tensor shapes, sizes, and offsets in exact original tensor order
    # Note: tensors in GGUF are stored in offset order; verify monotonic offsets
    ts_ordered = r.tensors
    offsets_check = [t[3] for t in ts_ordered]
    assert offsets_check == sorted(offsets_check), "Tensors in GGUF header are not in monotonic offset order!"

    ti_chunks = []
    plan = []
    cursor = 0
    for name, dims, dt, orig_off in ts_ordered:
        orig_sz = sizes[name]
        prunable, lay = is_prunable_moe_tensor(name, dims)
        if prunable:
            assert orig_sz % 256 == 0, f"{name} size {orig_sz} not divisible by 256"
            slice_sz = orig_sz // 256
            assert slice_sz % ALIGN == 0, f"{name} expert slice size {slice_sz} not 32-byte aligned"
            new_dims = list(dims[:-1]) + [k]
            new_sz = slice_sz * k
        else:
            slice_sz = orig_sz
            new_dims = list(dims)
            new_sz = orig_sz

        name_bytes = name.encode("utf-8")
        ti_entry = (
            struct.pack("<Q", len(name_bytes))
            + name_bytes
            + struct.pack("<I", len(new_dims))
            + struct.pack(f"<{len(new_dims)}Q", *new_dims)
            + struct.pack("<IQ", dt, cursor)
        )
        ti_chunks.append(ti_entry)
        plan.append((name, prunable, lay, orig_off, orig_sz, slice_sz, new_sz))
        cursor += new_sz

    header_body = bytes(kv_prefix) + b"".join(ti_chunks)
    pad_len = (ALIGN - (len(header_body) % ALIGN)) % ALIGN
    full_header = header_body + (b"\x00" * pad_len)
    assert len(full_header) == r.data_offset, f"Header size mismatch: {len(full_header)} vs {r.data_offset}"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    written_payload = 0
    total_payload = cursor

    with open(input_path, "rb") as fin, open(output_path, "wb") as fout:
        fout.write(full_header)
        for idx, (name, prunable, lay, orig_off, orig_sz, slice_sz, new_sz) in enumerate(plan):
            if not prunable:
                fin.seek(r.data_offset + orig_off)
                rem = orig_sz
                while rem > 0:
                    chunk = fin.read(min(16 * 1024 * 1024, rem))
                    fout.write(chunk)
                    rem -= len(chunk)
            else:
                # Read entire 256-expert tensor (~130-180 MB) into memory once, slice kept experts, and write!
                fin.seek(r.data_offset + orig_off)
                raw_256 = np.frombuffer(fin.read(orig_sz), dtype=np.uint8).reshape(256, slice_sz)
                kept_indices = kept_map[lay]
                pruned_arr = np.ascontiguousarray(raw_256[kept_indices])
                fout.write(pruned_arr.tobytes())

            written_payload += new_sz
            if (idx + 1) % 100 == 0 or idx + 1 == len(plan):
                elapsed = time.time() - t0
                pct = 100.0 * written_payload / total_payload
                speed_mb = (written_payload / (1024**2)) / max(elapsed, 0.001)
                print(f"  [{idx+1}/{len(plan)}] {pct:5.1f}% ({written_payload / (1024**3):.2f} GiB) | {speed_mb:.0f} MiB/s")

    total_time = time.time() - t0
    print(f"\n[DONE] Wrote pruned Shard 1 ({k} experts/layer): {output_path}")
    print(f"       Final size: {output_path.stat().st_size / (1024**3):.2f} GiB in {total_time:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True, help="Input Shard 1 GGUF (256 experts)")
    ap.add_argument("--output", type=Path, help="Output pruned Shard 1 GGUF")
    ap.add_argument("--keep-experts", type=int, default=160, help="Number of experts to keep per layer (out of 256)")
    ap.add_argument("--profile", type=Path, default=Path(r".\data\profiles\expert-profile-coder.bin"),
                    help="Optional Strata expert-profile-coder.bin for empirical frequency ranking")
    ap.add_argument("--rank-by", choices=["profile", "l2"], default="profile",
                    help="Rank experts by Strata empirical activation profile ('profile') or router L2 norm ('l2')")
    ap.add_argument("--dry-run", action="store_true", help="Report exact output size without writing file")
    args = ap.parse_args()

    file_size = args.input.stat().st_size
    r = load_raw_reader(args.input)
    sizes = compute_tensor_sizes(r, file_size)
    k = args.keep_experts
    assert 10 <= k <= 256, "keep-experts must be between 10 and 256"

    total_new_bytes = r.data_offset
    saved_bytes = 0
    for name, dims, dt, off in r.tensors:
        orig_sz = sizes[name]
        prunable, _ = is_prunable_moe_tensor(name, dims)
        if prunable:
            new_sz = (orig_sz // 256) * k
            total_new_bytes += new_sz
            saved_bytes += (orig_sz - new_sz)
        else:
            total_new_bytes += orig_sz

    print(f"=== GGUF Expert Pruner Plan (256 -> {k} experts/layer) ===")
    print(f"Original Shard 1 size : {file_size / (1024**3):.2f} GiB ({file_size / 1e9:.2f} GB)")
    print(f"Saved MoE bytes       : {saved_bytes / (1024**3):.2f} GiB ({saved_bytes / 1e9:.2f} GB)")
    print(f"Pruned Shard 1 size   : {total_new_bytes / (1024**3):.2f} GiB ({total_new_bytes / 1e9:.2f} GB)")

    if args.rank_by == "profile" and args.profile.exists():
        kept_map = rank_experts_by_strata_profile(args.profile, k)
        print(f"Ranked 256 -> {k} experts across {len(kept_map)} layers by Strata Empirical Profile ({args.profile.name}).")
    else:
        kept_map = rank_experts_per_layer(r, args.input, k)
        print(f"Ranked 256 -> {k} experts across {len(kept_map)} layers by Router L2 Norm.")
    print(f"  Sample Layer 0 kept indices (first 10): {kept_map[0][:10].tolist()}")

    if args.dry_run or not args.output:
        return

    write_pruned_gguf(r, args.input, args.output, sizes, kept_map, k)


if __name__ == "__main__":
    main()
