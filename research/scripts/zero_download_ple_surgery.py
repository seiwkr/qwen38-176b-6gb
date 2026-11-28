#!/usr/bin/env python3
"""
zero_download_ple_surgery.py
============================
Surgical PLE (Per-Layer N-gram Embedding) pruning for Split-GGUF Qwen3.8-Flash-Next models
(such as ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF).

Discovery:
  In ISTA-DASLab's split GGUF release:
  - Shard 1 (29.6 GB) holds all 1,223 Transformer & MoE tensors (256 of 512 experts, 1.89 bpw).
  - Shard 2 (28.8 GB) holds ONLY ONE tensor: `per_layer_token_embd.weight` ([160, 320001536], IQ4_NL).

  By combining EnlistedGhost's PLE head-dropping discovery (`surgery_qwen38.py`) with
  ISTA-DASLab's 2-shard separation, we NEVER have to download the 28.8 GB Shard 2!
  Instead:
  - Mode `--ple-keep 0` (100% PLE removal, 0 bytes downloaded from Shard 2):
    Synthesizes a 288-byte Shard 2 GGUF containing 1 all-zero IQ4_NL row,
    and patches 256 bytes in Shard 1's header (`head_offsets` & `head_vocab_sizes`) in 0.01s!
    Total model size drops from 58.4 GB -> 29.6 GB instantly!
  - Mode `--ple-keep 1` (87.5% PLE removal, keeping 1 bigram head + 1 trigram head):
    Downloads ONLY the 2 surviving heads (3.6 GB total via HTTP Range requests) from Shard 2,
    builds a 3.6 GB Shard 2 GGUF, and patches Shard 1's header in-place!
    Total model size drops from 58.4 GB -> 33.2 GB!
"""
import argparse
import shutil
import struct
import urllib.request
from pathlib import Path
import numpy as np
from gguf import GGUFReader, GGUFWriter
from gguf.constants import GGMLQuantizationType

ROW_BYTES = 90  # IQ4_NL: 160 dims / 32 block_size * 18 bytes = 90 bytes/row
SHARD2_DATA_OFFSET = 192  # Verified from shard2_head.gguf

ORIG_OFFSETS = [
    0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
    160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275
]
ORIG_VOCABS = [
    20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
    20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171
]

SHARD2_URL = "https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/resolve/main/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00002-of-00002.gguf"


def plan_heads(keep_per_gram: int):
    per_gram = 8
    n_heads = 16
    n_grams = 2
    keep = {g * per_gram + j for g in range(n_grams) for j in range(keep_per_gram)}

    new_offsets, new_vocabs, segments = [], [], []
    cursor = 0
    for h in range(n_heads):
        if h in keep:
            new_offsets.append(cursor)
            new_vocabs.append(ORIG_VOCABS[h])
            segments.append((ORIG_OFFSETS[h], ORIG_VOCABS[h]))
            cursor += ORIG_VOCABS[h]
        else:
            new_offsets.append(-1)
            new_vocabs.append(1)
    zero_row = cursor
    segments.append(("zero", 1))
    cursor += 1
    new_offsets = [zero_row if o < 0 else o for o in new_offsets]
    return new_offsets, new_vocabs, segments, cursor


def find_array_byte_offset(file_path: Path, key_name: str) -> int:
    """Find the exact byte offset of the 16 uint64 array values for key_name in GGUF header."""
    with open(file_path, "rb") as f:
        header_bytes = f.read(16 * 1024 * 1024)
    key_bytes = key_name.encode("utf-8")
    # In GGUF v3: uint64(len) + key_bytes + uint32(ARRAY=9) + uint32(UINT64=10) + uint64(16)
    pattern = struct.pack("<Q", len(key_bytes)) + key_bytes + struct.pack("<IIQ", 9, 10, 16)
    idx = header_bytes.find(pattern)
    if idx < 0:
        raise RuntimeError(f"Could not find GGUF header pattern for {key_name}")
    return idx + len(pattern)


def patch_shard1_header(shard1_path: Path, new_offsets: list[int], new_vocabs: list[int]):
    off_pos = find_array_byte_offset(shard1_path, "qwen4exp.ple.head_offsets")
    voc_pos = find_array_byte_offset(shard1_path, "qwen4exp.ple.head_vocab_sizes")
    print(f"Patching Shard 1 header in-place: offsets @ byte {off_pos}, vocabs @ byte {voc_pos}")
    with open(shard1_path, "r+b") as f:
        f.seek(off_pos)
        f.write(struct.pack("<16Q", *new_offsets))
        f.seek(voc_pos)
        f.write(struct.pack("<16Q", *new_vocabs))
    print("Shard 1 header patched successfully!")


def build_shard2(shard2_path: Path, segments: list, total_rows: int, shard2_url: str = SHARD2_URL):
    w = GGUFWriter(shard2_path, arch=None)
    w.add_uint16("split.no", 1)
    w.add_uint32("split.tensors.count", 1224)
    w.add_uint16("split.count", 2)

    qtype = GGMLQuantizationType.IQ4_NL
    nb = total_rows * ROW_BYTES
    # add_tensor_info with raw_dtype wants numpy-order shape with last axis in BYTES
    np_shape = [total_rows, ROW_BYTES]
    w.add_tensor_info("per_layer_token_embd.weight", np_shape, np.dtype(np.uint8), nb, raw_dtype=qtype)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()

    fout = w.fout[0]
    align = 32
    pos = fout.tell()
    need = (align - pos % align) % align
    if need:
        fout.write(b"\x00" * need)

    for seg in segments:
        if seg[0] == "zero":
            fout.write(b"\x00" * (seg[1] * ROW_BYTES))
        else:
            start_row, n_rows = seg
            byte_start = SHARD2_DATA_OFFSET + start_row * ROW_BYTES
            byte_len = n_rows * ROW_BYTES
            byte_end = byte_start + byte_len - 1
            print(f"Streaming {byte_len / 1e9:.2f} GB from Shard 2 via HTTP Range ({byte_start}-{byte_end})...")
            req = urllib.request.Request(shard2_url, headers={"Range": f"bytes={byte_start}-{byte_end}"})
            with urllib.request.urlopen(req) as resp:
                rem = byte_len
                while rem > 0:
                    chunk = resp.read(min(16 * 1024 * 1024, rem))
                    if not chunk:
                        raise RuntimeError("Unexpected EOF during HTTP Range stream")
                    fout.write(chunk)
                    rem -= len(chunk)
    fout.close()
    print(f"Built custom Shard 2: {shard2_path} ({shard2_path.stat().st_size / 1e6:.2f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard1", type=Path, required=True, help="Path to Shard 1 GGUF")
    ap.add_argument("--shard2", type=Path, required=True, help="Output path for synthesized Shard 2 GGUF")
    ap.add_argument("--ple-keep", type=int, default=0, choices=range(0, 9),
                    help="Heads per n-gram type to keep (0 = 288-byte zero table, 1 = 3.6 GB, 8 = 28.8 GB original)")
    args = ap.parse_args()

    new_offsets, new_vocabs, segments, total_rows = plan_heads(args.ple_keep)
    print(f"Plan (--ple-keep {args.ple_keep}): total_rows={total_rows} ({total_rows * ROW_BYTES / 1e9:.3f} GB)")
    build_shard2(args.shard2, segments, total_rows)
    patch_shard1_header(args.shard1, new_offsets, new_vocabs)


if __name__ == "__main__":
    main()
