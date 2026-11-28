#!/usr/bin/env python3
"""
patch_active_experts.py
=======================
In-place GGUF header patcher for `qwen4exp.expert_used_count` (Active Top-K experts per token).

Why this works:
  - By default, Qwen3.8-Flash-Next routes each token to Top-10 experts (`expert_used_count = 10`)
    plus 1 shared expert, reading ~937 MiB of MoE weights from CPU RAM per generated token.
  - Patching `qwen4exp.expert_used_count` in Shard 1's GGUF header (4 bytes at offset 857)
    to K=6 or K=4 directly reduces per-token CPU MoE memory bandwidth and matrix multiplications
    by 40% to 60% in 0.01 seconds, with zero weight modification and instant reversibility (`--top-k 10`).
"""
import argparse
import struct
from pathlib import Path

DEFAULT_SHARD1 = Path(r".\models\Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf")


def find_uint32_kv_offset(file_path: Path, key_name: str) -> tuple[int, int]:
    """Return (byte_offset_of_uint32_value, current_uint32_value) in GGUF v3 header."""
    with open(file_path, "rb") as f:
        header_bytes = f.read(2 * 1024 * 1024)
    key_bytes = key_name.encode("utf-8")
    # GGUF v3 KV entry for UINT32 (type=4): uint64(key_len) + key_bytes + uint32(4) + uint32(val)
    pattern = struct.pack("<Q", len(key_bytes)) + key_bytes + struct.pack("<I", 4)
    idx = header_bytes.find(pattern)
    if idx < 0:
        raise RuntimeError(f"Could not find UINT32 GGUF header key: {key_name}")
    val_offset = idx + len(pattern)
    curr_val = struct.unpack("<I", header_bytes[val_offset:val_offset + 4])[0]
    return val_offset, curr_val


def set_active_experts(shard1_path: Path, top_k: int | None = None) -> int:
    _, total_experts = find_uint32_kv_offset(shard1_path, "qwen4exp.expert_count")
    val_offset, curr_k = find_uint32_kv_offset(shard1_path, "qwen4exp.expert_used_count")
    print(f"[GGUF Header] expert_count = {total_experts}, expert_used_count = {curr_k} (offset {val_offset})")

    if top_k is not None and top_k != curr_k:
        assert 1 <= top_k <= total_experts, f"top_k must be between 1 and {total_experts}"
        with open(shard1_path, "r+b") as f:
            f.seek(val_offset)
            f.write(struct.pack("<I", top_k))
        _, verify_k = find_uint32_kv_offset(shard1_path, "qwen4exp.expert_used_count")
        print(f"[PATCHED] qwen4exp.expert_used_count: {curr_k} -> {verify_k}")
        return verify_k
    return curr_k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard1", type=Path, default=DEFAULT_SHARD1, help="Path to Shard 1 GGUF")
    ap.add_argument("--top-k", type=int, help="New active expert_used_count (default 10; try 8, 6, 4)")
    args = ap.parse_args()
    set_active_experts(args.shard1, args.top_k)


if __name__ == "__main__":
    main()
