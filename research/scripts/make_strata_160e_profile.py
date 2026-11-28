#!/usr/bin/env python3
"""
make_strata_160e_profile.py
===========================
Synthesizes a valid `48xK` (e.g. `48x160`) Strata expert profile (`STRP` v1 binary format)
from `expert-profile-coder.bin` (`48x256`) matching the exact K kept experts per layer
in `Qwen3.8-Flash-Next-Coder-160E-00001-of-00002.gguf`.

Binary format of `STRP` v1 (`expert-profile-coder.bin`):
  - Header (24 bytes): `<4s5I` = (`b"STRP"`, 1, n_layers, n_experts, total_experts, total_experts)
  - Array 0 (`total_experts * 4` bytes): `uint16[total_experts, 2]` of `(layer_idx, expert_idx)`
    ordered from rank 0 (hottest expert globally) to rank `total_experts - 1` (coldest).
  - Array 1 (`total_experts * 4` bytes): `uint32[total_experts]` inverse permutation where
    `array1[layer * n_experts + expert] = rank`.
"""
import struct
from pathlib import Path
import numpy as np

from gguf_expert_pruner import rank_experts_by_strata_profile

ORIG_PROFILE = Path(r".\data\profiles\expert-profile-coder.bin")
OUT_PROFILE = Path(r".\data\profiles\expert-profile-160e.bin")
KEEP_K = 160


def main():
    kept_map = rank_experts_by_strata_profile(ORIG_PROFILE, KEEP_K)

    # Build lookup: per layer, map old_expert_idx -> new_expert_idx (0..K-1)
    old_to_new = {}
    for lay, kept_arr in kept_map.items():
        old_to_new[lay] = {int(old_e): new_e for new_e, old_e in enumerate(kept_arr)}

    b = ORIG_PROFILE.read_bytes()
    magic, ver, n_layers, n_exp_orig, n0, n1 = struct.unpack("<4s5I", b[:24])
    assert magic == b"STRP" and n_layers == 48 and n_exp_orig == 256

    u16_orig = np.frombuffer(b[24:24 + n0 * 4], dtype=np.uint16).reshape(n0, 2)

    # Filter Array 0 to kept experts while preserving exact global hotness rank order!
    filtered_pairs = []
    for lay_u16, exp_u16 in u16_orig:
        lay = int(lay_u16)
        old_e = int(exp_u16)
        if old_e in old_to_new[lay]:
            new_e = old_to_new[lay][old_e]
            filtered_pairs.append((lay, new_e))

    total_new = n_layers * KEEP_K
    assert len(filtered_pairs) == total_new, f"Expected {total_new} pairs, got {len(filtered_pairs)}"

    arr0 = np.array(filtered_pairs, dtype=np.uint16)
    # Build inverse permutation Array 1: arr1[lay * KEEP_K + new_e] = rank
    arr1 = np.empty(total_new, dtype=np.uint32)
    for rank, (lay, new_e) in enumerate(filtered_pairs):
        arr1[lay * KEEP_K + new_e] = rank

    # Verify permutations
    flat0 = arr0[:, 0].astype(np.uint32) * KEEP_K + arr0[:, 1].astype(np.uint32)
    assert np.array_equal(np.sort(flat0), np.arange(total_new))
    assert np.array_equal(np.sort(arr1), np.arange(total_new))
    assert np.all(arr1[flat0] == np.arange(total_new))

    header = struct.pack("<4s5I", b"STRP", 1, n_layers, KEEP_K, total_new, total_new)
    OUT_PROFILE.write_bytes(header + arr0.tobytes() + arr1.tobytes())
    print(f"[OK] Wrote {OUT_PROFILE} ({OUT_PROFILE.stat().st_size} bytes) for 48x{KEEP_K} model!")


if __name__ == "__main__":
    main()
