"""
Zero-Download PLE Surgery for ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF
================================================================================
Shard 2 (28.8 GB) contains ONLY `per_layer_token_embd.weight` (shape=[160, 320001536], type=IQ4_NL=20).
Instead of downloading 28.8 GB of Shard 2 and throwing away 87.5% (or 100%) of it,
we can:
  - For --ple-keep 0 (100% PLE ablation, 0 bytes downloaded from Shard 2!):
    Generate a valid Shard 2 GGUF locally (~256 bytes!) containing 1 all-zero row of IQ4_NL (90 bytes),
    and patch Shard 1's `qwen4exp.ple.head_offsets` = [0]*16 and `qwen4exp.ple.head_vocab_sizes` = [1]*16!
  - For --ple-keep 1 (87.5% PLE ablation, keep Head 0 [bigram] & Head 8 [trigram]):
    Fetch ONLY the two needed byte ranges from Shard 2 via HTTP Range (3.6 GB instead of 28.8 GB!),
    write the compact Shard 2 (3.6 GB), and patch Shard 1's metadata!
"""
import argparse
import struct
from pathlib import Path
from gguf import GGUFWriter, GGUFValueType
from gguf.constants import GGMLQuantizationType
import numpy as np

# IQ4_NL: block_size=32, type_size=18 bytes -> 160 elements = 5 blocks = 90 bytes per row
ROW_BYTES = 90
HEAD_DIM = 160

ORIG_OFFSETS = [0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
                160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275]
ORIG_VOCABS  = [20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
                20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171]

def build_zero_shard2(out_path: Path):
    """Build a tiny 1-row all-zero Shard 2 GGUF (~300 bytes) for --ple-keep 0."""
    w = GGUFWriter(out_path, arch=None)
    # Shard 2 in split GGUF only has split.no, split.tensors.count, split.count
    w.add_uint16("split.no", 1)
    w.add_uint32("split.tensors.count", 1224)
    w.add_uint16("split.count", 2)

    qtype = GGMLQuantizationType.IQ4_NL
    n_rows = 1
    nb = n_rows * ROW_BYTES
    np_shape = [n_rows, ROW_BYTES]
    w.add_tensor_info("per_layer_token_embd.weight", np_shape, np.dtype(np.uint8), nb, raw_dtype=qtype)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    w.write_tensor_data(np.zeros((n_rows, ROW_BYTES), dtype=np.uint8))
    w.close()
    print(f"Created 0-PLE Shard 2: {out_path} ({out_path.stat().st_size} bytes)")

if __name__ == "__main__":
    out = Path(r".\test_zero_shard2.gguf")
    build_zero_shard2(out)
