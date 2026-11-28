"""
Verify byte-exact location of qwen4exp.ple.head_offsets and qwen4exp.ple.head_vocab_sizes
in Shard 1 header so we can patch Shard 1 in-place in 0.01 seconds without copying 29.6 GB!
"""
from pathlib import Path
from gguf import GGUFReader

def noop_build_tensors(self, start_offs, fields):
    self.tensors = []
    self.data_offset = start_offs

GGUFReader._build_tensors = noop_build_tensors

p1 = Path(r".\data\gguf_headers\shard1_head.gguf")
r1 = GGUFReader(p1)

for k in ["qwen4exp.ple.head_offsets", "qwen4exp.ple.head_vocab_sizes"]:
    f = r1.fields[k]
    print(f"Field: {k}")
    print(f"  offset in file: {f.offset}")
    print(f"  types: {f.types}")
    print(f"  data indices: {f.data}")
    for idx, part in enumerate(f.parts):
        print(f"    part[{idx}]: dtype={part.dtype}, shape={part.shape}, val={part}")
