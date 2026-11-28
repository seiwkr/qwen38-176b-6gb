"""
Inspect the exact shape and quantization type of blk.*.ffn_*_exps.weight
and blk.*.ffn_gate_inp.weight in Shard 1 to verify how easy it is to prune
256 experts -> 128 or 160 experts directly in GGUF!
"""
from pathlib import Path
from gguf import GGUFReader

p1 = Path(r".\data\gguf_headers\shard1_head.gguf")

def noop_build_tensors(self, start_offs, fields):
    self.tensors = []
    for field in fields:
        _name_len, name_data, _n_dims, dims, raw_dtype, offset_tensor = field.parts
        tensor_name = str(bytes(name_data), encoding='utf-8')
        self.tensors.append((tensor_name, [int(d) for d in dims], int(raw_dtype[0]), int(offset_tensor[0])))
    self.data_offset = start_offs

GGUFReader._build_tensors = noop_build_tensors
r1 = GGUFReader(p1)

for name, dims, dt, off in r1.tensors:
    if name.startswith("blk.0.ffn") or name.startswith("blk.1.ffn"):
        print(f"  {name:30s}: dims={dims}, dtype_enum={dt}, offset={off}")
