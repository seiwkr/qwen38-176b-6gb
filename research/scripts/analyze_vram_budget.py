"""
Analyze exact byte size of non-MoE (dense) tensors vs MoE expert tensors in Shard 1
to find the exact VRAM budget for RTX 3060 Laptop (6 GB VRAM).
"""
from pathlib import Path
import numpy as np
from gguf import GGUFReader
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType

# Q2_0 = 42 in newer llama.cpp; check or approximate its block size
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

# Sort by offset to get exact byte size of each tensor from offset differences!
ts = sorted(r1.tensors, key=lambda x: x[3])
total_shard1 = 29600159872 - r1.data_offset

dense_bytes = 0
moe_bytes = 0
embd_bytes = 0
output_bytes = 0
per_layer_dense = {}
per_layer_moe = {}

for i, (name, dims, dt, off) in enumerate(ts):
    next_off = ts[i+1][3] if i + 1 < len(ts) else total_shard1
    sz = next_off - off
    if "_exps." in name:
        moe_bytes += sz
        lay = int(name.split(".")[1])
        per_layer_moe[lay] = per_layer_moe.get(lay, 0) + sz
    elif name == "token_embd.weight":
        embd_bytes += sz
    elif name.startswith("output"):
        output_bytes += sz
    else:
        dense_bytes += sz
        if name.startswith("blk."):
            lay = int(name.split(".")[1])
            per_layer_dense[lay] = per_layer_dense.get(lay, 0) + sz

print(f"token_embd.weight : {embd_bytes / (1024**2):.1f} MiB")
print(f"output.*          : {output_bytes / (1024**2):.1f} MiB")
print(f"All 48L Dense/Attn: {dense_bytes / (1024**2):.1f} MiB ({dense_bytes / (1024**3):.2f} GiB)")
print(f"All 48L MoE Exps  : {moe_bytes / (1024**2):.1f} MiB ({moe_bytes / (1024**3):.2f} GiB)")
print(f"Avg Dense / layer : {np.mean(list(per_layer_dense.values())) / (1024**2):.1f} MiB")
print(f"Avg MoE / layer   : {np.mean(list(per_layer_moe.values())) / (1024**2):.1f} MiB")
