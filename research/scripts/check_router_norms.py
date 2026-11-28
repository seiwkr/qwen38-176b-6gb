"""
Inspect the router gate weights `blk.*.ffn_gate_inp.weight` (BF16, dims=[2560, 256])
in Shard 1 to see if we can rank the 256 experts by router L2 norm (or if ISTA-DASLab sorted them).
"""
from pathlib import Path
import numpy as np
from gguf import GGUFReader

p1 = Path(r".\models\Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf")

def noop_build_tensors(self, start_offs, fields):
    self.tensors = []
    for field in fields:
        _name_len, name_data, _n_dims, dims, raw_dtype, offset_tensor = field.parts
        tensor_name = str(bytes(name_data), encoding='utf-8')
        self.tensors.append((tensor_name, [int(d) for d in dims], int(raw_dtype[0]), int(offset_tensor[0])))
    self.data_offset = start_offs

GGUFReader._build_tensors = noop_build_tensors
r1 = GGUFReader(p1)

with open(p1, "rb") as f:
    for name, dims, dt, off in r1.tensors:
        if name in ("blk.0.ffn_gate_inp.weight", "blk.1.ffn_gate_inp.weight", "blk.24.ffn_gate_inp.weight"):
            # BF16: 2560 * 256 * 2 bytes = 1,310,720 bytes
            f.seek(r1.data_offset + off)
            raw = np.frombuffer(f.read(2560 * 256 * 2), dtype=np.uint16)
            # Convert BF16 to FP32 by shifting left 16 bits
            fp32 = (raw.astype(np.uint32) << 16).view(np.float32).reshape(256, 2560)
            norms = np.linalg.norm(fp32, axis=1)
            print(f"{name}: min_norm={norms.min():.4f}, max_norm={norms.max():.4f}, mean={norms.mean():.4f}")
            top5 = np.argsort(norms)[::-1][:5]
            bot5 = np.argsort(norms)[:5]
            print(f"  Top-5 expert indices by router L2 norm: {top5} -> {norms[top5].round(3)}")
            print(f"  Bot-5 expert indices by router L2 norm: {bot5} -> {norms[bot5].round(3)}")
