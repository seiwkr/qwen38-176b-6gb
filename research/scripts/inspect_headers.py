from pathlib import Path
from gguf import GGUFReader

def noop_build_tensors(self, start_offs, fields):
    self.tensors = []
    for field in fields:
        _name_len, name_data, _n_dims, dims, raw_dtype, offset_tensor = field.parts
        tensor_name = str(bytes(name_data), encoding='utf-8')
        self.tensors.append((tensor_name, [int(d) for d in dims], int(raw_dtype[0]), int(offset_tensor[0])))
    self.data_offset = start_offs

GGUFReader._build_tensors = noop_build_tensors

p1 = Path(r".\data\gguf_headers\shard1_head.gguf")
p2 = Path(r".\data\gguf_headers\shard2_head.gguf")

r1 = GGUFReader(p1)
print("=== Shard 1 ===")
print("Tensors in shard 1:", len(r1.tensors), "data_offset:", r1.data_offset)
for k in sorted(r1.fields.keys()):
    if "ple" in k or "split" in k or "expert" in k or "block" in k or "arch" in k:
        print(f"  {k} = {r1.fields[k].contents()}")
for t in r1.tensors:
    if "ple" in t[0] or "embd" in t[0]:
        print("  s1 tensor:", t)

r2 = GGUFReader(p2)
print("\n=== Shard 2 ===")
print("Tensors in shard 2:", len(r2.tensors), "data_offset:", r2.data_offset)
for k in sorted(r2.fields.keys()):
    print(f"  field: {k} = {r2.fields[k].contents()}")
for t in r2.tensors:
    print(f"  s2 tensor: {t}")
