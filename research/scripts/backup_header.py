import struct
from pathlib import Path

p = Path(r".\models\Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf")
bak = Path(r".\models\shard1_original_header_4KB.bin")

with open(p, "rb") as f:
    bak.write_bytes(f.read(4096))
print(f"Backed up original 4KB header to {bak}")
