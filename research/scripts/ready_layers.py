import json, os
M = r".\models_orig\Qwen3.8-Flash-Next"
ix = json.load(open(M + r"\model.safetensors.index.json"))["weight_map"]
ok = {l.split()[1] for l in open(r".\logs\download_orig.log") if l.startswith(("ok ", "skip "))}
r = [L for L in range(48) if all(ix[f"model.language_model.layers.{L}.mlp.experts.{t}"] in ok for t in ("gate_up_proj", "down_proj"))]
print(r)
