import sys, numpy as np, torch
sys.path.insert(0, ".")
import pack_decode as P, router_eval as R
layer = int(sys.argv[1]) if len(sys.argv) > 1 else 0
gu, dn = R.layer_tensors(layer)
for e in (0, 5, 77):
    g, u, d = P.decode_expert(layer, e)
    bg = R.bf16_to_f32(gu[e, :640].reshape(-1)).view(640, 2560).numpy()
    bu = R.bf16_to_f32(gu[e, 640:].reshape(-1)).view(640, 2560).numpy()
    bd = R.bf16_to_f32(dn[e].reshape(-1)).view(2560, 640).numpy()
    kg, kd = P.KS[(layer, e)]
    def rel(a, b): return float(np.linalg.norm(a - b) / np.linalg.norm(b))
    def cs(a, b): return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))
    print(f"layer {layer} expert {e} (Kg={kg}, Kd={kd}): rel err gate {rel(g,bg):.3f} up {rel(u,bu):.3f} down {rel(d,bd):.3f} | cos gate {cs(g,bg):.3f} up {cs(u,bu):.3f} down {cs(d,bd):.3f} | norms dec/bf16 gate {np.linalg.norm(g):.2f}/{np.linalg.norm(bg):.2f}")
