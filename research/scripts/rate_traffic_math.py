"""Rate-distortion allocation vs the real traffic (note 9-24).
 Time cost  = sum_i f_i * bytes_i(R_i)      (f_i = routed calls of expert i, from the workload trace)
 Quality    = sum_i f_i * s_i * D_i(R_i),  D(R) = sigma_i^2 * 2^(-2R)   (Gaussian rate-distortion; per-use error energy)
 Lagrangian: d/dR_i [ f_i*s_i*sigma_i^2*2^(-2R_i) + lam*f_i*R_i ] = 0   =>  R_i = 0.5*log2( 2 ln2 * s_i*sigma_i^2 / lam )
 f_i cancels: the optimal rate does NOT depend on how often an expert is used, only on s_i*sigma_i^2.
"""
import sys, math, collections
sys.path.insert(0, r".\engine_src\tools")
import make_profile as mp
K = {}
for ln in open(r".\sync_strata_lab\models\sync-xs-sb\experts_k.txt"):
    if ln.startswith("#"): continue
    l, e, g, d = map(int, ln.split()); K[(l, e)] = g - 180
freq = mp.read_trace(r".\results\routing_workload_merged.bin")
pairs = sorted(K, key=lambda p: -freq.get(p, 0))
N = len(pairs); tot = sum(freq.values())
print("decile  share_of_calls  mean_K(gu)  mean_bpw")
for d in range(10):
    seg = pairs[d * N // 10:(d + 1) * N // 10]
    share = sum(freq.get(p, 0) for p in seg) / tot
    mk = sum(K[p] for p in seg) / len(seg)
    print(f"{d+1:5d}  {share:12.3f}  {mk:10.2f}  {mk/4:8.2f}")
xs = [math.log(freq.get(p, 0) + 1) for p in pairs]; ys = [K[p] for p in pairs]
mx, my = sum(xs) / N, sum(ys) / N
c = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
print(f"corr(K, log(1+calls)) = {c:.3f}")
# per-layer: how K varies with layer (sensitivity proxy)
bl = collections.defaultdict(list)
for (l, e), k in K.items(): bl[l].append(k)
print("mean K by layer:", " ".join(f"{sum(v)/len(v):.1f}" for l, v in sorted(bl.items())))
# roofline (single token, no speculation)
dense_gib, bw = 2.43 + 0.34 + 0.62, 280.0
t_dense = dense_gib * 1.0737 / bw * 1000
calls_per_tok = 48 * 10 / 1  # top-10 of 48 layers (R4/Rs skipping lowers it)
avg_bytes = 1_380_000 * (1.42 / 1.43)  # placeholder order of magnitude
print(f"roofline: dense read {t_dense:.1f} ms/token (at {bw:.0f} GB/s effective)")
