"""Traffic-weighted expert bit-rate of the Sync-XS SB pack: how many bytes a routed token really moves vs the pack average."""
import sys, collections
sys.path.insert(0, r".\engine_src\tools")
import make_profile as mp
K = {}
for ln in open(r".\sync_strata_lab\models\sync-xs-sb\experts_k.txt"):
    if ln.startswith("#"): continue
    l, e, g, d = map(int, ln.split()); K[(l, e)] = (g - 180, d - 180)
trace = sys.argv[1]
freq = mp.read_trace(trace)
tot = sum(freq.values())
def bits(k): return k[0] + k[0] + k[1]   # gate+up use gu K, down uses d K  (per 4 weights x rows)
hist_pack = collections.Counter(v[0] for v in K.values())
hist_traf = collections.Counter()
for p, c in freq.items(): hist_traf[K[p][0]] += c
n = len(K)
avg_pack = sum(bits(v) for v in K.values()) / n
avg_traf = sum(bits(K[p]) * c for p, c in freq.items()) / tot
print("pack K(gu) histogram:", sorted(hist_pack.items()))
print("traffic K(gu) histogram:", sorted((k, round(v / tot, 3)) for k, v in hist_traf.items()))
print("avg (2*Kgu+Kd) per pack: %.2f  per routed call: %.2f  ratio %.3f" % (avg_pack, avg_traf, avg_traf / avg_pack))
print("distinct pairs seen", len(freq), "routings", tot)
