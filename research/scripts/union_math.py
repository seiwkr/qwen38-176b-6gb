"""Expert-union growth |U_n| of consecutive rows in one layer, from a --dump-routing trace (note 9-25).
Records are (layer, ids[10]) in groups of one window's rows per layer; weights are not recorded (all 0)."""
import struct, sys, collections, statistics as st
b = open(sys.argv[1], "rb").read(); off = 0; recs = []
while off + 8 <= len(b):
    l, k = struct.unpack_from("<ii", b, off); off += 8
    ids = struct.unpack_from("<%di" % k, b, off); off += 8 * k
    recs.append((l, frozenset(ids)))
groups = []; cur = []
for l, s in recs:
    if cur and cur[-1][0] != l: groups.append(cur); cur = []
    cur.append((l, s))
groups.append(cur)
bysize = collections.defaultdict(list)
for g in groups: bysize[len(g)].append([s for _, s in g])
print("group sizes:", sorted((n, len(v)) for n, v in bysize.items())[:12])
for n in sorted(bysize):
    if len(bysize[n]) < 200 or n > 32: continue
    gs = bysize[n]
    # |U_m| for the first m rows
    res = []
    for m in range(1, n + 1):
        res.append(st.mean(len(frozenset().union(*g[:m])) for g in gs))
    print(f"window rows n={n}: groups={len(gs)}  E|U_m|(m=1..{min(n,8)}):", " ".join(f"{x:.1f}" for x in res[:8]),
          f"| marginal: {' '.join(f'{res[i]-res[i-1]:.1f}' for i in range(1, min(n,8)))}")
# adjacent-token overlap in decode (n=3)
