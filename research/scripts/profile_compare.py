import sys, struct
from pathlib import Path
def rd(p):
    b = Path(p).read_bytes(); ver, nl, ne, slots, n = struct.unpack_from("<5I", b, 4)
    return [struct.unpack_from("<HH", b, 24 + 4 * i) for i in range(n)]
a, b = rd(sys.argv[1]), rd(sys.argv[2])
for n in (48, 1000, 5000, 13395, 20000):
    print(n, "overlap", len(set(a[:n]) & set(b[:n])), f"({len(set(a[:n]) & set(b[:n])) / n:.0%})")
