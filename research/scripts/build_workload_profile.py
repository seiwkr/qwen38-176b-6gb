"""Rank every (layer, expert) pair by routed frequency in the workload trace; ties and unseen pairs fall back to the
upstream ranking (a small prior), so a short trace cannot reorder the cold tail at random (research note 9-6)."""
import sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, r".\engine_src\tools")
import make_profile as mp
trace, base, out = sys.argv[1], sys.argv[2], sys.argv[3]
prior_w = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
freq = mp.read_trace(trace)
base_pairs = mp.read_profile(base)
n = len(base_pairs)
score = defaultdict(float)
for r, p in enumerate(base_pairs):
    score[(int(p[0]), int(p[1]))] += prior_w * (1.0 - r / n)
tot = sum(freq.values())
for p, c in freq.items():
    score[p] += c
ranked = [p for p, _ in sorted(score.items(), key=lambda kv: -kv[1])]
mp.write_profile(out, ranked)
assert mp.read_profile(out) == ranked
print("wrote", out, len(ranked), "pairs; trace", tot, "routings,", len(freq), "distinct pairs seen")
