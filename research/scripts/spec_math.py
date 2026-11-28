"""Information-theoretic model of speculative decoding on this machine (research note 9-23).
 acceptance per position  beta = E[sum_x min(p(x), q(x))] = 1 - E[TV(p,q)]      (p target, q drafter)
 tokens per window (n rows, i.i.d. beta)   A(n) = (1 - beta^n) / (1 - beta)
 window time (measured, linear in rows)    T(n) = a + b*n                          (ms)
 throughput  S = 1000 * A(n) / T(n);  required drafter divergence: Pinsker  TV <= sqrt(KL/2)  =>  KL <= 2*(1-beta)^2
"""
import math
# calibration: chat window 41.9 ms at n=3 rows (assumed), copy window 108 ms at n=12 rows (note 9-4)
n1, t1, n2, t2 = 3, 41.9, 12, 108.0
b = (t2 - t1) / (n2 - n1); a = t1 - b * n1
print(f"T(n) = {a:.1f} + {b:.2f} n ms")
def A(beta, n): return n if beta >= 1 else (1 - beta ** n) / (1 - beta)
def best(beta, a, b):
    return max(((1000 * A(beta, n) / (a + b * n)), n) for n in range(1, 33))
print("\nbeta  best n  tok/s   tok/window  max KL (Pinsker, nats)")
for beta in (0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95):
    s, n = best(beta, a, b)
    print(f"{beta:.2f}  {n:5d}  {s:6.1f}  {A(beta, n):8.2f}   {2 * (1 - beta) ** 2:.4f}")
# what fixed cost a would make 70 reachable at beta = 0.7, 0.8
for beta in (0.7, 0.8):
    for a2 in (a, 0.75 * a, 0.5 * a):
        s, n = best(beta, a2, b); print(f"beta {beta}: a={a2:.1f} ms -> {s:.1f} tok/s (n={n})")
# beta needed for 70 tok/s as a function of (a, b)
def need(a, b):
    lo, hi = 0.0, 0.999
    for _ in range(60):
        m = (lo + hi) / 2
        if best(m, a, b)[0] >= 70: hi = m
        else: lo = m
    return hi
print(f"\nbeta needed for 70 tok/s: now {need(a,b):.3f}; a x0.75 {need(.75*a,b):.3f}; b x0.7 {need(a,.7*b):.3f}; both {need(.75*a,.7*b):.3f}")
# current: 1.66 tok/window  -> implied beta at n=3
lo, hi = 0.0, 1.0
for _ in range(60):
    m = (lo + hi) / 2
    if A(m, 3) < 1.66: lo = m
    else: hi = m
print(f"implied beta for 1.66 tok/window at n=3: {lo:.3f}")
