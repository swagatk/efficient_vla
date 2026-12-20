"""Design numbers for the X-VLA P1 protocol (noise_reachability/README.md, "Third VLA: X-VLA, P1").

Assumed success rates: the published 91.0% (arXiv 2611.38676, LIBERO-Long, 10 executed actions) and 95% and 97% as
pessimistic cases (fewer failures); outputs are estimates, not results.
    python -S week6/xvla_third_vla/p1_design.py > week6/xvla_third_vla/p1_design.txt
"""
from math import comb


def binom_cdf(k, n, p):
    return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))


N = 300
GATE_LO = 243   # 81.0%: 10 points below the published 91.0%
MIN_FAILED = 8  # failed states needed before P2 runs (pi0.5's rule)
print(f"P1: {N} episodes; gate >= {GATE_LO} successes ({GATE_LO / N:.1%}); P2 runs if failed states >= {MIN_FAILED}")
for rate in (0.91, 0.95, 0.97):
    q = 1 - rate
    print(f"success {rate:.1%}: expected failed {N * q:.1f}; P(failed >= {MIN_FAILED}) = "
          f"{1 - binom_cdf(MIN_FAILED - 1, N, q):.3f}; P(gate fails, successes < {GATE_LO}) = "
          f"{1 - binom_cdf(N - GATE_LO, N, q):.2e}")
