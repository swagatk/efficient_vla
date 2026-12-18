"""Design numbers for the pi0.5 P1 protocol (noise_reachability/README.md, "Second VLA: pi0.5").

Assumed success rates are the published 94.2% (arXiv 2611.38676, Table 25, 10 executed actions) and 96.0% (LeRobot
LIBERO docs) plus 97% and 98% as pessimistic cases; outputs are estimates, not results.
    python -S week6/pi05_second_vla/p1_design.py > week6/pi05_second_vla/p1_design.txt
"""
from math import comb


def binom_cdf(k, n, p):
    return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))


N = 300
GATE_LO = 252   # 84.0%: 10 points below the published 94.2%, rounded down to a whole episode
MIN_FAILED = 8  # failed states needed before P2 runs
print(f"P1: {N} episodes; gate >= {GATE_LO} successes ({GATE_LO / N:.1%}); P2 runs if failed states >= {MIN_FAILED}")
for rate in (0.942, 0.96, 0.97, 0.98):
    q = 1 - rate
    print(f"success {rate:.1%}: expected failed {N * q:.1f}; P(failed >= {MIN_FAILED}) = "
          f"{1 - binom_cdf(MIN_FAILED - 1, N, q):.3f}; P(gate fails, successes < {GATE_LO}) = "
          f"{1 - binom_cdf(N - GATE_LO, N, q):.2e}")
