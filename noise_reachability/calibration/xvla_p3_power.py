"""Power of X-VLA's constant-noise test (P3: 5 states x 40 episodes per arm) at the rate `sampled` really reached.

Post hoc: the estimate made before the run (pi0_power.py) took `sampled` at 0.4%; it then succeeded in 4 of 200 (2%).
The test is the one of the run, stratified_tests.exact_stratified_greater with `repeat` above `sampled` at 0.05. Rates
are taken as equal across states. The power is computed exactly and not simulated: the test's p depends only on
each state's total of successes and on `repeat`'s sum, so it is enough to go through the states' totals, whose order
does not matter.

    python noise_reachability/calibration/xvla_p3_power.py --out week6/xvla_p3/posthoc_power.txt
"""
import argparse
from collections import Counter
from itertools import combinations_with_replacement
from math import comb, factorial, prod
from pathlib import Path

import numpy as np


def binomial(n, p):
    return np.array([comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)])


def power(states, n, p_repeat, p_sampled, alpha=0.05, tail=1e-7):
    """P(the test passes). Totals per state that are together less likely than about `states` x `tail` are left out,
    which can only lower the result."""
    a, b = binomial(n, p_repeat), binomial(n, p_sampled)
    null, joint, p_total = [], [], []
    for m in range(2 * n + 1):
        ks = range(max(0, m - n), min(n, m) + 1)
        h, j = np.zeros(m + 1), np.zeros(m + 1)              # index: `repeat`'s successes among the state's m
        for k in ks:
            h[k], j[k] = comb(n, k) * comb(n, m - k) / comb(2 * n, m), a[k] * b[m - k]
        null.append(h), joint.append(j), p_total.append(j.sum())
        if m >= n * (p_repeat + p_sampled) and 1 - sum(p_total) < tail:
            break
    out = 0.0
    for totals in combinations_with_replacement(range(len(p_total)), states):
        d0, d1 = np.ones(1), np.ones(1)
        for m in totals:
            d0, d1 = np.convolve(d0, null[m]), np.convolve(d1, joint[m])
        passes = np.cumsum(d0[::-1])[::-1] <= alpha + 1e-12           # p-value of each possible sum for `repeat`
        orders = factorial(states) // prod(factorial(c) for c in Counter(totals).values())
        out += orders * d1[passes].sum()
    return float(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--states", type=int, default=5)
    ap.add_argument("--n", type=int, default=40, help="episodes per state and arm")
    ap.add_argument("--sampled", type=float, nargs="+", default=[0.004, 0.02])
    ap.add_argument("--repeat", type=float, nargs="+", default=[0.02, 0.03, 0.04, 0.06, 0.08])
    a = ap.parse_args(argv)
    lines = ["pass probability at 0.05, computed exactly (post hoc: `sampled` reached 0.02 in the run; assumed, equal rates)"]
    for s in a.sampled:
        cells = ", ".join(f"{r:.3f}: {power(a.states, a.n, r, s, tail=1e-5):.2f}" for r in a.repeat)
        lines.append(f"{a.states} states x {a.n}, sampled {s:.3f}: repeat {cells}")
    Path(a.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
