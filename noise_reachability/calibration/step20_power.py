"""Power of step 20's rule (README.md, step 20, draft): exact over both arms' binomial counts; an estimate, not a result.

Both arms run concurrently with N episodes each, pooled over step 18's eight states (per-state differences ignored,
so the stratified test is approximated by the pooled one; slightly optimistic). The constant-offset arm succeeds at
rate p_c; another arm at theta * p_c. For each:

- P(gate): the constant arm has at least GATE successes;
- P(below): gate passes and the one-sided Fisher p (constant above the arm) is under 0.05;
- P(keeps half): gate passes and the rate-ratio interval's lower end is above 0.5 (analyze_step18.ratio_interval).

    python3 -S noise_reachability/calibration/step20_power.py
"""
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analyze_step18 as s18  # noqa: E402
import stratified_tests as st  # noqa: E402

GATE = 10
ALPHA = 0.05
RATES = (0.05, 0.069)            # constant offset: below step 19's 55/800, and step 19's own rate
THETAS = (0.1, 0.25, 0.5, 0.75, 1.0)
NS = (400, 600)
TAIL = 1e-12


def pmf_table(n, p):
    return [(x, comb(n, x) * p ** x * (1 - p) ** (n - x)) for x in range(n + 1)
            if comb(n, x) * p ** x * (1 - p) ** (n - x) > TAIL]


def power(n: int, p_c: float, theta: float) -> tuple[float, float, float]:
    cs, ks = pmf_table(n, p_c), pmf_table(n, theta * p_c)
    gate = below = half = 0.0
    for xc, wc in cs:
        if xc < GATE:
            continue
        gate += wc
        for xk, wk in ks:
            if st.fisher_greater(xc, n, xk, n) < ALPHA:
                below += wc * wk
            if s18.ratio_interval(xk, xc)[0] > s18.KEEP:
                half += wc * wk
    return gate, below, half


def main():
    print(f"gate: constant arm >= {GATE}; below: one-sided Fisher < {ALPHA}; keeps half: ratio interval lower end > "
          f"{s18.KEEP}. Pooled over states; an estimate.")
    for n in NS:
        for p_c in RATES:
            for t in THETAS:
                g, b, h = power(n, p_c, t)
                print(f"N {n} per arm, constant {100 * p_c:.1f}%, other arm theta {t:.2f} ({100 * t * p_c:.2f}%): "
                      f"P(gate) {g:.3f}, P(below) {b:.3f}, P(keeps half) {h:.3f}")


if __name__ == "__main__":
    main()
