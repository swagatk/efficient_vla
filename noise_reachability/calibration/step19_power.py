"""Power of step 19's rule (README.md, step 19): exact over the offset arm's binomial count; an estimate, not a result.

The reference is fixed: step 18's committed `repeat`, 50 of 800 on the eight states. An offset arm succeeds at theta
times that rate (pooled; per-state differences ignored, so slightly optimistic). For one scale on its own: P(below),
the one-sided Fisher p under 0.025 (Holm's first level of two), and P(keeps half), the rate-ratio interval's lower end
above 0.5. Both scales together are not modelled: they share ids, so their counts are correlated.

    python3 -S noise_reachability/calibration/step19_power.py
"""
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analyze_step7 import fisher_greater  # noqa: E402
import analyze_step18 as s18  # noqa: E402

X_REF, N = 50, 800
THETAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def pmf(x, n, p):
    return comb(n, x) * p ** x * (1 - p) ** (n - x)


def power(theta: float) -> tuple[float, float]:
    p = theta * X_REF / N
    below = half = 0.0
    for x in range(0, 200):
        w = pmf(x, N, p) if p > 0 else float(x == 0)
        if fisher_greater(X_REF, x, N) < 0.025:
            below += w
        if s18.ratio_interval(x, X_REF)[0] > s18.KEEP:
            half += w
    return below, half


def main():
    print(f"reference {X_REF}/{N} (step 18 repeat); one scale, Fisher at 0.025, keeps half at lower end > {s18.KEEP}")
    for t in THETAS:
        b, h = power(t)
        print(f"theta {t:.2f} (offset rate {100 * t * X_REF / N:.2f}%): P(below) {b:.3f}, P(keeps half) {h:.3f}")


if __name__ == "__main__":
    main()
