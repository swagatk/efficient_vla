"""Power of the pi0 protocol's test (README "Second VLA: pi0"): repeat against sampled, exact stratified, one-sided.

Assumed rates, equal on every state and independent episodes: an estimate, not a measurement of pi0.

    python noise_reachability/calibration/pi0_power.py > week6/pi0_second_vla/power.txt
"""
import random
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stratified_tests import exact_stratified_greater  # noqa: E402

SIMS, ALPHA = 2000, 0.05


@lru_cache(maxsize=None)
def p_value(strata):
    return exact_stratified_greater(strata)


def power(states, n, repeat, sampled, rng):
    def draw(rate):
        return sum(rng.random() < rate for _ in range(n))
    # sorted: the p-value does not depend on the order of the states, so more cache hits
    return sum(p_value(tuple(sorted((draw(repeat), n, draw(sampled), n) for _ in range(states)))) < ALPHA
               for _ in range(SIMS)) / SIMS


if __name__ == "__main__":
    print(f"pass probability at {ALPHA}, {SIMS} simulated runs per cell, seed 0 (an estimate: assumed, equal rates)")
    rng = random.Random(0)
    for states in (4, 6, 8):
        for n in (40, 60):
            for sampled in (0.004, 0.01):
                cells = [f"{r:.3f}: {power(states, n, r, sampled, rng):.2f}" for r in (sampled, 0.02, 0.03, 0.055, 0.08)]
                print(f"{states} states x {n}, sampled {sampled}: repeat " + ", ".join(cells))
