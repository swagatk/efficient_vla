"""Stage 2 S4 design input (simulation, no episodes): power of the two pre-registered tests.

Design simulated: 8 trained states x 32 evaluation seeds = 256 paired episodes per policy; policies base, O0-O2, N0-N2.
Test 1 (per training seed i, O_i above base, exact one-sided McNemar at ALPHA) passes if it passes for at least
MIN_SEEDS of the 3 seeds. Test 2 (only if test 1 passes): O against N pooled over the 3 seeds (768 pairs, O_i paired
with N_i by episode), exact two-sided McNemar at ALPHA. Episodes independent, every state at the same rate (states
differ in reality, so these are estimates, not data). Base rate from the committed sampled episodes on the 8 states
(analyze_stage2_s4.base_rate); the N reference rate from step 10's test 1 (N on its trained states, mean of 3 seeds).

    python noise_reachability/calibration/stage2_s4_power.py --out week6/stage2_s4/power.txt
"""
import argparse
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze_stage2_s4 as s4  # noqa: E402

ALPHA = 0.05
MIN_SEEDS = 2
N_EP = 8 * 32
SIMS = 4000
STEP10_REPORT = s4.WEEK6 / "noise_reachability_step10_kaggle" / "run" / "step10_report.txt.json"


def mcnemar_greater(a: int, b: int) -> float:
    n = a + b
    return sum(comb(n, j) for j in range(a, n + 1)) / 2 ** n


def mcnemar_two_sided(a: int, b: int) -> float:
    return min(1.0, 2 * min(mcnemar_greater(a, b), mcnemar_greater(b, a)))


def step10_n_rate() -> float:
    t1 = json.load(open(STEP10_REPORT))["tests"]["test 1"]["per_seed"]
    return sum(v["first"] for v in t1.values()) / sum(v["n"] for v in t1.values())


def simulate(p_base: float, p_o: float, p_n: float, rng) -> tuple[float, float]:
    """(P(test 1 passes), P(test 1 and test 2 pass))."""
    t1 = both = 0
    for _ in range(SIMS):
        base = rng.random(N_EP) < p_base
        o = [rng.random(N_EP) < p_o for _ in range(3)]
        n = [rng.random(N_EP) < p_n for _ in range(3)]
        ok = sum(mcnemar_greater(int((x & ~base).sum()), int((base & ~x).sum())) < ALPHA for x in o) >= MIN_SEEDS
        if ok:
            t1 += 1
            a = sum(int((x & ~y).sum()) for x, y in zip(o, n))
            b = sum(int((y & ~x).sum()) for x, y in zip(o, n))
            both += mcnemar_two_sided(a, b) < ALPHA
    return t1 / SIMS, both / SIMS


def simulate_adapters(p_o: float, p_n: float, sd_adapter: float, sd_state: float, rng) -> tuple[float, float]:
    """Test 2 when trained adapters differ: each adapter's logit shifts by N(0, sd_adapter) as a whole and by
    N(0, sd_state) per state. Returns P(pooled p < ALPHA) and P(that, and all 3 seed pairs in the pooled direction)."""
    pooled = same = 0
    for _ in range(SIMS):
        def arm(p):
            z = np.log(p / (1 - p)) + rng.normal(0, sd_adapter, (3, 1)) + rng.normal(0, sd_state, (3, 8))
            return rng.random((3, 8, 32)) < (1 / (1 + np.exp(-z)))[:, :, None]
        o, n = arm(p_o), arm(p_n)
        a, b = int((o & ~n).sum()), int((n & ~o).sum())
        if mcnemar_two_sided(a, b) < ALPHA:
            pooled += 1
            d = o.sum((1, 2)).astype(int) - n.sum((1, 2)).astype(int)
            same += bool((d > 0).all() or (d < 0).all())
    return pooled / SIMS, same / SIMS


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=None)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    x, n = s4.base_rate()
    p_base = x / n
    p_n10 = step10_n_rate()
    lines = [f"Stage 2 S4 power (simulation, {SIMS} runs per row, seed {a.seed}; estimates)",
             f"base rate on the 8 states, committed sampled episodes: {x}/{n} = {p_base:.4f}",
             f"step 10 N on its trained states (3 seeds): {p_n10:.3f}",
             "p_O   p_N   P(test 1)  P(test 2 | as run: both pass)"]
    for p_n in (round(p_n10, 3), 0.20):
        for p_o in sorted({0.01, 0.02, 0.05, 0.10, 0.20, 0.30, p_n, 0.50}):
            t1, both = simulate(p_base, p_o, p_n, rng)
            lines.append(f"{p_o:.3f} {p_n:.3f} {t1:.3f}      {both:.3f}")
    lines += ["test 2 with differences between adapters (assumed logit SDs; not measured for S4):",
              "p_O   p_N   SD adapter  SD state  P(pooled p < 0.05)  P(and all 3 seed pairs agree in direction)"]
    for p_o in (round(p_n10, 3), 0.30, 0.20):
        for sd_a, sd_s in ((0, 0), (0, 0.3), (0, 0.5), (0.3, 0), (0.3, 0.5)):
            x2, x3 = simulate_adapters(p_o, round(p_n10, 3), sd_a, sd_s, rng)
            lines.append(f"{p_o:.3f} {p_n10:.3f} {sd_a:<11} {sd_s:<9} {x2:.3f}               {x3:.3f}")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
