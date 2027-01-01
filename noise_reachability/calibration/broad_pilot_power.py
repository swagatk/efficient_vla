"""Power of the broad-distillation pilot's two tests (README, "Broad distillation pilot"); a simulation, not a result.

Four tasks x 50 official initial states x k episodes per policy, 3 adapters per arm. The test, as the protocol fixes it:
per state, the arm's success rate averaged over its adapters minus the comparison's; one-sided sign-flip test over the
200 states at 0.05 (here by its normal approximation), and the difference is positive for each of the 3 training seeds.

Assumed: a state's base rate is Beta-distributed around its task's rate in the census's base run, with the spread between
states measured on step 13's base episodes; an arm shifts each state's logit by a common amount plus N(0, 1) per state,
each adapter by N(0, sd) as a whole and N(0, 0.3) per state. `gain` is the mean shift in success rate.

    python noise_reachability/calibration/broad_pilot_power.py --out week6/broad_pilot/power.txt
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = {0: 8 / 30, 4: 11 / 30, 6: 15 / 30, 8: 13 / 30}            # census base run: T2b_census_by_task.md, 30 minus failed
STATES, SEEDS = 50, 3


def expit(x):
    return 1 / (1 + np.exp(-x))


def concentration(groups):
    """Beta concentration a + b by moments from {task: [(successes, episodes) per state]}, equal episodes per state."""
    num = den = 0.0
    for counts in groups.values():
        k, n = np.array(counts, float).T
        assert len(set(n)) == 1 and n[0] > 1
        m, n0 = k.sum() / n.sum(), n[0]
        between = np.var(k / n, ddof=1)
        icc = (between / (m * (1 - m)) - 1 / n0) / (1 - 1 / n0)
        num, den = num + icc * len(k), den + len(k)
    icc = num / den
    return (1 - icc) / icc


def step13_base():
    """{task: [(successes, episodes) per state]} of step 13's base episodes on initial states 30-49."""
    out = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for f in sorted((ROOT / "week6/noise_reachability_step13_colab/run/eval/base").rglob("per_episode_base.csv")):
        for r in csv.DictReader(f.open()):
            c = out[int(r["task_id"])][int(r["init_state"])]
            c[0], c[1] = c[0] + int(r["success"]), c[1] + 1
    return {t: [tuple(c) for c in s.values()] for t, s in out.items()}


def shift_for(gain, logit, noise):
    lo, hi = -6.0, 6.0
    base = expit(logit).mean()
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if expit(logit + mid + noise).mean() - base < gain else (lo, mid)
    return (lo + hi) / 2


def passes(arm, other):
    """arm: runs x seeds x states rates; other: the same, or runs x 1 x states."""
    d = arm - other
    s = d.mean(1)
    z = s.sum(1) / np.sqrt(np.maximum((s ** 2).sum(1), 1e-12))      # sign-flip null: mean 0, variance sum of squares
    return (z > 1.6449) & (d.mean(2) > 0).all(1)


def power(k, gain, kappa, adapter_sd, against="base", other_gain=0.0, sims=1500, seed=0):
    rng = np.random.default_rng(seed)
    p = np.concatenate([rng.beta(m * kappa, (1 - m) * kappa, (sims, STATES)) for m in BASE.values()], 1).clip(1e-4, 1 - 1e-4)
    logit = np.log(p / (1 - p))

    def arm(g):
        per_state = rng.normal(0, 1, logit.shape)
        mu = shift_for(g, logit, per_state)
        e = rng.normal(0, adapter_sd, (sims, SEEDS, 1)) + rng.normal(0, 0.3, (sims, SEEDS, logit.shape[1]))
        return rng.binomial(k, expit((logit + mu + per_state)[:, None] + e)) / k
    a = arm(gain)
    b = rng.binomial(k, p)[:, None] / k if against == "base" else arm(other_gain)
    return passes(a, b).mean()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    counts = step13_base()
    kappa = concentration(counts)
    n = sum(c[1] for s in counts.values() for c in s)
    lines = ["simulated probability of passing (an estimate; 1500 runs per cell, seed 0)",
             f"spread between states from step 13's {n} base episodes on {sum(map(len, counts.values()))} states: a + b = {kappa:.2f}"]
    for k in (2, 3, 4):
        for sd in (0.0, 0.3):
            cells = ", ".join(f"{g:+.2f}: {power(k, g, kappa, sd):.2f}" for g in (0, 0.03, 0.05, 0.08, 0.10, 0.15))
            lines.append(f"test 1, arm against base, k = {k}, adapter sd {sd}: gain {cells}")
    for k in (2, 3, 4):
        for sd in (0.0, 0.3):
            cells = ", ".join(f"{g:+.2f}: {power(k, 0.05 + g, kappa, sd, 'arm', 0.05):.2f}" for g in (0, 0.03, 0.05, 0.08, 0.10))
            lines.append(f"test 2, S against O (O at +0.05 over base), k = {k}, adapter sd {sd}: S minus O {cells}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
