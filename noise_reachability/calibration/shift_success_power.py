#!/usr/bin/env python3
"""Power and level of the two tests of README "Diagnostic: does a noise's push on the hand predict its success?".

Monte Carlo with the tests' own statistics (`analyze_shift_success.permutation_ps`). Only marginal success counts per state are read from
the committed step-16 map (never which noise succeeded); the noises' pushes and their link to success are simulated:
logit P(success of noise k on state s) = a_s + b_k, b_k = id_sd * (sqrt(share) * u_k + sqrt(1 - share) * e_k), u_k a
unit-variance linear function of the true 3-d push, the push measured with reliability `rel`. Pushes and quality are drawn per task
("independent") or once for all four ("shared"): the two extremes; the real case lies between.

    python noise_reachability/calibration/shift_success_power.py --out week6/shift_success/power.txt
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "noise_reachability"))
from analyze_shift_success import NOISE_IDS, RESISTANT, TASKS, other_states, permutation_ps  # noqa: E402

N_IDS = len(NOISE_IDS)
LEVEL = 0.025                                    # the stricter Holm level over the two tests


def marginals():
    """{task: {state: successes of 50}} of the step-16 map: counts only."""
    out = {}
    for t in TASKS:
        for s in range(30):
            k = n = 0
            for f in (ROOT / "week6/noise_reachability_step16_kaggle/run" / f"task_{t}").rglob(f"per_episode_repeat_state{s}.csv"):
                for r in csv.DictReader(open(f)):
                    k, n = k + int(r["success"]), n + 1
            assert n == N_IDS, (t, s, n)
            out.setdefault(t, {})[s] = k
    return out


def draw(counts, states, b, rng):
    """Outcomes (states x ids): each state's difficulty from its count, plus the noises' quality ``b``."""
    k = np.array([counts[s] for s in states])
    a = np.log((k + 0.5) / (N_IDS - k + 0.5))
    return (rng.random((len(states), N_IDS)) < 1 / (1 + np.exp(-(a[:, None] + b)))).astype(float)


def simulate(marg, id_sd, share, rel, shared, rng):
    tasks, true, b = [], None, None
    for t in TASKS:
        if shared and tasks:                     # the same pushes and noise quality on every task
            tasks.append((np.sqrt(rel) * true + np.sqrt(1 - rel) * rng.standard_normal((N_IDS, 3)),
                          draw(marg[t], other_states(t), b, rng), draw(marg[t], RESISTANT[t], b, rng)))
            continue
        true = rng.standard_normal((N_IDS, 3))
        w = rng.standard_normal(3)
        b = id_sd * (np.sqrt(share) * true @ (w / np.linalg.norm(w)) + np.sqrt(1 - share) * rng.standard_normal(N_IDS))
        push = np.sqrt(rel) * true + np.sqrt(1 - rel) * rng.standard_normal((N_IDS, 3))
        tasks.append((push, draw(marg[t], other_states(t), b, rng), draw(marg[t], RESISTANT[t], b, rng)))
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--perms", type=int, default=300)
    a = ap.parse_args()
    marg, rng = marginals(), np.random.default_rng(0)
    lines = [f"{a.sims} simulations x {a.perms} permutations, level {LEVEL}; estimates",
             "resistant states with a success / all, per task: " + ", ".join(
                 f"{t}: {sum(marg[t][s] > 0 for s in RESISTANT[t])}/{len(RESISTANT[t])}" for t in TASKS),
             "id_sd  share  rel   tasks        power T1  power T2"]
    for id_sd, share, rel, shared in [(s, x, r, sh) for sh in (False, True) for s, x, r in
                                      [(1, 0, .9), (.5, .1, .9), (.5, .25, .9), (.5, .5, .9), (1, .1, .9), (1, .25, .9),
                                       (1, .5, .9), (1, .5, .6)]]:
        rs = [permutation_ps(simulate(marg, id_sd, share, rel, shared, rng), a.perms, rng) for _ in range(a.sims)]
        ps = np.array([(r["T1"]["p"], r["T2"]["p"]) for r in rs])
        lines.append(f"{id_sd:<6} {share:<6} {rel:<5} {"shared" if shared else "independent":<12} {(ps[:, 0] <= LEVEL).mean():<9.2f} {(ps[:, 1] <= LEVEL).mean():.2f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
