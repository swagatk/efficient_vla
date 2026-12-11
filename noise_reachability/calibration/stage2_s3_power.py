"""Stage 2 S3 design input (simulation, no episodes): power and size of T1, the state-clustered sign-flip test of "a
hit noise succeeds more often than its matched control on the same perturbed scenes".

Design simulated: analyze_stage2_s3.design(), 52 (hit, matched control) pairs on 16 resistant states, all assumed
valid; K perturbed scenes per pair at one scale, each run with the hit and with the control. Per state d_s = hit
successes - control successes over its pairs and scenes; T1 is the one-sided sign-flip test of sum d_s over states at
ALPHA. Control rate p0 = the mean success rate of the step-16-id hits on their task's other resistant map states (their
matched controls share it by construction), read from the committed tables. Hit rate per state from Beta(mean p1,
concentration CONC), so states differ. The "size" row has p1 = p0: how often T1 passes when hits are no better than
their controls. Estimates, not data.

    python noise_reachability/calibration/stage2_s3_power.py --out week6/stage2_s3/power.txt
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze_stage2_s3 as s3  # noqa: E402

CONC = 4.0
FLIPS = 4000
SIMS = 1000
ALPHA = s3.ALPHA


def pairs_per_state() -> list[int]:
    return sorted(Counter((t, s) for t, s, _, _ in s3.design()).values(), reverse=True)


def control_rate() -> float:
    """Mean other-state rate of the step-16-id tested hits, from the committed tables."""
    m16, _ = s3._tables(s3.STEP16_TABLE, s3.S2_TABLE)
    r = [s3.other_rate(m16, t, s, k) for t, s, k, _ in s3.design() if k in s3.STEP16_IDS]
    return sum(r) / len(r)


def sign_flip_p(d, rng, flips=FLIPS):
    d = np.asarray(d, float)
    signs = rng.choice([-1.0, 1.0], size=(flips, len(d)))
    return (1 + np.sum(signs @ d >= d.sum())) / (flips + 1)


def power(p1, k, rng, per_state, p0, conc=CONC, sims=SIMS):
    wins = 0
    for _ in range(sims):
        d = []
        for h in per_state:
            q = rng.beta(p1 * conc, (1 - p1) * conc)
            d.append(rng.binomial(h * k, q) - rng.binomial(h * k, p0))
        wins += sign_flip_p(d, rng) < ALPHA
    return wins / sims


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    per, p0 = pairs_per_state(), control_rate()
    lines = [f"Stage 2 S3 power (simulation, seed {a.seed}, {SIMS} runs each): state-clustered sign-flip test at "
             f"{ALPHA}, {sum(per)} pairs on {len(per)} states {per}, control rate {p0:.3f}, hit rates "
             f"Beta(mean, concentration {CONC}) per state.",
             "hit rate | K=2 | K=4 | K=8"]
    for label, p1 in [(f"{p0:.3f} (size)", p0)] + [(f"{x:.2f}", x) for x in (0.20, 0.25, 0.30, 0.35)]:
        lines.append(f"{label} | " + " | ".join(f"{power(p1, k, rng, per, p0):.3f}" for k in (2, 4, 8)))
    text = "\n".join(lines)
    print(text)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
