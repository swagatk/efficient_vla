"""Design numbers for the X-VLA base run and census protocol (noise_reachability/README.md, "Diagnostic: X-VLA's base
run and census"). Everything but the last block is an estimate, not a result; the last block reads the committed
noise-sensitivity run 1 (commanded actions, 30 observations x 32 noises).
    python -S week6/xvla_third_vla/census_design.py > week6/xvla_third_vla/census_design.txt
"""
import json
from collections import defaultdict
from math import comb
from pathlib import Path

ALPHA = 0.05
SEC_PER_STEP = 0.0793   # pi0's P0 of record, L4, per process with two at once; X-VLA is smaller and not timed
LOAD_MIN = 2.7          # pi0's load per process; X-VLA's is not timed
PROCS = 2


def tail(k, n, p):
    """P(X >= k), X ~ Binomial(n, p)."""
    return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))


def threshold(n):
    """Smallest k with P(X >= k | 0.5) <= ALPHA (by symmetry n - k is the mirrored threshold)."""
    return next((k for k in range(n + 1) if tail(k, n, 0.5) <= ALPHA), None)


def hours(failed):
    steps = failed * (32 * 520 + 800)
    loads = failed * 5   # first part 1, second part 3, the 800-step rerun 1
    return steps * SEC_PER_STEP / PROCS / 3600, loads * LOAD_MIN / PROCS / 60


def main():
    print("Reading: most survive if k of n failed states at 0 of 32 has one-sided exact p <= 0.05 against one half")
    for n in (8, 15, 27, 40, 57):
        k = threshold(n)
        power = ", ".join(f"{s:.0%}: {tail(k, n, s):.2f}" for s in (0.6, 0.7, 0.8, 0.9))
        print(f"  n = {n}: 'most survive' needs k >= {k}, 'most rescued' k <= {n - k}; P('most survive') at true share {power}")
    print("Cost upper estimate after P1 (every state at 0 of 8, every episode at its limit):")
    for n in (27, 57):
        e, l = hours(n)
        print(f"  {n} failed states: {n * 32} census episodes + {n} reruns, {e:.1f} h episodes + {l:.1f} h loading = {e + l:.1f} h")
    print(f"Last screen id at 57 failed states: {80000 + 40 * 56 + 31}")
    path = Path(__file__).resolve().parent / "noise_sensitivity_run1/xvla/actions.jsonl"
    obs = defaultdict(list)
    for line in path.read_text().splitlines():
        r = json.loads(line)
        obs[r["task_id"], r["step"]].append(r["actions"])
    distinct = [len({json.dumps(a) for a in v}) for v in obs.values()]
    print(f"Run 1, X-VLA: {len(obs)} observations; distinct commanded chunks of 32 noises: min {min(distinct)}, max {max(distinct)}")


if __name__ == "__main__":
    main()
