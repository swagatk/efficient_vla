"""Independent recount of Stage 2 S4 from the per-episode CSVs, without analyze_stage2_s4.py.

    python week6/noise_reachability_stage2_s4_kaggle/checks/check_s4.py

Totals, the pre-registered tests, and (post hoc, not pre-registered) O against N per state and with each state left out.
"""
import csv
from collections import defaultdict
from pathlib import Path

from scipy.stats import binomtest

RUN = Path(__file__).resolve().parents[1] / "run"
SEEDS = range(3)


def mcnemar(x, y, keys, alternative="two-sided"):
    b, c = sum(x[k] > y[k] for k in keys), sum(x[k] < y[k] for k in keys)
    return b, c, binomtest(b, b + c, 0.5, alternative=alternative).pvalue if b + c else 1.0


def pooled(ev, keys):
    o = [sum(ev[f"O{i}"][k] for k in keys) for i in SEEDS]
    n = [sum(ev[f"N{i}"][k] for k in keys) for i in SEEDS]
    pairs = [mcnemar(ev[f"O{i}"], ev[f"N{i}"], keys) for i in SEEDS]
    b, c = sum(p[0] for p in pairs), sum(p[1] for p in pairs)
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return f"O {o} = {sum(o)}, N {n} = {sum(n)} of {3 * len(keys)}; discordant {b}/{c}, p {p:.3g}"


def main():
    ev = defaultdict(dict)
    for f in sorted(RUN.glob("eval/*/task_*/part*/per_episode_*.csv")):
        policy = f.relative_to(RUN).parts[1]
        for r in csv.DictReader(open(f)):
            k = (int(r["task_id"]), int(r["init_state"]), int(r["seed"]))
            assert k not in ev[policy], (policy, k)
            assert r["success"] == "1" or int(r["steps"]) == 520, (policy, k)
            ev[policy][k] = int(r["success"])
    keys = sorted(ev["base"])
    states = sorted({k[:2] for k in keys})
    assert len(ev) == 7 and all(sorted(v) == keys for v in ev.values())
    assert len(keys) == 256 and {k[2] for k in keys} == set(range(16, 48)) and len(states) == 8
    print("successes of 256:", {p: sum(v.values()) for p, v in sorted(ev.items())})
    for arm in "ON":
        for i in SEEDS:
            b, c, p = mcnemar(ev[f"{arm}{i}"], ev["base"], keys, "greater")
            print(f"{arm}{i} above base: discordant {b}/{c}, one-sided p {p:.3g}")
    print("O against N, all states:", pooled(ev, keys))
    for i in SEEDS:
        b, c, p = mcnemar(ev[f"O{i}"], ev[f"N{i}"], keys)
        print(f"  seed {i}: discordant {b}/{c}, two-sided p {p:.3g}")
    print("Post hoc, not pre-registered:")
    for s in states:
        print(f"  {s[0]}/{s[1]} only:    {pooled(ev, [k for k in keys if k[:2] == s])}")
        print(f"  without {s[0]}/{s[1]}: {pooled(ev, [k for k in keys if k[:2] != s])}")


if __name__ == "__main__":
    main()
