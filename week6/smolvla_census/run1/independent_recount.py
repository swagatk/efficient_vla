"""Recount the SmolVLA census from raw CSVs: own screen order, ids, counts and stratified test. No repo code.

Run: python -I week6/smolvla_census/run1/independent_recount.py week6/smolvla_census/run1
"""
import csv, glob, json, os, sys
import numpy as np
from scipy.stats import beta, hypergeom

z = sys.argv[1]
nread = 0
def rows(f):
    global nread
    rs = list(csv.DictReader(open(f)))
    nread += len(rs)
    for r in rs:   # success = 1 exactly when the episode ended before 520 steps
        assert (r["success"] == "1") == (int(r["steps"]) < 520), (f, r)
    return rs
def cp(x, n):
    lo = 0.0 if x == 0 else beta.ppf(0.025, x, n - x + 1)
    hi = 1.0 if x == n else beta.ppf(0.975, x + 1, n - x)
    return f"{100*lo:.1f}-{100*hi:.1f}%"
def rounds(by):
    out, k = [], 0
    while any(k < len(v) for v in by.values()):
        out += [(t, sorted(by[t])[k]) for t in sorted(by) if k < len(by[t])]
        k += 1
    return out
def count(path, seeds, t, s):
    rs = rows(path)
    assert sorted(int(r["seed"]) for r in rs) == sorted(seeds), path
    assert all(int(r["init_state"]) == s and int(r["task_id"]) == t for r in rs), path
    return sum(int(r["success"]) for r in rs)

failed, per = {}, []
for t in range(10):
    rs = rows(f"{z}/p1/task_{t}/per_episode_base.csv")
    assert sorted(int(r["init_state"]) for r in rs) == list(range(30))
    assert {int(r["seed"]) for r in rs} == {71000 + t}
    per.append(sum(int(r["success"]) for r in rs))
    f = [int(r["init_state"]) for r in rs if r["success"] == "0"]
    if f:
        failed[t] = f
print(f"P1: {sum(per)}/300 ({cp(sum(per), 300)}), per task {per}")
order = rounds(failed)
n = len(order)
zero8, zero32, second_hits = [], [], {}
for i, (t, s) in enumerate(order):
    base = 1000 + 80000 + 40 * i
    h = count(f"{z}/p2/task_{t}/screen1/state{s}/per_episode_sampled_state{s}.csv", [base + j for j in range(8)], t, s)
    p2 = f"{z}/p2/task_{t}/screen2/state{s}/per_episode_sampled_state{s}.csv"
    if h:
        assert not os.path.exists(p2), p2
        continue
    zero8.append((t, s))
    h2 = count(p2, [base + j for j in range(8, 32)], t, s)
    second_hits[f"{t}/{s}"] = h2
    if h2 == 0:
        zero32.append((t, s))
print(f"failed {n}; at 0 of 8: {len(zero8)}/{n} ({cp(len(zero8), n)}); at 0 of 32: {len(zero32)}/{n} ({cp(len(zero32), n)})")
print("at 0 of 32 per task:", {t: f"{sum(a == t for a, _ in zero32)} of {len(failed[t])} failed" for t in failed})
by = {}
for t, s in zero32:
    by.setdefault(t, []).append(s)
sel = rounds(by)[:8]
print("selected:", sel)
tot, strata = {"repeat": 0, "sampled": 0}, []
for e, (t, s) in enumerate(sel):
    x = {arm: sum(count(f"{z}/p3/task_{t}/{arm}/state{s}_block{b}/per_episode_{arm}_state{s}.csv",
                        [1000 + 90000 + 100 * e + 10 * b + j for j in range(10)], t, s) for b in range(4)) for arm in tot}
    for arm in tot:
        tot[arm] += x[arm]
    strata.append((x["repeat"], x["sampled"]))
    print(f"  {t}/{s}: repeat {x['repeat']}/40, sampled {x['sampled']}/40")
N = 40 * len(sel)
for arm, x in tot.items():
    print(f"pooled {arm}: {x}/{N} ({cp(x, N)})")
def p_strat(st):   # P(sum of repeat successes >= observed), successes per state fixed
    pmf = np.array([1.0])
    for r, q in st:
        pmf = np.convolve(pmf, hypergeom.pmf(np.arange(r + q + 1), 80, r + q, 40))
    return pmf[sum(r for r, _ in st):].sum()
print(f"exact stratified one-sided p = {p_strat(strata):.3g}; leave one out max p = "
      f"{max(p_strat(strata[:i] + strata[i+1:]) for i in range(len(strata))):.3g}")
for f in glob.glob(f"{z}/p2/task_*/scene/scene_state*.json"):
    print("scene", os.path.relpath(f, z), open(f).read().strip()[:400].replace("\n", " "))
print("episodes read (harness not included):", nread)
# Post hoc: the selected states with no constant-noise episode in any earlier run (scan of week6/, 2026-12-23).
new = {(1, 16), (5, 20), (8, 2)}
sub = [x for k, x in zip(sel, strata) if k in new]
print(f"post hoc, states not searched before {sorted(new)}: repeat {sum(r for r, _ in sub)}/{40*len(sub)}, "
      f"sampled {sum(q for _, q in sub)}/{40*len(sub)}, p = {p_strat(sub):.3g}")
