"""Recount pi0 rest-of-screen from raw CSVs: own screen order from P1, own ids, own counts. No repo code.

Run: python -I week6/pi0_second_vla/rest_run1/independent_recount.py week6/pi0_second_vla/main_run1 week6/pi0_second_vla/rest_run1
"""
import csv, os, sys
from scipy.stats import beta

p1root, z = sys.argv[1], sys.argv[2]
def rows(f):
    return list(csv.DictReader(open(f)))
failed = {}
for t in range(10):
    for r in rows(os.path.join(p1root, f"p1/task_{t}/per_episode_base.csv")):
        if r["success"] == "0":
            failed.setdefault(t, []).append(int(r["init_state"]))
for t in failed:
    failed[t].sort()
order, k = [], 0
while any(k < len(v) for v in failed.values()):
    for t in sorted(failed):
        if k < len(failed[t]):
            order.append((t, failed[t][k]))
    k += 1
print("P1 failed states:", len(order))
rest = order[40:]
print("rest:", len(rest), "first", rest[:3], "per task", [sum(1 for t, _ in rest if t == q) for q in range(10)])

def count(path, seeds, state):
    rs = rows(path)
    got = sorted(int(r["seed"]) for r in rs)
    assert got == sorted(seeds), (path, got[:3], len(got))
    assert all(int(r["init_state"]) == state for r in rs), path
    for r in rs:   # success=1 iff ended before max steps
        assert (r["success"] == "1") == (int(r["steps"]) < 520), (path, r)
    return sum(int(r["success"]) for r in rs)

zero8, zero32 = [], []
for t, s in rest:
    i = order.index((t, s))
    first = 80000 + 40 * i
    d = os.path.join(z, f"p2/task_{t}/screen1/state{s}/per_episode_sampled_state{s}.csv")
    h1 = count(d, [1000 + first + j for j in range(8)], s)
    d2 = os.path.join(z, f"p2/task_{t}/screen2/state{s}/per_episode_sampled_state{s}.csv")
    if h1 == 0:
        zero8.append((t, s))
        h2 = count(d2, [1000 + first + 8 + j for j in range(24)], s)
        if h2 == 0:
            zero32.append((t, s))
    else:
        assert not os.path.exists(d2), d2
def cp(x, n):
    lo = 0.0 if x == 0 else beta.ppf(0.025, x, n - x + 1)
    hi = 1.0 if x == n else beta.ppf(0.975, x + 1, n - x)
    return f"{100*lo:.1f}-{100*hi:.1f}%"
print(f"at 0 of 8: {len(zero8)}/113 ({cp(len(zero8),113)}): {zero8}")
print(f"at 0 of 32: {len(zero32)}/113 ({cp(len(zero32),113)}): {zero32}")
by = {}
for t, s in zero32:
    by.setdefault(t, []).append(s)
sel, k = [], 0                      # selection order: rounds over tasks, lowest state first (all 5 pass the scene rule:
while any(k < len(v) for v in by.values()):   # tasks 0 and 6 have no varying fixture)
    for t in sorted(by):
        if k < len(sorted(by[t])):
            sel.append((t, sorted(by[t])[k]))
    k += 1
print("selection order:", sel)
tot = {"repeat": [0, 0], "sampled": [0, 0]}
for e, (t, s) in enumerate(sel):
    out = []
    for arm in ("repeat", "sampled"):
        x = 0
        for b in range(4):
            ids = [90000 + 100 * e + 10 * b + j for j in range(10)]
            x += count(os.path.join(z, f"p3/task_{t}/{arm}/state{s}_block{b}/per_episode_{arm}_state{s}.csv"),
                       [1000 + i for i in ids], s)
        tot[arm][0] += x; tot[arm][1] += 40
        out.append(f"{arm} {x}/40")
    print(f"P3 {t}/{s}:", ", ".join(out))
for arm, (x, n) in tot.items():
    print(f"pooled {arm}: {x}/{n} ({cp(x, n)})")
