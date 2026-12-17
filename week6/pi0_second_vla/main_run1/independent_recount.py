"""Recount P1 and the P2 screen from the raw CSVs, without analyze_pi0_main.py.

Run: python -I week6/pi0_second_vla/main_run1/independent_recount.py week6/pi0_second_vla/main_run1
"""
import csv
import glob
import os
import sys

root = sys.argv[1]
total = 0
for t in range(10):
    rows = list(csv.DictReader(open(os.path.join(root, f"p1/task_{t}/per_episode_base.csv"))))
    states = sorted(int(r["init_state"]) for r in rows)
    assert states == list(range(30)), (t, states)
    assert {r["seed"] for r in rows} == {str(71000 + t)}, t
    s = sum(int(r["success"]) for r in rows)
    total += s
    print(f"P1 task {t}: {s} of 30")
print(f"P1 total: {total} of 300")
for f in sorted(glob.glob(os.path.join(root, "p2/task_*/screen*/state*/per_episode_*.csv"))):
    rows = list(csv.DictReader(open(f)))
    assert len({r["seed"] for r in rows}) == len(rows), f
    print(os.path.relpath(f, root), len(rows), "episodes,", sum(int(r["success"]) for r in rows), "successes")
