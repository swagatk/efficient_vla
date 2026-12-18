"""Independent recount of the pi0 lerobot-eval cross-check (no repo code).

Reads lerobot-eval's eval_info.json per task and P1's per_episode_base.csv per task, pairs them by
(task, init state), and computes the exact McNemar p with scipy.

    python -I week6/pi0_second_vla/lerobot_eval_run1/independent_recount.py <lerobot_eval dir> <P1 p1/ dir>
"""
import csv
import json
import sys

from scipy.stats import binomtest

le, p1 = sys.argv[1], sys.argv[2]
c = {"both": 0, "p1_only": 0, "lerobot_eval_only": 0, "neither": 0}
per_task = []
for t in range(10):
    pt = json.load(open(f"{le}/task_{t}_seed_0/eval_info.json"))["per_task"]
    assert len(pt) == 1 and pt[0]["task_id"] == t
    s = [int(bool(x)) for x in pt[0]["metrics"]["successes"]]
    assert len(s) == 30
    p = {int(r["init_state"]): int(r["success"]) for r in csv.DictReader(open(f"{p1}/task_{t}/per_episode_base.csv"))}
    assert sorted(p) == list(range(30))
    per_task.append((sum(p.values()), sum(s)))
    for i in range(30):
        a, b = p[i], s[i]
        c["both" if a and b else "p1_only" if a else "lerobot_eval_only" if b else "neither"] += 1
print("per task (P1, lerobot-eval):", ", ".join(f"{t}: {a}/{b}" for t, (a, b) in enumerate(per_task)))
print(c)
print("P1", c["both"] + c["p1_only"], "of 300; lerobot-eval", c["both"] + c["lerobot_eval_only"], "of 300")
print("exact McNemar p", round(binomtest(c["lerobot_eval_only"], c["p1_only"] + c["lerobot_eval_only"], 0.5).pvalue, 4))
