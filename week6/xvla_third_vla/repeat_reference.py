"""Run 1's outcomes that the L4 repeatability test compares itself with (README "Diagnostic: does X-VLA repeat an episode on
the L4?"): P1's rows of tasks 0-4, 6 and 7, states 0-5, and the 800-step rerun of task 2 state 5.

    python week6/xvla_third_vla/repeat_reference.py <unzipped xvla_census_results.zip> > week6/xvla_third_vla/repeat_reference.csv
"""
import csv
import sys
from pathlib import Path

root = Path(sys.argv[1])
w = csv.writer(sys.stdout, lineterminator="\n")
w.writerow(["source", "task_id", "seed", "init_state", "success", "steps"])
for source, path, states in [("p1", f"p1/task_{t}", range(6)) for t in (0, 1, 2, 3, 4, 6, 7)] + [("rerun", "slow/task_2/state5", [5])]:
    for r in csv.DictReader(open(root / path / "per_episode_base.csv")):
        if int(r["init_state"]) in states:
            w.writerow([source, r["task_id"], r["seed"], r["init_state"], r["success"], r["steps"]])
