"""Independent numpy recount of analyze_noise_persistence.py's P (bug check, not the pre-registered test): the
normalised persistent share per policy, a 500-permutation null (seed 1), and P within each capture step separately.
Run from the repo root: python week6/noise_persistence/independent_recount.py"""
import json
from pathlib import Path

import numpy as np

R = Path("week6/xvla_third_vla/noise_sensitivity_run1")
RUNS = {"xvla": R, "pi05": R, "smolvla": R, "pi0": Path("week6/pi0_second_vla/noise_sensitivity_run1")}  # pi0 added 2026-12-22


def P(e):
    return (np.linalg.norm(e.mean(0), axis=1) ** 2).sum() / (np.linalg.norm(e, axis=2) ** 2).sum(1).mean()


rng = np.random.default_rng(1)
for name, root in RUNS.items():
    by = {}
    for line in open(root / name / "actions.jsonl"):
        r = json.loads(line)
        by.setdefault((r["task_id"], r["step"]), {})[r["noise_id"]] = np.array(r["hand"][-1]) * 1000
    keys = sorted(by)
    h = np.array([[by[k][j] for j in range(32)] for k in keys])
    d = h - h.mean(1, keepdims=True)
    spread = np.sqrt((np.linalg.norm(d, axis=2) ** 2).mean(1))
    e = d / spread[:, None, None]
    steps = np.array([k[1] for k in keys])
    null = [P(np.array([x[rng.permutation(32)] for x in e])) for _ in range(500)]
    print(f"{name}: P {P(e):.3f}, null mean {np.mean(null):.3f} max {np.max(null):.3f}; step 0 only {P(e[steps == 0]):.3f}; "
          f"step 50 {P(e[steps == 50]):.3f}; step 150 {P(e[steps == 150]):.3f} (1/O 0.10 within a step); "
          f"RMS spread mm median {np.median(spread):.4f} min {spread.min():.4f}")
