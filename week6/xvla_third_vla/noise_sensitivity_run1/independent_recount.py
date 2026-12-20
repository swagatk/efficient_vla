"""Independent recount of noise_sensitivity_report.txt with numpy (not analyze_noise_sensitivity.py), plus the
integrity checks and a look at X-VLA's largest observation. python -I independent_recount.py <run folder>"""
import collections
import json
import sys

import numpy as np

root = sys.argv[1]
step0 = {}
for p in ("xvla", "pi05", "smolvla"):
    by = collections.defaultdict(list)
    for r in map(json.loads, open(f"{root}/{p}/actions.jsonl")):
        by[(r["task_id"], r["step"])].append(r)
    s = {}
    for k, rs in by.items():
        assert sorted(r["noise_id"] for r in rs) == list(range(32)), k
        assert len({r["obs_hash"] for r in rs}) == 1, k
        assert [r["restore_repeats"] for r in rs if "restore_repeats" in r] == [True], k
        h = np.array([r["hand"][-1] for r in rs])
        s[k] = 1000 * np.sqrt(h.var(axis=0, ddof=1).mean())
        if k[1] == 0:
            step0.setdefault(k, set()).add(rs[0]["obs_hash"])
    v = np.array(list(s.values()))
    top = sorted(s.items(), key=lambda kv: -kv[1])[:3]
    print(f"{p}: n {len(s)}, median {np.median(v):.4g} mm, min {v.min():.4g}, max {v.max():.4g}; >= 1 mm: "
          f"{int((v >= 1).sum())}; top {[(k, round(float(x), 3)) for k, x in top]}")
print("step-0 states identical across the three policies:", all(len(h) == 1 for h in step0.values()), len(step0))
rs = sorted((r for r in map(json.loads, open(f"{root}/xvla/actions.jsonl")) if (r["task_id"], r["step"]) == (0, 50)),
            key=lambda r: r["noise_id"])
h = 1000 * np.array([r["hand"][-1] for r in rs])
c = 1000 * np.array([r["actions"][-1][:3] for r in rs])
print("X-VLA task 0 step 50: max commanded-target deviation from the median %.3f mm; max hand deviation %.2f mm"
      % (np.linalg.norm(c - np.median(c, axis=0), axis=1).max(), np.linalg.norm(h - np.median(h, axis=0), axis=1).max()))
dev = [np.linalg.norm(np.array(r["hand"]) - np.median([x["hand"] for x in rs], axis=0), axis=1).max() for r in rs]
k = int(np.argmax(dev))
path = 1000 * np.linalg.norm(np.array(rs[k]["hand"]) - np.median([x["hand"] for x in rs], axis=0), axis=1)
print(f"  noise {rs[k]['noise_id']}: hand deviation by step (mm)", np.round(path, 2).tolist())
