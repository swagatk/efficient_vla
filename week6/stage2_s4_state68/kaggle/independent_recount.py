"""Independent recount of the 6/8 report from RULE.md, sharing no code with analyze_s4_state68."""
import csv, glob, json, os, sys
import numpy as np
root = sys.argv[1]
s4 = sys.argv[2]  # committed S4 eval rows
tot = {}
for f in sorted(glob.glob(f"{root}/record68/*/part*/episodes/seed*.npz")):
    pol = f.split("/record68/")[1].split("/")[0]
    d = np.load(f, allow_pickle=False)
    names = list(d["names"]); meta = json.loads(str(d["meta"]))
    n = meta["steps"]
    mug = d["objects"][:n, names.index("porcelain_mug_1")]
    plate = d["objects"][:n, names.index("plate_1")]
    close = d["actions"][:n, 6] > 0
    # first run of closing longer than 5 steps
    start, i = None, 0
    while i < n:
        if close[i]:
            j = i
            while j < n and close[j]: j += 1
            if j - i > 5: start = i; break
            i = j
        else: i += 1
    z0 = mug[0, 2]
    rise = mug[:, 2] - z0
    missed = start is None or not (rise[start:start + 41] >= 0.03).any()
    lifted = np.where(rise >= 0.03)[0]
    if meta["success"]: stage = "success"
    elif len(lifted) == 0: stage = "never"
    else:
        t = lifted[0]
        xy = np.linalg.norm(mug[t:, :2] - plate[t:, :2], axis=1)
        placed = ((xy <= 0.05) & (rise[t:] <= 0.03)).any()
        stage = "placed" if placed else "lifted"
    arm = pol[0]
    for k in (arm, pol):
        c = tot.setdefault(k, {"n": 0, "succ": 0, "missed": 0, "never": 0, "lifted": 0, "placed": 0, "success": 0})
        c["n"] += 1; c["succ"] += meta["success"]; c["missed"] += missed; c[stage] += 1
for k in sorted(tot): print(k, tot[k])
# reproduction against S4's committed rows
same = n_all = 0
for pol in ["O0", "O1", "O2", "N0", "N1", "N2"]:
    ref = {}
    for f in glob.glob(f"{s4}/{pol}/task_6/**/*.csv", recursive=True):
        for r in csv.DictReader(open(f)):
            if r["init_state"] == "8": ref[int(r["seed"])] = (r["success"], r["steps"])
    for f in glob.glob(f"{root}/record68/{pol}/part*/per_episode_lora.csv"):
        for r in csv.DictReader(open(f)):
            n_all += 1; same += ref.get(int(r["seed"])) == (r["success"], r["steps"])
print("reproduced", same, "of", n_all)
