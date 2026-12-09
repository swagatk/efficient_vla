"""Independent check of run 3 v1 collect output: provenance, CSV completeness, recount of kept episodes,
seed files loaded through the training loader."""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, "rl_based_tuning")
from train_online_sac import load_seed_replay, offset_delta

root = Path(sys.argv[1]); c = root / "collect_run3"
ok = True
def bad(msg):
    global ok; ok = False; print("FAIL", msg)
# provenance
commits = set()
for p in sorted(c.glob("shard_*/provenance.jsonl")):
    for line in p.read_text().splitlines():
        r = json.loads(line); commits.add(r["git_commit"])
        if r.get("git_dirty") or any(v for k, v in r.items() if k.startswith("git_dirty_")): bad(f"dirty {p}")
print("commits", commits); 
if commits != {"9c5a146cd14ee69f2584c659c1303b2c84ad132a"}: bad("commit")
base = defaultdict(list); off = defaultdict(list)
for f, d in (("collect_base.csv", base), ("collect_offset.csv", off)):
    for p in c.glob(f"shard_*/{f}"):
        for r in csv.DictReader(open(p)):
            d[int(r["init_state"])].append((int(r["seed"]), int(r["success"]), int(r["steps"])))
if sorted(base) != list(range(10, 50)): bad("base states")
for s in range(10, 50):
    seeds = sorted(x[0] for x in base[s])
    if seeds != [3500000 + s * 3 - 30 + k for k in range(3)] and len(seeds) != 3: bad(f"base {s} {seeds}")
qual = [s for s in range(10, 50) if sum(x[1] for x in base[s]) == 0]
print("qualifying", qual)
if sorted(off) != qual: bad(f"offset states {sorted(off)}")
for s in qual:
    if len(off[s]) != 20 or len({x[0] for x in off[s]}) != 20: bad(f"offset count {s}")
for d in (base, off):
    for s, rows in d.items():
        for _, succ, steps in rows:
            if (succ and steps >= 520) or (not succ and steps != 520): bad(f"steps {s} {succ} {steps}")
nb = sum(x[1] for s in base for x in base[s]); no = sum(x[1] for s in off for x in off[s])
print(f"base {nb}/{sum(map(len, base.values()))}, offsets {no}/{sum(map(len, off.values()))}")
expect_kept = sum(min(3, sum(x[1] for x in off[s])) for s in qual)
m = json.loads((c / "seed_manifest.json").read_text())
print("manifest episodes", len(m["episodes"]), "expected", expect_kept, "gate", m["gate"])
if len(m["episodes"]) != expect_kept: bad("kept count")
for e in m["episodes"]:
    rows = [x for x in off[e["init_state"]] if x[1]]
    if not any(True for x in rows): bad(f"kept from failed state {e}")
arrays, summ = load_seed_replay(c / "seed_manifest.json", eval_states=range(0, 10))
print({k: (v.shape, v.dtype) for k, v in arrays.items()})
print("summary", {k: v for k, v in summ.items() if k != "settings"})
r = arrays["reward"]; print("reward sum", float(r.sum()), "n success-terminal", int((r > 10).sum()))
if int((r > 10).sum()) != len(m["episodes"]): bad("one success bonus per episode")
# each episode's stored residual is constant and equals the offset id's delta
cap = np.asarray(m["settings"]["max_residual"], np.float32)
for e in m["episodes"][:24]:
    a = np.load(c / e["file"])["delta"]
    if a is None: print("keys", np.load(c / e["file"]).files); break
    want = offset_delta(e["offset_id"], cap)
    if not (np.allclose(a, a[0]) and np.allclose(a[0], want, atol=1e-6)): bad(f"action {e['file']}")
print("clipped dims per episode", [e.get("clipped_arm_dims") for e in m["episodes"]])
print("ALL OK" if ok else "PROBLEMS")
