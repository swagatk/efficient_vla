"""Independent check of the Stage 2 S2 run (Kaggle swagatk/stage2-s2-explorer-yield v1), written without
analyze_stage2_s2.py: recounts every arm from the raw per-episode CSVs, checks ids, seeds, episode lengths and
provenance, and recomputes T1's exact stratified p-value by enumeration (conditional on each state's success total).

    python week6/noise_reachability_stage2_s2_kaggle/checks/check_s2_v1.py <unzipped results folder>
"""
import csv
import json
import sys
from itertools import product
from math import comb, prod
from pathlib import Path

root = Path(sys.argv[1])
COMMIT = "8b4e72af3d774294175a7df3f153d6de4eb8ac0b"
LABEL = {"sampled": "sampled", "repeat": "repeat", "ticket": "repeat", "offset": "sampled_offset1"}
sel = json.loads((root / "gate_select.json").read_text())
states = [tuple(x) for x in sel["selected"]]
print("selected:", states)

# provenance: one commit, clean everywhere
recs = [json.loads(l) for p in root.rglob("provenance*.jsonl") for l in p.read_text().splitlines() if l.strip()]
commits = {r.get("git_commit") for r in recs}
dirty = [r for r in recs if any(v for k, v in r.items() if k.startswith("git_dirty"))]
print(f"provenance: {len(recs)} records, commits {commits}, dirty {len(dirty)}")
assert commits == {COMMIT} and not dirty

counts = {}
for e, (t, s) in enumerate(states):
    for arm in LABEL:
        rows = []
        for b in range(4):
            f = root / f"task_{t}" / arm / f"state{s}_block{b}" / f"per_episode_{LABEL[arm]}_state{s}.csv"
            rows += list(csv.DictReader(open(f)))
        ids = sorted(int(r["seed"]) - 1000 for r in rows)   # deep_noise_search: seed = noise id + 1000
        assert all(int(r["task_id"]) == t and int(r["init_state"]) == s for r in rows)
        assert len(rows) == 40 and len(set(ids)) == 40, (arm, t, s)
        if arm == "ticket":
            assert all(10000 <= i < 10050 for i in ids), ids
        else:
            assert ids == list(range(56000 + 100 * e, 56040 + 100 * e)), (arm, t, s, ids[:3])
        for r in rows:   # a success ends early; a failure runs the full 520 steps
            assert (r["success"] in ("1", "True")) == (int(r["steps"]) < 520), r
        counts[(t, s, arm)] = sum(r["success"] in ("1", "True") for r in rows)

# screen: the selected states really were 0 of 32 under sampling, with the protocol's ids
for t, s in states:
    rows = []
    for part in (1, 2):
        rows += list(csv.DictReader(open(root / f"task_{t}" / f"screen{part}" / f"state{s}" /
                                         f"per_episode_sampled_state{s}.csv")))
    assert len(rows) == 32 and sum(r["success"] in ("1", "True") for r in rows) == 0, (t, s)

for arm in LABEL:
    print(f"{arm:8s}", [counts[(t, s, arm)] for t, s in states], "pooled", sum(counts[(t, s, arm)] for t, s in states), "/ 200")

# T1: P(repeat total >= observed | each state's total successes), hypergeometric per state, by enumeration
dists = []
for t, s in states:
    m = counts[(t, s, "repeat")] + counts[(t, s, "sampled")]
    dists.append({x: comb(40, x) * comb(40, m - x) / comb(80, m) for x in range(max(0, m - 40), min(40, m) + 1)})
obs = sum(counts[(t, s, "repeat")] for t, s in states)
p = sum(prod(q for _, q in combo) for combo in product(*[d.items() for d in dists]) if sum(x for x, _ in combo) >= obs)
print(f"T1 exact stratified one-sided p = {p:.3e}  (report: 9.25e-05)")
h = json.loads((root / "s2_report.txt.json").read_text())
print("harness:", h["harness"]["same"] if "harness" in h else "see report")
