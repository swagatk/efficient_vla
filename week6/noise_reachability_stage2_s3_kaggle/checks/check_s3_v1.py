"""Independent check of Stage 2 S3 Kaggle v1 (swagatk/stage2-s3-perturbed-scenes), written without
analyze_stage2_s3.py: reads run/ directly and recomputes the replay gate, the valid scenes, every count, the exact
sign-flip p per scale and the matched reading, and checks the provenance.

PAIRS is the pre-registered design (task, state, hit id, control id), copied from analyze_stage2_s3.design() at
f27c38d; the replay ids per state are compared with the notebook's replay files below.

    python -I -S week6/noise_reachability_stage2_s3_kaggle/checks/check_s3_v1.py
"""
import csv
import itertools
import json
from pathlib import Path

RUN = Path(__file__).resolve().parent.parent / "run"
COMMIT = "f27c38d0db2aaeef6d3087af5928f2c997d89f24"
PAIRS = [(0, 2, 10010, 10005), (0, 2, 10018, 10004), (0, 2, 10022, 10006), (0, 2, 10046, 10008), (0, 5, 10005, 10011),
         (0, 6, 10009, 10012), (0, 6, 10027, 10015), (0, 6, 10033, 10018), (0, 6, 10041, 10013), (0, 8, 10000, 10009),
         (0, 8, 10002, 10019), (0, 8, 10016, 10023), (0, 8, 10037, 10031), (0, 8, 10040, 10014), (0, 8, 10047, 10041),
         (0, 14, 10006, 10017), (0, 14, 10015, 10020), (0, 14, 10019, 10021), (0, 14, 10023, 10024),
         (0, 14, 10031, 10025), (0, 33, 10003, 10028), (0, 33, 10007, 10030), (0, 33, 10045, 10032),
         (0, 33, 56001, 56000), (0, 33, 56007, 56006), (0, 33, 56017, 56016), (0, 33, 56023, 56022),
         (0, 33, 56025, 56024), (0, 39, 56218, 56217), (0, 39, 56222, 56221), (0, 42, 56330, 56329),
         (0, 49, 10001, 10034), (0, 49, 10043, 10035), (0, 49, 56424, 56423), (0, 49, 56426, 56425),
         (0, 49, 56427, 56429), (0, 49, 56428, 56430), (0, 49, 56435, 56434), (4, 2, 10012, 10000),
         (4, 2, 10024, 10001), (4, 2, 10035, 10002), (4, 2, 10037, 10010), (4, 2, 10043, 10003), (4, 2, 10047, 10004),
         (4, 11, 10010, 10005), (4, 11, 10040, 10006), (4, 18, 10038, 10007), (4, 26, 10033, 10008),
         (6, 8, 10037, 10000), (6, 8, 10046, 10001), (6, 12, 10018, 10002), (6, 20, 10039, 10003)]
POOLS = {"0.1": range(100, 112), "0.3": range(300, 312), "1": range(1000, 1012)}
SCALE = {"0.1": 0.1, "0.3": 0.3, "1": 1.0}


def rows(path):
    return list(csv.DictReader(open(path)))


def p_greater(d):
    obs = sum(d)
    return sum(sum(s * x for s, x in zip(sg, d)) >= obs for sg in itertools.product((1, -1), repeat=len(d))) / 2 ** len(d)


states = sorted({p[:2] for p in PAIRS})
# provenance: one clean commit everywhere
prov = [json.loads(line) for f in RUN.rglob("provenance*.jsonl") for line in open(f)]
assert prov and all(r["git_commit"] == COMMIT and r["git_dirty"] is False for r in prov), "provenance"
print(f"provenance: {len(prov)} records, all {COMMIT[:7]}, clean")
# harness: 12 committed 7/38 episodes reproduced (compared with step 16's file by the notebook; here: 12 rows, once)
h = rows(RUN / "harness/session0/per_episode_repeat_state38.csv")
assert len(h) == 12 and len({r["seed"] for r in h}) == 12
# replay: each id once with seed 1000 + id; hit succeeds, control fails
valid = 0
for t, s in states:
    rr = {int(r["seed"]) - 1000: int(r["success"]) for r in rows(RUN / f"task_{t}/replay/state{s}/per_episode_repeat_state{s}.csv")}
    ids = {k for p in PAIRS if p[:2] == (t, s) for k in p[2:]}
    assert set(rr) == ids, (t, s)
    valid += sum(rr[p[2]] == 1 and rr[p[3]] == 0 for p in PAIRS if p[:2] == (t, s))
print(f"replay: {valid} of {len(PAIRS)} pairs valid")
assert valid == len(PAIRS)
# scenes: valid = excess <= 0.01 m and moved >= half the injected offset; first 4 valid seeds of each pool
seeds, short = {}, {}
for t, s in states:
    sc = {(r["scale"], r["seed"]): r for r in map(json.loads, open(RUN / f"task_{t}/scene/perturbed_scene_state{s}.jsonl"))}
    assert len(sc) == 37 and (0.0, 0) in sc
    for f, pool in POOLS.items():
        ok = [q for q in pool if sc[(SCALE[f], q)]["excess"] <= 0.01
              and sc[(SCALE[f], q)]["applied"]["moved"] >= 0.5 * sc[(SCALE[f], q)]["applied"]["injected"] > 0]
        seeds[(t, s, f)] = ok[:4]
        if len(ok) < 4:
            short.setdefault(f"{t}/{s}", {})[f] = len(ok)
print("states with fewer than 4 valid scenes:", short)
# perturbed episodes: exactly the valid seeds, per pair and arm
for name, sel in (("all pairs", PAIRS), ("step-16-id pairs (reading)", [p for p in PAIRS if p[2] < 50000])):
    for f in POOLS:
        if name != "all pairs" and f != "0.3":
            continue
        tot, d = {"hit": [0, 0], "control": [0, 0]}, {}
        for t, s, k, c in sel:
            q = seeds[(t, s, f)]
            for arm, kk in (("hit", k), ("control", c)):
                path = RUN / f"task_{t}/perturb/state{s}/perturb_repeat_f{f}_n{kk}_state{s}.csv"
                rr = rows(path) if q else []
                assert sorted(int(r["seed"]) for r in rr) == q, path
                x = sum(int(r["success"]) for r in rr)
                tot[arm][0] += x
                tot[arm][1] += len(rr)
                if q:
                    d[(t, s)] = d.get((t, s), 0) + (x if arm == "hit" else -x)
        dv = [d[k] for k in sorted(d)]
        print(f"{name}, scale {f}: hit {tot['hit'][0]}/{tot['hit'][1]}, control {tot['control'][0]}/"
              f"{tot['control'][1]}, sign-flip p {p_greater(dv):.4g} over {len(dv)} states with scenes")
