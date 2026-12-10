"""Independent check of run 3 v3 (held-out eval): provenance and checkpoint identity, then counts, exact McNemar
and paired intervals recomputed from the per-episode CSVs."""
import csv, hashlib, json, sys
from pathlib import Path
from scipy.stats import binomtest
sys.path.insert(0, ".")
from noise_reachability.compare_action_steps import paired_difference_ci
O = Path(sys.argv[1]); A = Path.home() / "archive/efficient_vla"; ok = True
def bad(m):
    global ok; ok = False; print("FAIL", m)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
ES = {0: [18, 19, 20], 1: [21, 22, 23], 2: [24, 25, 26]}
ref = {"nas10_run3": lambda s: A / f"sac-residual-nas10-run3-v2-train/sac_residual_task6/nas10_run3/seed_{s}/latest_checkpoint.pt",
       "nas10_run1": lambda s: A / f"sac-residual-nas10-run1-v1/sac_residual_task6/nas10_run1/seed_{s}/latest_checkpoint.pt"}
for run in ref:
    for s in range(3):
        here = O / run / f"seed_{s}/latest_checkpoint.pt"
        if sha(here) != sha(ref[run](s)): bad(f"checkpoint {run} {s}")
def rows(p):
    return {(int(r["seed"]), int(r["init_state"])): int(r["success"]) for r in csv.DictReader(open(p))}
def test(a, b, label, n):
    ao = sum(a[k] and not b[k] for k in a); bo = sum(b[k] and not a[k] for k in a)
    p = binomtest(ao, ao + bo, 0.5).pvalue if ao + bo else 1.0
    lo, hi = paired_difference_ci(ao, bo, n)
    print(f"{label}: {sum(a.values())}/{n} vs {sum(b.values())}/{n}; only A {ao}, only B {bo}; p {p:.2g}; "
          f"95% B-A {100*lo:+.1f} to {100*hi:+.1f} points")
    return ao, bo
P = {k: {} for k in ("base", "r3", "r1")}
for s in range(3):
    b, r3, r1 = {}, {}, {}
    for e in ES[s]:
        for d, which, ck in (("eval", "residual", "nas10_run3"), ("eval_nas10_run1", "residual", "nas10_run1")):
            pr = [json.loads(l) for l in open(O / f"nas10_run3/seed_{s}/{d}/seed{e}/provenance.jsonl")]
            for r in pr:
                st = r["settings"]
                if r["git_commit"] != "9c5a146cd14ee69f2584c659c1303b2c84ad132a" or r["git_dirty"]: bad(f"prov {s} {d} {e}")
                if f"/{ck}/seed_{s}" not in st["checkpoint_dir"] or st["n_action_steps"] != 10: bad(f"ckpt in prov {s} {d} {e} {st['checkpoint_dir']}")
        b.update(rows(O / f"nas10_run3/seed_{s}/eval/seed{e}/per_episode_base.csv"))
        r3.update(rows(O / f"nas10_run3/seed_{s}/eval/seed{e}/per_episode_residual.csv"))
        r1.update(rows(O / f"nas10_run3/seed_{s}/eval_nas10_run1/seed{e}/per_episode_residual.csv"))
    want = {(e, i) for e in ES[s] for i in range(10)}
    if not (set(b) == set(r3) == set(r1) == want): bad(f"episodes {s}")
    test(b, r3, f"seed {s} base vs run3", 30); test(b, r1, f"seed {s} base vs run1", 30); test(r1, r3, f"seed {s} run1 vs run3", 30)
    P["base"].update(b); P["r3"].update(r3); P["r1"].update(r1)
print()
ao, bo = test(P["base"], P["r3"], "POOLED base vs run3 (H1'')", 90)
test(P["base"], P["r1"], "POOLED base vs run1", 90); test(P["r1"], P["r3"], "POOLED run1 vs run3", 90)
print("ALL OK" if ok else "PROBLEMS")
