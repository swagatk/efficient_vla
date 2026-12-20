import csv, glob, sys, os
from scipy.stats import beta
X = sys.argv[1]
def cp(k, n):
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n-k+1); hi = 1.0 if k == n else beta.ppf(0.975, k+1, n-k)
    return f"{100*lo:.1f}-{100*hi:.1f}%"
res = {}
for f in glob.glob(f"{X}/p2/task_*/screen*/state*/*.csv"):
    sc = f.split("/")[-3]
    for r in csv.DictReader(open(f)):
        res.setdefault((int(r["task_id"]), int(r["init_state"])), {}).setdefault(sc, []).append(int(r["success"]))
for k in sorted(res): print(k, {s: f"{sum(v)}/{len(v)}" for s, v in res[k].items()})
zero8 = [k for k, v in res.items() if len(v["screen1"]) == 8 and sum(v["screen1"]) == 0]
elig = [k for k in zero8 if len(v := res[k].get("screen2", [])) == 24 and sum(v) == 0]
print("states", len(res), "at 0/8", zero8, "eligible 0/32", elig)
print("pi0.5 share", f"{len(zero8)}/{len(res)}", cp(len(zero8), len(res)), "; pi0 4/40", cp(4, 40))
print("task 8 screened", sum(1 for k in res if k[0] == 8))
