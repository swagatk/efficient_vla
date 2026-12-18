import csv, sys, glob, os
from scipy.stats import beta, binomtest
x, pi0root = sys.argv[1], sys.argv[2]
def load(root):
    d = {}
    for t in range(10):
        fs = glob.glob(os.path.join(root, "p1", f"task_{t}", "per_episode_base.csv"))
        assert len(fs) == 1, fs
        for r in csv.DictReader(open(fs[0])):
            k = (int(r["task_id"]), int(r["init_state"]))
            assert k not in d; d[k] = int(r["success"])
    assert set(d) == {(t, s) for t in range(10) for s in range(30)}, len(d)
    return d
a, b = load(x), load(pi0root)
k = sum(a.values()); n = 300
print("pi0.5", k, "/", n, f"{k/n:.4f}", "CP95", f"{beta.ppf(.025,k,n-k+1):.4f}", f"{beta.ppf(.975,k+1,n-k):.4f}")
print("per task", [sum(a[(t,s)] for s in range(30)) for t in range(10)])
f = sorted(kk for kk, v in a.items() if v == 0); print("failed", len(f), f)
print("pi0", sum(b.values()))
both=sum(a[q]&b[q] for q in a); p5=sum(a[q]&(1-b[q]) for q in a); p0=sum((1-a[q])&b[q] for q in a); nei=sum((1-a[q])&(1-b[q]) for q in a)
print("both", both, "pi05_only", p5, "pi0_only", p0, "neither", nei, "pi0 also failed", sum(1-b[q] for q in f))
print("McNemar exact p", binomtest(p0, p0+p5, .5).pvalue)
