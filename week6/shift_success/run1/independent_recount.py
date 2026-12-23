"""Recount the push-vs-success diagnostic from raw files: own push, fits, AUROC and permutation test. No repo code.

Run from the repo root: python -I week6/shift_success/run1/independent_recount.py week6/shift_success/run1
"""
import csv, glob, itertools, json, sys
import numpy as np

root = sys.argv[1]
TASKS, MEAS = (0, 4, 6, 7), (3, 9, 15, 21, 28)
census = json.load(open("week6/smolvla_census/run1/gate_select.json"))["eligible"]
RES = {t: sorted(s for q, s in census if q == t) for t in TASKS}
Y = {t: np.full((30, 50), np.nan) for t in TASKS}
for f in glob.glob("week6/noise_reachability_step16_kaggle/run/task_*/**/per_episode_repeat_state*.csv", recursive=True):
    for r in csv.DictReader(open(f)):                         # raw per-episode files, not the table the analysis uses
        k = int(r["seed"]) - 11000
        assert np.isnan(Y[int(r["task_id"])][int(r["init_state"]), k])
        Y[int(r["task_id"])][int(r["init_state"]), k] = int(r["success"])
assert not any(np.isnan(y).any() for y in Y.values())
M, n_lines = {}, 0
for t in TASKS:
    e = []
    for s in MEAS:
        obs = {}
        for line in open(f"{root}/push/task_{t}/state_{s}/actions.jsonl"):
            r = json.loads(line)
            n_lines += 1
            assert r["family"] == "repeat" and r["task_id"] == t and r["init_state"] == s
            obs.setdefault((r["step"], r["obs_hash"]), {})[r["noise_id"]] = 1000 * np.array(r["hand"][-1])
        assert len(obs) == len({k[0] for k in obs})           # one restored state per step
        for o in obs.values():
            assert sorted(o) == list(range(10000, 10050))
            d = np.array([o[k] for k in sorted(o)])
            d = d - d.mean(0)
            e.append(d / np.sqrt((d ** 2).sum(1).mean()))
    M[t] = np.mean(e, 0)
print("lines", n_lines)

def ols(x, y, xnew):
    b = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0]
    return np.column_stack([np.ones(len(xnew)), xnew]) @ b

def stats(perm, detail=False):
    r2, au = [], {}
    for t in TASKS:
        y = Y[t][:, perm]
        q = y[[s for s in range(30) if s not in MEAS and s not in RES[t]]].mean(0)
        r2.append(1 - ((q - ols(M[t], q, M[t])) ** 2).sum() / ((q - q.mean()) ** 2).sum())
        pred = np.array([ols(np.delete(M[t], k, 0), np.delete(q, k), M[t][k:k + 1])[0] for k in range(50)])
        for s in RES[t]:
            a, b = pred[y[s] == 1], pred[y[s] == 0]
            if len(a) and len(b):
                au[f"{t}/{s}"] = np.mean([(u > v) + 0.5 * (u == v) for u, v in itertools.product(a, b)])
    return (np.mean(r2), np.mean(list(au.values())), r2, au) if detail else (np.mean(r2), np.mean(list(au.values())))

t1, t2, r2, au = stats(np.arange(50), True)
print("T1 mean R2 %.3f; per task" % t1, {t: round(v, 3) for t, v in zip(TASKS, r2)})
print("T2 mean AUROC %.3f over %d states" % (t2, len(au)), {k: round(v, 3) for k, v in au.items()})
rng = np.random.default_rng(12345)
null = np.array([stats(rng.permutation(50)) for _ in range(1000)])
print("own permutations (1000, one for all tasks): p T1 %.4f, p T2 %.4f; null means %.3f, %.3f" % (
    (1 + (null[:, 0] >= t1 - 1e-12).sum()) / 1001, (1 + (null[:, 1] >= t2 - 1e-12).sum()) / 1001, *null.mean(0)))
