#!/usr/bin/env python3
"""README "Diagnostic: does a noise's push on the hand predict its success?": step 16's 50 constant noises, their
persistent push on SmolVLA's hand (new measurement) against their success (step 16's committed map).

    python noise_reachability/analyze_shift_success.py --root <run folder> --gate               # exit 1 if not readable
    python noise_reachability/analyze_shift_success.py --root <run folder> --out shift_success_report.txt

<run folder>/push/task_<t>/state_<s>/ holds measure_noise_sensitivity.py's actions.jsonl, provenance.jsonl and
ended.jsonl (--family repeat --noise_ids 10000-10049 --tasks t --init_state s). `hat`, `t1_stat`, `loo_scores`,
`auroc_sum` and `permutation_ps` are also what calibration/shift_success_power.py simulates.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_noise_persistence as pers  # noqa: E402
import analyze_noise_sensitivity as ns  # noqa: E402
from analyze_pi0_main import DIRTY_KEYS, _require  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
TASKS = (0, 4, 6, 7)
NOISE_IDS = tuple(range(10000, 10050))
MEASURED = (3, 9, 15, 21, 28)                    # states whose observations give the push; in no test's outcomes
CAPTURE_STEPS = (0, 50, 150)
RESISTANT = {0: (0, 2, 5, 6, 7, 8, 11, 18, 27), 4: (11, 18, 26), 6: (8, 12, 14, 20), 7: (12,)}   # the census's 0 of 32
N_STATES = 30
MIN_OBSERVATIONS = 10                            # per task
GPU = "Tesla T4"
ALPHA, N_PERM, SEED = 0.05, 10_000, 0
MAP = REPO_ROOT / "week6/noise_reachability_step16_kaggle/run/step16_table_parts5.csv"
MAP_SHA256 = "ed0b3e32ee140d639b57415b3c690230a8c84bb96939563a11eeb4d42c1e036b"


def other_states(t: int) -> list[int]:
    return [s for s in range(N_STATES) if s not in RESISTANT[t] and s not in MEASURED]


# ---- the tests' statistics ----------------------------------------------------------------------------------------

def hat(m) -> np.ndarray:
    """OLS hat matrix, with intercept, of the predictors ``m`` (ids x dimensions)."""
    x = np.column_stack([np.ones(len(m)), m])
    return x @ np.linalg.pinv(x)


def t1_stat(h, y):
    """R^2 of the least-squares fit of ``y`` (..., ids) on the push; 0 where ``y`` is constant."""
    c = y - y.mean(-1, keepdims=True)
    tot = (c ** 2).sum(-1)
    return np.where(tot > 0, ((c @ h) ** 2).sum(-1) / np.where(tot > 0, tot, 1), 0.0)


def loo_scores(h, y):
    """Each id's value of ``y`` (..., ids) predicted from its push with that id left out of the fit."""
    d = np.diag(h)
    return (y @ h - d * y) / (1 - d)


def aurocs(scores, outcomes):
    """(AUROC - 0.5 per state, NaN where the state has no success or no failure). ``scores``: (..., ids);
    ``outcomes``: (..., states, ids), 0 or 1. Ties count one half."""
    r = rankdata(np.round(scores, 12), axis=-1)[..., None, :]
    n1 = outcomes.sum(-1)
    n0 = outcomes.shape[-1] - n1
    ok = (n1 > 0) & (n0 > 0)
    u = (r * outcomes).sum(-1) - n1 * (n1 + 1) / 2
    return np.where(ok, u / np.where(ok, n1 * n0, 1) - 0.5, np.nan)


def permutation_ps(tasks: list, n_perm: int, rng) -> dict:
    """T1 and T2 with their one-sided permutation p. ``tasks``: (push, other states' outcomes, resistant states'
    outcomes) per task, outcomes (states x ids), the same ids in the same order on every task. The null permutes the ids
    of all outcomes with one permutation for all tasks: it keeps every state's count and a noise's quality shared by
    states and by tasks, and breaks only the link to the push. (One permutation per task would treat the tasks as
    independent, which they are not: a noise pushes much the same way on every task.)"""
    n = len(tasks[0][0])
    if any(len(m) != n or o.shape[1] != n or r.shape[1] != n for m, o, r in tasks):
        raise ValueError("the tasks do not have the same noises")
    idx = np.vstack([np.arange(n), rng.permuted(np.tile(np.arange(n), (n_perm, 1)), axis=1)])   # row 0: observed
    s1, s2, n2 = np.zeros(n_perm + 1), np.zeros(n_perm + 1), 0
    for m, other, res in tasks:
        h = hat(m)
        q = other.mean(0)[idx]
        s1 += t1_stat(h, q) / len(tasks)
        a = aurocs(loo_scores(h, q), np.moveaxis(res[:, idx], 1, 0))
        s2 += np.nansum(a, axis=-1)
        n2 += int((~np.isnan(a[0])).sum())
    if n2 == 0:
        raise ValueError("T2: no resistant state has both a success and a failure")
    s2 /= n2

    def p(s):
        return float((1 + (s[1:] >= s[0] - 1e-12).sum()) / (n_perm + 1))     # a tie up to rounding counts against us
    return {"T1": {"stat": float(s1[0]), "p": p(s1), "null_mean": float(s1[1:].mean())},
            "T2": {"stat": float(s2[0]), "p": p(s2), "null_mean": float(s2[1:].mean()), "states": n2}}


# ---- outcomes -----------------------------------------------------------------------------------------------------

def load_outcomes(path=MAP, sha: str | None = MAP_SHA256) -> dict:
    """{task: outcomes (30 states x 50 ids)} of the complete step-16 map."""
    if sha is not None and hashlib.sha256(Path(path).read_bytes()).hexdigest() != sha:
        raise ValueError(f"{path}: not the committed map")
    out = {t: np.full((N_STATES, len(NOISE_IDS)), -1.0) for t in TASKS}
    with open(path) as f:
        for r in csv.DictReader(f):
            t, s, k, y = (int(r[c]) for c in ("task_id", "init_state", "noise_id", "success"))
            if t not in out or not 0 <= s < N_STATES or k not in NOISE_IDS or y not in (0, 1):
                raise ValueError(f"{path}: an unexpected row {r}")
            if out[t][s, k - NOISE_IDS[0]] != -1:
                raise ValueError(f"{path}: {t}/{s} noise {k} twice")
            out[t][s, k - NOISE_IDS[0]] = y
    if any((y == -1).any() for y in out.values()):
        raise ValueError(f"{path}: the map is incomplete")
    return out


# ---- the push -----------------------------------------------------------------------------------------------------

def push_dir(root, t: int, s: int) -> Path:
    return Path(root, "push", f"task_{t}", f"state_{s}")


def check_provenance(root) -> dict:
    """One clean commit, Tesla T4 only, SmolVLA at its revision, the protocol's settings in every measured folder and no
    other folder."""
    snapshot, mode, rename = ns.POLICIES["smolvla"]
    want = {push_dir(root, t, s) for t in TASKS for s in MEASURED}
    extra = {f.parent for f in Path(root, "push").rglob("*.jsonl")} - want
    if extra:
        raise ValueError(f"provenance: unexpected folders {sorted(map(str, extra))}")
    commits, packages, n = set(), set(), 0
    for t in TASKS:
        for s in MEASURED:
            f = push_dir(root, t, s) / "provenance.jsonl"
            rs = ns._jsonl(f)
            _require(bool(rs), f, "no provenance records")
            for r in rs:
                stg = r["settings"]
                flags = [r[k] for k in DIRTY_KEYS if k in r]
                _require(r.get("git_dirty") is False and flags and all(v is False for v in flags), f, "a dirty tree")
                _require(bool(r.get("gpus")) and all(g == GPU for g in r["gpus"]), f, f"GPUs {r.get('gpus')}")
                _require(str(stg["policy_path"]).rstrip("/").endswith(snapshot), f, f"policy {stg['policy_path']}")
                _require(r.get("control_mode") == mode and stg.get("rename_map") == rename, f, "control mode or cameras")
                _require(stg.get("family") == "repeat" and stg["noise_ids"] == f"{NOISE_IDS[0]}-{NOISE_IDS[-1]}"
                         and stg["tasks"] == str(t) and stg["init_state"] == s and stg["seed_base"] == ns.SEED_BASE
                         and stg["n_action_steps"] == ns.N_ACTION_STEPS
                         and stg["capture_steps"] == ",".join(map(str, CAPTURE_STEPS)), f, "settings")
                lr = (r.get("packages") or {}).get("lerobot")
                _require(isinstance(lr, dict) and str(lr.get("commit") or "").startswith(ns.LEROBOT_COMMIT), f,
                         f"lerobot {lr}")
                commits.add(r.get("git_commit"))
                packages.add(json.dumps(r["packages"], sort_keys=True))
                n += 1
    if len(commits) != 1 or None in commits:
        raise ValueError(f"provenance: commits {commits}")
    if len(packages) != 1:
        raise ValueError("provenance: packages changed between records")
    return {"records": n, "commit": commits.pop()}


def load_task(root, t: int) -> dict:
    """{(state, step): [line of noise k for k in NOISE_IDS]} of one task; every observation is measured with all 50
    noises from one restored state (analyze_noise_sensitivity.observation) or recorded as after the episode's end."""
    out = {}
    for s in MEASURED:
        d = push_dir(root, t, s)
        by: dict = {step: {} for step in CAPTURE_STEPS}
        for r in ns._jsonl(d / "actions.jsonl"):
            if (r["task_id"], r["init_state"]) != (t, s) or r["step"] not in by or r["noise_id"] not in NOISE_IDS \
                    or r.get("family") != "repeat" or r["control_mode"] != "relative":
                raise ValueError(f"{d}: an unexpected line, step {r['step']} noise {r['noise_id']}")
            if r["noise_id"] in by[r["step"]]:
                raise ValueError(f"{d}: noise {r['noise_id']} twice at step {r['step']}")
            by[r["step"]][r["noise_id"]] = r
        ended = {r["step"] for r in ns._jsonl(d / "ended.jsonl") if r["task_id"] == t}
        for step, ids in by.items():
            if (step in ended) == bool(ids):
                raise ValueError(f"{d}: step {step} " + ("both measured and after the end" if ids
                                                        else "missing; finish the run"))
            if not ids:
                continue
            if len(ids) != len(NOISE_IDS):
                raise ValueError(f"{d}: step {step} has {len(ids)} of {len(NOISE_IDS)} noises")
            lines = [ids[k] for k in NOISE_IDS]
            ns.observation(lines)                # refuses a bad restore, two states or a short chunk
            out[(s, step)] = lines
    return out


def gate(obs: dict, n_perm: int = N_PERM, seed: int = SEED) -> dict:
    """Per task: at least MIN_OBSERVATIONS, and a persistent push shown (analyze_noise_persistence's P and null, Holm
    over the tasks)."""
    per = {}
    for t, o in obs.items():
        e, dropped = pers.normalise(pers.deviations(o))
        per[t] = {"observations": len(e), "left_out_no_spread": dropped}
        per[t].update(pers.permutation_test(e, n_perm, seed) if e else {"P": None, "p": 1.0})
    adj = pers.holm({t: v["p"] for t, v in per.items()})
    for t, v in per.items():
        v["p_holm"] = adj[t]
        v["passes"] = bool(adj[t] < ALPHA and v["observations"] >= MIN_OBSERVATIONS)
    return {"per_task": per, "passes": all(v["passes"] for v in per.values())}


def push(o: dict) -> np.ndarray:
    """m (ids x 3): the mean over observations of the normalised displacement e(o, k)."""
    return np.mean(pers.normalise(pers.deviations(o))[0], axis=0)


def commanded_shift(o: dict) -> np.ndarray:
    """(ids x 7): the mean over observations of the chunk's mean action minus its mean over the noises."""
    a = np.array([[np.mean(r["actions"], axis=0) for r in lines] for lines in o.values()])
    return (a - a.mean(1, keepdims=True)).mean(0)


# ---- the analysis -------------------------------------------------------------------------------------------------

def spearman_brown(a, b) -> float | None:
    """Reliability of the whole from the correlation of its two halves; None where a half is constant."""
    a, b = np.ravel(a), np.ravel(b)
    if a.std() == 0 or b.std() == 0:
        return None
    r = float(np.corrcoef(a, b)[0, 1])
    return 2 * r / (1 + r) if r > -1 else None


def loo_r2(h, y) -> float | None:
    tot = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - loo_scores(h, y)) ** 2).sum() / tot) if tot > 0 else None


def describe(o: dict, y: np.ndarray, t: int) -> dict:
    """One task's descriptive numbers (README "Reported, not part of the rule")."""
    m, others, res = push(o), other_states(t), list(RESISTANT[t])
    q, h, e = y[others].mean(0), hat(m), np.array(pers.normalise(pers.deviations(o))[0])
    slope = np.linalg.lstsq(np.column_stack([np.ones(len(m)), m]), q, rcond=None)[0][1:]
    norm = float(np.linalg.norm(slope))
    unread = [s for s in range(N_STATES) if s not in MEASURED]
    size = np.linalg.norm(m, axis=1)
    a = aurocs(loo_scores(h, q), y[res])
    return {"R2": float(t1_stat(h, q)), "R2_leave_one_out": loo_r2(h, q),
            "direction_xyz": (slope / norm).tolist() if norm > 0 else None,
            "R2_all_unmeasured_states": float(t1_stat(h, y[unread].mean(0))),
            "R2_leave_one_out_commanded": loo_r2(hat(commanded_shift(o)), q),
            "reliability_push": spearman_brown(e[::2].mean(0), e[1::2].mean(0)),
            "reliability_success": spearman_brown(y[others[::2]].mean(0), y[others[1::2]].mean(0)),
            "size_spearman": float(spearmanr(size, q)[0]) if size.std() > 0 and q.std() > 0 else None,
            "push_rms_mm": float(np.sqrt((np.mean(pers.deviations(o), axis=0) ** 2).sum(1).mean())),
            "resistant_auroc": {f"{t}/{s}": None if np.isnan(v) else float(v + 0.5) for s, v in zip(res, a)}}


def reading(p1: bool, p2: bool) -> str:
    if p1 and p2:
        return "a noise's push predicts its success, also on states that sampling fails (prediction, not cause)"
    if p1:
        return ("a noise's push predicts its success in general; not shown for the resistant states (T2 is weakly "
                "powered: not 'absent')")
    if p2:
        return "T2 passes without T1: reported, not interpreted"
    return "not shown that the push predicts success"


def analyse(root, outcomes: dict | None = None, n_perm: int = N_PERM) -> dict:
    prov = check_provenance(root)
    obs = {t: load_task(root, t) for t in TASKS}
    g = gate(obs, n_perm)
    out = {"provenance": prov, "gate": g, "n_perm": n_perm}
    if not g["passes"]:
        out["reading"] = "not read: a persistent push (or 10 observations) is not shown on every task"
        return out
    y = load_outcomes() if outcomes is None else outcomes
    tests = permutation_ps([(push(obs[t]), y[t][other_states(t)], y[t][list(RESISTANT[t])]) for t in TASKS], n_perm,
                           np.random.default_rng(SEED))
    adj = pers.holm({k: v["p"] for k, v in tests.items()})
    for k, v in tests.items():
        v.update({"p_holm": adj[k], "passes": bool(adj[k] < ALPHA)})
    out.update({"tests": tests, "describe": {t: describe(obs[t], y[t], t) for t in TASKS},
                "reading": reading(tests["T1"]["passes"], tests["T2"]["passes"])})
    return out


def _f(x, spec=".3f") -> str:
    return "n/a" if x is None else format(x, spec)


def format_report(r: dict) -> str:
    lines = ["Does a noise's push on the hand predict its success? (README \"Diagnostic: does a noise's push on the hand "
             "predict its success?\"); SmolVLA, repeat noises 10000-10049, step 16's outcomes",
             f"provenance: {r['provenance']['records']} records, commit {r['provenance']['commit']}"]
    for t, v in r["gate"]["per_task"].items():
        lines.append(f"gate, task {t}: {v['observations']} observations, persistent share P {_f(v['P'])}, p {v['p']:.3g}, "
                     f"Holm {v['p_holm']:.3g}: {'passes' if v['passes'] else 'FAILS'}")
    if "tests" in r:
        a, b = r["tests"]["T1"], r["tests"]["T2"]
        lines.append(f"T1, mean R^2 over tasks {a['stat']:.3f} (null mean {a['null_mean']:.3f}); p {a['p']:.3g}, Holm "
                     f"{a['p_holm']:.3g}: {'passes' if a['passes'] else 'fails'} ({r['n_perm']} permutations)")
        lines.append(f"T2, mean AUROC {b['stat'] + 0.5:.3f} (null mean {b['null_mean'] + 0.5:.3f}) over {b['states']} resistant states; "
                     f"p {b['p']:.3g}, Holm {b['p_holm']:.3g}: {'passes' if b['passes'] else 'fails'}")
        for t, d in r["describe"].items():
            xyz = "n/a" if d["direction_xyz"] is None else " ".join(f"{x:+.2f}" for x in d["direction_xyz"])
            lines.append(f"  task {t}: R^2 {d['R2']:.3f} (leave one out {_f(d['R2_leave_one_out'])}; all unmeasured states "
                         f"{d['R2_all_unmeasured_states']:.3f}; commanded action, leave one out "
                         f"{_f(d['R2_leave_one_out_commanded'])}); direction x y z {xyz}; reliability push "
                         f"{_f(d['reliability_push'])}, success {_f(d['reliability_success'])}; size against success rho "
                         f"{_f(d['size_spearman'])}; push {d['push_rms_mm']:.2f} mm")
            lines.append("    AUROC " + ", ".join(f"{k} {_f(v)}" for k, v in d["resistant_auroc"].items()))
    lines.append(f"READING: {r['reading']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--gate", action="store_true", help="only the measurement's checks and the gate (no outcome is read)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.gate:
        check_provenance(args.root)
        g = gate({t: load_task(args.root, t) for t in TASKS})
        print(json.dumps(g))
        return 0 if g["passes"] else 1
    r = analyse(args.root)
    text = format_report(r)
    if args.out:
        Path(args.out).write_text(text + "\n")
        Path(args.out + ".json").write_text(json.dumps(r, indent=1) + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
