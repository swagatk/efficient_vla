#!/usr/bin/env python3
"""P1 of README "Third VLA: X-VLA, P1": X-VLA's base rate on LIBERO-10 states 0-29 and which states fail, set beside
pi0's and pi0.5's P1 on the same 300 (task, state) pairs. Standard library only.

    python3 -S noise_reachability/analyze_xvla_p1.py --root <run folder> --gate harness   # exit 1 stops the run
    python3 -S noise_reachability/analyze_xvla_p1.py --root <run folder> --out xvla_p1_report.txt

<run folder> has pi0.5 P1's layout (analyze_pi05_p1.py): harness/session<k>/a, b (3 `sampled` episodes, task 5 state
0, seeds 1000-1002, a and b at once in the first session, a alone later), harness/_aborted_session<k>/, and
p1/task_<t>/ (eval_noise_selection `base`, init states 0-29, seed 71000 + t, pi0's P1 exactly).

- *Gate*: at least P1_MIN of 300 successes (81.0%, 10 points below the published 91.0%); no upper gate.
- *Then*: P2 may run only if at least MIN_FAILED states fail, after check_step5a passes on X-VLA.
- *Reported beside pi0 and pi0.5* (their committed P1 files, sha256-checked): the paired table on the same pairs and
  how many of X-VLA's failed states each also failed. Descriptive: the protocol states no test on it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_pi05_p1 as p5  # noqa: E402
import analyze_pi0_main as a  # noqa: E402
from analyze_pi05_main import p1_rows as pi05_p1_rows  # noqa: E402  (sha256-checked committed pi0.5 P1)
from analyze_pi0_lerobot_eval import p1_rows as pi0_p1_rows  # noqa: E402  (sha256-checked committed pi0 P1)
from analyze_pi0_main import _require  # noqa: E402
from analyze_step7 import clopper_pearson  # noqa: E402
from analyze_step12 import _rows  # noqa: E402

POLICY_REVISION = "8e6aeef01f634f5d3b5be4340328f19cc2c25a65"   # lerobot/xvla-libero
POLICY_SNAPSHOT = f"models--lerobot--xvla-libero/snapshots/{POLICY_REVISION}"
CONTROL_MODE = "absolute"
GPU = p5.GPU
TASKS, P1_STATES = a.TASKS, a.P1_STATES
P1_MIN = 243                                     # of 300: 81.0%, inclusive
MIN_FAILED = 8                                   # failed states before P2 may run (pi0.5's rule)
LEROBOT_COMMIT = "b6ec006"                       # the lerobot Colab installs; vla_core/xvla.py copies two of its methods
MAX_STEPS = 520


# ---- provenance ---------------------------------------------------------------------------------------------------

def check_provenance(root, check=None, max_steps=None, commit_rule=None) -> dict:
    """pi0.5 P1's checks (one commit, clean trees, L4 only, n_action_steps 10, 520 steps, rename_map {}, one package
    set, one policy path, P1's folders and settings), with X-VLA at its revision and absolute control in every
    record. ``check(root, file, record)`` replaces P1's folder check and ``max_steps(root, file)`` gives a folder's step
    limit (analyze_xvla_census passes both; default 520 everywhere). ``commit_rule([(folder parts, commit), ...])`` replaces
    the one-commit rule: it returns the text for ``commit`` or raises."""
    check = p5.check_settings if check is None else check
    records, where = [], []
    for f in sorted(Path(root).rglob("provenance.jsonl")):
        for line in open(f):
            r = json.loads(line)
            check(root, f, r)
            limit = MAX_STEPS if max_steps is None else max_steps(root, f)
            stg = r["settings"]
            flags = [r[k] for k in a.DIRTY_KEYS if k in r]
            _require(r.get("git_dirty") is False and flags and all(v is False for v in flags), f, "a dirty tree")
            _require(stg["n_action_steps"] == 10 and stg["max_steps"] == limit, f, "n_action_steps or max_steps")
            _require(stg.get("rename_map") == {}, f, f"rename_map {stg.get('rename_map')}")
            _require(bool(r.get("gpus")) and all(g == GPU for g in r["gpus"]), f, f"GPUs {r.get('gpus')}")
            _require(str(stg["policy_path"]).rstrip("/").endswith(POLICY_SNAPSHOT), f, f"policy {stg['policy_path']}")
            _require(r.get("control_mode") == CONTROL_MODE, f, f"control_mode {r.get('control_mode')}")
            lr = (r.get("packages") or {}).get("lerobot")
            _require(isinstance(lr, dict) and str(lr.get("commit") or "").startswith(LEROBOT_COMMIT), f,
                     f"lerobot {lr}")
            records.append(r)
            where.append((f.parent.relative_to(Path(root)).parts, r.get("git_commit")))
    if not records:
        raise ValueError("provenance: no records")
    commits = {r.get("git_commit") for r in records}
    if None in commits or (len(commits) != 1 and commit_rule is None):
        raise ValueError(f"provenance: commits {commits}")
    commit = commits.pop() if commit_rule is None else commit_rule(where)
    if len({json.dumps(r.get("packages"), sort_keys=True) for r in records}) != 1:
        raise ValueError("provenance: packages changed between records")
    if len({r["settings"]["policy_path"] for r in records}) != 1:
        raise ValueError("provenance: more than one policy path")
    return {"records": len(records), "commit": commit}


# ---- P1 -----------------------------------------------------------------------------------------------------------

def p1_steps(root) -> dict[tuple[int, int], int]:
    """{(task, state): steps} of P1's episodes (the files p1_rows has checked)."""
    return {(t, s): n for t in TASKS for (_, s), (_, n) in _rows(a.p1_file(root, t)).items()}


def p1_summary(rows: dict, steps: dict | None = None) -> dict:
    k, n = sum(rows.values()), len(rows)
    failed = sorted(key for key, y in rows.items() if y == 0)
    out = {"successes": k, "episodes": n, "passes": k >= P1_MIN, "interval": list(clopper_pearson(k, n)),
           "per_task": {t: sum(rows[(t, s)] for s in P1_STATES) for t in TASKS},
           "failed": [list(key) for key in failed], "p2_may_run": len(failed) >= MIN_FAILED}
    if steps is not None:
        # a failure that ran to the step limit, against one that ended earlier (a terminal state): lerobot's docs run
        # X-VLA for 800 steps, so this shows how many failures the 520-step horizon may have cut short
        out["failed_at_step_limit"] = sum(steps[key] == MAX_STEPS for key in failed)
        out["failed_before_step_limit"] = sum(steps[key] < MAX_STEPS for key in failed)
    return out


def beside(x: dict, other: dict) -> dict:
    """Paired table of X-VLA and another VLA on the same (task, state) pairs."""
    if set(x) != set(other):
        raise ValueError("the two P1 runs cover different (task, state) pairs")
    c = {"both": 0, "xvla_only": 0, "other_only": 0, "neither": 0}
    for key in x:
        yx, yo = x[key], other[key]
        c["both" if yx and yo else "xvla_only" if yx else "other_only" if yo else "neither"] += 1
    failed = [key for key, y in x.items() if y == 0]
    return {"counts": c, "other_successes": sum(other.values()), "xvla_failed": len(failed),
            "xvla_failed_also_failed_by_other": sum(other[key] == 0 for key in failed)}


def analyse(root, pi0_rows=None, pi05_rows=None) -> dict:
    out: dict = {"provenance": check_provenance(root), "harness": p5.harness(root)}
    if not out["harness"]["passes"]:
        out["reading"] = (f"not read: the harness repeated {out['harness']['same']} of {out['harness']['episodes']}; "
                          "find the cause before spending more")
        return out
    rows = p5.p1_rows(root)
    g = p1_summary(rows, p1_steps(root))
    out["p1"] = g
    out["beside"] = {"pi0": beside(rows, pi0_p1_rows() if pi0_rows is None else pi0_rows),
                     "pi05": beside(rows, pi05_p1_rows() if pi05_rows is None else pi05_rows)}
    if not g["passes"]:
        out["reading"] = (f"gate fails: {g['successes']} of {g['episodes']} is below {P1_MIN}; check the stack before "
                          "anything else (FAIL-006)")
    elif g["p2_may_run"]:
        out["reading"] = (f"{len(g['failed'])} failed states (>= {MIN_FAILED}): P2 may run, after check_step5a "
                          "passes on X-VLA")
    else:
        out["reading"] = (f"{len(g['failed'])} failed states (< {MIN_FAILED}): X-VLA fails too rarely here for the "
                          "question; nothing more is run on it")
    return out


def format_report(r: dict) -> str:
    h = r["harness"]
    lines = ['X-VLA P1 (README "Third VLA: X-VLA, P1"): base rate on LIBERO-10 states 0-29, beside pi0 and pi0.5',
             f"provenance: {r['provenance']['records']} records, commit {r['provenance']['commit']}",
             f"harness: {h['same']} of {h['episodes']} equal to the first session's a per session; set aside (a session "
             f"ended inside its harness): {h['aborted'] or 'none'}"]
    if "p1" in r:
        g = r["p1"]
        lines.append(f"P1: {g['successes']} of {g['episodes']} ({100 * g['successes'] / g['episodes']:.1f}%, exact 95% "
                     f"{100 * g['interval'][0]:.1f}-{100 * g['interval'][1]:.1f}%), gate >= {P1_MIN}: "
                     f"{'passes' if g['passes'] else 'FAILS'}; per task "
                     + ", ".join(f"{t}: {k}" for t, k in g["per_task"].items()))
        lines.append(f"failed states ({len(g['failed'])}): " + (", ".join(f"{t}/{s}" for t, s in g["failed"]) or "none"))
        lines.append(f"failed at the {MAX_STEPS}-step limit: {g['failed_at_step_limit']}; ended earlier: "
                     f"{g['failed_before_step_limit']}")
        for name, label in (("pi0", "pi0"), ("pi05", "pi0.5")):
            b = r["beside"][name]
            c = b["counts"]
            lines.append(f"beside {label}'s P1 ({b['other_successes']} of 300) on the same pairs: both {c['both']}, "
                         f"X-VLA only {c['xvla_only']}, {label} only {c['other_only']}, neither {c['neither']}; of "
                         f"X-VLA's {b['xvla_failed']} failed states {label} also failed "
                         f"{b['xvla_failed_also_failed_by_other']}")
    lines.append(f"READING: {r['reading']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--gate", choices=("harness",), default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.gate == "harness":
        check_provenance(args.root)
        h = p5.harness(args.root)
        if args.out:
            Path(args.out).write_text(json.dumps(h) + "\n")
        print(json.dumps(h))
        return 0 if h["passes"] else 1
    r = analyse(args.root)
    text = format_report(r)
    if args.out:
        Path(args.out).write_text(text + "\n")
        Path(args.out + ".json").write_text(json.dumps(r, indent=1, default=str) + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
