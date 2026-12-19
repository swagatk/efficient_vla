#!/usr/bin/env python3
"""P1 of README "Second VLA: pi0.5, P1": pi0.5's base rate on LIBERO-10 states 0-29 and which states fail, set beside
pi0's P1 on the same 300 (task, state) pairs. Standard library only.

    python3 -S noise_reachability/analyze_pi05_p1.py --root <run folder> --gate harness   # exit 1 stops the run
    python3 -S noise_reachability/analyze_pi05_p1.py --root <run folder> --out pi05_p1_report.txt

<run folder> holds
  harness/session<k>/a/, b/        every session k, first: 3 `sampled` episodes (task 5 state 0, seeds 1000-1002)
                                   through eval_noise_selection's `base`, P1's program. The first session runs them
                                   twice, two processes at once (a and b); a later session runs a only. a and b of the
                                   first session must agree, and every later a must agree with the first session's a,
                                   in success and steps
  harness/_aborted_session<k>/     a session that died inside its harness (set aside by the notebook; counts nowhere)
  p1/task_<t>/                     P1: eval_noise_selection `base`, init states 0-29, seed 71000 + t (pi0's P1 exactly)

- *Gate*: at least P1_MIN of 300 successes (84.0%, 10 points below the published 94.2%); no upper gate.
- *Then*: P2 may run (after the fixed-noise wrappers accept pi0.5's call) only if at least MIN_FAILED states fail.
- *Reported beside pi0*: the paired table on the same (task, state) pairs and how many of pi0.5's failed states pi0
  also failed. Descriptive: the protocol states no test on it.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_pi0_main as a  # noqa: E402
from analyze_pi0_lerobot_eval import p1_rows as pi0_p1_rows  # noqa: E402  (sha256-checked committed pi0 P1)
from analyze_pi0_main import _base_eval, _require  # noqa: E402
from analyze_step7 import clopper_pearson  # noqa: E402
from analyze_step12 import _rows  # noqa: E402

POLICY_REVISION = "7152f13e34c6c115d808aea0e5d08aca74eac14b"   # lerobot/pi05_libero_finetuned_v044
GPU = "NVIDIA L4"
TASKS, P1_STATES = a.TASKS, a.P1_STATES
P1_MIN = 252                                     # of 300: 84.0%, inclusive
MIN_FAILED = 8                                   # failed states before P2 may run
HARNESS_TASK, HARNESS_STATE, HARNESS_SEEDS = 5, 0, "1000-1002"
HARNESS_KEYS = {(1000 + k, HARNESS_STATE) for k in range(3)}
FIRST, SECOND = "a", "b"


def p1_seed(task: int) -> int:
    return a.p1_seed(task)                       # 71000 + t, the same as pi0's P1


# ---- provenance ---------------------------------------------------------------------------------------------------

def _session_no(name: str) -> int | None:
    for prefix in ("session", "_aborted_session"):
        if name.startswith(prefix) and name.removeprefix(prefix).isdigit():
            return int(name.removeprefix(prefix))
    return None


def check_settings(root, f: Path, r: dict) -> None:
    """The protocol's settings for the folder ``f`` is in; refuses a folder the protocol does not have."""
    stg = r["settings"]
    rel = f.parent.relative_to(Path(root)).parts
    if len(rel) == 3 and rel[0] == "harness" and _session_no(rel[1]) is not None and rel[2] in (FIRST, SECOND):
        _base_eval(f, stg, HARNESS_TASK, str(HARNESS_STATE), HARNESS_SEEDS)
        return
    tasks = {f"task_{t}": t for t in TASKS}
    if len(rel) == 2 and rel[0] == "p1" and rel[1] in tasks:
        t = tasks[rel[1]]
        _base_eval(f, stg, t, f"{P1_STATES[0]}-{P1_STATES[-1]}", str(p1_seed(t)))
        return
    raise ValueError(f"provenance: an unexpected folder {f.parent}")


def check_provenance(root, check=None) -> dict:
    """One commit, clean trees, L4 only, pi0.5 at its revision with no rename, n_action_steps 10, 520 steps, one package
    set and one policy path in every record; each record has the protocol's settings for its folder (``check``, by
    default P1's check_settings; analyze_pi05_main passes P2's)."""
    check = check_settings if check is None else check
    records = []
    for f in sorted(Path(root).rglob("provenance.jsonl")):
        for line in open(f):
            r = json.loads(line)
            stg = r["settings"]
            check(root, f, r)
            flags = [r[k] for k in a.DIRTY_KEYS if k in r]
            _require(r.get("git_dirty") is False and flags and all(v is False for v in flags), f, "a dirty tree")
            _require(stg["n_action_steps"] == 10 and stg["max_steps"] == 520, f, "n_action_steps or max_steps")
            _require(stg.get("rename_map") == {}, f, f"rename_map {stg.get('rename_map')}")
            _require(bool(r.get("gpus")) and all(g == GPU for g in r["gpus"]), f, f"GPUs {r.get('gpus')}")
            _require(str(stg["policy_path"]).rstrip("/").endswith(
                f"models--lerobot--pi05_libero_finetuned_v044/snapshots/{POLICY_REVISION}"), f,
                f"policy {stg['policy_path']}")
            records.append(r)
    if not records:
        raise ValueError("provenance: no records")
    commits = {r.get("git_commit") for r in records}
    if len(commits) != 1 or None in commits:
        raise ValueError(f"provenance: commits {commits}")
    if len({json.dumps(r.get("packages"), sort_keys=True) for r in records}) != 1:
        raise ValueError("provenance: packages changed between records")
    if len({r["settings"]["policy_path"] for r in records}) != 1:
        raise ValueError("provenance: more than one policy path")
    return {"records": len(records), "commit": commits.pop()}


# ---- harness ------------------------------------------------------------------------------------------------------

def _harness_rows(d: Path, job: str) -> dict:
    path = d / job / "per_episode_base.csv"
    rows = _rows(path) if path.exists() else {}
    if set(rows) != HARNESS_KEYS:
        raise ValueError(f"harness {d.name}/{job}: has {len(rows)} of {len(HARNESS_KEYS)} episodes; finish the run")
    with open(path) as fh:
        if {int(r["task_id"]) for r in csv.DictReader(fh)} != {HARNESS_TASK}:
            raise ValueError(f"{path}: another task's rows")
    return rows


def harness(root) -> dict:
    """The first session's a and b agree; every later session's a agrees with the first session's a."""
    sessions = sorted((d for d in Path(root, "harness").glob("session*") if _session_no(d.name) is not None),
                      key=lambda p: _session_no(p.name))
    if not sessions:
        raise ValueError("harness: no session has run")
    ref = _harness_rows(sessions[0], FIRST)
    per = {sessions[0].name: sum(_harness_rows(sessions[0], SECOND)[k] == ref[k] for k in ref)}
    for d in sessions[1:]:
        if (d / SECOND).exists():
            raise ValueError(f"harness {d.name}: only the first session runs {SECOND}")
        new = _harness_rows(d, FIRST)
        per[d.name] = sum(new[k] == ref[k] for k in ref)
    aborted = sorted(d.name for d in Path(root, "harness").glob("_aborted_session*"))
    n = len(HARNESS_KEYS)
    return {"same": per, "episodes": n, "passes": all(v == n for v in per.values()), "aborted": aborted,
            "reference": {f"{seed}": list(v) for (seed, _), v in sorted(ref.items())}}


# ---- P1 -----------------------------------------------------------------------------------------------------------

def p1_rows(root) -> dict[tuple[int, int], int]:
    """{(task, state): success} of P1's 300 episodes; refuses a missing, partial or foreign file (pi0's reader: same
    folders, seeds and states)."""
    return a.p1_rows(root)


def p1_summary(rows: dict) -> dict:
    k, n = sum(rows.values()), len(rows)
    failed = sorted(key for key, y in rows.items() if y == 0)
    return {"successes": k, "episodes": n, "passes": k >= P1_MIN, "interval": list(clopper_pearson(k, n)),
            "per_task": {t: sum(rows[(t, s)] for s in P1_STATES) for t in TASKS},
            "failed": [list(key) for key in failed], "p2_may_run": len(failed) >= MIN_FAILED}


def beside_pi0(pi05: dict, pi0: dict) -> dict:
    """Paired table of pi0.5 and pi0 on the same (task, state) pairs."""
    if set(pi05) != set(pi0):
        raise ValueError("pi0.5 and pi0 P1 cover different (task, state) pairs")
    c = {"both": 0, "pi05_only": 0, "pi0_only": 0, "neither": 0}
    for key in pi05:
        y5, y0 = pi05[key], pi0[key]
        c["both" if y5 and y0 else "pi05_only" if y5 else "pi0_only" if y0 else "neither"] += 1
    failed = [key for key, y in pi05.items() if y == 0]
    return {"counts": c, "pi0_successes": sum(pi0.values()),
            "pi05_failed_also_failed_by_pi0": sum(pi0[key] == 0 for key in failed), "pi05_failed": len(failed)}


def analyse(root, pi0_root=None) -> dict:
    out: dict = {"provenance": check_provenance(root), "harness": harness(root)}
    if not out["harness"]["passes"]:
        out["reading"] = (f"not read: the harness repeated {out['harness']['same']} of {out['harness']['episodes']}; "
                          "find the cause before spending more")
        return out
    rows = p1_rows(root)
    g = p1_summary(rows)
    out["p1"] = g
    out["beside_pi0"] = beside_pi0(rows, pi0_p1_rows() if pi0_root is None else pi0_p1_rows(pi0_root))
    if not g["passes"]:
        out["reading"] = (f"gate fails: {g['successes']} of {g['episodes']} is below {P1_MIN}; check the stack before "
                          "anything else (FAIL-006)")
    elif g["p2_may_run"]:
        out["reading"] = (f"{len(g['failed'])} failed states (>= {MIN_FAILED}): P2 may run, after the fixed-noise "
                          "wrappers accept pi0.5's call and check_step5a passes on pi0.5")
    else:
        out["reading"] = (f"{len(g['failed'])} failed states (< {MIN_FAILED}): pi0.5 fails too rarely here for the "
                          "question; nothing more is run on it")
    return out


def format_report(r: dict) -> str:
    h = r["harness"]
    lines = ['pi0.5 P1 (README "Second VLA: pi0.5, P1"): base rate on LIBERO-10 states 0-29, beside pi0',
             f"provenance: {r['provenance']['records']} records, commit {r['provenance']['commit']}",
             f"harness: {h['same']} of {h['episodes']} equal to the first session's a per session; set aside (a session "
             f"ended inside its harness): {h['aborted'] or 'none'}"]
    if "p1" in r:
        g, b = r["p1"], r["beside_pi0"]
        lines.append(f"P1: {g['successes']} of {g['episodes']} ({100 * g['successes'] / g['episodes']:.1f}%, exact 95% "
                     f"{100 * g['interval'][0]:.1f}-{100 * g['interval'][1]:.1f}%), gate >= {P1_MIN}: "
                     f"{'passes' if g['passes'] else 'FAILS'}; per task "
                     + ", ".join(f"{t}: {k}" for t, k in g["per_task"].items()))
        lines.append(f"failed states ({len(g['failed'])}): " + (", ".join(f"{t}/{s}" for t, s in g["failed"]) or "none"))
        c = b["counts"]
        lines.append(f"beside pi0's P1 ({b['pi0_successes']} of 300) on the same pairs: both {c['both']}, pi0.5 only "
                     f"{c['pi05_only']}, pi0 only {c['pi0_only']}, neither {c['neither']}; of pi0.5's {b['pi05_failed']} "
                     f"failed states pi0 also failed {b['pi05_failed_also_failed_by_pi0']}")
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
        h = harness(args.root)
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
