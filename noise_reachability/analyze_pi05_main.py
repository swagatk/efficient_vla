#!/usr/bin/env python3
"""P2 and P3 of README "Second VLA: pi0.5, P2 and P3": on initial states where pi0.5 fails all of 32 sampled episodes,
does a fresh constant noise per episode (`repeat`) succeed more often than sampling at equal episodes? pi0's P2 and P3
exactly (analyze_pi0_main's screen ids, scene rule, selection, P3 ids and test), on the failed states of pi0.5's
committed P1 run 1. Standard library only.

    python3 -S noise_reachability/analyze_pi05_main.py --root <run folder> --gate harness   # exit 1 stops the run
    python3 -S noise_reachability/analyze_pi05_main.py --root <run folder> --gate screen --out screen.json
    python3 -S noise_reachability/analyze_pi05_main.py --root <run folder> --gate second --out second.json
    python3 -S noise_reachability/analyze_pi05_main.py --root <run folder> --gate select --out selection.json
    python3 -S noise_reachability/analyze_pi05_main.py --root <run folder> --out pi05_report.txt [--table table.csv]

<run folder> holds
  harness/session<k>/base/            every session k, first: P1's 3 harness episodes (task 5 state 0, seeds 1000-1002,
                                      eval_noise_selection `base`), equal to P1 run 1's session 0 `a` (committed)
  harness/session<k>/check_step5a.txt check_step5a.py on task 0; must say "[check] all passed"
  harness/session<k>/repeat_a/, repeat_b/
                                      3 `repeat` episodes (task 5 state 0, ids 0-2, deep_noise_search); the first
                                      session runs a and b at once and they must agree; a later session runs a only,
                                      equal to the first session's a (success and steps)
  harness/_aborted_session<k>/        a session that died inside its harness (set aside by the notebook; counts nowhere)
  harness/*/FAILED                    written by the notebook when a harness failed: the analysis then refuses the run
  p2/task_<t>/screen1/state<s>/       P2: `sampled`, the state's first 8 screen ids (pi0's layout)
  p2/task_<t>/screen2/state<s>/       its next 24 (every state at 0 of 8)
  p2/task_<t>/scene/                  check_scene.py on eligible states, in selection order, until enough pass
  p3/task_<t>/<arm>/state<s>_block<b>/ P3: `repeat` and `sampled` on each selected state, blocks of 10 ids.

P1 is not in the run folder: its failed states come from week6/pi05_second_vla/p1_run1 (sha256-checked).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_pi05_p1 as p  # noqa: E402
import analyze_pi0_main as a  # noqa: E402
from analyze_pi0_main import _base_eval, _plain, _require  # noqa: E402
from analyze_step7 import clopper_pearson  # noqa: E402
from analyze_step8 import round_robin  # noqa: E402
from analyze_step12 import _rows  # noqa: E402
from analyze_step15 import ids_spec  # noqa: E402

P1_ROOT = a.REPO_ROOT / "week6" / "pi05_second_vla" / "p1_run1"
P1_SHA256 = {
    0: "4153b459c7ef0592c910ec424683a7c2b3edd1307ecf56e69aeedefaaa4e7968",
    1: "d18423a5defff813ed6cb7cc31176c088e3dd1310e8bf16e9db27257f029e401",
    2: "473bed6689c0015fe1b0d2f9c20d2bde3b1df2818f56db9a78687d284eea8012",
    3: "b1ba5e2e8ecfb376c359ccee6f5705740a3aed3c5af88be227ca106e9cdf2d62",
    4: "03d35729541a4b609ada77e2fe204795aa15875372a4b7ff356a7c4d899236ee",
    5: "276faffb4f4d54eb165b77640ce1f3998dd11fb1072ba3c70d5c6b55c95e69ed",
    6: "d2c81d03e29aad8bb52fb6c857e43e39493519e6edc408c0bf13daa924dfe5dd",
    7: "d7f9933cad772ea8022e27c24fb16a5f08db4482b1f1af67b4cbe0c5c45b177f",
    8: "fc97ba83b7bdcbab1ec75fea770ac9d388b132fddcc41bc0dc56bb6b1abe8354",
    9: "ed68a4becd9635ed54ae5e93fc147fb14ed7948015e3e3221398aa6d07fe7765",
    "harness": "eb544c9dc83673c41b6643b1c5ba77fdbc213e42480fa9a54fb9841766e67be7",
}
PI0_REPORT = a.REPO_ROOT / "week6" / "pi0_second_vla" / "main_run1" / "pi0_report.txt.json"
PI0_REPORT_SHA256 = "3dcb86e36404b8300c24b8e65abd99f71ce7cad6cb89078c97c7dc635859c894"
HARNESS_TASK, HARNESS_STATE, HARNESS_SEEDS = p.HARNESS_TASK, p.HARNESS_STATE, p.HARNESS_SEEDS
HARNESS_IDS = (0, 1, 2)
HARNESS_KEYS = {(a.EPISODE_SEED_BASE + k, HARNESS_STATE) for k in HARNESS_IDS}
BASE, REPEAT_A, REPEAT_B = "base", "repeat_a", "repeat_b"
STEP5A_FILE, STEP5A_PASSED = "check_step5a.txt", "[check] all passed"
FOCUS_TASK = 8                                    # 10 of P1's 15 failed states: reported, as the protocol says


# ---- P1's failed states (committed) -------------------------------------------------------------------------------

def _check_sha(path: Path, want: str | None) -> None:
    if want is not None and hashlib.sha256(Path(path).read_bytes()).hexdigest() != want:
        raise ValueError(f"{path}: not the committed file")


def p1_rows(p1_root=P1_ROOT, sha=P1_SHA256) -> dict[tuple[int, int], int]:
    """{(task, state): success} of pi0.5's P1 run 1 (sha256-checked unless ``sha`` is None)."""
    for t in a.TASKS:
        _check_sha(a.p1_file(p1_root, t), None if sha is None else sha[t])
    return a.p1_rows(p1_root)


def screen_order(p1_root=P1_ROOT, sha=P1_SHA256) -> list[tuple[int, int]]:
    """P1's failed states in rounds over the tasks, each task's lowest state first, at most MAX_SCREEN (pi0's rule)."""
    failed: dict = {}
    for (t, s), y in sorted(p1_rows(p1_root, sha).items()):
        if y == 0:
            failed.setdefault(t, []).append(s)
    return round_robin(failed, a.MAX_SCREEN)


def p1_harness_rows(p1_root=P1_ROOT, sha=P1_SHA256) -> dict:
    """P1 run 1's session 0 `a`: the 3 harness episodes every P2 session must repeat."""
    path = Path(p1_root, "harness", "session0", p.FIRST, "per_episode_base.csv")
    _check_sha(path, None if sha is None else sha["harness"])
    rows = _rows(path)
    if set(rows) != HARNESS_KEYS:
        raise ValueError(f"{path}: not P1's harness episodes")
    return rows


def pi0_second(path=PI0_REPORT, sha=PI0_REPORT_SHA256) -> tuple[int, int]:
    """(states at 0 of 8, states screened) of pi0's run 1, from its committed report."""
    _check_sha(path, sha)
    r = json.loads(Path(path).read_text())
    return len(r["second"]), r["screened"]


# ---- provenance ---------------------------------------------------------------------------------------------------

def check_settings(root, f: Path, r: dict) -> None:
    """The protocol's settings for the folder ``f`` is in; refuses a folder the protocol does not have (a P1 folder
    included: P1 is committed, not rerun). P2's and P3's folders are pi0's, checked by analyze_pi0_main."""
    stg = r["settings"]
    rel = f.parent.relative_to(Path(root)).parts
    if len(rel) == 3 and rel[0] == "harness" and p._session_no(rel[1]) is not None:
        if rel[2] == BASE:
            _base_eval(f, stg, HARNESS_TASK, str(HARNESS_STATE), HARNESS_SEEDS)
            return
        if rel[2] in (REPEAT_A, REPEAT_B):
            _require(stg.get("family") == a.REPEAT and stg["task_id"] == HARNESS_TASK
                     and stg["init_state"] == HARNESS_STATE and stg["noise_ids"] == ids_spec(HARNESS_IDS), f,
                     "harness settings")
            _plain(f, stg)
            return
    if rel and rel[0] in ("p2", "p3"):
        a.check_settings(root, f, r)
        return
    raise ValueError(f"provenance: an unexpected folder {f.parent}")


def check_provenance(root) -> dict:
    """pi0.5 P1's checks (one clean commit, L4 only, pi0.5 at its revision, no rename, n_action_steps 10, 520 steps,
    one package set and policy path) with this protocol's folders."""
    return p.check_provenance(root, check=check_settings)


# ---- harness ------------------------------------------------------------------------------------------------------

def _harness_rows(d: Path, job: str) -> dict:
    path = d / job / ("per_episode_base.csv" if job == BASE else f"per_episode_repeat_state{HARNESS_STATE}.csv")
    rows = _rows(path) if path.exists() else {}
    if set(rows) != HARNESS_KEYS:
        raise ValueError(f"harness {d.name}/{job}: has {len(rows)} of {len(HARNESS_KEYS)} episodes; finish the run")
    with open(path) as fh:
        if {int(x["task_id"]) for x in csv.DictReader(fh)} != {HARNESS_TASK}:
            raise ValueError(f"{path}: another task's rows")
    return rows


def _step5a_passed(d: Path) -> bool:
    path = d / STEP5A_FILE
    if not path.exists():
        raise ValueError(f"harness {d.name}: {STEP5A_FILE} is missing; finish the run")
    lines = path.read_text().splitlines()
    return STEP5A_PASSED in lines and not any(x.startswith("[check] FAIL") for x in lines)


def harness(root, p1_root=P1_ROOT, sha=P1_SHA256) -> dict:
    """Every session: check_step5a passes; the base episodes equal P1's; the repeat episodes agree (a and b in the first
    session, a with the first session's a later)."""
    marks = sorted(f.parent.name for f in Path(root, "harness").glob("*/FAILED"))
    if marks:
        raise ValueError(f"harness: failed in {marks} (FAILED file); nothing is read until the cause is known")
    sessions = sorted((d for d in Path(root, "harness").glob("session*") if p._session_no(d.name) is not None),
                      key=lambda q: p._session_no(q.name))
    if not sessions:
        raise ValueError("harness: no session has run")
    ref_base = p1_harness_rows(p1_root, sha)
    ref_rep = _harness_rows(sessions[0], REPEAT_A)
    per = {}
    for i, d in enumerate(sessions):
        if i == 0:
            rep = _harness_rows(d, REPEAT_B)
        elif (d / REPEAT_B).exists():
            raise ValueError(f"harness {d.name}: only the first session runs {REPEAT_B}")
        else:
            rep = _harness_rows(d, REPEAT_A)
        base = _harness_rows(d, BASE)
        per[d.name] = {"check_step5a": _step5a_passed(d), BASE: sum(base[k] == ref_base[k] for k in ref_base),
                       "repeat": sum(rep[k] == ref_rep[k] for k in ref_rep)}
    n = len(HARNESS_KEYS)
    aborted = sorted(d.name for d in Path(root, "harness").glob("_aborted_session*"))
    passes = all(v["check_step5a"] and v[BASE] == n and v["repeat"] == n for v in per.values())
    return {"same": per, "episodes": n, "passes": passes, "aborted": aborted,
            "repeat_reference": {f"{seed}": list(v) for (seed, _), v in sorted(ref_rep.items())}}


# ---- the rule and the report --------------------------------------------------------------------------------------

def rule(per: dict) -> dict:
    """analyze_pi0_main's rule, with the reading named for pi0.5."""
    res = a.rule(per)
    if res["read"]:
        res["reading"] = ("passes: constant noise found by search also solves resistant states of pi0.5"
                          if res["passes"] else "fails: not shown for pi0.5 (not 'absent')")
    return res


def analyse(root, p1_root=P1_ROOT, sha=P1_SHA256, pi0_report=PI0_REPORT, pi0_sha=PI0_REPORT_SHA256) -> tuple[dict, dict]:
    out: dict = {"provenance": check_provenance(root), "harness": harness(root, p1_root, sha)}
    if not out["harness"]["passes"]:
        out["reading"] = f"not read: the harness did not repeat ({out['harness']['same']}); find the cause"
        return out, {}
    order = screen_order(p1_root, sha)
    chosen, pending = a.selection(root, order)
    if pending is not None:
        raise ValueError(f"the scene check of {pending} is missing; finish the run")
    second = a.second_states(root, order)
    k0, n0 = pi0_second(pi0_report, pi0_sha)
    out.update({"screened": len(order), "second": [list(k) for k in second],
                "eligible": [list(k) for k in a.eligible(root, order)], "selected": [list(k) for k in chosen],
                "share_at_0_of_8": {"pi05": [len(second), len(order)], "pi05_interval": list(clopper_pearson(len(second), len(order))),
                                    "pi0": [k0, n0], "pi0_interval": list(clopper_pearson(k0, n0))},
                "focus_task": {"task": FOCUS_TASK, "screened": sum(t == FOCUS_TASK for t, _ in order),
                               "selected": sum(t == FOCUS_TASK for t, _ in chosen)}})
    if len(chosen) < a.MIN_SELECTED:                 # P3 does not run: nothing to read
        out.update({"per_state": {}, "rule": rule({f"{t}/{s}": None for t, s in chosen})})
        out["reading"] = out["rule"]["reading"]
        return out, {}
    per, eps = {}, {}
    for e, (t, s) in enumerate(chosen):
        lab = f"{t}/{s}"
        per[lab] = {}
        for arm in a.ARMS:
            rows = a.arm_rows(root, t, s, arm, a.arm_ids(e))
            if rows is None:
                raise ValueError(f"{arm} on {lab}: not every block has run; finish the run")
            per[lab][arm] = (sum(v[0] for v in rows.values()), len(rows))
            eps.update({(arm, t, s, k): v for k, v in rows.items()})
    res = rule(per)
    out.update({"per_state": {lab: {arm: list(v) for arm, v in d.items()} for lab, d in per.items()},
                "rule": res, "reading": res["reading"]})
    return out, eps


def _pct(lo_hi) -> str:
    return f"{100 * lo_hi[0]:.1f}-{100 * lo_hi[1]:.1f}%"


def format_report(r: dict) -> str:
    h = r["harness"]
    lines = ['pi0.5 P2-P3 (README "Second VLA: pi0.5, P2 and P3"): repeat against sampled on states where pi0.5 fails '
             '32 of 32',
             f"provenance: {r['provenance']['records']} records, commit {r['provenance']['commit']}",
             f"harness per session (check_step5a, base equal to P1 of {h['episodes']}, repeat equal of {h['episodes']}): "
             f"{h['same']}; set aside (a session ended inside its harness): {h['aborted'] or 'none'}"]
    if "selected" in r:
        sh, ft = r["share_at_0_of_8"], r["focus_task"]
        lines.append(f"P2: {r['screened']} states screened, {len(r['second'])} at 0 of {a.FIRST_N}, "
                     f"{len(r['eligible'])} eligible (0 of {a.FIRST_N + a.SECOND_N}); selected after the scene check: "
                     + (", ".join(f"{t}/{s}" for t, s in r["selected"]) or "none"))
        lines.append(f"share at 0 of {a.FIRST_N}: pi0.5 {sh['pi05'][0]}/{sh['pi05'][1]} (exact 95% "
                     f"{_pct(sh['pi05_interval'])}), pi0 {sh['pi0'][0]}/{sh['pi0'][1]} ({_pct(sh['pi0_interval'])}); "
                     f"task {ft['task']}: {ft['screened']} of the screened, {ft['selected']} of the selected")
        for lab, d in r["per_state"].items():
            lines.append(f"  {lab}: " + ", ".join(f"{arm} {v[0]}/{v[1]}" for arm, v in d.items()))
    res = r.get("rule", {})
    if res.get("read"):
        lines.append("pooled: " + ", ".join(f"{arm} {v[0]}/{v[1]}" for arm, v in res["pooled"].items())
                     + "; exact 95%: " + ", ".join(f"{arm} {_pct(iv)}" for arm, iv in res["intervals"].items()))
        lines.append(f"P3 repeat above sampled: exact stratified one-sided p = {res['p']:.3g} -> "
                     f"{'passes' if res['passes'] else 'fails'} (at {a.ALPHA})")
        lines.append("leave one state out, p: " + ", ".join(f"{k} {v:.3g}" for k, v in res["leave_one_out"].items()))
        lines.append("coverage (states with a success): " + ", ".join(f"{arm} {v}" for arm, v in res["coverage"].items())
                     + f"; Mantel-Haenszel odds ratio {res['mantel_haenszel_or']:.2f}")
    lines.append(f"READING: {r['reading']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--gate", choices=("harness", "screen", "second", "select"), default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--table", default=None)
    args = ap.parse_args(argv)
    if args.gate == "harness":
        check_provenance(args.root)
        h = harness(args.root)
        if args.out:
            Path(args.out).write_text(json.dumps(h) + "\n")
        print(json.dumps(h))
        return 0 if h["passes"] else 1
    if args.gate is not None:
        check_provenance(args.root)   # a bad record stops the run here, not at the end
        order = screen_order()
        if args.gate == "screen":
            res = {"screen": [list(k) for k in order],
                   "screen1": {f"{t}/{s}": ids_spec(a.screen_ids(order, t, s, 1)) for t, s in order},
                   "screen2": {f"{t}/{s}": ids_spec(a.screen_ids(order, t, s, 2)) for t, s in order}}
        elif args.gate == "second":
            res = {"second": [list(k) for k in a.second_states(args.root, order)]}
        else:
            chosen, pending = a.selection(args.root, order)
            res = {"eligible": [list(k) for k in a.eligible(args.root, order)], "selected": [list(k) for k in chosen],
                   "pending_scene": list(pending) if pending else None,
                   "blocks": {f"{t}/{s}": [ids_spec(bl) for bl in a.blocks(a.arm_ids(e))]
                              for e, (t, s) in enumerate(chosen)}}
        text = json.dumps(res)
        if args.out:
            Path(args.out).write_text(text + "\n")
        print(text)
        return 0
    r, eps = analyse(args.root)
    text = format_report(r)
    if args.out:
        Path(args.out).write_text(text + "\n")
        Path(args.out + ".json").write_text(json.dumps(r, indent=1, default=str) + "\n")
    if args.table and eps:
        with open(args.table, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["arm", "task_id", "init_state", "noise_id", "success", "steps"])
            for (arm, t, s, k), (y, n) in sorted(eps.items()):
                w.writerow([arm, t, s, k, y, n])
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
