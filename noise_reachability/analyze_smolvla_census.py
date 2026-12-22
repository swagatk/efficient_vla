#!/usr/bin/env python3
"""README "Diagnostic: SmolVLA's census on pi0's rule": SmolVLA's P1 on the 300 (task, state, seed) of pi0's and pi0.5's
P1, the screen of every failed state (no cap), and pi0's P3 on the states at 0 of 32. pi0's rules exactly
(analyze_pi0_main's screen ids, scene rule, selection, P3 ids and test); the harness checks repeatability within the run
(there is no SmolVLA episode of record on an L4). Standard library only.

    python3 -S noise_reachability/analyze_smolvla_census.py --root <run folder> --gate harness   # exit 1 stops the run
    python3 -S noise_reachability/analyze_smolvla_census.py --root <run folder> --gate p1 --out p1.json   # exit 1 stops it
    python3 -S noise_reachability/analyze_smolvla_census.py --root <run folder> --gate second --out second.json
    python3 -S noise_reachability/analyze_smolvla_census.py --root <run folder> --gate select --out selection.json
    python3 -S noise_reachability/analyze_smolvla_census.py --root <run folder> --out smolvla_census_report.txt [--table t.csv]

<run folder> holds
  harness/session<k>/base_a/, base_b/      every session k, first: task 5 state 0, seeds 1000-1002, eval_noise_selection
                                           `base` (P1's program)
  harness/session<k>/repeat_a/, repeat_b/  task 5 state 0, `repeat` ids 0-2, deep_noise_search (P3's program). The first
                                           session runs a and b at once and they must agree; a later session runs a
                                           only, equal to the first session's a (success and steps)
  harness/_aborted_session<k>/             a session that died inside its harness (set aside by the notebook)
  p1/task_<t>/                             P1: eval_noise_selection `base`, init states 0-29, seed 71000 + t
  p2/task_<t>/screen1|2/state<s>/, p2/task_<t>/scene/, p3/...   pi0's layout (analyze_pi0_main).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_pi0_main as a  # noqa: E402
from analyze_pi0_main import _base_eval, _plain, _require  # noqa: E402
from analyze_step7 import clopper_pearson  # noqa: E402
from analyze_step8 import round_robin  # noqa: E402
from analyze_step12 import _rows  # noqa: E402
from analyze_step15 import ids_spec  # noqa: E402

POLICY_REPO_DIR = "models--lerobot--smolvla_libero"
POLICY_REVISION = "a24f1f380461b665158d52acd140152c79e8b36d"
RENAME_MAP = {"observation.images.image": "observation.images.camera1",
              "observation.images.image2": "observation.images.camera2"}
GPU = "NVIDIA L4"
P1_MIN, P1_MAX = 186, 246                        # of 300: 62% and 82%, inclusive (step 0's 72.0% +- 10 points)
MAX_SECOND = 40                                  # states given the second part (at 0 of 8), in screen order
HARNESS_TASK, HARNESS_STATE, HARNESS_SEEDS = 5, 0, "1000-1002"
HARNESS_IDS = (0, 1, 2)
HARNESS_KEYS = {(a.EPISODE_SEED_BASE + k, HARNESS_STATE) for k in HARNESS_IDS}
JOBS = ("base", "repeat")
FIRST, SECOND = "a", "b"
# Committed results of the other two VLAs (sha256-checked): their P1 on the same 300 pairs and their census.
PI0_REST_REPORT = a.REPO_ROOT / "week6" / "pi0_second_vla" / "rest_run1" / "pi0_rest_report.txt.json"
PI0_REST_SHA256 = "b48e4c5526d754994d3205a073a10c788624648d460a9794248afb0521771b4e"
PI05_REPORT = a.REPO_ROOT / "week6" / "pi05_second_vla" / "main_run1" / "pi05_report.txt.json"
PI05_SHA256 = "13044302aa515edb7a5107cf50e983e07a5963f200704d0839d7d0da8667a9ac"


def _check_sha(path: Path, want: str | None) -> None:
    if want is not None and hashlib.sha256(Path(path).read_bytes()).hexdigest() != want:
        raise ValueError(f"{path}: not the committed file")


def _session_no(name: str) -> int | None:
    for prefix in ("session", "_aborted_session"):
        if name.startswith(prefix) and name.removeprefix(prefix).isdigit():
            return int(name.removeprefix(prefix))
    return None


# ---- provenance ---------------------------------------------------------------------------------------------------

def check_settings(root, f: Path, r: dict) -> None:
    """The protocol's settings for the folder ``f`` is in; refuses a folder the protocol does not have. P1's, P2's and
    P3's folders are pi0's (analyze_pi0_main.check_settings)."""
    stg = r["settings"]
    rel = f.parent.relative_to(Path(root)).parts
    if len(rel) == 3 and rel[0] == "harness" and _session_no(rel[1]) is not None:
        job = {f"{j}_{x}": j for j in JOBS for x in (FIRST, SECOND)}.get(rel[2])
        if job == "base":
            _base_eval(f, stg, HARNESS_TASK, str(HARNESS_STATE), HARNESS_SEEDS)
            return
        if job == "repeat":
            _require(stg.get("family") == a.REPEAT and stg["task_id"] == HARNESS_TASK
                     and stg["init_state"] == HARNESS_STATE and stg["noise_ids"] == ids_spec(HARNESS_IDS), f,
                     "harness settings")
            _plain(f, stg)
            return
    if rel and rel[0] in ("p1", "p2", "p3"):
        a.check_settings(root, f, r)
        return
    raise ValueError(f"provenance: an unexpected folder {f.parent}")


def check_provenance(root) -> dict:
    """One commit, clean trees, L4 only, SmolVLA at its revision with its rename map, n_action_steps 10, 520 steps, one
    package set and one policy path in every record; each record has the protocol's settings for its folder."""
    records = []
    for f in sorted(Path(root).rglob("provenance.jsonl")):
        for line in open(f):
            r = json.loads(line)
            stg = r["settings"]
            check_settings(root, f, r)
            flags = [r[k] for k in a.DIRTY_KEYS if k in r]
            _require(r.get("git_dirty") is False and flags and all(v is False for v in flags), f, "a dirty tree")
            _require(stg["n_action_steps"] == 10 and stg["max_steps"] == 520, f, "n_action_steps or max_steps")
            _require(stg.get("rename_map") == RENAME_MAP, f, f"rename_map {stg.get('rename_map')}")
            _require(bool(r.get("gpus")) and all(g == GPU for g in r["gpus"]), f, f"GPUs {r.get('gpus')}")
            _require(str(stg["policy_path"]).rstrip("/").endswith(f"{POLICY_REPO_DIR}/snapshots/{POLICY_REVISION}"), f,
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

def _harness_file(d: Path, job: str, x: str) -> Path:
    name = "per_episode_base.csv" if job == "base" else f"per_episode_repeat_state{HARNESS_STATE}.csv"
    return d / f"{job}_{x}" / name


def _harness_rows(d: Path, job: str, x: str) -> dict:
    path = _harness_file(d, job, x)
    rows = _rows(path) if path.exists() else {}
    if set(rows) != HARNESS_KEYS:
        raise ValueError(f"harness {d.name}/{job}_{x}: has {len(rows)} of {len(HARNESS_KEYS)} episodes; finish the run")
    with open(path) as fh:
        if {int(r["task_id"]) for r in csv.DictReader(fh)} != {HARNESS_TASK}:
            raise ValueError(f"{path}: another task's rows")
    return rows


def harness(root) -> dict:
    """The first session's a and b agree on both jobs; every later session's a agrees with the first session's a."""
    sessions = sorted((d for d in Path(root, "harness").glob("session*") if _session_no(d.name) is not None),
                      key=lambda p: _session_no(p.name))
    if not sessions:
        raise ValueError("harness: no session has run")
    ref = {job: _harness_rows(sessions[0], job, FIRST) for job in JOBS}
    per = {sessions[0].name: sum(_harness_rows(sessions[0], job, SECOND)[k] == ref[job][k]
                                 for job in JOBS for k in ref[job])}
    for d in sessions[1:]:
        if any((d / f"{job}_{SECOND}").exists() for job in JOBS):
            raise ValueError(f"harness {d.name}: only the first session runs {SECOND}")
        per[d.name] = sum(_harness_rows(d, job, FIRST)[k] == ref[job][k] for job in JOBS for k in ref[job])
    n = len(JOBS) * len(HARNESS_KEYS)
    aborted = sorted(d.name for d in Path(root, "harness").glob("_aborted_session*"))
    return {"same": per, "episodes": n, "passes": all(v == n for v in per.values()), "aborted": aborted,
            "reference": {job: {f"{seed}": list(v) for (seed, _), v in sorted(rows.items())}
                          for job, rows in ref.items()}}


# ---- P1, the screen and the selection -----------------------------------------------------------------------------

def p1_gate(root) -> dict:
    rows = a.p1_rows(root)
    k = sum(rows.values())
    return {"successes": k, "episodes": len(rows), "passes": P1_MIN <= k <= P1_MAX,
            "per_task": {t: sum(rows[(t, s)] for s in a.P1_STATES) for t in a.TASKS},
            "interval": list(clopper_pearson(k, len(rows)))}


def screen_order(root) -> list[tuple[int, int]]:
    """Every P1 failed state, in rounds over the tasks, each task's lowest state first (pi0's order, no cap)."""
    failed: dict = {}
    for (t, s), y in sorted(a.p1_rows(root).items()):
        if y == 0:
            failed.setdefault(t, []).append(s)
    return round_robin(failed)


def zero_of_8(root, order: list) -> list[tuple[int, int]]:
    """Every screened state at 0 of 8, in screen order (no cap); refuses an unfinished first part."""
    out = []
    for t, s in order:
        h = a.screen_hits(root, order, t, s, 1)
        if h is None:
            raise ValueError(f"screen1 {t}/{s} has not run; finish the run")
        if h == 0:
            out.append((t, s))
    return out


def second_states(root, order: list) -> list[tuple[int, int]]:
    """The states given the second part: the first MAX_SECOND at 0 of 8, in screen order."""
    return zero_of_8(root, order)[:MAX_SECOND]


def eligible(root, order: list) -> list[tuple[int, int]]:
    """States at 0 of 32, in selection order (rounds over tasks, lowest state first)."""
    by_task: dict = {}
    for t, s in second_states(root, order):
        h = a.screen_hits(root, order, t, s, 2)
        if h is None:
            raise ValueError(f"screen2 {t}/{s} has not run; finish the run")
        if h == 0:
            by_task.setdefault(t, []).append(s)
    return round_robin(by_task)


def selection(root, order: list) -> tuple[list[tuple[int, int]], tuple[int, int] | None]:
    """(selected states, next state whose scene check is needed or None): analyze_pi0_main.selection's rule."""
    chosen = []
    for key in eligible(root, order):
        if len(chosen) == a.MAX_SELECTED:
            break
        same = a.scene_of(root, *key)
        if same is None:
            return chosen, key
        if same:
            chosen.append(key)
    return chosen, None


# ---- beside pi0 and pi0.5 -----------------------------------------------------------------------------------------

def others_p1() -> dict[str, dict]:
    """{"pi0": rows, "pi05": rows}: their committed P1 on the same 300 pairs (sha256-checked by their modules)."""
    from analyze_pi0_lerobot_eval import p1_rows as pi0_rows
    import analyze_pi05_main as m5
    return {"pi0": pi0_rows(), "pi05": m5.p1_rows()}


def paired(smol: dict, other: dict) -> dict:
    if set(smol) != set(other):
        raise ValueError("P1 files cover different (task, state) pairs")
    c = {"both": 0, "smolvla_only": 0, "other_only": 0, "neither": 0}
    for key in smol:
        y, z = smol[key], other[key]
        c["both" if y and z else "smolvla_only" if y else "other_only" if z else "neither"] += 1
    return c


def others_census(pi0_path=PI0_REST_REPORT, pi0_sha=PI0_REST_SHA256, pi05_path=PI05_REPORT, pi05_sha=PI05_SHA256) -> dict:
    """pi0's (all 153 failed states, from the rest run's report, which adds run 1's 40) and pi0.5's census."""
    _check_sha(pi0_path, pi0_sha)
    _check_sha(pi05_path, pi05_sha)
    r0, r5 = json.loads(Path(pi0_path).read_text()), json.loads(Path(pi05_path).read_text())
    if r0["at_0_of_32"].get("not_asked"):
        raise ValueError("pi0's census has states not asked: its count at 0 of 32 is a lower bound")
    n0 = r0["at_0_of_8"]["with_run1"][1]
    return {"pi0": {"failed": n0, "at_0_of_8": r0["at_0_of_8"]["with_run1"][0],
                    "at_0_of_32": r0["at_0_of_32"]["with_run1"][0]},
            "pi05": {"failed": r5["screened"], "at_0_of_8": len(r5["second"]), "at_0_of_32": len(r5["eligible"])}}


def census(root, order: list) -> dict:
    """This run's failed states, at 0 of 8 and at 0 of 32 (exact 95%); bounds when the second part's cap was hit."""
    z8 = zero_of_8(root, order)
    n = len(order)
    elig = len(eligible(root, order))
    not_asked = len(z8) - len(second_states(root, order))
    return {"failed": n, "at_0_of_8": len(z8), "at_0_of_32": elig, "not_asked": not_asked,
            "interval_0_of_8": list(clopper_pearson(len(z8), n)) if n else None,
            "interval_0_of_32": list(clopper_pearson(elig, n)) if n else None}


# ---- the rule and the report --------------------------------------------------------------------------------------

def rule(per: dict) -> dict:
    """pi0's rule (analyze_pi0_main.rule) with SmolVLA's wording."""
    res = a.rule(per)
    if res["read"]:
        res["reading"] = ("passes: constant noise found by search solves states where SmolVLA fails 32 of 32 (pi0's "
                          "protocol)" if res["passes"] else "fails: not shown for SmolVLA under pi0's protocol (not 'absent')")
    return res


def analyse(root, others=None, others_c=None) -> tuple[dict, dict]:
    prov = check_provenance(root)
    h = harness(root)
    out: dict = {"provenance": prov, "harness": h}
    if not h["passes"]:
        out["reading"] = f"not read: the harness repeated {h['same']} of {h['episodes']}"
        return out, {}
    g = p1_gate(root)
    out["p1"] = g
    if not g["passes"]:
        out["reading"] = f"not read: P1 {g['successes']} of {g['episodes']} is outside {P1_MIN}-{P1_MAX}"
        return out, {}
    rows = a.p1_rows(root)
    others = others_p1() if others is None else others
    out["beside"] = {name: paired(rows, o) for name, o in others.items()}
    order = screen_order(root)
    chosen, pending = selection(root, order)
    if pending is not None:
        raise ValueError(f"the scene check of {pending} is missing; finish the run")
    out["census"] = census(root, order)
    out["others_census"] = others_census() if others_c is None else others_c
    out.update({"screened": len(order), "zero_of_8": [list(k) for k in zero_of_8(root, order)],
                "second": [list(k) for k in second_states(root, order)],
                "eligible": [list(k) for k in eligible(root, order)], "selected": [list(k) for k in chosen]})
    if len(chosen) < a.MIN_SELECTED:
        out.update({"per_state": {}, "rule": rule({f"{t}/{s}": None for t, s in chosen})})
        out["reading"] = out["rule"]["reading"]
        return out, {}
    per, eps = {}, {}
    for e, (t, s) in enumerate(chosen):
        lab = f"{t}/{s}"
        per[lab] = {}
        for arm in a.ARMS:
            arm_rows = a.arm_rows(root, t, s, arm, a.arm_ids(e))
            if arm_rows is None:
                raise ValueError(f"{arm} on {lab}: not every block has run; finish the run")
            per[lab][arm] = (sum(v[0] for v in arm_rows.values()), len(arm_rows))
            eps.update({(arm, t, s, k): v for k, v in arm_rows.items()})
    res = rule(per)
    out.update({"per_state": {lab: {arm: list(v) for arm, v in d.items()} for lab, d in per.items()},
                "rule": res, "reading": res["reading"]})
    return out, eps


def _pct(k: int, n: int, iv) -> str:
    return f"{k}/{n} ({100 * iv[0]:.1f}-{100 * iv[1]:.1f}%)"


def format_report(r: dict) -> str:
    h = r["harness"]
    lines = ["SmolVLA's census on pi0's rule (README \"Diagnostic: SmolVLA's census on pi0's rule\")",
             f"provenance: {r['provenance']['records']} records, commit {r['provenance']['commit']}",
             f"harness: {h['same']} of {h['episodes']} equal to the first session's a per session; set aside (a session "
             f"ended inside its harness): {h['aborted'] or 'none'}"]
    if "p1" in r:
        g = r["p1"]
        lines.append(f"P1: {g['successes']} of {g['episodes']} ({100 * g['successes'] / g['episodes']:.1f}%, exact 95% "
                     f"{100 * g['interval'][0]:.1f}-{100 * g['interval'][1]:.1f}%), gate {P1_MIN}-{P1_MAX}: "
                     f"{'passes' if g['passes'] else 'FAILS'}; per task "
                     + ", ".join(f"{t}: {k}" for t, k in g["per_task"].items()))
    for name, c in r.get("beside", {}).items():
        lines.append(f"beside {name}'s P1 on the same 300 pairs: both {c['both']}, SmolVLA only {c['smolvla_only']}, "
                     f"{name} only {c['other_only']}, neither {c['neither']}")
    if "census" in r:
        c = r["census"]
        if c["failed"]:
            lines.append(f"census: {c['failed']} failed states; at 0 of {a.FIRST_N}: "
                         f"{_pct(c['at_0_of_8'], c['failed'], c['interval_0_of_8'])}; at 0 of {a.FIRST_N + a.SECOND_N}: "
                         f"{_pct(c['at_0_of_32'], c['failed'], c['interval_0_of_32'])}"
                         + (" (a lower bound: the second part's cap was hit)" if c["not_asked"] else ""))
        else:
            lines.append("census: no failed state")
        if c["not_asked"]:
            lines.append(f"  the second part's cap ({MAX_SECOND}) left {c['not_asked']} states at 0 of 8 not asked: "
                         f"at 0 of 32 is {c['at_0_of_32']} to {c['at_0_of_32'] + c['not_asked']}")
        for name, o in r["others_census"].items():
            lines.append(f"  {name}: {o['failed']} failed states; at 0 of 8 {o['at_0_of_8']}; at 0 of 32 {o['at_0_of_32']}")
        lines.append("at 0 of 8: " + (", ".join(f"{t}/{s}" for t, s in r["zero_of_8"]) or "none") + "; eligible: "
                     + (", ".join(f"{t}/{s}" for t, s in r["eligible"]) or "none") + "; selected after the scene check: "
                     + (", ".join(f"{t}/{s}" for t, s in r["selected"]) or "none"))
        for lab, d in r["per_state"].items():
            lines.append(f"  {lab}: " + ", ".join(f"{arm} {v[0]}/{v[1]}" for arm, v in d.items()))
    res = r.get("rule", {})
    if res.get("read"):
        lines.append("pooled: " + ", ".join(f"{arm} {v[0]}/{v[1]}" for arm, v in res["pooled"].items())
                     + "; exact 95%: " + ", ".join(f"{arm} {100 * lo:.1f}-{100 * hi:.1f}%"
                                                   for arm, (lo, hi) in res["intervals"].items()))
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
    ap.add_argument("--gate", choices=("harness", "p1", "second", "select"), default=None)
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
        if args.gate == "p1":
            g = p1_gate(args.root)
            order = screen_order(args.root) if g["passes"] else []
            res = {"p1": g, "screen": [list(k) for k in order],
                   "screen1": {f"{t}/{s}": ids_spec(a.screen_ids(order, t, s, 1)) for t, s in order},
                   "screen2": {f"{t}/{s}": ids_spec(a.screen_ids(order, t, s, 2)) for t, s in order}}
        elif args.gate == "second":
            res = {"second": [list(k) for k in second_states(args.root, screen_order(args.root))]}
        else:
            order = screen_order(args.root)
            chosen, pending = selection(args.root, order)
            res = {"eligible": [list(k) for k in eligible(args.root, order)], "selected": [list(k) for k in chosen],
                   "pending_scene": list(pending) if pending else None,
                   "blocks": {f"{t}/{s}": [ids_spec(bl) for bl in a.blocks(a.arm_ids(e))]
                              for e, (t, s) in enumerate(chosen)}}
        text = json.dumps(res)
        if args.out:
            Path(args.out).write_text(text + "\n")
        print(text)
        return 0 if args.gate != "p1" or res["p1"]["passes"] else 1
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
