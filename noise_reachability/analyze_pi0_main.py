#!/usr/bin/env python3
"""P1-P3 of README "Second VLA: pi0": on initial states where pi0 fails all of 32 sampled episodes, does a fresh
constant noise per episode (`repeat`) succeed more often than sampling at equal episodes? Standard library only.

    python3 -S noise_reachability/analyze_pi0_main.py --root <run folder> --gate harness   # exit 1 stops the run
    python3 -S noise_reachability/analyze_pi0_main.py --root <run folder> --gate p1 --out p1.json   # exit 1 stops it
    python3 -S noise_reachability/analyze_pi0_main.py --root <run folder> --gate second --out second.json
    python3 -S noise_reachability/analyze_pi0_main.py --root <run folder> --gate select --out selection.json
    python3 -S noise_reachability/analyze_pi0_main.py --root <run folder> --out pi0_report.txt [--table table.csv]

<run folder> holds
  harness/session<k>/{sampled,repeat,base}/  every session k, first: P0's 6 committed episodes (task 5 state 0, ids 0-2)
                                             with deep_noise_search, and the 3 sampled ones again through
                                             eval_noise_selection's `base` (the program P1 runs); all 9 must match P0
  harness/_aborted_session<k>/               a session that died inside its harness (the notebook moves it here; its
                                             episodes count nowhere)
  p1/task_<t>/                               P1: eval_noise_selection `base`, init states 0-29, one seed per task
  p2/task_<t>/screen1/state<s>/              P2: `sampled`, the state's first 8 screen ids (at most 40 P1 failures)
  p2/task_<t>/screen2/state<s>/              its next 24 (the first 20 states at 0 of 8)
  p2/task_<t>/scene/                         check_scene.py on eligible states, in selection order, until enough pass
  p3/task_<t>/<arm>/state<s>_block<b>/       P3: `repeat` and `sampled` on each selected state, blocks of BLOCK ids.

- *P1 gate*: P1 successes in [P1_MIN, P1_MAX] of 300 (33-54%, about 10 points around the published 43.4%).
- *Gate*: at least MIN_SELECTED selected states (after the scene check); otherwise nothing is read.
- *Test*: `repeat` above `sampled`, exact stratified one-sided over the selected states, at ALPHA.
- *Scene check*: as step 8 (no body moves between two resets with different environment seeds), except that on the
  five tasks with fixtures LIBERO places at random at every reset, those fixtures may move (SCENE_VARIES, measured with
  diag_fixture.py: tasks 2 and 5 with the environment seed, tasks 3, 8 and 9 even without it, FAIL-010); both arms meet
  them alike, as task 8 in steps 1, 6 and 7. Any other body that moves fails the state.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stratified_tests as st  # noqa: E402
from analyze_step5a import read_rows  # noqa: E402
from analyze_step7 import clopper_pearson  # noqa: E402
from analyze_step8 import round_robin  # noqa: E402
from analyze_step12 import _rows  # noqa: E402
from analyze_step15 import ids_spec  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
EPISODE_SEED_BASE = 1000                         # deep_noise_search: an episode's seed is 1000 + its noise id
POLICY_REVISION = "45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f"   # lerobot/pi0_libero_finetuned_v044
GPU = "NVIDIA L4"                                # P0's GPU (week6/pi0_second_vla/p0_colab_v2): every episode runs on it
DIRTY_KEYS = ("git_dirty_noise_reachability", "git_dirty_sfbc")
TASKS = tuple(range(10))
P1_STATES = tuple(range(30))
P1_SEED_BASE = 71000                             # P1's one episode seed per task: 71000 + t (fresh for pi0)
P1_MIN, P1_MAX = 99, 162                         # of 300: 33% and 54%, inclusive
MAX_SCREEN, MAX_SECOND = 40, 20
SCREEN_ID_BASE, SCREEN_STRIDE = 80000, 40
FIRST_N, SECOND_N = 8, 24                        # 0 of 8, then 0 of 32 in all: eligible
MAX_SELECTED, MIN_SELECTED = 8, 4
ARM_ID_BASE, ARM_STRIDE = 90000, 100
B, BLOCK = 40, 10                                # episodes per selected state and arm; ids per process
SAMPLED, REPEAT = "sampled", "repeat"
ARMS = (REPEAT, SAMPLED)
ALPHA = 0.05
SCENE_VARIES = {2: {"flat_stove_1_main"}, 3: {"white_cabinet_1_main", "wine_rack_1_main"}, 5: {"desk_caddy_1_main"},
                8: {"flat_stove_1_main"}, 9: {"microwave_1_main"}}   # week6/pi0_second_vla/fixture_check.txt
HARNESS_TASK, HARNESS_STATE, HARNESS_IDS = 5, 0, (0, 1, 2)
HARNESS_BASE_SEEDS = "1000-1002"                 # eval_noise_selection's seeds: P0's sampled episodes again
P0_DIR = REPO_ROOT / "week6" / "pi0_second_vla" / "p0_colab_v2" / "one"
P0_SHA256 = {SAMPLED: "c259b5251c9b5df9ad0885d1a4ac3186cf614717b8eadd9ae6479417b493b7a8",
             REPEAT: "2bf0205dd45a4b2acb4a4add34cdbc2704e9b218ee0dbe706805278e96bf7cdb"}


def _require(cond: bool, f, what: str) -> None:
    if not cond:
        raise ValueError(f"provenance: {what} in {f}")


# ---- P1 -----------------------------------------------------------------------------------------------------------

def p1_seed(task: int) -> int:
    return P1_SEED_BASE + task


def p1_file(root, task: int) -> Path:
    return Path(root, "p1", f"task_{task}", "per_episode_base.csv")


def p1_rows(root) -> dict[tuple[int, int], int]:
    """{(task, state): success} of P1's 300 episodes; refuses a missing, partial or foreign file."""
    out = {}
    for t in TASKS:
        path = p1_file(root, t)
        if not path.exists():
            raise ValueError(f"P1 task {t} has not run; finish the run")
        rows = _rows(path)                    # one seed for all of a task's states: keyed by (seed, state)
        if any(y not in (0, 1) for y, _ in rows.values()):
            raise ValueError(f"{path}: a success that is not 0 or 1")
        want = {(p1_seed(t), s) for s in P1_STATES}
        if set(rows) != want:
            raise ValueError(f"P1 task {t}: {len(set(rows) & want)} of {len(want)} episodes and "
                             f"{len(set(rows) - want)} others; finish the run")
        with open(path) as f:
            if {int(r["task_id"]) for r in csv.DictReader(f)} != {t}:
                raise ValueError(f"{path}: another task's rows")
        out.update({(t, s): rows[(p1_seed(t), s)][0] for s in P1_STATES})
    return out


def p1_gate(root) -> dict:
    rows = p1_rows(root)
    k = sum(rows.values())
    return {"successes": k, "episodes": len(rows), "passes": P1_MIN <= k <= P1_MAX,
            "per_task": {t: sum(rows[(t, s)] for s in P1_STATES) for t in TASKS},
            "interval": list(clopper_pearson(k, len(rows)))}


# ---- P2: the screen and the selection -----------------------------------------------------------------------------

def screen_order(root) -> list[tuple[int, int]]:
    """P1's failed states in rounds over the tasks, each task's lowest state first, at most MAX_SCREEN."""
    rows = p1_rows(root)
    failed: dict = {}
    for (t, s), y in rows.items():
        if y == 0:
            failed.setdefault(t, []).append(s)
    return round_robin(failed, MAX_SCREEN)


def screen_ids(order: list, task: int, state: int, part: int) -> list[int]:
    first = SCREEN_ID_BASE + SCREEN_STRIDE * order.index((task, state))
    return list(range(first, first + FIRST_N)) if part == 1 else list(range(first + FIRST_N, first + FIRST_N + SECOND_N))


def screen_dir(root, task: int, state: int, part: int) -> Path:
    return Path(root, "p2", f"task_{task}", f"screen{part}", f"state{state}")


def screen_hits(root, order, task: int, state: int, part: int) -> int | None:
    """Successes on the part's ids, or None if its file is missing; a partial or foreign file is an error."""
    path = screen_dir(root, task, state, part) / f"per_episode_sampled_state{state}.csv"
    if not path.exists():
        return None
    rows = _rows(path)
    read_rows(path)
    want = {(EPISODE_SEED_BASE + k, state) for k in screen_ids(order, task, state, part)}
    if set(rows) != want:
        raise ValueError(f"screen{part} {task}/{state}: {len(set(rows) & want)} of {len(want)} episodes and "
                         f"{len(set(rows) - want)} others; finish the run")
    return sum(v[0] for v in rows.values())


def second_states(root, order=None) -> list[tuple[int, int]]:
    """States at 0 of 8, in screen order, at most MAX_SECOND; refuses an unfinished first part."""
    order = screen_order(root) if order is None else order
    out = []
    for t, s in order:
        h = screen_hits(root, order, t, s, 1)
        if h is None:
            raise ValueError(f"screen1 {t}/{s} has not run; finish the run")
        if h == 0 and len(out) < MAX_SECOND:
            out.append((t, s))
    return out


def eligible(root, order=None) -> list[tuple[int, int]]:
    """States at 0 of 32, in selection order (rounds over tasks, lowest state first)."""
    order = screen_order(root) if order is None else order
    by_task: dict = {}
    for t, s in second_states(root, order):
        h = screen_hits(root, order, t, s, 2)
        if h is None:
            raise ValueError(f"screen2 {t}/{s} has not run; finish the run")
        if h == 0:
            by_task.setdefault(t, []).append(s)
    return round_robin(by_task)


def scene_passes(record: dict, task: int) -> bool:
    """Step 8's check, except that the task's fixtures LIBERO places at random (SCENE_VARIES) may move."""
    moved = set(record["moved"])
    if bool(record["same"]) != (not moved):
        raise ValueError(f"scene record of {task}/{record['init_state']}: 'same' disagrees with 'moved'")
    return moved <= SCENE_VARIES.get(task, set())


def scene_of(root, task: int, state: int) -> bool | None:
    """Whether the state passes the scene check; None if not checked. Refuses a file for another state."""
    path = Path(root, "p2", f"task_{task}", "scene", f"scene_state{state}.json")
    if not path.exists():
        return None
    r = json.loads(path.read_text())
    if r["task_id"] != task or r["init_state"] != state:
        raise ValueError(f"{path}: another state")
    return scene_passes(r, task)


def selection(root, order=None) -> tuple[list[tuple[int, int]], tuple[int, int] | None]:
    """(selected states, next state whose scene check is needed or None). A failed scene is passed over."""
    chosen = []
    for key in eligible(root, order):
        if len(chosen) == MAX_SELECTED:
            break
        same = scene_of(root, *key)
        if same is None:
            return chosen, key
        if same:
            chosen.append(key)
    return chosen, None


# ---- P3 -----------------------------------------------------------------------------------------------------------

def arm_ids(e: int) -> list[int]:
    """The ids both arms run on the e-th selected state."""
    return [ARM_ID_BASE + ARM_STRIDE * e + j for j in range(B)]


def blocks(ids: list[int]) -> list[list[int]]:
    return [sorted(ids[b:b + BLOCK]) for b in range(0, len(ids), BLOCK)]


def arm_file(root, task: int, state: int, arm: str, b: int) -> Path:
    return Path(root, "p3", f"task_{task}", arm, f"state{state}_block{b}", f"per_episode_{arm}_state{state}.csv")


def arm_rows(root, task: int, state: int, arm: str, ids: list[int]) -> dict[int, tuple[int, int]] | None:
    """{id: (success, steps)}, or None if a block has not run; foreign or missing rows in a block that ran are an error."""
    out = {}
    for b, bl in enumerate(blocks(ids)):
        path = arm_file(root, task, state, arm, b)
        if not path.exists():
            return None
        rows = _rows(path)
        read_rows(path)
        want = {(EPISODE_SEED_BASE + k, state) for k in bl}
        if set(rows) != want:
            raise ValueError(f"{arm} {task}/{state} block {b}: {len(set(rows) & want)} of {len(bl)} episodes and "
                             f"{len(set(rows) - want)} others; finish the run")
        out.update({seed - EPISODE_SEED_BASE: v for (seed, _), v in rows.items()})
    return out


# ---- provenance and the harness -----------------------------------------------------------------------------------

def _plain(f, stg) -> None:
    _require(all(stg.get(k) is None for k in ("jitter_seeds", "record_dir", "lora_dir", "feature_dir", "rho", "sigma",
                                              "action_offset_scale", "perturb_scale", "perturb_seeds", "offset_rho")),
             f, "not a plain search of the base")


def _base_eval(f, stg, task: int, states: str, seeds: str) -> None:
    _require(stg.get("policies") == "base" and stg["task_id"] == task and stg.get("init_states") == states
             and stg.get("seeds") == seeds, f, "eval_noise_selection settings")


def check_settings(root, f: Path, r: dict) -> None:
    """The protocol's settings for the folder ``f`` is in; refuses a folder the protocol does not have. P2's and P3's
    ids are checked against the outcomes that chose them when their rows are read."""
    stg = r["settings"]
    rel = f.parent.relative_to(Path(root)).parts
    if len(rel) == 3 and rel[0] == "harness" and (rel[1].removeprefix("session").isdigit()
                                                  or rel[1].removeprefix("_aborted_session").isdigit()):
        if rel[2] == "base":
            _base_eval(f, stg, HARNESS_TASK, str(HARNESS_STATE), HARNESS_BASE_SEEDS)
            return
        _require(rel[2] in ARMS and stg.get("family") == rel[2] and stg["task_id"] == HARNESS_TASK
                 and stg["init_state"] == HARNESS_STATE and stg["noise_ids"] == ids_spec(HARNESS_IDS), f,
                 "harness settings")
        _plain(f, stg)
        return
    tasks = {f"task_{t}": t for t in TASKS}
    if len(rel) == 2 and rel[0] == "p1" and rel[1] in tasks:
        t = tasks[rel[1]]
        _base_eval(f, stg, t, f"{P1_STATES[0]}-{P1_STATES[-1]}", str(p1_seed(t)))
        return
    if len(rel) == 3 and rel[0] == "p2" and rel[1] in tasks and rel[2] == "scene":
        _require(stg["task_id"] == tasks[rel[1]] and stg["init_state"] in P1_STATES and "family" not in stg, f,
                 "scene check")
        return
    if len(rel) == 4 and rel[0] == "p2" and rel[1] in tasks and rel[2] in ("screen1", "screen2") \
            and rel[3].startswith("state") and rel[3].removeprefix("state").isdigit():
        s = int(rel[3].removeprefix("state"))
        _require(stg["task_id"] == tasks[rel[1]] and stg["init_state"] == s and s in P1_STATES
                 and stg.get("family") == SAMPLED, f, "screen settings")
        _plain(f, stg)
        return
    if len(rel) == 4 and rel[0] == "p3" and rel[1] in tasks and rel[2] in ARMS and rel[3].startswith("state") \
            and "_block" in rel[3]:
        s, _ = (int(x) for x in rel[3].removeprefix("state").split("_block"))
        _require(stg["task_id"] == tasks[rel[1]] and stg["init_state"] == s and s in P1_STATES
                 and stg.get("family") == rel[2], f, "arm settings")
        _plain(f, stg)
        return
    raise ValueError(f"provenance: an unexpected folder {f.parent}")


def check_provenance(root, check=None) -> dict:
    """One commit, clean trees, L4 only, pi0 at its revision with no rename, n_action_steps 10, 520 steps and one package
    set in every record; each record has the protocol's settings for its folder (``check``, default check_settings)."""
    check = check_settings if check is None else check
    records = []
    for f in sorted(Path(root).rglob("provenance.jsonl")):
        for line in open(f):
            r = json.loads(line)
            stg = r["settings"]
            check(root, f, r)
            flags = [r[k] for k in DIRTY_KEYS if k in r]
            _require(r.get("git_dirty") is False and flags and all(v is False for v in flags), f, "a dirty tree")
            _require(stg["n_action_steps"] == 10 and stg["max_steps"] == 520, f, "n_action_steps or max_steps")
            _require(stg.get("rename_map") == {}, f, f"rename_map {stg.get('rename_map')}")
            _require(bool(r.get("gpus")) and all(g == GPU for g in r["gpus"]), f, f"GPUs {r.get('gpus')}")
            _require(POLICY_REVISION in stg["policy_path"], f, f"policy {stg['policy_path']}")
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


def p0_rows(p0_dir=P0_DIR) -> dict[str, dict]:
    """{family: {(seed, state): (success, steps)}} of P0's committed one-process episodes (sha256-checked when the
    committed folder is read)."""
    out = {}
    for fam in ARMS:
        path = Path(p0_dir, fam, f"per_episode_{fam}_state{HARNESS_STATE}.csv")
        if Path(p0_dir).resolve() == P0_DIR.resolve() and hashlib.sha256(path.read_bytes()).hexdigest() != P0_SHA256[fam]:
            raise ValueError(f"{path}: not P0's committed file")
        out[fam] = _rows(path)
        if set(out[fam]) != {(EPISODE_SEED_BASE + k, HARNESS_STATE) for k in HARNESS_IDS}:
            raise ValueError(f"{path}: not P0's episodes")
    return out


def harness(root, p0_dir=P0_DIR) -> dict:
    """Every session's harness: P0's 6 episodes with deep_noise_search and its 3 sampled ones through
    eval_noise_selection's `base`. All 9 must equal P0's success and steps."""
    old = p0_rows(p0_dir)
    sessions = sorted((d for d in Path(root, "harness").glob("session*") if d.name.removeprefix("session").isdigit()),
                      key=lambda p: int(p.name.removeprefix("session")))
    if not sessions:
        raise ValueError("harness: no session has run")
    want = {fam: old[fam] for fam in ARMS} | {"base": old[SAMPLED]}
    per = {}
    for d in sessions:
        same = 0
        for job, rows in want.items():
            path = d / job / (f"per_episode_{job}_state{HARNESS_STATE}.csv" if job in ARMS else "per_episode_base.csv")
            new = _rows(path) if path.exists() else {}
            if set(new) != set(rows):
                raise ValueError(f"harness {d.name}/{job}: has {len(new)} of {len(rows)} episodes; finish the run")
            same += sum(new[e] == rows[e] for e in rows)
        per[d.name] = same
    n = sum(len(v) for v in want.values())
    aborted = sorted(d.name for d in Path(root, "harness").glob("_aborted_session*"))
    return {"same": per, "episodes": n, "passes": all(v == n for v in per.values()), "aborted": aborted}


# ---- the rule and the report --------------------------------------------------------------------------------------

def rule(per: dict) -> dict:
    """per: {"t/s": {arm: (successes, episodes)}} over the selected states."""
    labels = list(per)
    if len(labels) < MIN_SELECTED:
        return {"read": False, "reading": f"not read: {len(labels)} selected states (< {MIN_SELECTED})"}
    for lab in labels:
        if per[lab][REPEAT][1] != per[lab][SAMPLED][1]:
            raise ValueError(f"{lab}: unequal episode counts {per[lab]}")
    strata = [tuple(per[lab][REPEAT]) + tuple(per[lab][SAMPLED]) for lab in labels]
    p = st.exact_stratified_greater(strata)
    passes = p < ALPHA
    reading = ("passes: constant noise found by search also solves resistant states of pi0" if passes
               else "fails: not shown for pi0 (not 'absent')")
    pooled = {a: [sum(per[lab][a][i] for lab in labels) for i in (0, 1)] for a in ARMS}
    return {"read": True, "p": p, "passes": passes, "reading": reading, "pooled": pooled,
            "leave_one_out": st.leave_one_out(strata, labels),
            "intervals": {a: list(clopper_pearson(*v)) for a, v in pooled.items()},
            "coverage": {a: sum(per[lab][a][0] > 0 for lab in labels) for a in ARMS},
            "mantel_haenszel_or": st.mantel_haenszel_or(strata)}


def analyse(root, p0_dir=P0_DIR) -> tuple[dict, dict]:
    prov = check_provenance(root)
    h = harness(root, p0_dir)
    out: dict = {"provenance": prov, "harness": h}
    if not h["passes"]:
        out["reading"] = f"not read: the harness reproduced {h['same']} of {h['episodes']}"
        return out, {}
    g = p1_gate(root)
    out["p1"] = g
    if not g["passes"]:
        out["reading"] = f"not read: P1 {g['successes']} of {g['episodes']} is outside {P1_MIN}-{P1_MAX}"
        return out, {}
    order = screen_order(root)
    chosen, pending = selection(root, order)
    if pending is not None:
        raise ValueError(f"the scene check of {pending} is missing; finish the run")
    out.update({"screened": len(order), "second": [list(k) for k in second_states(root, order)],
                "eligible": [list(k) for k in eligible(root, order)], "selected": [list(k) for k in chosen]})
    if len(chosen) < MIN_SELECTED:                 # P3 does not run: nothing to read
        out.update({"per_state": {}, "rule": rule({f"{t}/{s}": None for t, s in chosen})})
        out["reading"] = out["rule"]["reading"]
        return out, {}
    per, eps = {}, {}
    for e, (t, s) in enumerate(chosen):
        lab = f"{t}/{s}"
        per[lab] = {}
        for arm in ARMS:
            rows = arm_rows(root, t, s, arm, arm_ids(e))
            if rows is None:
                raise ValueError(f"{arm} on {lab}: not every block has run; finish the run")
            per[lab][arm] = (sum(v[0] for v in rows.values()), len(rows))
            eps.update({(arm, t, s, k): v for k, v in rows.items()})
    res = rule(per)
    out.update({"per_state": {lab: {a: list(v) for a, v in d.items()} for lab, d in per.items()},
                "rule": res, "reading": res["reading"]})
    return out, eps


def format_report(r: dict) -> str:
    lines = ["pi0 P1-P3 (README \"Second VLA: pi0\"): repeat against sampled on states where pi0 fails 32 of 32",
             f"provenance: {r['provenance']['records']} records, commit {r['provenance']['commit']}",
             f"harness: {r['harness']['same']} of {r['harness']['episodes']} equal to P0 per session; set aside "
             f"(a session ended inside its harness): {r['harness']['aborted'] or 'none'}"]
    if "p1" in r:
        g = r["p1"]
        lines.append(f"P1: {g['successes']} of {g['episodes']} ({100 * g['successes'] / g['episodes']:.1f}%, exact 95% "
                     f"{100 * g['interval'][0]:.1f}-{100 * g['interval'][1]:.1f}%), gate {P1_MIN}-{P1_MAX}: "
                     f"{'passes' if g['passes'] else 'FAILS'}; per task "
                     + ", ".join(f"{t}: {k}" for t, k in g["per_task"].items()))
    if "selected" in r:
        lines.append(f"P2: {r['screened']} states screened, {len(r['second'])} at 0 of {FIRST_N}, "
                     f"{len(r['eligible'])} eligible (0 of {FIRST_N + SECOND_N}); selected after the scene check: "
                     + (", ".join(f"{t}/{s}" for t, s in r["selected"]) or "none"))
        for lab, d in r["per_state"].items():
            lines.append(f"  {lab}: " + ", ".join(f"{a} {v[0]}/{v[1]}" for a, v in d.items()))
    res = r.get("rule", {})
    if res.get("read"):
        lines.append("pooled: " + ", ".join(f"{a} {v[0]}/{v[1]}" for a, v in res["pooled"].items())
                     + "; exact 95%: " + ", ".join(f"{a} {100 * lo:.1f}-{100 * hi:.1f}%"
                                                   for a, (lo, hi) in res["intervals"].items()))
        lines.append(f"P3 repeat above sampled: exact stratified one-sided p = {res['p']:.3g} -> "
                     f"{'passes' if res['passes'] else 'fails'} (at {ALPHA})")
        lines.append("leave one state out, p: " + ", ".join(f"{k} {v:.3g}" for k, v in res["leave_one_out"].items()))
        lines.append("coverage (states with a success): " + ", ".join(f"{a} {v}" for a, v in res["coverage"].items())
                     + f"; Mantel-Haenszel odds ratio {res['mantel_haenszel_or']:.2f}")
    lines.append(f"READING: {r['reading']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--gate", choices=("harness", "p1", "second", "select"), default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--table", default=None)
    a = ap.parse_args(argv)
    if a.gate == "harness":
        check_provenance(a.root)
        h = harness(a.root)
        if a.out:
            Path(a.out).write_text(json.dumps(h) + "\n")
        print(json.dumps(h))
        return 0 if h["passes"] else 1
    if a.gate is not None:
        check_provenance(a.root)   # a bad record stops the run here, not at the end
        if a.gate == "p1":
            g = p1_gate(a.root)
            order = screen_order(a.root) if g["passes"] else []
            res = {"p1": g, "screen": [list(k) for k in order],
                   "screen1": {f"{t}/{s}": ids_spec(screen_ids(order, t, s, 1)) for t, s in order},
                   "screen2": {f"{t}/{s}": ids_spec(screen_ids(order, t, s, 2)) for t, s in order}}
        elif a.gate == "second":
            res = {"second": [list(k) for k in second_states(a.root)]}
        else:
            chosen, pending = selection(a.root)
            res = {"eligible": [list(k) for k in eligible(a.root)], "selected": [list(k) for k in chosen],
                   "pending_scene": list(pending) if pending else None,
                   "blocks": {f"{t}/{s}": [ids_spec(bl) for bl in blocks(arm_ids(e))] for e, (t, s) in enumerate(chosen)}}
        text = json.dumps(res)
        if a.out:
            Path(a.out).write_text(text + "\n")
        print(text)
        return 0 if a.gate != "p1" or res["p1"]["passes"] else 1
    r, eps = analyse(a.root)
    text = format_report(r)
    if a.out:
        Path(a.out).write_text(text + "\n")
        Path(a.out + ".json").write_text(json.dumps(r, indent=1, default=str) + "\n")
    if a.table and eps:
        with open(a.table, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["arm", "task_id", "init_state", "noise_id", "success", "steps"])
            for (arm, t, s, k), (y, n) in sorted(eps.items()):
                w.writerow([arm, t, s, k, y, n])
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
