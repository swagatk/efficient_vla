#!/usr/bin/env python3
"""README "Third VLA: X-VLA, does constant noise solve its resistant states?": X-VLA's P1 and screen on init states 30-49,
the selection of up to 8 resistant states (these and the census's four), and `repeat` against `sampled` on them. Standard
library only.

    python3 -S noise_reachability/analyze_xvla_p3.py --root <run folder> --gate harness|scenes|p1|second|select --out gate.json
    python3 -S noise_reachability/analyze_xvla_p3.py --root <run folder> --out xvla_p3_report.txt [--table t.csv]

<run folder> holds
  harness/session<k>/base_a, repeat_a (every session), repeat_b (the first), base_retry, repeat_retry (a second try)
  p1/task_<t>/                         states 30-49, one `sampled` episode each, seed 71000 + t
  p2/task_<t>/screen1|2/state<s>/      8 draws on every failed state, 24 more on every state at 0 of 8
  p2/task_<t>/scene/                   check_scene.py, in selection order
  slow/task_<t>/state<s>/              one 800-step rerun of every new state at 0 of 32
  p3/task_<t>/repeat|sampled/state<s>_block<b>/     analyze_pi0_main's layout and ids

One primary test: `repeat` above `sampled`, exact stratified by state, one-sided, 0.05. Everything else is descriptive.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_pi05_p1 as p5  # noqa: E402
import analyze_pi0_main as a  # noqa: E402
import analyze_xvla_census as c  # noqa: E402
import analyze_xvla_p1 as x  # noqa: E402
import check_scene as cs  # noqa: E402
import stratified_tests as st  # noqa: E402
from analyze_pi0_main import _base_eval, _plain, _require  # noqa: E402
from analyze_step7 import clopper_pearson  # noqa: E402
from analyze_step8 import round_robin  # noqa: E402
from analyze_step12 import _rows  # noqa: E402
from analyze_step15 import ids_spec  # noqa: E402

STATES = tuple(range(30, 50))                    # the census and the other VLAs used 0-29
P1_MIN = 162                                     # of 200: 81%, the census's share
SCREEN_ID_BASE = 81200                           # the census's ids end at 81191
CENSUS_ROOT = c.RUN1_BASE.parent / "run1"        # committed; its four states at 0 of 32 enter the selection
CENSUS_RESISTANT = ((1, 18), (6, 14), (6, 20), (9, 13))
HARNESS_IDS = (0, 1, 2)
BASE, REPEAT = "base", "repeat"
JOBS = (BASE, REPEAT)
RETRY = "retry"


# ---- the census ---------------------------------------------------------------------------------------------------

def census_resistant() -> list[tuple[int, int]]:
    """The states at 0 of 32 in the committed census, recomputed from its episodes."""
    order = c.m.screen_order(CENSUS_ROOT)
    found = sorted(k for k, v in c.hits(CENSUS_ROOT, order).items() if v == (0, a.FIRST_N + a.SECOND_N))
    if tuple(found) != CENSUS_RESISTANT:
        raise ValueError(f"the committed census gives {found}, not {CENSUS_RESISTANT}")
    return found


def census_stamp() -> tuple[str, dict]:
    """(package versions, {(seed, state): (success, steps)} of the first harness) of the committed census."""
    r = json.loads((CENSUS_ROOT / "harness/session0/a/provenance.jsonl").read_text().splitlines()[0])
    return json.dumps(r["packages"], sort_keys=True), p5._harness_rows(CENSUS_ROOT / "harness" / "session0", p5.FIRST)


# ---- provenance ---------------------------------------------------------------------------------------------------

def _state(name: str) -> int | None:
    s = name.removeprefix("state")
    return int(s) if name.startswith("state") and s.isdigit() else None


def check_settings(root, f: Path, r: dict) -> None:
    """The protocol's settings for the folder ``f`` is in; refuses a folder the protocol does not have. The ids of the
    draws are checked when their rows are read."""
    stg, rel = r["settings"], c._rel(root, f)
    tasks = {f"task_{t}": t for t in a.TASKS}
    if len(rel) == 3 and rel[0] == "harness" and p5._session_no(rel[1]) is not None:
        job, _, part = rel[2].partition("_")
        if job == BASE and part in ("a", RETRY):
            _base_eval(f, stg, p5.HARNESS_TASK, str(p5.HARNESS_STATE), p5.HARNESS_SEEDS)
            return
        if job == REPEAT and part in ("a", "b", RETRY):
            _require(stg.get("family") == a.REPEAT and stg["task_id"] == p5.HARNESS_TASK
                     and stg["init_state"] == p5.HARNESS_STATE and stg["noise_ids"] == ids_spec(HARNESS_IDS), f, "harness settings")
            _plain(f, stg)
            return
    if len(rel) == 2 and rel[0] == "p1" and rel[1] in tasks:
        t = tasks[rel[1]]
        _base_eval(f, stg, t, ids_spec(STATES), str(a.p1_seed(t)))
        return
    if len(rel) == 3 and rel[0] == "slow" and rel[1] in tasks and _state(rel[2]) in STATES:
        t = tasks[rel[1]]
        _base_eval(f, stg, t, str(_state(rel[2])), str(a.p1_seed(t)))
        return
    if len(rel) == 3 and rel[0] == "p2" and rel[1] in tasks and rel[2] == "scene":
        t, s = tasks[rel[1]], stg["init_state"]
        _require(stg["task_id"] == t and (s in STATES or (t, s) in CENSUS_RESISTANT) and "family" not in stg, f, "scene check")
        return
    if len(rel) == 4 and rel[0] == "p2" and rel[1] in tasks and rel[2] in ("screen1", "screen2") and _state(rel[3]) in STATES:
        _require(stg["task_id"] == tasks[rel[1]] and stg["init_state"] == _state(rel[3])
                 and stg.get("family") == a.SAMPLED, f, "screen settings")
        _plain(f, stg)
        return
    if len(rel) == 4 and rel[0] == "p3" and rel[1] in tasks and rel[2] in a.ARMS:
        t, (name, _, b) = tasks[rel[1]], rel[3].partition("_block")
        s = _state(name)
        if b in [str(i) for i in range(a.B // a.BLOCK)] and (s in STATES or (t, s) in CENSUS_RESISTANT):
            _require(stg["task_id"] == t and stg["init_state"] == s and stg.get("family") == rel[2], f, "arm settings")
            _plain(f, stg)
            return
    raise ValueError(f"provenance: an unexpected folder {f.parent}")


def check_provenance(root) -> dict:
    """The census's file checks; X-VLA P1's checks on every record (800 steps in slow/, 520 elsewhere), one commit, and the
    census's package versions."""
    c.check_files(root, c._limit, but="")                     # nothing here comes from an earlier run
    out = x.check_provenance(root, check=check_settings, max_steps=c._limit)
    first = next(Path(root).rglob("provenance.jsonl"))       # all records have one package set by now
    if json.dumps(json.loads(first.read_text().splitlines()[0])["packages"], sort_keys=True) != census_stamp()[0]:
        raise ValueError("provenance: other package versions than the census's")
    return out


# ---- harness ------------------------------------------------------------------------------------------------------

def _harness_rows(d: Path, job: str, part: str) -> dict | None:
    """The job's 3 episodes, or None if its file is missing or unfinished."""
    path = d / f"{job}_{part}" / ("per_episode_base.csv" if job == BASE else f"per_episode_repeat_state{p5.HARNESS_STATE}.csv")
    rows = _rows(path) if path.exists() else {}
    if not set(rows) <= p5.HARNESS_KEYS:
        raise ValueError(f"{path}: other episodes than the harness's")
    return rows if set(rows) == p5.HARNESS_KEYS else None


def harness(root) -> dict:
    """Every session's `base_a` against the census's harness; `repeat_a`, episode by episode, against the first session's two
    runs (that session's own check is `repeat_b` against `repeat_a`). A job with an episode that does not match runs once
    more: the second `base` try counts alone; of `repeat`, an episode matches if either try does. ``same``: episodes
    matched; ``retry_needed``: [session, job] still to run."""
    sessions = sorted((d for d in Path(root, "harness").glob("session*") if p5._session_no(d.name) is not None),
                      key=lambda d: p5._session_no(d.name))
    if not sessions:
        raise ValueError("harness: no session has run")
    first = sessions[0]
    census = census_stamp()[1]
    one, two = (_harness_rows(first, REPEAT, part) for part in "ab")
    if one is None or two is None:
        raise ValueError(f"harness {first.name}/{REPEAT}_{'a' if one is None else 'b'}: unfinished; finish the run")
    same, tries, needed = {}, {}, []
    for d in sessions:
        if d != first and (d / f"{REPEAT}_b").exists():
            raise ValueError(f"harness {d.name}: only the first session runs {REPEAT}_b")
        for job in JOBS:
            part = "b" if job == REPEAT and d == first else "a"
            new = _harness_rows(d, job, part)
            if new is None:
                raise ValueError(f"harness {d.name}/{job}_{part}: unfinished; finish the run")
            refs = [census] if job == BASE else [one] if d == first else [one, two]
            hit = {k for k in new if new[k] in [r[k] for r in refs]}
            n = len(hit)
            again = d / f"{job}_{RETRY}"
            if n == len(p5.HARNESS_KEYS):
                if again.exists():
                    raise ValueError(f"{again}: a second try that the rule does not ask for")
            else:
                second = _harness_rows(d, job, RETRY)
                if second is None:
                    needed.append([d.name, job])
                else:
                    refs = [census] if job == BASE else [one, two]
                    again_hit = {k for k in second if second[k] in [r[k] for r in refs]}
                    tries[f"{d.name}/{job}"], n = n, len(again_hit if job == BASE else hit | again_hit)
            same[f"{d.name}/{job}"] = n
    return {"same": same, "episodes": len(p5.HARNESS_KEYS), "passes": all(n == len(p5.HARNESS_KEYS) for n in same.values()),
            "retry_needed": needed, "first_try": tries,
            "aborted": sorted(d.name for d in Path(root, "harness").glob("_aborted_session*"))}


# ---- step 1: P1 and the screen ------------------------------------------------------------------------------------

def p1_rows(root) -> dict[tuple[int, int], int]:
    """{(task, state): success} of the 200 episodes; refuses a missing, partial or foreign file."""
    out = {}
    for t in a.TASKS:
        path = a.p1_file(root, t)
        if not path.exists():
            raise ValueError(f"P1 task {t} has not run; finish the run")
        rows, want = _rows(path), {(a.p1_seed(t), s) for s in STATES}
        if set(rows) != want:
            raise ValueError(f"P1 task {t}: {len(set(rows) & want)} of {len(want)} episodes and {len(set(rows) - want)} others; finish the run")
        out.update({(t, s): rows[(a.p1_seed(t), s)][0] for s in STATES})
    return out


def p1_gate(root) -> dict:
    rows = p1_rows(root)
    k = sum(rows.values())
    return {"successes": k, "episodes": len(rows), "passes": k >= P1_MIN, "interval": list(clopper_pearson(k, len(rows))),
            "per_task": {t: sum(rows[(t, s)] for s in STATES) for t in a.TASKS}}


def rounds(keys) -> list[tuple[int, int]]:
    """In rounds over the tasks, each task's lowest state first."""
    by_task: dict = {}
    for t, s in sorted(keys):
        by_task.setdefault(t, []).append(s)
    return round_robin(by_task)


def screen_order(root) -> list[tuple[int, int]]:
    return rounds(k for k, y in p1_rows(root).items() if y == 0)


def screen_ids(order: list, task: int, state: int, part: int) -> list[int]:
    first = SCREEN_ID_BASE + a.SCREEN_STRIDE * order.index((task, state))
    return list(range(first, first + a.FIRST_N)) if part == 1 else list(range(first + a.FIRST_N, first + a.FIRST_N + a.SECOND_N))


def screen_hits(root, order: list, task: int, state: int, part: int) -> int:
    path = a.screen_dir(root, task, state, part) / f"per_episode_sampled_state{state}.csv"
    if not path.exists():
        raise ValueError(f"screen{part} {task}/{state} has not run; finish the run")
    rows, want = _rows(path), {(a.EPISODE_SEED_BASE + k, state) for k in screen_ids(order, task, state, part)}
    if set(rows) != want:
        raise ValueError(f"screen{part} {task}/{state}: {len(set(rows) & want)} of {len(want)} episodes and "
                         f"{len(set(rows) - want)} others; finish the run")
    return sum(y for y, _ in rows.values())


def zero_of_8(root, order: list) -> list[tuple[int, int]]:
    return [k for k in order if screen_hits(root, order, *k, 1) == 0]


def new_resistant(root, order: list) -> list[tuple[int, int]]:
    return [k for k in zero_of_8(root, order) if screen_hits(root, order, *k, 2) == 0]


# ---- step 2: the selection ----------------------------------------------------------------------------------------

def scene_of(root, task: int, state: int) -> bool | None:
    """Whether the state passes; None if not checked. Refuses a cut-off file, other noise or seeds, and one without its record."""
    path = Path(root, "p2", f"task_{task}", "scene", f"scene_state{state}.json")
    try:
        same = a.scene_of(root, task, state)
        if same is None:
            return None
        r = json.loads(path.read_text())
        _require((r["noise_id"], r["seeds"]) == (cs.SCENE_NOISE_ID, list(cs.SCENE_SEEDS)), path, "the scene check's noise and seeds")
    except (json.JSONDecodeError, KeyError) as e:
        raise ValueError(f"p2/task_{task}/scene/scene_state{state}.json is empty or cut off: delete it on Drive and Run all") from e
    log = path.with_name("provenance.jsonl")
    states = [json.loads(q)["settings"]["init_state"] for q in log.read_text().splitlines()] if log.exists() else []
    if state not in states:
        raise ValueError(f"{path}: no provenance record of this check beside it")
    return same


def scenes_gate(root) -> dict:
    """The scene checks of the census's four states, read before the long part; refuses a missing or damaged one."""
    out = {f"{t}/{s}": scene_of(root, t, s) for t, s in census_resistant()}
    if None in out.values():
        raise ValueError(f"scene checks without a result: {[k for k, v in out.items() if v is None]}")
    return {"scenes": out}


def selection(root, eligible: list) -> tuple[list[tuple[int, int]], tuple[int, int] | None]:
    """(selected states, next state whose scene check is needed or None). A failed scene is passed over."""
    chosen = []
    for key in eligible:
        if len(chosen) == a.MAX_SELECTED:
            break
        same = scene_of(root, *key)
        if same is None:
            return chosen, key
        if same:
            chosen.append(key)
    return chosen, None


def check_no_extra(root, order: list, new: list, chosen: list) -> None:
    """No screen, rerun or test episode outside the rule."""
    allowed = ({a.screen_dir(root, *k, 1) for k in order} | {a.screen_dir(root, *k, 2) for k in zero_of_8(root, order)}
               | {c.slow_dir(root, *k) for k in new})
    if len(chosen) >= a.MIN_SELECTED:
        allowed |= {a.arm_file(root, t, s, arm, b).parent for t, s in chosen for arm in a.ARMS for b in range(a.B // a.BLOCK)}
    for pattern in ("p2/task_*/screen*/*", "slow/task_*/*", "p3/task_*/*/*"):
        for d in Path(root).glob(pattern):
            if d.is_dir() and d not in allowed:
                raise ValueError(f"{d}: a folder the rule does not ask for")


# ---- step 3: the test ---------------------------------------------------------------------------------------------

def _pooled(per: dict, labels) -> dict:
    return {arm: [sum(per[k][arm][i] for k in labels) for i in (0, 1)] for arm in a.ARMS}


def rule(per: dict) -> dict:
    """pi0's rule with X-VLA's wording, and the descriptive tests beside it. per: {"t/s": {arm: (successes, episodes)}}."""
    res = a.rule(per)
    if not res["read"]:
        return res
    res["reading"] = ("passes: constant noise also solves resistant states of X-VLA better than fresh noise" if res["passes"]
                      else "fails: not shown for X-VLA (not 'absent')")
    res["p_opposite"] = st.exact_stratified_greater([tuple(d[a.SAMPLED]) + tuple(d[a.REPEAT]) for d in per.values()])
    fixed = [k for k in per if int(k.split("/")[0]) not in c.FIXTURE_TASKS]
    old = [k for k in per if tuple(map(int, k.split("/"))) in CENSUS_RESISTANT]
    res["groups"] = {name: {"states": len(ks), "pooled": _pooled(per, ks),
                            "p": st.exact_stratified_greater([tuple(per[k][a.REPEAT]) + tuple(per[k][a.SAMPLED]) for k in ks]) if ks else None}
                     for name, ks in (("only the noise changes (tasks 0, 1, 4, 6, 7)", fixed), ("the census's states", old),
                                      ("new states (30-49)", [k for k in per if k not in old]))}
    return res


def analyse(root) -> tuple[dict, dict]:
    out: dict = {"provenance": check_provenance(root), "harness": harness(root)}
    if not out["harness"]["passes"]:
        out["reading"] = f"not read: the harness repeated {out['harness']['same']} of {out['harness']['episodes']}"
        return out, {}
    g = out["p1"] = p1_gate(root)
    if not g["passes"]:
        out["reading"] = f"not read: P1 {g['successes']} of {g['episodes']} is below {P1_MIN}; check the stack (FAIL-006)"
        return out, {}
    order = screen_order(root)
    z8, new = zero_of_8(root, order), new_resistant(root, order)
    eligible = rounds([*census_resistant(), *new])
    chosen, pending = selection(root, eligible)
    if pending is not None:
        raise ValueError(f"the scene check of {pending} is missing; finish the run")
    check_no_extra(root, order, new, chosen)
    n = len(order)
    reached = eligible[:eligible.index(chosen[-1]) + 1] if len(chosen) == a.MAX_SELECTED else eligible
    out["screen"] = {"failed": n, "at_0_of_8": len(z8), "at_0_of_32": len(new),
                     "interval_0_of_8": list(clopper_pearson(len(z8), n)) if n else None,
                     "interval_0_of_32": list(clopper_pearson(len(new), n)) if n else None}
    out["slow"] = {f"{t}/{s}": c.slow_status(root, t, s) for t, s in new}
    out.update({"eligible": [list(k) for k in eligible], "selected": [list(k) for k in chosen],
                "scene_failed": [list(k) for k in reached if scene_of(root, *k) is False], "per_state": {}})
    if len(chosen) < a.MIN_SELECTED:
        out["rule"] = a.rule({f"{t}/{s}": None for t, s in chosen})
        out["reading"] = out["rule"]["reading"]
        return out, {}
    per, eps = {}, {}
    for e, (t, s) in enumerate(chosen):
        for arm in a.ARMS:
            rows = a.arm_rows(root, t, s, arm, a.arm_ids(e))
            if rows is None:
                raise ValueError(f"{arm} on {t}/{s}: not every block has run; finish the run")
            per.setdefault(f"{t}/{s}", {})[arm] = (sum(v[0] for v in rows.values()), len(rows))
            eps.update({(arm, t, s, k): v for k, v in rows.items()})
    out["per_state"] = {k: {arm: list(v) for arm, v in d.items()} for k, d in per.items()}
    out["rule"] = rule(per)
    out["reading"] = out["rule"]["reading"]
    return out, eps


# ---- report -------------------------------------------------------------------------------------------------------

def _names(keys) -> str:
    return ", ".join(f"{t}/{s}" for t, s in keys) or "none"


def format_report(r: dict) -> str:
    h = r["harness"]
    lines = ["X-VLA: constant noise on its resistant states (README \"Third VLA: X-VLA, does constant noise solve its resistant states?\")",
             "decided after X-VLA's census was seen (README)",
             f"provenance: {r['provenance']['records']} records, commit {r['provenance']['commit']}",
             f"harness: {h['same']} of {h['episodes']} equal (base: the census's, repeat: either run of the first session's); set aside: "
             f"{h['aborted'] or 'none'}; second tries (equal in the first): {h['first_try'] or 'none'}"]
    if "p1" in r:
        g = r["p1"]
        lines.append(f"P1, states 30-49: {g['successes']} of {g['episodes']} ({100 * g['successes'] / g['episodes']:.1f}%, exact 95% "
                     f"{100 * g['interval'][0]:.1f}-{100 * g['interval'][1]:.1f}%), gate >= {P1_MIN}: {'passes' if g['passes'] else 'FAILS'}; "
                     "per task " + ", ".join(f"{t}: {k}" for t, k in g["per_task"].items()))
    if "screen" in r:
        q = r["screen"]
        lines.append("screen, states 30-49 (apart from the census's 4 of 30): "
                     + (f"{q['failed']} failed states; at 0 of 8: {c.m._pct(q['at_0_of_8'], q['failed'], q['interval_0_of_8'])}; at 0 of 32: "
                        f"{c.m._pct(q['at_0_of_32'], q['failed'], q['interval_0_of_32'])}" if q["failed"] else "no failed state"))
        lines.append("800-step reruns of the new resistant states: " + (", ".join(f"{k} {v}" for k, v in r["slow"].items()) or "none"))
        lines.append(f"eligible: {_names(r['eligible'])}; scene check failed: {_names(r['scene_failed'])}; selected: {_names(r['selected'])}")
        for k, d in r["per_state"].items():
            lines.append(f"  {k}: " + ", ".join(f"{arm} {v[0]}/{v[1]}" for arm, v in d.items()))
    res = r.get("rule", {})
    if res.get("read"):
        lines.append("pooled: " + ", ".join(f"{arm} {c.m._pct(*v, res['intervals'][arm])}" for arm, v in res["pooled"].items()))
        lines.append(f"PRIMARY: repeat above sampled, exact stratified one-sided p = {res['p']:.3g} -> "
                     f"{'passes' if res['passes'] else 'fails'} (at {a.ALPHA})")
        worst = max(res["leave_one_out"], key=res["leave_one_out"].get)
        lines.append(f"largest p with one state left out: {res['leave_one_out'][worst]:.3g} (without {worst}); opposite direction: "
                     f"p = {res['p_opposite']:.3g} (descriptive)")
        lines.append("coverage (states with a success): " + ", ".join(f"{arm} {v}" for arm, v in res["coverage"].items()))
        for name, q in res["groups"].items():
            if q["states"]:
                lines.append(f"  {name}: {q['states']} states, " + ", ".join(f"{arm} {v[0]}/{v[1]}" for arm, v in q["pooled"].items())
                             + f", p = {q['p']:.3g} (descriptive)")
    lines.append(f"READING: {r['reading']}")
    return "\n".join(lines)


def gate(root, which: str) -> tuple[dict, bool]:
    """(the gate's JSON, whether the run may go on)."""
    check_provenance(root)                       # a bad record or file stops the run here, not at the end
    if which == "harness":
        h = harness(root)
        return h, h["passes"]
    if which == "scenes":
        return scenes_gate(root), True
    g = p1_gate(root)
    if which == "p1":
        order = screen_order(root) if g["passes"] else []
        return {"p1": g, "screen": [list(k) for k in order],
                **{f"screen{i}": {f"{t}/{s}": ids_spec(screen_ids(order, t, s, i)) for t, s in order} for i in (1, 2)}}, g["passes"]
    if not g["passes"]:
        raise ValueError(f"P1 {g['successes']} of {g['episodes']} is below {P1_MIN}")
    order = screen_order(root)
    if which == "second":
        return {"second": [list(k) for k in zero_of_8(root, order)]}, True
    new = new_resistant(root, order)
    eligible = rounds([*census_resistant(), *new])
    chosen, pending = selection(root, eligible)
    return {"eligible": [list(k) for k in eligible], "selected": [list(k) for k in chosen],
            "pending_scene": list(pending) if pending else None,
            "slow_seed": {f"{t}/{s}": a.p1_seed(t) for t, s in new},
            "blocks": {f"{t}/{s}": [ids_spec(q) for q in a.blocks(a.arm_ids(e))] for e, (t, s) in enumerate(chosen)}}, True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--gate", choices=("harness", "scenes", "p1", "second", "select"), default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--table", default=None)
    args = ap.parse_args(argv)
    if args.gate is not None:
        res, ok = gate(args.root, args.gate)
        text = json.dumps(res)
        if args.out:
            Path(args.out).write_text(text + "\n")
        print(text)
        return 0 if ok else 1
    r, eps = analyse(args.root)
    text = format_report(r)
    if args.out:
        Path(args.out).write_text(text + "\n")
        Path(args.out + ".json").write_text(json.dumps(r, indent=1) + "\n")
    if args.table and eps:
        with open(args.table, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["arm", "task_id", "init_state", "noise_id", "success", "steps"])
            w.writerows([*k, *v] for k, v in sorted(eps.items()))
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
