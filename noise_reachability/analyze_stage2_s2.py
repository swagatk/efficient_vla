#!/usr/bin/env python3
"""Stage 2 S2 analysis (README "## Stage 2 S2"): explorer yield at equal budget on held-out states that resist
sampling. The screen, the selection, the arms' ids and flags, the harness, the rule and the report. Standard library
only.

    python3 -S noise_reachability/analyze_stage2_s2.py --root <run folder> --gate harness      # exit 1 stops the run
    python3 -S noise_reachability/analyze_stage2_s2.py --root <run folder> --gate second --out second.json
    python3 -S noise_reachability/analyze_stage2_s2.py --root <run folder> --gate select --out selection.json
    python3 -S noise_reachability/analyze_stage2_s2.py --root <run folder> --out s2_report.txt [--table table.csv]

<run folder> holds
  harness/session<k>/                    step 16's 12 committed 7/38 episodes, rerun at the start of every session k;
  task_<t>/screen1/state<s>/             `sampled`, the state's first 8 screen ids (every held-out state);
  task_<t>/screen2/state<s>/             `sampled`, its next 24 screen ids (states at 0 of 8);
  task_<t>/scene/                        check_scene.py, eligible states in selection order until enough pass;
  task_<t>/<arm>/state<s>_block<b>/      the four arms on each selected state, blocks of BLOCK ids.

- *Gate*: at least MIN_SELECTED selected states (after the scene check); otherwise nothing is read.
- *T1*: `repeat` above `sampled`, exact stratified one-sided test over the selected states, at ALPHA (read whatever
  `repeat`'s count: few successes are evidence against H-a, not a reason to withhold it).
- *Interval readings, not tests*, only when `repeat` has at least MIN_REPEAT successes: ticket / `repeat` and
  offset / `repeat` rate ratios (analyze_step18.ratio_interval). The ticket's interval treats its episodes as
  independent, but it runs the same ids on every selected state of a task, so it is too narrow; descriptive only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_step16 as s16  # noqa: E402
import analyze_step18 as s18  # noqa: E402
import analyze_step19 as s19  # noqa: E402
import stratified_tests as st  # noqa: E402
from analyze_step5a import read_rows  # noqa: E402
from analyze_step7 import clopper_pearson  # noqa: E402
from analyze_step8 import round_robin, scene_of  # noqa: E402
from analyze_step12 import _rows  # noqa: E402
from analyze_step15 import ids_spec  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
EPISODE_SEED_BASE = 1000
TASKS = s16.TASKS                                    # 0, 4, 6, 7
HELD_OUT = s16.HELD_OUT_STATES                       # states 30-49, without 7/33, 7/38, 7/47 (77 states)
SCREEN_ID_BASE, SCREEN_STRIDE = 50000, 40            # fresh: committed ids reach 35449 (step 20)
FIRST_N, SECOND_N = 8, 24                            # 0 of 8, then 0 of 32 in all: eligible
MAX_SECOND = 30                                      # at most this many states go on to the screen's second part
MAX_SELECTED, MIN_SELECTED = 10, 4
ARM_ID_BASE, ARM_STRIDE = 56000, 100
B = 40                                               # episodes per selected state and arm
BLOCK = 10
SAMPLED, REPEAT, TICKET, OFFSET = "sampled", "repeat", "ticket", "offset"
ARMS = (SAMPLED, REPEAT, TICKET, OFFSET)
FLAGS = {SAMPLED: "--family sampled", REPEAT: "--family repeat", TICKET: "--family repeat",
         OFFSET: "--family sampled --action_offset_scale 1"}
FILE_LABEL = {SAMPLED: "sampled", REPEAT: "repeat", TICKET: "repeat", OFFSET: "sampled_offset1"}
MIN_REPEAT = 5
ALPHA = 0.05
TWICE, KEEP = 2.0, s18.KEEP
STEP16_TABLE = REPO_ROOT / "week6" / "noise_reachability_step16_kaggle" / "run" / "step16_table_parts5.csv"
STEP16_TABLE_SHA256 = "ed0b3e32ee140d639b57415b3c690230a8c84bb96939563a11eeb4d42c1e036b"


# ---- the screen and the selection ---------------------------------------------------------------------------------

def screen_order() -> list[tuple[int, int]]:
    """Every held-out state, in rounds over the tasks, each task's lowest state first (step 8's order)."""
    return round_robin({t: list(HELD_OUT[t]) for t in TASKS})


def screen_ids(task: int, state: int, part: int) -> list[int]:
    i = screen_order().index((task, state))
    first = SCREEN_ID_BASE + SCREEN_STRIDE * i
    return list(range(first, first + FIRST_N)) if part == 1 else list(range(first + FIRST_N, first + FIRST_N + SECOND_N))


def screen_dir(root, task: int, state: int, part: int) -> Path:
    return Path(root, f"task_{task}", f"screen{part}", f"state{state}")


def screen_hits(root, task: int, state: int, part: int) -> int | None:
    """Successes on the part's ids, or None if its file is missing; a partial or foreign file is an error."""
    path = screen_dir(root, task, state, part) / f"per_episode_sampled_state{state}.csv"
    if not path.exists():
        return None
    rows = _rows(path)
    read_rows(path)
    want = {EPISODE_SEED_BASE + k for k in screen_ids(task, state, part)}
    got = {seed for seed, stt in rows if stt == state}
    if got != want or len(rows) != len(want):
        raise ValueError(f"screen{part} {task}/{state}: {len(got & want)} of {len(want)} episodes and "
                         f"{len(rows) - len(got & want)} others; finish the run")
    return sum(v[0] for v in rows.values())


def second_states(root) -> list[tuple[int, int]]:
    """States at 0 of 8, in screen order, at most MAX_SECOND; refuses an unfinished first part."""
    out = []
    for t, s in screen_order():
        h = screen_hits(root, t, s, 1)
        if h is None:
            raise ValueError(f"screen1 {t}/{s} has not run; finish the run")
        if h == 0 and len(out) < MAX_SECOND:
            out.append((t, s))
    return out


def eligible(root) -> list[tuple[int, int]]:
    """States at 0 of 32, in selection order (rounds over tasks, lowest state first)."""
    by_task: dict = {}
    for t, s in second_states(root):
        h = screen_hits(root, t, s, 2)
        if h is None:
            raise ValueError(f"screen2 {t}/{s} has not run; finish the run")
        if h == 0:
            by_task.setdefault(t, []).append(s)
    return round_robin(by_task)


def selection(root) -> tuple[list[tuple[int, int]], tuple[int, int] | None]:
    """(selected states, next state whose scene check is needed or None). A failed scene is passed over."""
    chosen = []
    for key in eligible(root):
        if len(chosen) == MAX_SELECTED:
            break
        same = scene_of(root, *key)
        if same is None:
            return chosen, key
        if same:
            chosen.append(key)
    return chosen, None


# ---- the arms -----------------------------------------------------------------------------------------------------

def ticket_order(path=STEP16_TABLE) -> dict[int, list[int]]:
    """{task: step 16's 50 ids, best first}: success over the task's 30 map states, ties by id (sha256-checked)."""
    data = Path(path).read_bytes()
    if Path(path).resolve() == STEP16_TABLE.resolve() and hashlib.sha256(data).hexdigest() != STEP16_TABLE_SHA256:
        raise ValueError(f"{path}: not step 16's committed table")
    wins: dict = {}
    for r in csv.DictReader(data.decode().splitlines()):
        t, k = int(r["task_id"]), int(r["noise_id"])
        w = wins.setdefault(t, {}).setdefault(k, [0, 0])
        w[0] += int(r["success"])
        w[1] += 1
    out = {}
    for t in TASKS:
        n = {v[1] for v in wins[t].values()}
        if len(wins[t]) != 50 or n != {30}:
            raise ValueError(f"step 16 table, task {t}: {len(wins[t])} ids, episodes per id {sorted(n)}")
        out[t] = sorted(wins[t], key=lambda k: (-wins[t][k][0], k))
    return out


def arm_ids(arm: str, task: int, e: int, ticket=None) -> list[int]:
    """The ids an arm runs on the e-th selected state, in its search order (the ticket's: best first)."""
    if arm == TICKET:
        return list((ticket_order() if ticket is None else ticket)[task][:B])
    return [ARM_ID_BASE + ARM_STRIDE * e + j for j in range(B)]


def blocks(ids: list[int]) -> list[list[int]]:
    """Blocks of BLOCK ids in search order; each block runs its ids sorted (one fixed noise is one deterministic
    episode, so the order in which they run changes no outcome)."""
    return [sorted(ids[b:b + BLOCK]) for b in range(0, len(ids), BLOCK)]


def arm_dir(root, task: int, state: int, arm: str, b: int) -> Path:
    return Path(root, f"task_{task}", arm, f"state{state}_block{b}")


def arm_file(root, task: int, state: int, arm: str, b: int) -> Path:
    return arm_dir(root, task, state, arm, b) / f"per_episode_{FILE_LABEL[arm]}_state{state}.csv"


# ---- provenance and the harness -----------------------------------------------------------------------------------

def check_settings(root, f: Path, r: dict, ticket=None) -> None:
    """The protocol's settings for the folder ``f`` is in; refuses a folder the protocol does not have."""
    stg = r["settings"]
    rel = f.parent.relative_to(Path(root)).parts
    tasks = {f"task_{t}": t for t in TASKS}
    if len(rel) == 2 and rel[0] in tasks and rel[1] == "scene":
        s19._require(stg["task_id"] == tasks[rel[0]] and stg["init_state"] in HELD_OUT[tasks[rel[0]]]
                     and "family" not in stg, f, "scene check")
        return
    s19._plain(f, stg)
    if len(rel) == 2 and rel[0] == "harness" and rel[1].removeprefix("session").isdigit():
        s19._require(stg.get("family") == "repeat" and stg.get("action_offset_scale") is None
                     and stg["task_id"] == s16.HARNESS_TASK and stg["init_state"] == s16.HARNESS_STATE
                     and stg["noise_ids"] == ids_spec(s16.HARNESS_IDS), f, "harness settings")
        return
    if len(rel) == 3 and rel[0] in tasks and rel[1] in ("screen1", "screen2") and rel[2].startswith("state"):
        t, s, part = tasks[rel[0]], int(rel[2].removeprefix("state")), int(rel[1][-1])
        s19._require(s in HELD_OUT[t] and stg["task_id"] == t and stg["init_state"] == s
                     and stg.get("family") == "sampled" and stg.get("action_offset_scale") is None
                     and stg["noise_ids"] == ids_spec(screen_ids(t, s, part)), f, "screen settings")
        return
    if len(rel) == 3 and rel[0] in tasks and rel[1] in ARMS and rel[2].startswith("state") and "_block" in rel[2]:
        t, arm = tasks[rel[0]], rel[1]
        s, b = (int(x) for x in rel[2].removeprefix("state").split("_block"))
        fam = FLAGS[arm].split()[1]
        scale = 1.0 if arm == OFFSET else None
        s19._require(stg["task_id"] == t and stg["init_state"] == s and s in HELD_OUT[t], f, "arm state")
        s19._require(stg.get("family") == fam and stg.get("action_offset_scale") == scale
                     and stg.get("offset_rho") is None, f, f"{arm} flags")
        if arm == OFFSET:
            import action_offset
            std = r.get("action_offset_std")
            s19._require(std is not None and [round(x, 9) for x in std]
                         == [round(float(x), 9) for x in action_offset.ACTION_STD], f, "action_offset_std")
        # the ids are checked against the selection in arm_rows (it needs the screen's outcome)
        return
    raise ValueError(f"provenance: an unexpected folder {f.parent}")


def harness(root, step15=s16.STEP15) -> dict:
    """Every session's rerun of step 16's 12 committed 7/38 episodes; each must reproduce at least HARNESS_MIN_SAME."""
    old = s16.committed_harness(step15)
    sessions = sorted(Path(root, "harness").glob("session*"), key=lambda p: int(p.name.removeprefix("session")))
    if not sessions:
        raise ValueError("harness: no session has run")
    per = {}
    for d in sessions:
        path = d / f"per_episode_repeat_state{s16.HARNESS_STATE}.csv"
        new = _rows(path) if path.exists() else {}
        if set(new) != set(old):
            raise ValueError(f"harness {d.name}: has {len(new)} of {len(old)} episodes; finish the run")
        per[d.name] = sum(new[e] == old[e] for e in old)
    return {"same": per, "episodes": len(old), "passes": all(v >= s16.HARNESS_MIN_SAME for v in per.values())}


# ---- the episodes and the rule ------------------------------------------------------------------------------------

def arm_rows(root, task: int, state: int, arm: str, ids: list[int]) -> dict[int, tuple[int, int]] | None:
    """{id: (success, steps)} of the arm's ids on the state, or None if a block has not run; foreign or missing
    rows in a block that has run are an error."""
    out = {}
    for b, bl in enumerate(blocks(ids)):
        path = arm_file(root, task, state, arm, b)
        if not path.exists():
            return None
        rows = _rows(path)
        read_rows(path)
        got = {seed - EPISODE_SEED_BASE: v for (seed, stt), v in rows.items() if stt == state}
        if set(got) != set(bl) or len(rows) != len(bl):
            raise ValueError(f"{arm} {task}/{state} block {b}: {len(set(got) & set(bl))} of {len(bl)} episodes and "
                             f"{len(rows) - len(set(got) & set(bl))} others; finish the run")
        out.update(got)
    return out


def first_success(ids: list[int], rows: dict) -> int | None:
    """1-based position in search order of the first success, or None."""
    return next((i + 1 for i, k in enumerate(ids) if rows[k][0]), None)


def interval_reading(lo: float, hi: float, what: str) -> str:
    parts = []
    if hi < TWICE:
        parts.append(f"{what} at least twice `repeat` is excluded")
    if lo > KEEP:
        parts.append(f"{what} keeps at least half of `repeat`'s rate")
    if lo > 1:
        parts.append(f"{what} above `repeat`")
    if hi < 1:
        parts.append(f"{what} below `repeat`")
    return "; ".join(parts) if parts else f"{what}: not resolved"


def rule(per: dict) -> dict:
    """per: {"t/s": {arm: (successes, episodes)}} over the selected states."""
    labels = list(per)
    if len(labels) < MIN_SELECTED:
        return {"read": False, "reading": f"not read: {len(labels)} selected states (< {MIN_SELECTED})"}
    for lab in labels:
        if len({per[lab][a][1] for a in ARMS}) != 1:
            raise ValueError(f"{lab}: unequal episode counts {per[lab]}")
    pooled = {a: [sum(per[lab][a][i] for lab in labels) for i in (0, 1)] for a in ARMS}
    p = st.exact_stratified_greater([tuple(per[lab][REPEAT]) + tuple(per[lab][SAMPLED]) for lab in labels])
    t1 = p < ALPHA
    reading = ("T1 passes: constant noise found by search yields more successes than sampling on unsearched resistant "
               "states at equal episodes" if t1 else "T1 fails: not shown that constant noise yields more than sampling")
    out = {"read": True, "pooled": pooled, "t1_p": p, "t1_passes": t1, "reading": reading}
    if pooled[REPEAT][0] < MIN_REPEAT:
        out["intervals_read"] = False
        out["ticket_reading"] = out["offset_reading"] = (f"interval readings not made: `repeat` has "
                                                         f"{pooled[REPEAT][0]} successes (< {MIN_REPEAT})")
        return out
    ratios = {a: list(s18.ratio_interval(pooled[a][0], pooled[REPEAT][0])) for a in (TICKET, OFFSET, SAMPLED)}
    out.update({"intervals_read": True, "ratio_to_repeat": ratios,
                "ticket_reading": interval_reading(*ratios[TICKET], "the ticket") + " (descriptive: ids shared "
                                  "across a task's states make this interval too narrow)",
                "offset_reading": interval_reading(*ratios[OFFSET], "the offset")})
    return out


def analyse(root, step15=s16.STEP15, ticket=None) -> tuple[dict, dict]:
    ticket = ticket_order() if ticket is None else ticket
    prov = s16.check_provenance(root, lambda rt, f, r: check_settings(rt, f, r, ticket))
    h = harness(root, step15)
    out: dict = {"provenance": prov, "harness": h}
    if not h["passes"]:
        out["reading"] = f"not read: the harness reproduced {h['same']} of {h['episodes']}"
        return out, {}
    chosen, pending = selection(root)
    if pending is not None:
        raise ValueError(f"the scene check of {pending} is missing; finish the run")
    per, first, eps = {}, {}, {}
    for e, (t, s) in enumerate(chosen):
        lab = f"{t}/{s}"
        per[lab], first[lab] = {}, {}
        for arm in ARMS:
            ids = arm_ids(arm, t, e, ticket)
            rows = arm_rows(root, t, s, arm, ids)
            if rows is None:
                raise ValueError(f"{arm} on {lab}: not every block has run; finish the run")
            per[lab][arm] = (sum(rows[k][0] for k in ids), len(ids))
            first[lab][arm] = first_success(ids, rows)
            eps.update({(arm, t, s, k): rows[k] for k in ids})
    res = rule(per)
    out.update({"eligible": [list(k) for k in eligible(root)], "selected": [list(k) for k in chosen],
                "per_state": {lab: {a: list(v) for a, v in d.items()} for lab, d in per.items()},
                "first_success": first, "rule": res, "reading": res["reading"]})
    if res.get("pooled"):
        out["reported"] = {
            "intervals": {a: list(clopper_pearson(*v)) for a, v in res["pooled"].items()},
            "per_1000": {a: 1000 * v[0] / v[1] for a, v in res["pooled"].items() if v[1]},
            "coverage": {a: sum(per[lab][a][0] > 0 for lab in per) for a in ARMS},
            "mantel_haenszel_or_repeat_vs_sampled": st.mantel_haenszel_or(
                [tuple(per[lab][REPEAT]) + tuple(per[lab][SAMPLED]) for lab in per]),
        }
    return out, eps


def format_report(r: dict) -> str:
    lines = ["Stage 2 S2: explorer yield at equal budget on held-out resistant states (README \"## Stage 2 S2\").",
             f"provenance: {r['provenance']['records']} records, commit {r['provenance']['commit']}",
             f"harness: {r['harness']['same']} of {r['harness']['episodes']} reproduced per session"]
    if "selected" in r:
        lines.append(f"eligible (0 of 32): {len(r['eligible'])}; selected after the scene check: "
                     + ", ".join(f"{t}/{s}" for t, s in r["selected"]))
        for lab, d in r["per_state"].items():
            lines.append(f"  {lab}: " + ", ".join(f"{a} {v[0]}/{v[1]} (first {r['first_success'][lab][a] or '-'})"
                                                   for a, v in d.items()))
    res = r.get("rule", {})
    if res.get("read"):
        lines.append("pooled: " + ", ".join(f"{a} {v[0]}/{v[1]}" for a, v in res["pooled"].items()))
        lines.append(f"T1 repeat above sampled: exact stratified one-sided p = {res['t1_p']:.3g} -> "
                     f"{'passes' if res['t1_passes'] else 'fails'}")
        for a in (TICKET, OFFSET, SAMPLED):
            if res.get("intervals_read"):
                lo, hi = res["ratio_to_repeat"][a]
                lines.append(f"{a} / repeat rate ratio, 95%: {lo:.2f}-{hi:.2f}")
        lines.append(res["ticket_reading"])
        lines.append(res["offset_reading"])
        rep = r["reported"]
        lines.append("exact 95% intervals of the rates: " + ", ".join(
            f"{a} {100 * lo:.1f}-{100 * hi:.1f}%" for a, (lo, hi) in rep["intervals"].items()))
        lines.append(f"Mantel-Haenszel odds ratio, repeat vs sampled: {rep['mantel_haenszel_or_repeat_vs_sampled']:.2f}")
        lines.append("coverage (states with a success): " + ", ".join(f"{a} {v}" for a, v in rep["coverage"].items()))
        lines.append("per 1,000 episodes: " + ", ".join(f"{a} {v:.1f}" for a, v in rep["per_1000"].items()))
    lines.append(f"READING: {r['reading']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--gate", choices=("harness", "second", "select"), default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--table", default=None)
    a = ap.parse_args(argv)
    if a.gate == "harness":
        s16.check_provenance(a.root, check_settings)
        h = harness(a.root)
        print(json.dumps(h))
        return 0 if h["passes"] else 1
    if a.gate in ("second", "select"):
        s16.check_provenance(a.root, check_settings)   # a bad screen or scene record stops the run here, not at the end
        if a.gate == "second":
            res = {"second": [list(k) for k in second_states(a.root)]}
        else:
            chosen, pending = selection(a.root)
            res = {"eligible": [list(k) for k in eligible(a.root)], "selected": [list(k) for k in chosen],
                   "pending_scene": list(pending) if pending else None,
                   "arm_ids": {f"{t}/{s}": {arm: arm_ids(arm, t, e) for arm in ARMS} for e, (t, s) in enumerate(chosen)},
                   "blocks": {f"{t}/{s}": {arm: [ids_spec(bl) for bl in blocks(arm_ids(arm, t, e))] for arm in ARMS}
                              for e, (t, s) in enumerate(chosen)}}
        text = json.dumps(res)
        if a.out:
            Path(a.out).write_text(text + "\n")
        print(text)
        return 0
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
