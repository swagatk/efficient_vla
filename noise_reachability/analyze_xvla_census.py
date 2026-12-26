#!/usr/bin/env python3
"""README "Diagnostic: X-VLA's base run and census": X-VLA's P1 on the 300 (task, state, seed) of the other VLAs, one
800-step rerun of every failed state, and the screen of every failed state with 32 `sampled` draws (no cap, no
constant-noise test). Standard library only.

    python3 -S noise_reachability/analyze_xvla_census.py --root <run folder> --gate harness   # exit 1 stops the run
    python3 -S noise_reachability/analyze_xvla_census.py --root <run folder> --gate p1 --out p1.json   # exit 1 stops it
    python3 -S noise_reachability/analyze_xvla_census.py --root <run folder> --gate slow      # exit 1 stops it
    python3 -S noise_reachability/analyze_xvla_census.py --root <run folder> --gate second --out second.json
    python3 -S noise_reachability/analyze_xvla_census.py --root <run folder> --out xvla_census_report.txt [--table t.csv]

<run folder> holds
  harness/, p1/                        X-VLA P1's layout (analyze_xvla_p1.py)
  slow/task_<t>/state<s>/              a P1 failed state again: eval_noise_selection `base`, seed 71000 + t, 800 steps
  p2/task_<t>/screen1|2/state<s>/      pi0's layout (analyze_pi0_main): 8 draws on every failed state, 24 more on every
                                       state at 0 of 8

Reading (one primary test): k of the n failed states at 0 of 32 against one half, exact one-sided binomial, 0.05 on each
side. A rescue is one by a new draw; only on tasks 0, 1, 4, 6 and 7 is the noise all that a draw changes, so the paper's
Sec. 4 sentence is judged on those tasks alone. Everything else is descriptive.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_pi05_p1 as p5  # noqa: E402
import analyze_pi0_main as a  # noqa: E402
import analyze_smolvla_census as m  # noqa: E402
import analyze_xvla_p1 as x  # noqa: E402
from analyze_pi0_main import _base_eval  # noqa: E402
from analyze_step7 import clopper_pearson  # noqa: E402
from analyze_step12 import _rows  # noqa: E402
from analyze_step15 import ids_spec  # noqa: E402

ALPHA = 0.05
SLOW_STEPS = 800                                 # lerobot's docs run X-VLA this long
FIXTURE_TASKS = tuple(sorted(a.SCENE_VARIES))    # LIBERO moves a fixture between draws: 2, 3, 5, 8, 9
SAME_SEED_MOVES = (3, 8, 9)                      # also by the episode's position in its process (week6/xvla_third_vla/fixture_position.txt)
SLOW, FAILED, NOT_REPEATED = "slow", "failed", "not repeated"
# SmolVLA's committed census run (sha256-checked): its P1 on the same 300 pairs and its census.
SMOL_ROOT = a.REPO_ROOT / "week6" / "smolvla_census" / "run1"
SMOL_REPORT_SHA256 = "45d862f174c89d6fd5e1fead8fb4acdd9af5ac5ba5a88f8a88814b7053de1b69"
SMOL_P1_SHA256 = {
    0: "e91d14d216e66846339c4bc9cf399de4e22c49d4f4dd5514352fac07dcd9dbb0",
    1: "727450bbe58157b9461bb7c861fc490a34483e133cbc87841e114a3c092f79ab",
    2: "4b89bf35128dae4b9f6122bf1d3de7126e77e1592048585a8e7d38b37b82a141",
    3: "13531ff1b2e77b94f5902187ff0d7b5db8bbc779550840e0c30b618212198dfb",
    4: "b34c8f16e77e7581952d5eb05b0a2e2f14fafd04e5a704d2dd603e8333f6cbc5",
    5: "5b086d0f5fa91dae2df2aa3884568edbcb1e9478395f3d97c5ac087d6e3eba3c",
    6: "36d9999f680e54f447542672aa0514291853a8b52781fda568edd71ae1d02131",
    7: "6c6cc022967cab521235c21095e1fa1a576fe89674176d246785ccc58e0197e3",
    8: "eae77a21a09e601c223bad821ce717baa736c598ea2121db82b4887f690881ef",
    9: "2b62581ee69fef8a7f6232b1b5100d6659160a0bb048f58bda8e49577e7c3220"}


# ---- provenance ---------------------------------------------------------------------------------------------------

def _rel(root, f: Path) -> tuple[str, ...]:
    return f.parent.relative_to(Path(root)).parts


def check_settings(root, f: Path, r: dict) -> None:
    """The protocol's settings for the folder ``f`` is in; refuses a folder the protocol does not have (P3, a scene)."""
    stg, rel = r["settings"], _rel(root, f)
    if rel and rel[0] in ("harness", "p1"):
        p5.check_settings(root, f, r)
        return
    if len(rel) == 4 and rel[0] == "p2" and rel[2] in ("screen1", "screen2"):
        a.check_settings(root, f, r)
        return
    tasks = {f"task_{t}": t for t in a.TASKS}
    states = {f"state{s}": s for s in a.P1_STATES}
    if len(rel) == 3 and rel[0] == "slow" and rel[1] in tasks and rel[2] in states:
        t = tasks[rel[1]]
        _base_eval(f, stg, t, str(states[rel[2]]), str(a.p1_seed(t)))
        return
    raise ValueError(f"provenance: an unexpected folder {f.parent}")


def check_provenance(root) -> dict:
    """X-VLA P1's checks on every record, with 800 steps in slow/ and 520 everywhere else."""
    return x.check_provenance(root, check=check_settings,
                              max_steps=lambda r, f: SLOW_STEPS if _rel(r, f)[0] == "slow" else x.MAX_STEPS)


# ---- the 800-step reruns ------------------------------------------------------------------------------------------

def slow_dir(root, task: int, state: int) -> Path:
    return Path(root, "slow", f"task_{task}", f"state{state}")


def slow_status(root, task: int, state: int) -> str:
    """SLOW (succeeds after step 520), FAILED, or NOT_REPEATED (succeeds by step 520, where P1 failed under the same seed:
    only possible where the fixture also depends on the episode's position in its process; an error on the other tasks)."""
    path = slow_dir(root, task, state) / "per_episode_base.csv"
    if not path.exists():
        raise ValueError(f"slow {task}/{state} has not run; finish the run")
    rows = _rows(path)
    if set(rows) != {(a.p1_seed(task), state)}:
        raise ValueError(f"{path}: not the one episode of {task}/{state}")
    with open(path) as fh:
        if {int(r["task_id"]) for r in csv.DictReader(fh)} != {task}:
            raise ValueError(f"{path}: another task's rows")
    y, n = rows[(a.p1_seed(task), state)]
    if y not in (0, 1) or not 1 <= n <= SLOW_STEPS:
        raise ValueError(f"{path}: success {y}, steps {n}")
    if not y:
        return FAILED
    if n > x.MAX_STEPS:
        return SLOW
    if task not in SAME_SEED_MOVES:
        raise ValueError(f"slow {task}/{state}: succeeds at step {n}, but P1 failed with the same seed and nothing else "
                         "changes on this task; explain it before going on")
    return NOT_REPEATED


# ---- the census ---------------------------------------------------------------------------------------------------

def hits(root, order: list) -> dict[tuple[int, int], tuple[int, int]]:
    """{(task, state): (successes, draws)}: 8 draws if one of them succeeded, else 32. Refuses an unfinished screen."""
    zero = set(m.zero_of_8(root, order))
    out = {}
    for t, s in order:
        if (t, s) not in zero:
            out[(t, s)] = (a.screen_hits(root, order, t, s, 1), a.FIRST_N)
            continue
        h = a.screen_hits(root, order, t, s, 2)
        if h is None:
            raise ValueError(f"screen2 {t}/{s} has not run; finish the run")
        out[(t, s)] = (h, a.FIRST_N + a.SECOND_N)
    return out


def check_no_extra(root, order: list) -> None:
    """No screen or rerun outside the rule: P1's failed states, and 24 more draws only at 0 of 8."""
    zero = m.zero_of_8(root, order)
    allowed = ({a.screen_dir(root, t, s, 1) for t, s in order} | {a.screen_dir(root, t, s, 2) for t, s in zero}
               | {slow_dir(root, t, s) for t, s in order})
    for pattern in ("p2/task_*/*/*", "slow/task_*/*"):
        for d in Path(root).glob(pattern):
            if d.is_dir() and d not in allowed:
                raise ValueError(f"{d}: a folder the rule does not ask for")


def share(states, res: dict) -> dict:
    """Failed states, at 0 of 8 and at 0 of 32 among ``states`` (exact 95%)."""
    n = len(states)
    z8 = sum(res[key][1] == a.FIRST_N + a.SECOND_N for key in states)
    z32 = sum(res[key] == (0, a.FIRST_N + a.SECOND_N) for key in states)
    return {"failed": n, "at_0_of_8": z8, "at_0_of_32": z32,
            "interval_0_of_8": list(clopper_pearson(z8, n)) if n else None,
            "interval_0_of_32": list(clopper_pearson(z32, n)) if n else None}


def half_tail(k: int, n: int) -> float:
    """P(X >= k) for X ~ Binomial(n, 1/2), exact."""
    return sum(comb(n, i) for i in range(k, n + 1)) / 2**n


def rule(k: int, n: int) -> dict:
    """The protocol's reading: ``k`` of ``n`` failed states at 0 of 32."""
    if n < x.MIN_FAILED:
        return {"read": False, "kind": "too few", "reading": f"{n} failed states (< {x.MIN_FAILED}): X-VLA fails too rarely here for the question"}
    up, down = half_tail(k, n), half_tail(n - k, n)
    out = {"read": True, "p_most_survive": up, "p_most_rescued": down}
    if up <= ALPHA:
        out["kind"] = "most survive"
        out["reading"] = "most survive: the hypothesis holds (most of X-VLA's failed states fail all 32 new draws)"
    elif down <= ALPHA:
        out["kind"] = "most are rescued"
        out["reading"] = ("most are rescued by a new draw: the hypothesis fails (on tasks "
                          + ", ".join(map(str, FIXTURE_TASKS)) + " a new draw also moves a fixture)")
    else:
        out["kind"] = out["reading"] = "not shown either way"
    return out


def slow_caveat(all_states: dict, without_slow: dict) -> str:
    """Added to the reading if leaving out the slow states would change it, else empty."""
    r, w = (rule(q["at_0_of_32"], q["failed"]) for q in (all_states, without_slow))
    if r["kind"] == w["kind"]:
        return ""
    return (f"; CAVEAT: without the {all_states['failed'] - without_slow['failed']} slow states it is "
            f"{without_slow['at_0_of_32']} of {without_slow['failed']}, {w['kind']}"
            + ("" if w["read"] else " to read"))


def section4(states, res: dict) -> dict:
    """The paper's Sec. 4 sentence (no choice of noise can help when the spread is near zero) against the failed states
    of the tasks where nothing but the noise changes between draws: one rescue contradicts it."""
    fixed = [k for k in states if k[0] not in FIXTURE_TASKS]
    rescued = [k for k in fixed if res[k][0] > 0]
    if rescued:
        text = (f"withdraw it or limit it to one chunk: {len(rescued)} of {len(fixed)} failed states rescued where only the "
                "noise changes (" + ", ".join(f"{t}/{s}" for t, s in rescued) + ")")
    elif fixed:
        text = (f"not contradicted: 0 of {len(fixed)} failed states rescued where only the noise changes (32 draws each do "
                "not prove it)")
    else:
        text = "not tested: no failed state where only the noise changes"
    return {"failed": len(fixed), "rescued": [list(k) for k in rescued], "text": text}


# ---- beside the other VLAs ----------------------------------------------------------------------------------------

def smol_p1_rows() -> dict:
    for t in a.TASKS:
        m._check_sha(a.p1_file(SMOL_ROOT, t), SMOL_P1_SHA256[t])
    return a.p1_rows(SMOL_ROOT)


def others_census() -> dict:
    path = SMOL_ROOT / "smolvla_census_report.txt.json"
    m._check_sha(path, SMOL_REPORT_SHA256)
    c = json.loads(path.read_text())["census"]
    if c["not_asked"]:
        raise ValueError("SmolVLA's census has states not asked")
    return {"smolvla": {k: c[k] for k in ("failed", "at_0_of_8", "at_0_of_32")}, **m.others_census()}


# ---- report -------------------------------------------------------------------------------------------------------

def analyse(root) -> dict:
    out: dict = {"provenance": check_provenance(root), "harness": p5.harness(root)}
    if not out["harness"]["passes"]:
        out["reading"] = f"not read: the harness repeated {out['harness']['same']} of {out['harness']['episodes']}"
        return out
    rows = p5.p1_rows(root)
    g = x.p1_summary(rows)
    out["p1"] = g
    out["beside"] = {name: x.beside(rows, o) for name, o in {"smolvla": smol_p1_rows(), **m.others_p1()}.items()}
    if not g["passes"]:
        out["reading"] = f"not read: P1 {g['successes']} of {g['episodes']} is below {x.P1_MIN}; check the stack (FAIL-006)"
        return out
    order = m.screen_order(root)
    if len(order) < x.MIN_FAILED:
        out["rule"] = rule(0, len(order))
        out["reading"] = out["rule"]["reading"]
        return out
    res = hits(root, order)
    check_no_extra(root, order)
    status = {key: slow_status(root, *key) for key in order}
    c = share(order, res)
    out["census"] = c
    out["others_census"] = others_census()
    out["subsets"] = {"without the slow states": share([k for k in order if status[k] != SLOW], res),
                      "fixed scene (tasks " + ", ".join(str(t) for t in a.TASKS if t not in FIXTURE_TASKS) + ")":
                          share([k for k in order if k[0] not in FIXTURE_TASKS], res),
                      "moving fixture (tasks " + ", ".join(map(str, FIXTURE_TASKS)) + ")":
                          share([k for k in order if k[0] in FIXTURE_TASKS], res)}
    out["per_task"] = {t: [sum(res[k] == (0, 32) for k in order if k[0] == t), sum(k[0] == t for k in order)]
                       for t in a.TASKS}
    out["states"] = [{"task": t, "state": s, "successes": res[(t, s)][0], "draws": res[(t, s)][1],
                      "rerun_800": status[(t, s)]} for t, s in order]
    out["rule"] = rule(c["at_0_of_32"], c["failed"])
    out["reading"] = out["rule"]["reading"] + slow_caveat(c, out["subsets"]["without the slow states"])
    out["section4"] = section4(order, res)
    return out


def _share_text(c: dict) -> str:
    if not c["failed"]:
        return "no failed state"
    return (f"{c['failed']} failed states; at 0 of 8: {m._pct(c['at_0_of_8'], c['failed'], c['interval_0_of_8'])}; "
            f"at 0 of 32: {m._pct(c['at_0_of_32'], c['failed'], c['interval_0_of_32'])}")


def format_report(r: dict) -> str:
    h = r["harness"]
    lines = ["X-VLA's base run and census (README \"Diagnostic: X-VLA's base run and census\")",
             f"provenance: {r['provenance']['records']} records, commit {r['provenance']['commit']}",
             f"harness: {h['same']} of {h['episodes']} equal to the first session's a per session; set aside (a session "
             f"ended inside its harness): {h['aborted'] or 'none'}"]
    if "p1" in r:
        g = r["p1"]
        lines.append(f"P1: {g['successes']} of {g['episodes']} ({100 * g['successes'] / g['episodes']:.1f}%, exact 95% "
                     f"{100 * g['interval'][0]:.1f}-{100 * g['interval'][1]:.1f}%), gate >= {x.P1_MIN}: "
                     f"{'passes' if g['passes'] else 'FAILS'}; per task "
                     + ", ".join(f"{t}: {k}" for t, k in g["per_task"].items()))
        for name, b in r["beside"].items():
            c = b["counts"]
            lines.append(f"beside {name}'s P1 ({b['other_successes']} of 300) on the same pairs: both {c['both']}, X-VLA "
                         f"only {c['xvla_only']}, {name} only {c['other_only']}, neither {c['neither']}")
    if "census" in r:
        lines.append("census: " + _share_text(r["census"]))
        for name, o in r["others_census"].items():
            lines.append(f"  {name}: {o['failed']} failed states; at 0 of 8 {o['at_0_of_8']}; at 0 of 32 {o['at_0_of_32']}")
        lines.append("at 0 of 32 / failed per task: " + ", ".join(f"{t}: {k}/{n}" for t, (k, n) in r["per_task"].items()))
        for name, c in r["subsets"].items():
            lines.append(f"{name}: {_share_text(c)}")
        for st in (SLOW, NOT_REPEATED):
            lines.append(f"800-step rerun, {st}: " + (", ".join(f"{d['task']}/{d['state']}" for d in r["states"]
                                                                if d["rerun_800"] == st) or "none"))
        lines.append("successes / draws: " + ", ".join(f"{d['task']}/{d['state']} {d['successes']}/{d['draws']}"
                                                       for d in r["states"]))
    if r.get("rule", {}).get("read"):
        lines.append(f"against one half, exact one-sided p: most survive {r['rule']['p_most_survive']:.3g}, most rescued "
                     f"{r['rule']['p_most_rescued']:.3g} (at {ALPHA} each; states of one task are not independent)")
    if "section4" in r:
        lines.append(f"SEC. 4 SENTENCE: {r['section4']['text']}")
    lines.append(f"READING: {r['reading']}")
    return "\n".join(lines)


def gate(root, which: str) -> tuple[dict, bool]:
    """(the gate's JSON, whether the run may go on)."""
    check_provenance(root)                       # a bad record stops the run here, not at the end
    if which == "harness":
        h = p5.harness(root)
        return h, h["passes"]
    g = x.p1_summary(p5.p1_rows(root))
    order = m.screen_order(root) if g["passes"] and g["p2_may_run"] else []    # too few failures: nothing more to run
    if which == "p1":
        return {"p1": g, "screen": [list(k) for k in order],
                "slow_seed": {f"{t}/{s}": a.p1_seed(t) for t, s in order},
                "screen1": {f"{t}/{s}": ids_spec(a.screen_ids(order, t, s, 1)) for t, s in order},
                "screen2": {f"{t}/{s}": ids_spec(a.screen_ids(order, t, s, 2)) for t, s in order}}, g["passes"]
    if not g["passes"]:
        raise ValueError(f"P1 {g['successes']} of {g['episodes']} is below {x.P1_MIN}")
    if which == "slow":
        return {"slow": {f"{t}/{s}": slow_status(root, t, s) for t, s in order}}, True
    return {"second": [list(k) for k in m.zero_of_8(root, order)]}, True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--gate", choices=("harness", "p1", "slow", "second"), default=None)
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
    r = analyse(args.root)
    text = format_report(r)
    if args.out:
        Path(args.out).write_text(text + "\n")
        Path(args.out + ".json").write_text(json.dumps(r, indent=1) + "\n")
    if args.table and "states" in r:
        with open(args.table, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["task", "state", "successes", "draws", "rerun_800"])
            w.writeheader()
            w.writerows(r["states"])
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
