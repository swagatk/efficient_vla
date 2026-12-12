#!/usr/bin/env python3
"""Stage 2 S3 analysis (README "## Stage 2 S3"): do constant-noise successes survive a perturbed scene? The tested
pairs (hit and matched control), the replay and scene gates, the settings checks, the harness, the rule and the
report. Standard library only.

    python3 -S noise_reachability/analyze_stage2_s3.py --root <run folder> --gate harness       # exit 1 stops the run
    python3 -S noise_reachability/analyze_stage2_s3.py --root <run folder> --gate replay --out replay.json
    python3 -S noise_reachability/analyze_stage2_s3.py --root <run folder> --gate scenes --out scenes.json
    python3 -S noise_reachability/analyze_stage2_s3.py --root <run folder> --out s3_report.txt [--table table.csv]

<run folder> holds
  harness/session<k>/                 step 16's 12 committed 7/38 episodes, rerun at the start of every session k;
  task_<t>/replay/state<s>/           each pair's hit and control once, unperturbed (`repeat`);
  task_<t>/scene/                     check_perturbed_scene.py on each state with a valid pair, every seed pool;
  task_<t>/perturb/state<s>/          deep_noise_search.py --perturb_scale f: each valid pair on the state's first K
                                      valid scenes of each scale.

- *Hits*: every success of step 16's map on its 12 resistant states of 0-29 and of S2's `repeat` and ticket arms
  (79 on 17 states; both tables sha256-checked). *Tested*: each (task, id) once, on its first state in (task, state)
  order (52 on 16 states): a noise hit on several states would make those states' results dependent.
- *Matched control* of a tested hit (t, s, k): a noise of the same pool that was tried on the same exact state and
  failed there. Step 16's ids: among the ids tried on (t, s) (step 16's map for states 0-29, S2's ticket arm for 30-49)
  that failed, the one whose success rate on the task's other resistant map states is closest to k's (ties: lower id).
  S2's fresh `repeat` ids: the failed id of S2's `repeat` arm on (t, s) closest to k (ties: lower). No id is a control
  twice on one state. Hit and control then differ only in that the hit succeeded on the exact scene.
- *Valid pair*: unperturbed, the hit succeeds again and the control fails again (replays on the run's hardware).
- *Gate*: at least MIN_PAIRS valid pairs; only those are read.
- *T1*: at PRIMARY, per state d = hit successes - control successes over its valid pairs and scenes; exact one-sided
  sign-flip test over states, at ALPHA.
- *Readings*: per scale, hit and control rates (episode-level exact intervals, which ignore clustering) and the same
  sign-flip p.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "calibration"))
import analyze_stage2_s2 as s2  # noqa: E402
import analyze_step16 as s16  # noqa: E402
import analyze_step19 as s19  # noqa: E402
from analyze_step5a import read_rows  # noqa: E402
from analyze_step7 import clopper_pearson  # noqa: E402
from analyze_step15 import ids_spec  # noqa: E402
from stage2_s2_ticket_rate import RESISTANT  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
EPISODE_SEED_BASE = 1000
TASKS = s16.TASKS
STEP16_TABLE, STEP16_TABLE_SHA256 = s2.STEP16_TABLE, s2.STEP16_TABLE_SHA256
S2_TABLE = REPO_ROOT / "week6" / "noise_reachability_stage2_s2_kaggle" / "run" / "s2_table.csv"
S2_TABLE_SHA256 = "473091245afca18af711d1ff4dc7933322e349ce87c72c452d9c8deea19e5c0e"
S2_HIT_ARMS = ("repeat", "ticket")                   # both constant noise (`--family repeat`)
STEP16_IDS = range(10000, 10050)
SCALES = (0.1, 0.3, 1.0)
PRIMARY = 0.3
K = 4                                                # valid scenes per state and scale
SEED_POOL = {0.1: list(range(100, 112)), 0.3: list(range(300, 312)), 1.0: list(range(1000, 1012))}
MAX_EXCESS = 0.01                                    # check_perturbed_scene.MAX_EXCESS
NOT_MOVED = 1e-9                                     # check_perturbed_scene.NOT_MOVED
MIN_PAIRS = 26                                       # half of the 52 tested pairs
ALPHA = 0.05


def _sha(path, want) -> None:
    got = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if got != want:
        raise ValueError(f"{path}: sha256 {got} is not the committed file's")


def _tables(step16, s2_table):
    if Path(step16).resolve() == STEP16_TABLE.resolve():
        _sha(step16, STEP16_TABLE_SHA256)
    if Path(s2_table).resolve() == S2_TABLE.resolve():
        _sha(s2_table, S2_TABLE_SHA256)
    m16 = defaultdict(dict)                          # (t, s) -> {id: success}, resistant map states only
    for r in csv.DictReader(open(step16)):
        key = (int(r["task_id"]), int(r["init_state"]))
        if key in RESISTANT:
            m16[key][int(r["noise_id"])] = int(r["success"])
    arms = defaultdict(dict)                         # (arm, t, s) -> {id: success}
    for r in csv.DictReader(open(s2_table)):
        arms[(r["arm"], int(r["task_id"]), int(r["init_state"]))][int(r["noise_id"])] = int(r["success"])
    return m16, arms


def hits(step16=STEP16_TABLE, s2_table=S2_TABLE) -> list[tuple[int, int, int]]:
    """(task, state, noise id) of every known constant-noise success on a resistant state, sorted."""
    m16, arms = _tables(step16, s2_table)
    out = {key + (k,) for key, row in m16.items() for k, y in row.items() if y == 1}
    out |= {(t, s, k) for (arm, t, s), row in arms.items() if arm in S2_HIT_ARMS for k, y in row.items() if y == 1}
    return sorted(out)


def tested(hit_list) -> list[tuple[int, int, int]]:
    """Each (task, id) once, on its first state in (task, state, id) order."""
    seen, out = set(), []
    for t, s, k in sorted(hit_list):
        if (t, k) not in seen:
            seen.add((t, k))
            out.append((t, s, k))
    return out


def other_rate(m16, t: int, s: int, k: int) -> float:
    """Success rate of id k on the task's resistant map states other than s."""
    ys = [row[k] for (tt, ss), row in m16.items() if tt == t and ss != s]
    return sum(ys) / len(ys)


def design(step16=STEP16_TABLE, s2_table=S2_TABLE) -> list[tuple[int, int, int, int]]:
    """(task, state, hit id, control id) of every tested hit, sorted."""
    m16, arms = _tables(step16, s2_table)
    all_hits = hits(step16, s2_table)
    hit_ids = {(t, k) for t, _, k in all_hits}
    used, out = defaultdict(set), []                 # used[t]: the task's controls so far
    for t, s, k in tested(all_hits):
        if k in STEP16_IDS:
            tried = m16[(t, s)] if (t, s) in m16 else arms[("ticket", t, s)]
            target = other_rate(m16, t, s, k)
            # nearest rate first; then, review 2026-12-11 (second round), a control not used on another state of the
            # task and never a hit in it, so that states share as few noises as the rates allow
            key = lambda c: (abs(other_rate(m16, t, s, c) - target), c in used[t], (t, c) in hit_ids, c)  # noqa: E731
        else:
            tried = arms[("repeat", t, s)]
            key = lambda c: (c in used[t], abs(c - k), c)  # noqa: E731
        cand = [c for c, y in tried.items() if y == 0 and (t, s, c) not in {(p[0], p[1], p[3]) for p in out}]
        c = min(cand, key=key)
        used[t].add(c)
        out.append((t, s, k, c))
    return out


def states(pairs) -> list[tuple[int, int]]:
    return sorted({(p[0], p[1]) for p in pairs})


def state_ids(pairs, t: int, s: int) -> list[int]:
    """Hit and control ids of a state's pairs, sorted (what its replay runs)."""
    return sorted(x for p in pairs if p[:2] == (t, s) for x in p[2:])


def replay_file(root, t: int, s: int) -> Path:
    return Path(root, f"task_{t}", "replay", f"state{s}", f"per_episode_repeat_state{s}.csv")


def scene_file(root, t: int, s: int) -> Path:
    return Path(root, f"task_{t}", "scene", f"perturbed_scene_state{s}.jsonl")


def perturb_dir(root, t: int, s: int) -> Path:
    return Path(root, f"task_{t}", "perturb", f"state{s}")


def perturb_file(root, t: int, s: int, f: float, k: int) -> Path:
    return perturb_dir(root, t, s) / f"perturb_repeat_f{f:g}_n{k}_state{s}.csv"


def scale_label(f: float) -> str:
    return f"{f:g}"


# ---- gates ------------------------------------------------------------------------------------------------------

def valid_pairs(root, pairs) -> dict[tuple[int, int, int, int], bool]:
    """{pair: the hit succeeds again and the control fails again, unperturbed}; refuses missing or foreign rows."""
    out = {}
    for t, s in states(pairs):
        ids = state_ids(pairs, t, s)
        path = replay_file(root, t, s)
        if not path.exists():
            raise ValueError(f"replay {t}/{s}: not run")
        rows = read_rows(path)
        want = {EPISODE_SEED_BASE + k for k in ids}
        if set(rows) != want:
            raise ValueError(f"replay {t}/{s}: {len(set(rows) & want)} of {len(want)} episodes and "
                             f"{len(set(rows) - want)} others; finish the run")
        for p in pairs:
            if p[:2] == (t, s):
                out[p] = rows[EPISODE_SEED_BASE + p[2]] == 1 and rows[EPISODE_SEED_BASE + p[3]] == 0
    return out


def read_states(pairs, ok: dict) -> list[tuple[int, int]]:
    """States with at least one valid pair: the only ones scene-checked and run perturbed."""
    return [(t, s) for t, s in states(pairs) if any(ok[p] for p in pairs if p[:2] == (t, s))]


def scene_seeds(root, t: int, s: int) -> dict[float, list[int]]:
    """Per scale, the first K valid seeds of its pool, in pool order; refuses a pool not fully checked."""
    path = scene_file(root, t, s)
    if not path.exists():
        raise ValueError(f"scene {t}/{s}: not checked")
    rows = {}
    for line in open(path):
        r = json.loads(line)
        if r["task_id"] != t or r["init_state"] != s:
            raise ValueError(f"scene {t}/{s}: a row of {r['task_id']}/{r['init_state']}")
        key = (float(r["scale"]), int(r["seed"]))
        if key in rows:
            raise ValueError(f"scene {t}/{s}: {key} twice")
        if key[0] > 0 and not (r.get("applied") or {}).get("moved", 0) > NOT_MOVED:
            raise ValueError(f"scene {t}/{s}: {key} has no record that the perturbation reached the simulator")
        rows[key] = r
    if (0.0, 0) not in rows:
        raise ValueError(f"scene {t}/{s}: no benchmark row")
    out = {}
    for f in SCALES:
        missing = [p for p in SEED_POOL[f] if (f, p) not in rows]
        if missing:
            raise ValueError(f"scene {t}/{s} scale {f}: seeds {missing} not checked")
        out[f] = [p for p in SEED_POOL[f]
                  if rows[(f, p)]["excess"] <= MAX_EXCESS and rows[(f, p)]["applied"]["arrived"]][:K]
    extra = set(rows) - {(0.0, 0)} - {(f, p) for f in SCALES for p in SEED_POOL[f]}
    if extra:
        raise ValueError(f"scene {t}/{s}: unexpected rows {sorted(extra)}")
    return out


def run_ids(pairs, ok: dict, t: int, s: int) -> list[int]:
    """The ids run perturbed on a state: hits and controls of its valid pairs, sorted."""
    return sorted(x for p in pairs if p[:2] == (t, s) and ok[p] for x in p[2:])


# ---- settings ---------------------------------------------------------------------------------------------------

def check_settings(root, f: Path, r: dict, pairs=None) -> None:
    """The protocol's settings for the folder ``f`` is in; refuses a folder the protocol does not have."""
    pairs = design() if pairs is None else pairs
    stg = r["settings"]
    rel = f.parent.relative_to(Path(root)).parts
    tasks = {f"task_{t}": t for t in TASKS}
    s19._plain(f, stg)
    if len(rel) == 2 and rel[0] == "harness" and rel[1].removeprefix("session").isdigit():
        s19._require(stg.get("family") == "repeat" and stg.get("action_offset_scale") is None
                     and stg.get("perturb_scale") is None
                     and stg["task_id"] == s16.HARNESS_TASK and stg["init_state"] == s16.HARNESS_STATE
                     and stg["noise_ids"] == ids_spec(s16.HARNESS_IDS), f, "harness settings")
        return
    if len(rel) == 3 and rel[0] in tasks and rel[1] in ("replay", "perturb") and rel[2].startswith("state"):
        t, s = tasks[rel[0]], int(rel[2].removeprefix("state"))
        s19._require((t, s) in states(pairs) and stg["task_id"] == t and stg["init_state"] == s, f, "state")
        s19._require(stg.get("family") == "repeat" and stg.get("action_offset_scale") is None
                     and stg.get("offset_rho") is None, f, "family")
        if rel[1] == "replay":
            s19._require(stg.get("perturb_scale") is None and stg.get("perturb_seeds") is None
                         and stg["noise_ids"] == ids_spec(state_ids(pairs, t, s)), f, "replay settings")
        else:
            fs = stg.get("perturb_scale")
            s19._require(fs in SCALES, f, f"perturb_scale {fs}")
            s19._require(stg["perturb_seeds"] == ids_spec(scene_seeds(root, t, s)[fs]), f, "perturbation seeds")
            s19._require(stg["noise_ids"] == ids_spec(run_ids(pairs, valid_pairs(root, pairs), t, s)), f,
                         "perturbed ids")
        return
    raise ValueError(f"provenance: an unexpected folder {f.parent}")


def check_scene_provenance(root, commit: str | None, pairs=None, need=()) -> int:
    """The scene checks' records: one commit (the episodes' if given), clean trees, every state's full seed pools,
    and at least one record for every state in ``need`` (the states whose scenes are read)."""
    pairs = design() if pairs is None else pairs
    n, commits, seen = 0, set(), set()
    pools = ";".join(f"{scale_label(f)}:{ids_spec(SEED_POOL[f])}" for f in SCALES)
    for f in sorted(Path(root).rglob("provenance_scene.jsonl")):
        for line in open(f):
            r = json.loads(line)
            st = r["settings"]
            flags = [r[k] for k in s16.DIRTY_KEYS if k in r]
            s19._require(r.get("git_dirty") is False and flags and all(v is False for v in flags), f, "a dirty tree")
            s19._require((st["task_id"], st["init_state"]) in states(pairs)
                         and f.parent == Path(root, f"task_{st['task_id']}", "scene"), f, "scene state")
            s19._require(st["scales"] == ",".join(scale_label(x) for x in SCALES) and st["seeds"] == pools, f,
                         "scene pools")
            commits.add(r.get("git_commit"))
            seen.add((st["task_id"], st["init_state"]))
            n += 1
    missing = [k for k in need if k not in seen]
    if missing:
        raise ValueError(f"scene provenance: no record for {missing}")
    if n and (len(commits) != 1 or (commit is not None and commits != {commit})):
        raise ValueError(f"scene provenance: commits {commits}, episodes at {commit}")
    return n


# ---- the rule ---------------------------------------------------------------------------------------------------

def sign_flip_greater(d: list[int]) -> float:
    """Exact one-sided sign-flip p: P(sum of +-d_i >= sum d_i) with independent fair signs."""
    dist = {0: 1}
    for x in d:
        new = defaultdict(int)
        for v, c in dist.items():
            new[v + x] += c
            new[v - x] += c
        dist = new
    obs = sum(d)
    return sum(c for v, c in dist.items() if v >= obs) / 2 ** len(d)


class Unfinished(ValueError):
    """Episodes of a scale still to run (none foreign)."""


def perturbed_counts(root, pairs, ok: dict, f: float) -> dict[tuple[int, int], dict]:
    """Per state at scale f: {"hit": (successes, episodes), "control": (...)} over its valid pairs and scenes."""
    out = {}
    for t, s in read_states(pairs, ok):
        seeds = scene_seeds(root, t, s)[f]
        c = {"hit": [0, 0], "control": [0, 0]}
        for p in pairs:
            if p[:2] != (t, s) or not ok[p]:
                continue
            for arm, k in (("hit", p[2]), ("control", p[3])):
                path = perturb_file(root, t, s, f, k)
                rows = read_rows(path) if path.exists() else {}
                if set(rows) != set(seeds):
                    err = Unfinished if set(rows) < set(seeds) else ValueError
                    raise err(f"perturbed {t}/{s} f {f} id {k}: {len(set(rows) & set(seeds))} of "
                                     f"{len(seeds)} scenes and {len(set(rows) - set(seeds))} others; finish the run")
                c[arm][0] += sum(rows.values())
                c[arm][1] += len(seeds)
        out[(t, s)] = {a: tuple(v) for a, v in c.items()}
    return out


def level_summary(per: dict) -> dict:
    d = [per[k]["hit"][0] - per[k]["control"][0] for k in sorted(per)]
    tot = {a: [sum(per[k][a][i] for k in per) for i in (0, 1)] for a in ("hit", "control")}
    return {"pooled": tot, "d": d, "p": sign_flip_greater(d),
            "intervals": {a: list(clopper_pearson(*tot[a])) if tot[a][1] else None for a in tot}}


def rule(levels: dict, n_valid: int) -> dict:
    if n_valid < MIN_PAIRS:
        return {"read": False, "reading": f"not read: {n_valid} valid pairs (< {MIN_PAIRS})"}
    p = levels[PRIMARY]["p"]
    t1 = p < ALPHA
    reading = ("T1 passes: a constant-noise success survives a small change of the scene better than an equally good "
               "noise that failed there: it is a region, not a point" if t1 else
               "T1 fails: not shown that a success survives a scene perturbation of 0.3 of the benchmark's spread "
               "better than a matched noise")
    return {"read": True, "t1_p": p, "t1_passes": t1, "reading": reading}


def analyse(root, pairs=None, step15=s16.STEP15) -> tuple[dict, list[dict]]:
    pairs = design() if pairs is None else pairs
    prov = s16.check_provenance(root, lambda r_, f, r: check_settings(r_, f, r, pairs))
    h = s2.harness(root, step15)
    if not h["passes"]:
        raise ValueError(f"harness: {h['same']} of {h['episodes']}; the run is not read")
    ok = valid_pairs(root, pairs)
    used = read_states(pairs, ok)
    n_scene = check_scene_provenance(root, prov["commit"], pairs, used)
    levels = {PRIMARY: level_summary(perturbed_counts(root, pairs, ok, PRIMARY))}   # T1 needs its scale finished
    for f in SCALES:
        if f != PRIMARY:
            try:
                levels[f] = level_summary(perturbed_counts(root, pairs, ok, f))
            except Unfinished:
                levels[f] = None                     # reported as unfinished; T1 does not need it
    matched = [p for p in pairs if p[2] in STEP16_IDS]
    res = rule(levels, sum(ok.values()))
    res["matched_reading"] = level_summary(perturbed_counts(root, matched, ok, PRIMARY))
    scenes = {f"{t}/{s}": {scale_label(f): v for f, v in scene_seeds(root, t, s).items()} for t, s in used}
    r = {"provenance": prov, "scene_records": n_scene, "harness": h, "pairs": len(pairs),
         "valid_pairs": sum(ok.values()), "invalid_pairs": [list(p) for p, v in ok.items() if not v],
         "scenes": scenes, "levels": {scale_label(f): levels[f] for f in SCALES}, "rule": res,
         "reading": res["reading"]}
    table = []
    for p in pairs:
        t, s, k, c = p
        if not ok[p]:
            continue
        for f in [f for f in SCALES if levels[f] is not None]:
            if not scene_seeds(root, t, s)[f]:
                continue                             # no valid scene: nothing ran (Kaggle v1, 2026-12-12: 0/2)
            for arm, kk in (("hit", k), ("control", c)):
                for seed, v in sorted(read_rows(perturb_file(root, t, s, f, kk)).items()):
                    table.append({"task_id": t, "init_state": s, "hit_id": k, "arm": arm, "noise_id": kk,
                                  "scale": scale_label(f), "perturb_seed": seed, "success": v})
    return r, table


def format_report(r: dict) -> str:
    lines = ['Stage 2 S3: do constant-noise successes survive a perturbed scene? (README "## Stage 2 S3")',
             f"provenance: {r['provenance']['records']} episode records + {r['scene_records']} scene records, "
             f"commit {r['provenance']['commit']}",
             f"harness: {r['harness']['same']} of {r['harness']['episodes']} reproduced per session",
             f"pairs: {r['pairs']}, valid (hit succeeds and control fails again, unperturbed): {r['valid_pairs']}; "
             f"invalid: {r['invalid_pairs']}"]
    short = {k: {f: len(v) for f, v in d.items() if len(v) < K} for k, d in r["scenes"].items()}
    short = {k: v for k, v in short.items() if v}
    lines.append(f"states with fewer than {K} valid scenes: {short or 'none'}")
    lines.append("rates with episode-level exact 95% intervals (they ignore clustering by state, pair and scene):")
    for f, lv in r["levels"].items():
        if lv is None:
            lines.append(f"scale {f}: unfinished (not read)")
            continue
        (hx, hn), (cx, cn) = lv["pooled"]["hit"], lv["pooled"]["control"]
        if not hn:
            lines.append(f"scale {f}: no valid scene on any state")
            continue
        hi, ci = lv["intervals"]["hit"], lv["intervals"]["control"]
        lines.append(f"scale {f}: hit {hx}/{hn} ({100 * hx / hn:.1f}%, {100 * hi[0]:.1f}-{100 * hi[1]:.1f}%), "
                     f"control {cx}/{cn} ({100 * cx / cn:.1f}%, {100 * ci[0]:.1f}-{100 * ci[1]:.1f}%), "
                     f"sign-flip p {lv['p']:.3g} over {len(lv['d'])} states")
    lines.append(f"READING: {r['reading']}")
    if r["rule"].get("read"):
        lines.append(f"T1 (scale {scale_label(PRIMARY)}): p = {r['rule']['t1_p']:.3g} at {ALPHA}")
        m = r["rule"]["matched_reading"]
        lines.append(f"reading, not a test: the same statistic on the step-16-id pairs alone (rate-matched controls): "
                     f"hit {m['pooled']['hit'][0]}/{m['pooled']['hit'][1]}, control {m['pooled']['control'][0]}/"
                     f"{m['pooled']['control'][1]}, sign-flip p {m['p']:.3g} over {len(m['d'])} states")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--gate", choices=("harness", "replay", "scenes"), default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--table", default=None)
    a = ap.parse_args(argv)
    pairs = design()
    check = lambda r_, f, r: check_settings(r_, f, r, pairs)  # noqa: E731
    if a.gate == "harness":
        s16.check_provenance(a.root, check)
        h = s2.harness(a.root)
        print(f"harness: {h['same']} of {h['episodes']}: {'passes' if h['passes'] else 'FAILS'}")
        return 0 if h["passes"] else 1
    if a.gate == "replay":
        s16.check_provenance(a.root, check)
        ok = valid_pairs(a.root, pairs)
        n = sum(ok.values())
        out = {"valid_pairs": n, "pairs": len(pairs), "passes": n >= MIN_PAIRS,
               "invalid_pairs": [list(p) for p, v in ok.items() if not v],
               "states": [list(k) for k in read_states(pairs, ok)]}
        print(f"replay: {n} of {len(pairs)} pairs valid: {'passes' if out['passes'] else 'FAILS'} (>= {MIN_PAIRS})")
        if a.out:
            Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
        return 0 if out["passes"] else 1
    if a.gate == "scenes":
        prov = s16.check_provenance(a.root, check)
        ok = valid_pairs(a.root, pairs)
        used = read_states(pairs, ok)
        check_scene_provenance(a.root, prov["commit"], pairs, used)
        out = {"runs": {}}
        for t, s in used:
            seeds = scene_seeds(a.root, t, s)
            out["runs"][f"{t}/{s}"] = {"noise_ids": ids_spec(run_ids(pairs, ok, t, s)),
                                       "seeds": {scale_label(f): ids_spec(seeds[f]) for f in SCALES if seeds[f]}}
        print(json.dumps(out, indent=1))
        if a.out:
            Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
        return 0
    r, table = analyse(a.root, pairs)
    text = format_report(r)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")
        Path(a.out + ".json").write_text(json.dumps(r, indent=1, default=str) + "\n")
    if a.table:
        with open(a.table, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["task_id", "init_state", "hit_id", "arm", "noise_id", "scale",
                                               "perturb_seed", "success"])
            w.writeheader()
            w.writerows(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
