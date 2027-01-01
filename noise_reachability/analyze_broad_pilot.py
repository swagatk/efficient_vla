"""Broad distillation pilot (README, "Broad distillation pilot"): its design, its gates and its analysis.

Arm S trains on successes searched on generated layouts 0-59 of tasks 0, 4, 6 and 8 (first draw, then up to 7 more
`sampled` draws, then up to 24 constant noises), arm O on as many first-draw successes. Both are evaluated, with the
base, on LIBERO's official initial states, which no training episode uses. Standard library only.

    python -S noise_reachability/analyze_broad_pilot.py --root <run> --gate harness|first|retry|constant|match|main [--out f.json]
    python -S noise_reachability/analyze_broad_pilot.py --root <run> --out report.txt

Layout of a run folder:
  harness/session<k>/                          step 16's 12 committed 7/38 episodes, every session k
  collect/<stage>/task_<t>/part<j>/            layout_search.py: per_episode.csv (init_state = the layout), record/episodes/
  runs/<S|O><i>/                               self_filtered_bc.py --stage train
  eval/<policy>/task_<t>/part<j>/              self_filtered_bc.py --stage eval on the official states
  trained/<policy>/task_<t>/                   layout_search.py --stage trained on 20 of S's training layouts per task
  guard/<policy>/task_<t>/                     self_filtered_bc.py --stage eval on the other six tasks, if test 1 passes
The training folders are links to the matched recordings, made by the notebook in /tmp from gate_match.json.
Each stage's work follows from the results of the one before; the analysis derives it again from the raw files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_stage2_s2 as s2  # noqa: E402
import analyze_step16 as s16  # noqa: E402
from analyze_stage2_s4 import CHECKPOINT_REVISION, TRAIN_SETTINGS as S4_TRAIN_SETTINGS, ids_of  # noqa: E402
from analyze_step7 import clopper_pearson  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LAYOUT_DIR = "week6/broad_pilot/layouts"
TASKS, OTHER_TASKS = (0, 4, 6, 8), (1, 2, 3, 5, 7, 9)
N_ACTION_STEPS, MAX_STEPS, FRAME_STRIDE = 10, 520, 2
SHARED, ORDINARY = range(0, 60), range(60, 360)            # layouts of the first draws; the control's further layouts
STAGES = ("first", "retry", "constant", "ordinary")
PARTS = {"first": 2, "retry": 2, "constant": 2, "ordinary": 1}
DRAW_SEED, RETRIES = 96_000, 7                              # sampled draw j of a layout: seed 96000 + j
NOISE_BASE, NOISE_PER_TASK, CONSTANTS = 300_000, 10_000, 24  # constant noises, new for every task and layout
FIRST_RATE = (0.25, 0.55)                                   # layout gate, inclusive
EPS = 1e-9                                                  # thresholds are inclusive despite rounding (0.05 x 1200 > 60)
MIN_MATCHED = 30                                            # per task and arm
ARMS, TRAIN_SEEDS = ("S", "O"), (0, 1, 2)
TRAIN_TASK, TRAIN_TASK_IDS = 0, "0,4,6,8"
TRAIN_SETTINGS = {**S4_TRAIN_SETTINGS, "train_steps": 4000}
ADAPTERS = tuple(f"{a}{i}" for i in TRAIN_SEEDS for a in ARMS)
POLICIES = ("base",) + ADAPTERS
S_POLICIES = ("base", "S0", "S1", "S2")
EVAL_SEEDS, EVAL_STATE_PARTS = "95000-95001", ("0-24", "25-49")
TRAINED_SEED, TRAINED_PER_TASK = 95_100, 20
GUARD_SEED, GUARD_STATES = "95200", "0-49"
ALPHA, MIN_GAIN, MAX_HARM = 0.05, 0.05, 0.05
DIRTY_KEYS = ("git_dirty_noise_reachability", "git_dirty_sfbc")


def spec(ids) -> str:
    return ",".join(map(str, sorted(ids)))


# ---- collection: which episodes, and when a layout is done ------------------------------------------------------------

def draws(stage: str, task: int, layout: int) -> list[tuple[int | None, int]]:
    """(constant noise id or None for `sampled`, episode seed) of the stage's episodes on a layout, in order."""
    if stage in ("first", "ordinary"):
        return [(None, DRAW_SEED)]
    if stage == "retry":
        return [(None, DRAW_SEED + j) for j in range(1, RETRIES + 1)]
    if stage == "constant":
        first = NOISE_BASE + NOISE_PER_TASK * task + CONSTANTS * layout
        return [(k, k) for k in range(first, first + CONSTANTS)]
    if stage == "trained":
        return [(None, TRAINED_SEED)]
    raise ValueError(f"unknown stage {stage!r}")


def walk(stage: str, task: int, layouts, rows: dict, target: int | None = None) -> dict:
    """Follow the stage's stopping rule over ``rows`` {(seed, layout): success}: the next episode to run (None when the
    stage is done), the rows the rule uses, and each solved layout's first success. Layouts go in the given order; each
    stops at its first success, and ``ordinary`` stops altogether at ``target`` solved layouts."""
    used, solved = set(), {}
    for layout in layouts:
        if stage == "ordinary" and len(solved) >= target:
            break
        for noise, seed in draws(stage, task, layout):
            if (seed, layout) not in rows:
                return {"next": (layout, noise, seed), "used": used, "solved": solved}
            used.add((seed, layout))
            if rows[seed, layout]:
                solved[layout] = (noise, seed)
                break
    return {"next": None, "used": used, "solved": solved}


def part_of(stage: str, layouts, j: int) -> list[int]:
    return sorted(layouts)[j::PARTS[stage]]


def stage_dir(root, stage: str, t: int, j: int) -> Path:
    return Path(root, "collect", stage, f"task_{t}", f"part{j}")


def record_name(layout: int, noise: int | None, seed: int) -> str:
    return f"{'sampled' if noise is None else 'repeat'}_l{layout:03d}_seed{seed}.npz"


def read_episodes(path, task: int) -> dict[tuple[int, int], int]:
    """{(seed, init state or layout): success}; refuses a repeated row or another task's."""
    out = {}
    if not Path(path).exists():
        return out
    with open(path) as f:
        for r in csv.DictReader(f):
            key = int(r["seed"]), int(r["init_state"])
            if int(r["task_id"]) != task or key in out or r["success"] not in ("0", "1"):
                raise ValueError(f"{path}: a repeated or foreign row {r}")
            out[key] = int(r["success"])
    return out


def stage_results(root, stage: str, t: int, layouts, target: int | None = None) -> dict:
    """{layout: (noise, seed, part)} of the stage's solved layouts; refuses an unfinished stage and rows outside the rule."""
    solved = {}
    for j in range(PARTS[stage]):
        path = stage_dir(root, stage, t, j) / "per_episode.csv"
        rows = read_episodes(path, t)
        w = walk(stage, t, part_of(stage, layouts, j), rows, target)
        if w["next"] is not None:
            raise ValueError(f"{stage}, task {t}, part {j}: not finished, next {w['next']}")
        if set(rows) != w["used"]:
            raise ValueError(f"{path}: {len(set(rows) - w['used'])} episodes that the stopping rule does not run")
        solved |= {k: (*v, j) for k, v in w["solved"].items()}
    return solved


def collection(root, upto: str) -> dict:
    """Every stage's layouts, targets and successes up to and including ``upto``, each derived from the one before."""
    c = {"layouts": {"first": {t: list(SHARED) for t in TASKS}}, "solved": {}, "target": {}}
    for stage in STAGES[: STAGES.index(upto) + 1]:
        if stage == "retry":
            c["layouts"][stage] = {t: [i for i in SHARED if i not in c["solved"]["first"][t]] for t in TASKS}
        if stage == "constant":
            c["layouts"][stage] = {t: [i for i in c["layouts"]["retry"][t] if i not in c["solved"]["retry"][t]] for t in TASKS}
        if stage == "ordinary":
            c["layouts"][stage] = {t: list(ORDINARY) for t in TASKS}
            c["target"] = {t: len(c["solved"]["retry"][t]) + len(c["solved"]["constant"][t]) for t in TASKS}
        c["solved"][stage] = {t: stage_results(root, stage, t, c["layouts"][stage][t], c["target"].get(t)) for t in TASKS}
    return c


def next_work(c: dict, stage: str) -> dict:
    """What the stage after ``stage`` runs, for its gate's file: {task: [layouts per part]}, or the control's targets."""
    if stage == "constant":
        return {"target": {str(t): len(c["solved"]["retry"][t]) + len(c["solved"]["constant"][t]) for t in TASKS}}
    after = STAGES[STAGES.index(stage) + 1]
    left = {t: [i for i in c["layouts"][stage][t] if i not in c["solved"][stage][t]] for t in TASKS}
    return {"layouts": {str(t): [part_of(after, left[t], j) for j in range(PARTS[after])] for t in TASKS}}


def match(c: dict) -> dict:
    """Per task, the same number of episodes in both arms, one per layout: O the first in layout order, S by a shuffle
    seeded with the task if it has more; and S's layouts to evaluate again, of those that the first draw had failed."""
    train, per_task, trained = {a: [] for a in ARMS}, {}, {}
    for t in TASKS:
        arm = {"S": {}, "O": {}}
        for stage in STAGES:
            for layout, (noise, seed, j) in c["solved"][stage][t].items():
                e = (stage, layout, noise, seed, j)
                if stage != "ordinary":
                    arm["S"][layout] = e
                if stage in ("first", "ordinary"):
                    arm["O"][layout] = e
        n = min(len(arm["S"]), len(arm["O"]))
        picks = {"O": sorted(arm["O"])[:n], "S": sorted(arm["S"])}
        random.Random(f"broad/{t}/S").shuffle(picks["S"])
        picks["S"] = sorted(picks["S"][:n])
        for a in ARMS:
            for layout in picks[a]:
                stage, _, noise, seed, j = arm[a][layout]
                name = record_name(layout, noise, seed)
                train[a].append({"src": str(stage_dir(".", stage, t, j) / "record" / "episodes" / name), "name": f"t{t}_{name}"})
        hard = [i for i in picks["S"] if arm["S"][i][0] != "first"]
        random.Random(f"broad/{t}/trained/{TRAINED_SEED}").shuffle(hard)
        trained[str(t)] = sorted(hard[:TRAINED_PER_TASK])
        per_task[str(t)] = {"first": len(c["solved"]["first"][t]), "retry": len(c["solved"]["retry"][t]),
                            "constant": len(c["solved"]["constant"][t]), "unsolved": len(SHARED) - len(arm["S"]),
                            "ordinary": len(c["solved"]["ordinary"][t]), "matched": n,
                            "in_both": len(set(picks["S"]) & set(picks["O"]))}
    return {"per_task": per_task, "train": train, "trained": trained,
            "passes": all(v["matched"] >= MIN_MATCHED for v in per_task.values())}


def train_steps_per_arm(root, m: dict) -> dict:
    """{arm: {task: environment steps of its training episodes}}: the arms have as many episodes, not as many steps."""
    out = {arm: {str(t): 0 for t in TASKS} for arm in ARMS}
    for arm, episodes in m["train"].items():
        for x in episodes:
            src = Path(root, x["src"])
            layout, seed = src.stem.split("_l")[1].split("_seed")
            with open(src.parents[2] / "per_episode.csv") as f:
                steps = [int(r["steps"]) for r in csv.DictReader(f) if (int(r["init_state"]), int(r["seed"])) == (int(layout), int(seed))]
            out[arm][x["name"][1:].split("_")[0]] += steps[0]
    return out


def first_gate(c: dict) -> dict:
    k, n = sum(len(v) for v in c["solved"]["first"].values()), len(TASKS) * len(SHARED)
    return {"successes": k, "episodes": n, "per_task": {str(t): len(v) for t, v in c["solved"]["first"].items()},
            "passes": FIRST_RATE[0] * n - EPS <= k <= FIRST_RATE[1] * n + EPS}


# ---- provenance -----------------------------------------------------------------------------------------------------

def _require(cond: bool, f, what: str) -> None:
    if not cond:
        raise ValueError(f"provenance: {what} in {f}")


def layout_sha(t: int) -> str:
    return hashlib.sha256((ROOT / LAYOUT_DIR / f"task_{t}.npz").read_bytes()).hexdigest()


def check_settings(root, f: Path, r: dict, c: dict, m: dict | None) -> None:
    """The protocol's settings for the kind of record the folder holds; refuses a record anywhere else."""
    st, rel = r["settings"], f.parent.relative_to(Path(root)).parts
    kind, where = rel[0], dict(zip(("a", "b", "c"), rel[1:]))

    def number(x, prefix):
        _require(str(x).startswith(prefix) and str(x)[len(prefix):].isdigit(), f, "an unexpected folder")
        return int(x[len(prefix):])

    def search(stage, t, lora):
        _require(st.get("stage") == stage and st["task_id"] == t and r.get("layout_sha256") == layout_sha(t), f,
                 "stage, task or layout file")
        _require(r.get("git_dirty_sfbc") is False, f, "no clean record of self_filtered_bc (the recorder)")
        _require((st.get("lora_dir") is None) if lora is None else str(st.get("lora_dir")).endswith(f"runs/{lora}/adapter"),
                 f, f"adapter {st.get('lora_dir')}")

    def official(t, states, seeds, policy, other):
        name = "base" if policy == "base" else "lora"
        _require(st.get("stage") == "eval" and st["task_id"] == t and ids_of(st["eval_init_states"]) == ids_of(states)
                 and ids_of(st["eval_seeds"]) == ids_of(seeds), f, "evaluation episodes")
        _require(st["eval_policies"] == name and st.get("policy") == name
                 and (policy == "base" or str(st["lora_dir"]).endswith(f"runs/{policy}/adapter")), f, f"policy {st.get('lora_dir')}")
        _require(policy == "base" or st.get("lora_other_tasks") == other, f, "lora_other_tasks")

    if kind == "harness" and len(rel) == 2:
        number(where["a"], "session")
        _require(st.get("family") == "repeat" and not any(st.get(k) for k in ("action_offset_scale", "record_dir", "lora_dir",
                 "jitter_seeds", "perturb_scale")) and st["task_id"] == s16.HARNESS_TASK
                 and st["init_state"] == s16.HARNESS_STATE and ids_of(st["noise_ids"]) == set(s16.HARNESS_IDS), f, "harness settings")
    elif kind == "collect" and len(rel) == 4 and where["a"] in STAGES:
        stage, t, j = where["a"], number(where["b"], "task_"), number(where["c"], "part")
        _require(t in TASKS and j < PARTS[stage] and stage in c["layouts"], f, "a collection that is not due")
        search(stage, t, None)
        want = part_of(stage, c["layouts"][stage][t], j)
        _require(ids_of(st["layouts"]) == set(want), f, "layouts")
        _require(st.get("target") == (c["target"][t] if stage == "ordinary" else None), f, f"target {st.get('target')}")
        _require(st.get("record") == 1 and st.get("frame_stride") == FRAME_STRIDE, f, "recording")
    elif kind == "runs" and len(rel) == 2 and where["a"] in ADAPTERS:
        arm, seed = where["a"][0], int(where["a"][1])
        _require(st.get("stage") == "train" and st.get("seed") == seed and str(st.get("data_dir")).endswith(f"train_data/{arm}"),
                 f, "training seed or data")
        _require(st.get("task_id") == TRAIN_TASK and st.get("task_ids") == TRAIN_TASK_IDS and not st.get("val_init_states")
                 and not st.get("val_demo_every"), f, "tasks or validation")
        _require(all(st.get(k) == v for k, v in TRAIN_SETTINGS.items()), f, "training settings")
        _require(m is not None and sorted(st.get("train_episodes") or []) == sorted(x["name"] for x in m["train"][arm]), f,
                 "training episodes are not the matched list")
    elif kind == "eval" and len(rel) == 4 and where["a"] in POLICIES:
        t, j = number(where["b"], "task_"), number(where["c"], "part")
        _require(t in TASKS and j < len(EVAL_STATE_PARTS), f, "an unexpected folder")
        official(t, EVAL_STATE_PARTS[j], EVAL_SEEDS, where["a"], 0)
    elif kind == "trained" and len(rel) == 3 and where["a"] in S_POLICIES:
        t = number(where["b"], "task_")
        _require(t in TASKS and m is not None, f, "an unexpected folder")
        search("trained", t, None if where["a"] == "base" else where["a"])
        _require(ids_of(st["layouts"]) == set(m["trained"][str(t)]) and st.get("record") == 0, f, "layouts or recording")
    elif kind == "guard" and len(rel) == 3 and where["a"] in S_POLICIES:
        t = number(where["b"], "task_")
        _require(t in OTHER_TASKS, f, "an unexpected folder")
        official(t, GUARD_STATES, GUARD_SEED, where["a"], 1)
    else:
        raise ValueError(f"provenance: a record in an unexpected folder {f}")


def read_records(root) -> list[tuple[Path, dict]]:
    return [(f, json.loads(line)) for f in sorted(Path(root).rglob("provenance.jsonl")) for line in open(f)]


def check_provenance(root, c: dict, m: dict) -> dict:
    """``check_stack``, and every record has its folder's settings."""
    for f, r in read_records(root):
        check_settings(root, f, r, c, m)
    return check_stack(root)


def check_stack(root) -> dict:
    """One commit, clean trees, T4s, one checkpoint and one package set in every record of the sessions so far."""
    records = []
    for f, r in read_records(root):
        flags = [r[k] for k in DIRTY_KEYS if k in r]
        _require(r.get("git_dirty") is False and flags and all(v is False for v in flags), f, "a run on a dirty tree")
        _require(r["settings"]["n_action_steps"] == N_ACTION_STEPS and r["settings"]["max_steps"] == MAX_STEPS, f,
                 "n_action_steps or max_steps")
        _require(bool(r.get("gpus")) and all("T4" in g for g in r["gpus"]), f, f"GPUs {r.get('gpus')}")
        records.append(r)
    if not records:
        raise ValueError("provenance: no records")
    for what, values in (("commits", {r.get("git_commit") for r in records}),
                         ("package sets", {json.dumps(r.get("packages"), sort_keys=True) for r in records}),
                         ("policy paths", {r["settings"]["policy_path"] for r in records})):
        if len(values) != 1 or None in values:
            raise ValueError(f"provenance: {len(values)} {what}")
    if CHECKPOINT_REVISION not in records[0]["settings"]["policy_path"]:
        raise ValueError(f"provenance: policy path {records[0]['settings']['policy_path']}")
    return {"records": len(records), "commit": records[0]["git_commit"]}


def check_complete(root, c: dict, m: dict, guard: bool) -> None:
    """Every folder of a finished run has a provenance record: one without it would skip every settings check."""
    want = sorted(Path(root, "harness").glob("session*"))
    want += [stage_dir(root, s, t, j) for s in STAGES for t in TASKS for j in range(PARTS[s])
             if part_of(s, c["layouts"][s][t], j) and not (s == "ordinary" and c["target"][t] == 0)]
    want += [Path(root, "runs", p) for p in ADAPTERS]
    want += [Path(root, "eval", p, f"task_{t}", f"part{j}") for p in POLICIES for t in TASKS for j in range(len(EVAL_STATE_PARTS))]
    want += [Path(root, "trained", p, f"task_{t}") for p in S_POLICIES for t in TASKS if m["trained"][str(t)]]
    want += [Path(root, "guard", p, f"task_{t}") for p in S_POLICIES for t in OTHER_TASKS] if guard else []
    for d in want:
        if not (d / "provenance.jsonl").exists() or not (d / "provenance.jsonl").read_text().strip():
            raise ValueError(f"provenance: no record in {d}")


# ---- evaluation and the rule ------------------------------------------------------------------------------------------

def _exactly(path, task: int, want: set) -> dict:
    rows = read_episodes(path, task)
    if set(rows) != want:
        raise ValueError(f"{path}: {len(set(rows) & want)} of {len(want)} episodes and {len(set(rows) - want)} others")
    return rows


def load_eval(root, policy: str) -> dict[tuple[int, int], int]:
    """{(task, official state): successes of 2} of one policy."""
    name, out = "base" if policy == "base" else "lora", {}
    for t in TASKS:
        for j, states in enumerate(EVAL_STATE_PARTS):
            rows = _exactly(Path(root, "eval", policy, f"task_{t}", f"part{j}", f"per_episode_{name}.csv"), t,
                            {(seed, s) for seed in ids_of(EVAL_SEEDS) for s in ids_of(states)})
            for (_, s), y in rows.items():
                out[t, s] = out.get((t, s), 0) + y
    return out


def load_once(root, folder: str, policy: str, tasks, keys) -> dict[tuple[int, int], int]:
    """{(task, state or layout): success} for the two evaluations with one episode each; ``keys(task)`` are its episodes."""
    name = "" if folder == "trained" else "_base" if policy == "base" else "_lora"
    return {(t, s): y for t in tasks for (_, s), y in
            _exactly(Path(root, folder, policy, f"task_{t}", f"per_episode{name}.csv"), t, keys(t)).items()}


def sign_flip_greater(d: list[int]) -> float:
    """Exact one-sided sign-flip test: the probability that the differences' sum is at least the observed one when each
    state's difference is equally likely to have either sign."""
    dist, off = [1], 0                                      # weights of the sum, from -off upward
    for x in (abs(v) for v in d if v):
        new = [0] * (len(dist) + 2 * x)
        for i, w in enumerate(dist):
            new[i] += w
            new[i + 2 * x] += w
        dist, off = new, off + x
    return sum(dist[sum(d) + off:]) / sum(dist)


def compare(first: list[dict], second: list[dict], keys) -> dict:
    """The protocol's test of an arm (its three adapters) above another arm, or above the base given three times. Counts
    are successes, so the differences are integers; ``gain`` is the mean difference in success rate."""
    keys = list(keys)
    d = [sum(a[k] for a in first) - sum(b[k] for b in second) for k in keys]
    per_seed = [[sum(a[k] for k in keys), sum(b[k] for k in keys)] for a, b in zip(first, second)]
    p, above = sign_flip_greater(d), all(a > b for a, b in per_seed)
    return {"per_seed": per_seed, "sum": sum(d), "gain": sum(d) / (len(first) * len(ids_of(EVAL_SEEDS)) * len(keys)), "p": p,
            "all_seeds_above": above, "passes": p < ALPHA and above}


def bootstrap_interval(d: dict[tuple[int, int], int], scale: int, runs: int = 10_000) -> tuple[float, float]:
    """95% percentile interval of the mean of d / scale, resampling states within tasks."""
    rng, by_task = random.Random(0), {}
    for (t, _), v in sorted(d.items()):
        by_task.setdefault(t, []).append(v)
    means = sorted(sum(sum(rng.choices(v, k=len(v))) for v in by_task.values()) / (scale * len(d)) for _ in range(runs))
    return means[int(0.025 * runs)], means[int(0.975 * runs) - 1]


def rule(evals: dict, guard: dict | None) -> dict:
    """Tests 1 and 2, what is reported beside them, the reading and the decision about ten tasks."""
    keys = sorted(evals["base"])
    s, o, b = [evals[f"S{i}"] for i in TRAIN_SEEDS], [evals[f"O{i}"] for i in TRAIN_SEEDS], [evals["base"]] * len(TRAIN_SEEDS)
    t1, t2, control = compare(s, b, keys), compare(s, o, keys), compare(o, b, keys)
    t2["run"] = t1["passes"]
    t2["passes"] = t2["passes"] and t2["run"]
    for x, first, second in ((t1, s, b), (t2, s, o), (control, o, b)):
        x["interval"] = bootstrap_interval({k: sum(a[k] for a in first) - sum(c[k] for c in second) for k in keys},
                                           len(first) * len(ids_of(EVAL_SEEDS)))
    out = {"test1": t1, "test2": t2, "control_above_base": control}
    if not t1["passes"]:
        return out | {"reading": "not shown that broad distillation raises SmolVLA on unseen states", "ten_tasks": "no: test 1 fails"}
    out["reading"] = ("broad distillation raises SmolVLA on unseen states of the four tasks, and the searched successes help more "
                      "than ordinary ones" if t2["passes"] else
                      "distilling successes from many layouts raises SmolVLA on unseen states of the four tasks; not shown that the search matters")
    if guard is None:
        return out | {"ten_tasks": "open: the guard has not run"}
    g = sum(sum(guard[f"S{i}"].values()) - sum(guard["base"].values()) for i in TRAIN_SEEDS)
    n = len(TRAIN_SEEDS) * len(guard["base"])
    out["guard"] = {"totals": {p: sum(v.values()) for p, v in guard.items()}, "states": len(guard["base"]), "change": g / n,
                    "passes": g >= -MAX_HARM * n - EPS}
    enough = t1["sum"] >= MIN_GAIN * len(TRAIN_SEEDS) * len(ids_of(EVAL_SEEDS)) * len(keys) - EPS
    if not enough or not out["guard"]["passes"]:
        why = [w for w, bad in (("the gain is under 5 points", not enough), ("the other tasks lose more than 5 points", not out["guard"]["passes"])) if bad]
        return out | {"ten_tasks": "no: " + " and ".join(why)}
    return out | {"ten_tasks": "yes, with ordinary successes (O), after a guard of their own" if not t2["passes"] and control["passes"]
                  else "yes, with searched successes (S)"}


def analyse(root) -> dict:
    c = collection(root, "ordinary")
    f, m = first_gate(c), match(c)
    stored = Path(root, "gate_match.json")
    if not stored.exists() or json.loads(stored.read_text()) != json.loads(json.dumps(m)):
        raise ValueError("gate_match.json is missing or differs from the collection: the training lists are not these")
    if not f["passes"] or not m["passes"]:
        raise ValueError("the layout gate or the matching gate fails: not read")
    evals = {p: load_eval(root, p) for p in POLICIES}
    need_guard = rule(evals, None)["test1"]["passes"]
    check_complete(root, c, m, need_guard)
    prov = check_provenance(root, c, m)
    h = s2.harness(root)
    if not h["passes"]:
        raise ValueError(f"harness: {h['same']} of {h['episodes']}; the run is not read")
    guard = {p: load_once(root, "guard", p, OTHER_TASKS, lambda t: {(int(GUARD_SEED), s) for s in ids_of(GUARD_STATES)})
             for p in S_POLICIES} if need_guard else None
    trained = {p: load_once(root, "trained", p, TASKS, lambda t: {(TRAINED_SEED, i) for i in m["trained"][str(t)]}) for p in S_POLICIES}
    res = rule(evals, guard)
    hard = [k for k, v in evals["base"].items() if v == 0]
    return {"provenance": prov, "harness": h, "first_draws": f, "collection": m["per_task"],
            "train_steps": train_steps_per_arm(root, m),
            "totals": {p: [sum(v.values()), 2 * len(v)] for p, v in evals.items()},
            "per_task": {str(t): {p: sum(y for (tt, _), y in evals[p].items() if tt == t) for p in POLICIES} for t in TASKS},
            "base_failed_twice": {"states": len(hard), **{p: sum(evals[p][k] for k in hard) for p in POLICIES}},
            "trained_layouts": {p: [sum(v.values()), len(v)] for p, v in trained.items()}, "rule": res, "reading": res["reading"]}


def format_report(r: dict) -> str:
    res, f = r["rule"], r["first_draws"]
    lines = ['Broad distillation pilot (README "## Broad distillation pilot")',
             f"provenance: {r['provenance']['records']} records, commit {r['provenance']['commit']}",
             f"harness: {r['harness']['same']} of {r['harness']['episodes']} reproduced per session",
             f"first draws on generated layouts: {f['successes']}/{f['episodes']}, per task {f['per_task']}",
             "collection per task (layouts solved by the first draw, by a retry, by a constant noise, unsolved; the control's "
             "further layouts; episodes per arm, of which in both):"]
    lines += [f"  task {t}: {v['first']}, {v['retry']}, {v['constant']}, {v['unsolved']}; {v['ordinary']}; {v['matched']}, {v['in_both']}"
              for t, v in r["collection"].items()]
    lines.append("environment steps in the training episodes: " + "; ".join(
        f"{arm} {sum(v.values())} (" + ", ".join(f"{t}: {n}" for t, n in v.items()) + ")" for arm, v in r["train_steps"].items()))
    lines.append("successes on the 200 official states, 2 episodes each (exact 95%, episodes taken as independent):")
    for p, (k, n) in r["totals"].items():
        lo, hi = clopper_pearson(k, n)
        lines.append(f"  {p}: {k}/{n} ({100 * k / n:.1f}%, {100 * lo:.1f}-{100 * hi:.1f}%); per task "
                     + ", ".join(f"{t}: {v[p]}" for t, v in r["per_task"].items()))
    for title, x in (("test 1, S above the base", res["test1"]), ("test 2, S above O", res["test2"]),
                     ("reported, O above the base by test 1's rule", res["control_above_base"])):
        lo, hi = x["interval"]
        lines.append(f"{title}: {100 * x['gain']:+.1f} points (95% bootstrap over states {100 * lo:+.1f} to {100 * hi:+.1f}), sign-flip "
                     f"p {x['p']:.3g}, per training seed {', '.join(f'{a} v {b}' for a, b in x['per_seed'])}"
                     + (" -> passes" if x["passes"] else " -> not run as a test: test 1 fails" if x.get("run") is False else " -> does not pass"))
    b = r["base_failed_twice"]
    lines.append(f"on the {b['states']} states that the base failed twice (chosen by the base's own failures, so its 0 is by selection): "
                 + ", ".join(f"{p} {b[p]}" for p in ADAPTERS) + f" of {2 * b['states']}")
    lines.append("on S's hard training layouts, new noise: " + ", ".join(f"{p} {k}/{n}" for p, (k, n) in r["trained_layouts"].items()))
    if "guard" in res:
        g = res["guard"]
        lines.append(f"other six tasks: {g['totals']} of {g['states']}, change {100 * g['change']:+.1f} points")
    lines += [f"READING: {r['reading']}", f"TEN TASKS: {res['ten_tasks']}"]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--gate", choices=("harness", "first", "retry", "constant", "match", "main"))
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.gate is None:
        r = analyse(a.root)
        print(format_report(r))
        if a.out:
            Path(a.out).write_text(format_report(r) + "\n")
            Path(a.out + ".json").write_text(json.dumps(r, indent=1) + "\n")
        return 0
    if a.gate == "harness":                     # every session: a session on another stack stops before it adds episodes
        check_stack(a.root)
        h = s2.harness(a.root)
        print(f"harness: {h['same']} of {h['episodes']}: {'passes' if h['passes'] else 'FAILS'}")
        return 0 if h["passes"] else 1
    c = collection(a.root, a.gate if a.gate in STAGES else "ordinary")
    ok = first_gate(c)["passes"]
    if a.gate in STAGES:
        g = {"first": first_gate(c)} | next_work(c, a.gate)
    else:
        g = match(c)
        check_provenance(a.root, c, g)          # before training and before the guard, not only at the end
        ok = ok and g["passes"]
        if a.gate == "main":
            res = rule({p: load_eval(a.root, p) for p in POLICIES}, None)
            g = {"test1_passes": res["test1"]["passes"]}
    print(f"gate {a.gate}: {'passes' if ok else 'FAILS'} "
          + json.dumps(g["per_task"] if a.gate == "match" else first_gate(c) if a.gate == "first" else g))
    if a.out:
        Path(a.out).write_text(json.dumps(g, indent=1) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
