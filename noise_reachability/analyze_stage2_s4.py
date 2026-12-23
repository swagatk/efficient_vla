"""Stage 2 S4: do constant-*offset* successes distil into the weights as constant-*noise* successes do?

README.md "Stage 2 S4". Arm O trains on constant action-offset successes (steps 19 and 20: sampled noise plus a constant
offset; the recorded action is the executed one, offset included); arm N on constant-noise successes (``repeat``) on the
same 8 states. Both are replayed and recorded on the run's hardware; a replay that fails is not trained on; per state
both arms keep the same number of successful replays (``match``). One multi-task LoRA per arm and training seed
(O0-O2, N0-N2) is evaluated with sampled noise and no offset, with the base, on the 8 states x seeds 16-47.

    python3 -S noise_reachability/analyze_stage2_s4.py --root <run folder> --gate harness   # exit 1 stops the run
    python3 -S noise_reachability/analyze_stage2_s4.py --root <run folder> --gate replay --out gate_replay.json
    python3 -S noise_reachability/analyze_stage2_s4.py --root <run folder> --out s4_report.txt

Layout of a run folder:
  harness/session<k>/                        step 16's 12 committed 7/38 episodes, every session k
  replay/<O|N>/task_<t>/state<s>[_offset<c>]/ deep_noise_search.py with --record_dir <that folder>/record
  train_data/<O|N>/episodes/t<t>_<name>.npz   the matched recordings (copied by the notebook from gate_replay.json)
  runs/<O|N><i>/                             self_filtered_bc.py --stage train (adapter/, provenance.jsonl)
  eval/<policy>/task_<t>/part<j>/            self_filtered_bc.py --stage eval (per_episode_<base|lora>.csv)
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import random
import sys
from math import comb, sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_stage2_s2 as s2  # noqa: E402
import analyze_step16 as s16  # noqa: E402
from analyze_step5a import read_rows  # noqa: E402
from analyze_step7 import clopper_pearson  # noqa: E402
from analyze_step15 import ids_spec  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
WEEK6 = REPO_ROOT / "week6"
EPISODE_SEED_BASE = 1000
TASKS = (0, 4, 6, 7)
STATES = ((0, 6), (0, 8), (4, 11), (4, 26), (6, 8), (6, 12), (7, 33), (7, 47))   # step 18's resistant states
CHECKPOINT_REVISION = "a24f1f380461b665158d52acd140152c79e8b36d"
N_ACTION_STEPS = 10
MAX_STEPS = 520
# Where the successes were found. O: a constant offset (rho absent) at scale 1 or 2 on sampled noise; N: a constant noise.
O_SOURCES = ("noise_reachability_step19_kaggle/run", "noise_reachability_step20_kaggle/run")
N_SOURCES = ("noise_reachability_step7_kaggle/run", "noise_reachability_step8_kaggle/run",
             "noise_reachability_step9_kaggle/run", "noise_reachability_step10_kaggle/run",
             "noise_reachability_step16_kaggle/run", "noise_reachability_step18_kaggle/run")
O_SCALES = (1.0, 2.0)
ARMS = ("O", "N")
MATCH_SEED = 0
MIN_MATCHED = 40                                   # matched episodes per arm after replay, else not read
FRAME_STRIDE = 2
TRAIN_TASK, TRAIN_TASK_IDS = 0, "0,4,6,7"
TRAIN_SEEDS = (0, 1, 2)
TRAIN_SETTINGS = {"train_steps": 2000, "batch_size": 16, "learning_rate": 1e-4, "weight_decay": 0.0, "warmup_steps": 100,
                  "grad_clip": 1.0, "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.0, "lora_targets": "all",
                  "train_action_heads": 0, "bf16": 1, "selection": "success"}   # step 4's and step 10's
EVAL_SEEDS = tuple(range(16, 48))
EVAL_SEED_PARTS = ("16-23", "24-31", "32-39", "40-47")
POLICIES = ("base",) + tuple(f"{a}{i}" for a in ARMS for i in TRAIN_SEEDS)
MIN_SEEDS = 2                                      # of the 3 training seeds, for test 1
ALPHA = 0.05
DIRTY_KEYS = ("git_dirty_noise_reachability", "git_dirty_sfbc")


def ids_of(spec) -> set[int]:
    out = set()
    for part in str(spec).split(","):
        lo, hi = (part.split("-") + [part])[:2]
        out |= set(range(int(lo), int(hi) + 1))
    return out


def task_states(t: int) -> tuple[int, ...]:
    return tuple(s for tt, s in STATES if tt == t)


# ---- the design ---------------------------------------------------------------------------------------------------

def _settings(folder: Path) -> list[dict]:
    path = folder / "provenance.jsonl"
    return [json.loads(line)["settings"] for line in open(path)] if path.exists() else []


def arm_of(st: dict) -> tuple[str, float | None] | None:
    """('O', scale) or ('N', None) for a search run that may supply training episodes, else None."""
    if st.get("lora_dir") or st.get("jitter_seeds") or st.get("perturb_scale") is not None:
        return None
    if st.get("n_action_steps") != N_ACTION_STEPS or CHECKPOINT_REVISION not in str(st.get("policy_path")):
        return None
    scale, rho = st.get("action_offset_scale"), st.get("offset_rho")
    if st.get("family") == "sampled" and scale in O_SCALES and rho is None:
        return ("O", float(scale))
    if st.get("family") == "repeat" and scale is None and rho is None:
        return ("N", None)
    return None


def label_of(st: dict) -> str:
    """The result-file label deep_noise_search.py gives a run: family, then _offset<c> and _rho<r> if set."""
    out = st["family"]
    if st.get("action_offset_scale") is not None:
        out += f"_offset{st['action_offset_scale']:g}"
        if st.get("offset_rho") is not None:
            out += f"_rho{st['offset_rho']:g}"
    return out


def candidates(week6=WEEK6) -> dict[str, list[tuple]]:
    """{"O": [...], "N": [...]}: every success of each arm on STATES in O_SOURCES / N_SOURCES as
    (task, state, noise or offset id, offset scale or None, source folder), each (task, state, id, scale) once
    (the first source in the order above; a repeated episode is the same episode). A folder can hold several
    families under one provenance file (steps 7, 8), so each result file is matched, by its label, to the runs that
    wrote it; all of those must qualify."""
    out = {"O": {}, "N": {}}
    for arm, sources in (("O", O_SOURCES), ("N", N_SOURCES)):
        for src in sources:
            for f in sorted(glob.glob(str(Path(week6, src, "**", "per_episode_*_state*.csv")), recursive=True)):
                folder = Path(f).parent
                if "harness" in folder.parts:
                    continue
                label = Path(f).name[len("per_episode_"):].rsplit("_state", 1)[0]
                runs = [st for st in _settings(folder) if label_of(st) == label and not st.get("jitter_seeds")]
                kinds = {arm_of(st) for st in runs}
                if len(kinds) != 1 or None in kinds or next(iter(kinds))[0] != arm:
                    continue
                scale = next(iter(kinds))[1]
                ids = set().union(*(ids_of(st["noise_ids"]) for st in runs))
                for r in csv.DictReader(open(f)):
                    t, s = int(r["task_id"]), int(r["init_state"])
                    if (t, s) not in STATES or not int(r["success"]):
                        continue
                    k = int(r["seed"]) - EPISODE_SEED_BASE
                    if k not in ids:
                        raise ValueError(f"{f}: seed {r['seed']} is not 1000 + one of the run's ids")
                    out[arm].setdefault((t, s, k, scale), (t, s, k, scale, src))
    return {a: sorted(v.values()) for a, v in out.items()}


def match(replayed: dict[str, list[tuple]], seed: int = MATCH_SEED) -> dict[str, list[tuple]]:
    """Per state, the same number of episodes in each arm: n = min(O, N) successful replays there, drawn from each
    arm's list by a shuffle seeded with (state, arm, seed), so no source is preferred."""
    out = {"O": [], "N": []}
    for t, s in STATES:
        per = {a: sorted(e for e in replayed[a] if e[:2] == (t, s)) for a in ARMS}
        n = min(len(per["O"]), len(per["N"]))
        for a in ARMS:
            eps = list(per[a])
            random.Random(f"{t}/{s}/{a}/{seed}").shuffle(eps)
            out[a] += sorted(eps[:n])
    return out


def base_rate(week6=WEEK6) -> tuple[int, int]:
    """(successes, episodes) of the base with ordinary sampled noise (no offset, no adapter, n_action_steps 10,
    the benchmark scene) on STATES in the committed runs: the reference for the power estimate."""
    x = n = 0
    for f in sorted(glob.glob(str(Path(week6, "**", "per_episode_sampled_state*.csv")), recursive=True)):
        folder = Path(f).parent
        if "harness" in folder.parts or "smoke" in folder.parts:
            continue
        if "smolvla_census" in folder.parts:          # run after S4's estimate was fixed (2026-12-22): not part of it
            continue
        runs = [st for st in _settings(folder) if label_of(st) == "sampled"]
        if not runs or any(st.get("n_action_steps") != N_ACTION_STEPS or st.get("lora_dir")
                           or st.get("perturb_scale") is not None
                           or CHECKPOINT_REVISION not in str(st.get("policy_path")) for st in runs):
            continue
        for r in csv.DictReader(open(f)):
            if (int(r["task_id"]), int(r["init_state"])) in STATES:
                x += int(r["success"])
                n += 1
    return x, n


# ---- the replays ----------------------------------------------------------------------------------------------------

def replay_label(arm: str, scale: float | None) -> str:
    return "repeat" if arm == "N" else f"sampled_offset{scale:g}"


def replay_dir(root, arm: str, t: int, s: int, scale: float | None) -> Path:
    return Path(root, "replay", arm, f"task_{t}", f"state{s}" + ("" if arm == "N" else f"_offset{scale:g}"))


def record_file(root, arm: str, t: int, s: int, k: int, scale: float | None) -> Path:
    """deep_noise_search.record_name of a replayed success."""
    seed = EPISODE_SEED_BASE + k
    return replay_dir(root, arm, t, s, scale) / "record" / "episodes" / \
        f"{replay_label(arm, scale)}_n{k}_init{s:02d}_seed{seed}.npz"


def replay_jobs(cands=None) -> list[dict]:
    """One deep_noise_search.py call per (arm, task, state, scale): its ids, sorted."""
    cands = candidates() if cands is None else cands
    groups = {}
    for arm in ARMS:
        for t, s, k, scale, _ in cands[arm]:
            groups.setdefault((arm, t, s, scale), []).append(k)
    return [{"arm": arm, "task": t, "state": s, "scale": scale, "ids": ids_spec(sorted(ks))}
            for (arm, t, s, scale), ks in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2], x[0][3] or 0))]


def replay_results(root, cands=None, need_records: bool = True) -> dict[str, list[tuple]]:
    """{arm: candidates whose replay succeeded}; refuses a missing or unplanned replay and, with ``need_records`` (the
    notebook's gate, where the recordings exist), a success without its recording."""
    cands = candidates() if cands is None else cands
    out = {a: [] for a in ARMS}
    for job in replay_jobs(cands):
        arm, t, s, scale = job["arm"], job["task"], job["state"], job["scale"]
        d = replay_dir(root, arm, t, s, scale)
        path = d / f"per_episode_{replay_label(arm, scale)}_state{s}.csv"
        rows = read_rows(path) if path.exists() else {}
        want = {EPISODE_SEED_BASE + k for k in ids_of(job["ids"])}
        if set(rows) != want:
            raise ValueError(f"replay {arm} {t}/{s} {scale}: {len(set(rows) & want)} of {len(want)} episodes and "
                             f"{len(set(rows) - want)} others; finish the run")
        for e in cands[arm]:
            if (e[0], e[1], e[3]) == (t, s, scale) and rows[EPISODE_SEED_BASE + e[2]]:
                if need_records and not record_file(root, arm, t, s, e[2], scale).exists():
                    raise ValueError(f"replay {arm} {t}/{s} id {e[2]} succeeded but has no recording")
                out[arm].append(e)
    return out


def train_name(e: tuple, arm: str) -> str:
    """File name of a matched recording in train_data/<arm>/episodes (task prefix: states repeat across tasks)."""
    t, s, k, scale, _ = e
    return f"t{t}_{replay_label(arm, scale)}_n{k}_init{s:02d}_seed{EPISODE_SEED_BASE + k}.npz"


def gate_replay(root, cands=None, need_records: bool = True) -> dict:
    cands = candidates() if cands is None else cands
    rep = replay_results(root, cands, need_records)
    m = match(rep)
    per = {f"{t}/{s}": {"candidates": {a: sum(e[:2] == (t, s) for e in cands[a]) for a in ARMS},
                        "replayed": {a: sum(e[:2] == (t, s) for e in rep[a]) for a in ARMS},
                        "matched": sum(e[:2] == (t, s) for e in m["O"])} for t, s in STATES}
    train = {a: [{"src": str(record_file(".", a, e[0], e[1], e[2], e[3])), "name": train_name(e, a)} for e in m[a]]
             for a in ARMS}
    return {"per_state": per, "replayed": {a: len(rep[a]) for a in ARMS}, "candidates": {a: len(cands[a]) for a in ARMS},
            "matched": len(m["O"]), "passes": len(m["O"]) >= MIN_MATCHED, "train": train}


# ---- provenance -----------------------------------------------------------------------------------------------------

def _require(cond: bool, f, what: str) -> None:
    if not cond:
        raise ValueError(f"provenance: {what} in {f}")


def check_settings(root, f: Path, r: dict, cands=None, gate=None) -> None:
    """The protocol's settings for the kind of record its folder holds; refuses a record in an unknown folder."""
    st = r["settings"]
    rel = f.parent.relative_to(Path(root)).parts
    if len(rel) == 2 and rel[0] == "harness" and rel[1].removeprefix("session").isdigit():
        _require(st.get("family") == "repeat" and st.get("action_offset_scale") is None
                 and st.get("record_dir") is None and st.get("lora_dir") is None
                 and st["task_id"] == s16.HARNESS_TASK and st["init_state"] == s16.HARNESS_STATE
                 and st["noise_ids"] == ids_spec(s16.HARNESS_IDS), f, "harness settings")
        return
    if len(rel) == 4 and rel[0] == "replay" and rel[1] in ARMS and rel[2].startswith("task_"):
        arm, t = rel[1], int(rel[2].removeprefix("task_"))
        jobs = [j for j in replay_jobs(cands) if j["arm"] == arm and j["task"] == t
                and replay_dir(root, arm, t, j["state"], j["scale"]) == f.parent]
        _require(len(jobs) == 1, f, "a replay folder that is not planned")
        j = jobs[0]
        _require(st["task_id"] == t and st["init_state"] == j["state"] and st["noise_ids"] == j["ids"], f,
                 "replay ids")
        _require(st["family"] == ("repeat" if arm == "N" else "sampled") and st.get("action_offset_scale") == j["scale"]
                 and st.get("offset_rho") is None and not st.get("jitter_seeds") and st.get("lora_dir") is None
                 and st.get("perturb_scale") is None, f, "replay family")
        _require(str(st.get("record_dir")).endswith(str(Path(*rel)) + "/record"), f, f"record_dir {st.get('record_dir')}")
        _require(st.get("frame_stride") == FRAME_STRIDE and st.get("record_successes_only") == 1, f,
                 "frame_stride or record_successes_only")
        _require(r.get("git_dirty_sfbc") is False, f, "no clean record of self_filtered_bc (the recorder)")
        if arm == "O":
            import action_offset
            _require(r.get("action_offset_std") == [float(x) for x in action_offset.ACTION_STD], f, "offset std")
        return
    if len(rel) == 2 and rel[0] == "runs" and rel[1][:1] in ARMS and rel[1][1:].isdigit():
        arm, seed = rel[1][0], int(rel[1][1:])
        _require(seed in TRAIN_SEEDS and st.get("stage") == "train" and st.get("seed") == seed, f, "training seed")
        _require(str(st.get("data_dir")).endswith(f"train_data/{arm}"), f, f"data {st.get('data_dir')}")
        _require(st.get("task_id") == TRAIN_TASK and st.get("task_ids") == TRAIN_TASK_IDS and st.get("val_init_states") == ""
                 and not st.get("val_demo_every"), f, "tasks or validation")
        _require(all(st.get(k) == v for k, v in TRAIN_SETTINGS.items()), f, "training settings")
        if gate is not None:
            want = sorted(x["name"] for x in gate["train"][arm])
            _require(sorted(st.get("train_episodes") or []) == want, f, "training episodes are not the matched list")
        return
    if len(rel) == 4 and rel[0] == "eval" and rel[1] in POLICIES and rel[2].startswith("task_"):
        policy, t, j = rel[1], int(rel[2].removeprefix("task_")), int(rel[3].removeprefix("part"))
        _require(t in TASKS and st["task_id"] == t and st.get("stage") == "eval"
                 and st["eval_init_states"] == ids_spec(task_states(t))
                 and st["eval_seeds"] == EVAL_SEED_PARTS[j], f, "evaluation episodes")
        if policy == "base":
            _require(st["eval_policies"] == "base" and st.get("policy") == "base", f, "not the base")
        else:
            _require(st["eval_policies"] == "lora" and st.get("policy") == "lora"
                     and str(st["lora_dir"]).endswith(f"runs/{policy}/adapter"), f, f"adapter {st.get('lora_dir')}")
        return
    raise ValueError(f"provenance: a record in an unexpected folder {f}")


def check_complete(root, cands=None) -> None:
    """Every harness session, replay, adapter and evaluation part of a finished run has a provenance record: a run
    without one would skip every settings check."""
    folders = sorted(Path(root, "harness").glob("session*"))
    folders += [replay_dir(root, j["arm"], j["task"], j["state"], j["scale"]) for j in replay_jobs(cands)]
    folders += [Path(root, "runs", p) for p in POLICIES if p != "base"]
    folders += [eval_dir(root, p, t, j) for p in POLICIES for t in TASKS for j in range(len(EVAL_SEED_PARTS))]
    for d in folders:
        f = d / "provenance.jsonl"
        if not f.exists() or not f.read_text().strip():
            raise ValueError(f"provenance: no record in {d}")


def check_provenance(root, cands=None, gate=None) -> dict:
    """One commit, clean trees, T4s, n_action_steps 10, 520 steps, one checkpoint and one package set in every record;
    each record has the protocol's settings for its folder."""
    records = []
    for f in sorted(Path(root).rglob("provenance.jsonl")):
        for line in open(f):
            r = json.loads(line)
            check_settings(root, f, r, cands, gate)
            records.append(r)
    if not records:
        raise ValueError("provenance: no records")
    for r in records:
        st = r["settings"]
        flags = [r[k] for k in DIRTY_KEYS if k in r]
        if r.get("git_dirty") is not False or not flags or any(v is not False for v in flags):
            raise ValueError("provenance: a run on a dirty tree")
        if st["n_action_steps"] != N_ACTION_STEPS or st["max_steps"] != MAX_STEPS:
            raise ValueError(f"provenance: n_action_steps or max_steps {st['n_action_steps']}, {st['max_steps']}")
        if not r.get("gpus") or not all("T4" in g for g in r["gpus"]):
            raise ValueError(f"provenance: GPUs {r.get('gpus')}")
    commits = {r.get("git_commit") for r in records}
    if len(commits) != 1 or None in commits:
        raise ValueError(f"provenance: commits {commits}")
    if len({json.dumps(r.get("packages"), sort_keys=True) for r in records}) != 1:
        raise ValueError("provenance: packages changed between records")
    paths = {r["settings"]["policy_path"] for r in records}
    if len(paths) != 1 or CHECKPOINT_REVISION not in next(iter(paths)):
        raise ValueError(f"provenance: policy paths {paths}")
    return {"records": len(records), "commit": commits.pop()}


# ---- the evaluation and the rule --------------------------------------------------------------------------------------

def eval_dir(root, policy: str, t: int, j: int) -> Path:
    return Path(root, "eval", policy, f"task_{t}", f"part{j}")


def load_eval(root, policy: str) -> dict[tuple[int, int, int], int]:
    """{(task, seed, state): success} of one policy over its parts; refuses gaps, repeats and foreign rows."""
    name = "base" if policy == "base" else "lora"
    out = {}
    for t in TASKS:
        for j in range(len(EVAL_SEED_PARTS)):
            path = eval_dir(root, policy, t, j) / f"per_episode_{name}.csv"
            if not path.exists():
                continue
            for r in csv.DictReader(open(path)):
                key = (int(r["task_id"]), int(r["seed"]), int(r["init_state"]))
                if key[0] != t or key[1] not in ids_of(EVAL_SEED_PARTS[j]) or key[2] not in task_states(t):
                    raise ValueError(f"{path}: an episode {key} that is not this part's")
                if key in out:
                    raise ValueError(f"{path}: episode {key} twice")
                out[key] = int(r["success"])
    want = set(eval_keys())
    if set(out) != want:
        raise ValueError(f"{policy}: {len(set(out) & want)} of {len(want)} episodes; finish the run")
    return out


def eval_keys() -> list[tuple[int, int, int]]:
    return [(t, seed, s) for t, s in STATES for seed in EVAL_SEEDS]


def mcnemar_greater(first_only: int, second_only: int) -> float:
    """One-sided exact McNemar: P(X >= first_only), X ~ Bin(first_only + second_only, 1/2)."""
    n = first_only + second_only
    return sum(comb(n, j) for j in range(first_only, n + 1)) / 2 ** n


def mcnemar_two_sided(a: int, b: int) -> float:
    return min(1.0, 2 * min(mcnemar_greater(a, b), mcnemar_greater(b, a)))


def paired(first: dict, second: dict, keys) -> dict:
    keys = list(keys)
    a = sum(1 for k in keys if first[k] and not second[k])
    b = sum(1 for k in keys if second[k] and not first[k])
    return {"n": len(keys), "first": sum(first[k] for k in keys), "second": sum(second[k] for k in keys),
            "first_only": a, "second_only": b}


def paired_diff_interval(a: int, b: int, n: int) -> tuple[float, float]:
    """Approximate 95% interval of a paired difference of proportions (b and c the discordant counts; Wald)."""
    d = (a - b) / n
    se = sqrt(max(a + b - (a - b) ** 2 / n, 0.0)) / n
    return d - 1.96 * se, d + 1.96 * se


def rule(evals: dict, matched: int) -> dict:
    if matched < MIN_MATCHED:
        return {"read": False, "reading": f"not read: {matched} matched episodes per arm, fewer than {MIN_MATCHED}"}
    keys = eval_keys()
    t1 = {}
    for i in TRAIN_SEEDS:
        c = paired(evals[f"O{i}"], evals["base"], keys)
        c["p"] = mcnemar_greater(c["first_only"], c["second_only"])
        c["passes"] = c["p"] < ALPHA
        t1[str(i)] = c
    t1_pass = sum(v["passes"] for v in t1.values()) >= MIN_SEEDS
    res = {"read": True, "test1": {"per_seed": t1, "passes": t1_pass}}
    control = {}                                   # N, the positive control: does this recipe distil at all?
    for i in TRAIN_SEEDS:
        c = paired(evals[f"N{i}"], evals["base"], keys)
        c["p"] = mcnemar_greater(c["first_only"], c["second_only"])
        c["passes"] = c["p"] < ALPHA
        control[str(i)] = c
    n_pass = sum(v["passes"] for v in control.values()) >= MIN_SEEDS
    res["control"] = {"per_seed": control, "passes": n_pass}
    a = b = n = o = nn = 0
    per_pair = {}
    for i in TRAIN_SEEDS:
        c = paired(evals[f"O{i}"], evals[f"N{i}"], keys)
        per_pair[str(i)] = c | {"p": mcnemar_two_sided(c["first_only"], c["second_only"])}
        a, b, n, o, nn = a + c["first_only"], b + c["second_only"], n + c["n"], o + c["first"], nn + c["second"]
    t2 = {"n": n, "O": o, "N": nn, "O_only": a, "N_only": b, "p": mcnemar_two_sided(a, b),
          "diff_interval": paired_diff_interval(a, b, n)}
    d = [c["first"] - c["second"] for c in per_pair.values()]
    t2["same_direction"] = all(x > 0 for x in d) or all(x < 0 for x in d)      # a tied seed pair does not agree
    t2["passes"] = t1_pass and t2["p"] < ALPHA and t2["same_direction"]
    res["test2"] = t2 | {"run": t1_pass, "per_seed": per_pair}
    if not t1_pass and not n_pass:
        res["reading"] = ("neither arm shown to distil: the recipe did not work on its positive control (N), so nothing "
                          "is said about offsets")
    elif not t1_pass:
        res["reading"] = "not shown that offset successes distil, while noise successes do"
    elif not t2["passes"]:
        res["reading"] = "offset successes distil; not shown to differ from noise successes"
    else:
        res["reading"] = ("offset successes distil better than noise successes" if a > b
                          else "offset successes distil, worse than noise successes") + ", for these six adapters"
    return res


def analyse(root, cands=None) -> dict:
    cands = candidates() if cands is None else cands
    g = gate_replay(root, cands, need_records=False)       # results zips leave the recordings out
    stored = Path(root, "gate_replay.json")
    if not stored.exists() or json.loads(stored.read_text()) != json.loads(json.dumps(g)):
        raise ValueError("gate_replay.json is missing or differs from the replays: the training lists are not these")
    check_complete(root, cands)
    prov = check_provenance(root, cands, g)
    h = s2.harness(root)
    if not h["passes"]:
        raise ValueError(f"harness: {h['same']} of {h['episodes']}; the run is not read")
    evals = {p: load_eval(root, p) for p in POLICIES}
    res = rule(evals, g["matched"])
    per_state = {f"{t}/{s}": {p: sum(evals[p][(t, seed, s)] for seed in EVAL_SEEDS) for p in POLICIES}
                 for t, s in STATES}
    totals = {p: [sum(evals[p].values()), len(evals[p])] for p in POLICIES}
    return {"provenance": prov, "harness": h, "replay": {k: g[k] for k in ("candidates", "replayed", "matched")},
            "per_state_replay": g["per_state"], "totals": totals, "per_state": per_state,
            "rule": res, "reading": res["reading"]}


def format_report(r: dict) -> str:
    lines = ['Stage 2 S4: do constant-offset successes distil as constant-noise successes do? (README "## Stage 2 S4")',
             f"provenance: {r['provenance']['records']} records, commit {r['provenance']['commit']}",
             f"harness: {r['harness']['same']} of {r['harness']['episodes']} reproduced per session",
             f"replay: candidates {r['replay']['candidates']}, replayed successfully {r['replay']['replayed']}, "
             f"matched per arm {r['replay']['matched']} (gate >= {MIN_MATCHED})",
             "per state (task/state): candidates, replayed, matched:"]
    for k, v in r["per_state_replay"].items():
        lines.append(f"  {k}: {v['candidates']}, {v['replayed']}, {v['matched']}")
    lines.append(f"successes per policy over {len(EVAL_SEEDS)} seeds x {len(STATES)} states (exact 95% intervals):")
    for p, (x, n) in r["totals"].items():
        lo, hi = clopper_pearson(x, n)
        lines.append(f"  {p}: {x}/{n} ({100 * x / n:.1f}%, {100 * lo:.1f}-{100 * hi:.1f}%)")
    lines.append("per state: " + "; ".join(f"{k} " + " ".join(f"{p} {v}" for p, v in d.items())
                                           for k, d in r["per_state"].items()))
    res = r["rule"]
    if res.get("read"):
        lines.append("positive control (N_i above base, as test 1): " + "; ".join(
            f"N{i} {c['first']} vs {c['second']} p {c['p']:.3g}" for i, c in res["control"]["per_seed"].items())
            + f" -> {'passes' if res['control']['passes'] else 'fails'}")
        lines.append("test 1 (O_i above base, one-sided McNemar, 2 of 3 seeds): " + "; ".join(
            f"O{i} {c['first']} vs {c['second']} p {c['p']:.3g}" for i, c in res["test1"]["per_seed"].items())
            + f" -> {'passes' if res['test1']['passes'] else 'fails'}")
        t2 = res["test2"]
        lo, hi = t2["diff_interval"]
        lines.append(f"test 2 (O against N, pooled, two-sided McNemar, and all 3 seed pairs agree){'' if t2['run'] else ' [not run: test 1 failed]'}: "
                     f"O {t2['O']}/{t2['n']}, N {t2['N']}/{t2['n']}, discordant {t2['O_only']}/{t2['N_only']}, "
                     f"p {t2['p']:.3g}; O - N {100 * lo:.1f} to {100 * hi:.1f} points (approximate 95%); "
                     f"all 3 seed pairs in one direction: {'yes' if t2['same_direction'] else 'no'}"
                     f" -> {'passes' if t2['passes'] else 'does not pass'}")
        lines.append("  p and interval treat the 768 pairs as independent: the 256 episodes recur for each seed and "
                     "adapters vary, so both are too narrow (README S4, Power)")
        lines.append("  O_i against N_i (reported): " + "; ".join(
            f"seed {i} {c['first']} vs {c['second']} p {c['p']:.3g}" for i, c in t2["per_seed"].items()))
    lines.append(f"READING: {r['reading']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None)
    ap.add_argument("--gate", choices=("harness", "replay"), default=None)
    ap.add_argument("--replay_jobs", action="store_true", help="print the replay jobs as JSON and exit")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.replay_jobs:
        print(json.dumps(replay_jobs()))
        return 0
    if a.root is None:
        ap.error("--root is required")
    cands = candidates()
    if a.gate == "harness":
        check_provenance(a.root, cands)
        h = s2.harness(a.root)
        print(f"harness: {h['same']} of {h['episodes']}: {'passes' if h['passes'] else 'FAILS'}")
        return 0 if h["passes"] else 1
    if a.gate == "replay":
        check_provenance(a.root, cands)
        g = gate_replay(a.root, cands)
        print(f"replay: matched {g['matched']} per arm (replayed {g['replayed']} of {g['candidates']}): "
              f"{'passes' if g['passes'] else 'FAILS'} (>= {MIN_MATCHED})")
        if a.out:
            Path(a.out).write_text(json.dumps(g, indent=1) + "\n")
        return 0 if g["passes"] else 1
    r = analyse(a.root, cands)
    text = format_report(r)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")
        Path(a.out + ".json").write_text(json.dumps(r, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
