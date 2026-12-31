"""Tables of the full (four-VLA) paper, generated from committed result files; no number is typed by hand.

T1_policies: checkpoint, control mode, P1 success, noise sensitivity and persistent share of the four VLAs.
T2_census: how many of each VLA's failed initial states survive 8 and 32 sampled draws. T2b: the same per task.
T3_smolvla_tests: SmolVLA, constant against sampled noise on states that sampling did not solve (steps 5a, 7, 8, 9/11,
stage 2 S2).
T3b_what_varies: the same eight states under other noise processes and arm offsets (steps 18-20).
T4_constant_noise: on states at 0 of 32, a fresh constant noise per episode (`repeat`) against sampling (`sampled`).
T5_push: SmolVLA, does a constant noise's push on the hand predict its success (per task).
T6_distilled: SmolVLA after training on constant-noise successes (step 10). T6b_teachers: on constant-noise against
constant-offset successes (stage 2, S4). T6c_unseen: the adapters of steps 10 and 12 on states they never trained on (step 13).
T6d_perturbed: do constant-noise successes survive a perturbed scene (stage 2, S3; its test failed).
residual_sac() counts the three residual-RL runs that the text only summarises; they have no table.
P1, the census, T3, T3b, T4 and T6 to T6d are recounted from the raw per-episode files and must agree with the committed reports; the
sensitivity, the persistent share and T5's fits are read from their reports (T5's successes are recounted from the map). Standard library only. main_v7's tables stay in
paper_tables.py.

    python -S noise_reachability/full_paper_tables.py --out_dir noise_reachability/full_paper_tables
"""
import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_stage2_s3  # noqa: E402
from analyze_pi0_main import rule  # noqa: E402
from paper_tables import STEP10_ROWS, rate, table, to_tex, train_counts  # noqa: E402
from stratified_tests import exact_stratified_greater, fisher_greater  # noqa: E402

W6 = "week6"
SENSITIVITY = f"{W6}/pi0_second_vla/noise_sensitivity_run1/pi0_sensitivity_report.txt.json"
PERSISTENCE = f"{W6}/noise_persistence/persistence_report_with_pi0.txt.json"
CENSUS = f"{W6}/smolvla_census/run1/smolvla_census_report.txt.json"
PI0_REST = f"{W6}/pi0_second_vla/rest_run1/pi0_rest_report.txt.json"
XVLA_CENSUS = f"{W6}/xvla_census/run1/xvla_census_report.txt.json"
XVLA_P3 = f"{W6}/xvla_p3/run1"
XVLA_TEST = f"{XVLA_P3}/xvla_p3_report.txt.json"
# T4: policy, P3 folder, report with the same test. pi0.5 had no state at 0 of 32, so no such run exists.
TESTS = (("smolvla", f"{W6}/smolvla_census/run1/p3", CENSUS), ("pi0", f"{W6}/pi0_second_vla/rest_run1/p3", PI0_REST),
         ("xvla", f"{XVLA_P3}/p3", XVLA_TEST))
# states screened for the test only, apart from the census: policy -> P1 folder, P2 folders, init states, report
EXTRA = {"xvla": (f"{XVLA_P3}/p1", (f"{XVLA_P3}/p2",), range(30, 50), XVLA_TEST)}
EPISODES = 40                  # per state and family in T4
# SmolVLA's T4 states that no earlier step had searched with constant noise (README, the census result; post hoc)
UNSEARCHED = ("1/16", "5/20", "8/2")
XVLA_RUN = f"{W6}/xvla_third_vla/noise_sensitivity_run1"
SENSITIVITY_1 = f"{XVLA_RUN}/noise_sensitivity_report.txt.json"        # the other three policies' observations
S = f"{W6}/noise_reachability_step"
STEP = {"5a": f"{S}5a_colab/run/step5a_report.txt.json",
        **{n: f"{S}{n}_kaggle/run/step{n}_report.txt.json" for n in ("7", "8", "11", "18", "19", "20")}}
PUSH = f"{W6}/shift_success/run1/shift_success_report.txt.json"
PUSH_MAP = f"{S}16_kaggle/run/step16_table_parts5.csv"          # 50 constant noises x 30 states x 4 tasks, one episode each
PUSH_STATES = (3, 9, 15, 21, 28)                                  # gave the push; left out of all outcomes
# Distillation: run -> (folder, report, evaluation files with the policy's name as {p}, policies, base included)
DISTILLED = {
    "10": (f"{S}10_kaggle/run", "step10_report.txt.json", "task_*/eval/{p}/part*/per_episode_*.csv", ("N", "A"), True),
    "12": (f"{S}12_kaggle/run", "step12_report.txt.json", "task_*/eval/{p}/part*/per_episode_*.csv", ("N", "R"), False),
    "13": (f"{S}13_colab/run", "step13_report.txt.json", "eval/{p}/task_*/part*/per_episode_*.csv", ("N", "R"), True),
    "S4": (f"{W6}/noise_reachability_stage2_s4_kaggle/run", "s4_report.txt.json", "eval/{p}/task_*/part*/per_episode_*.csv",
           ("O", "N"), True)}
TRAIN_SEEDS = range(3)
HELD_OUT = f"{W6}/noise_reachability_stage2_s2_kaggle/run"       # S2: the file label of each arm on the states it selected
HELD_OUT_ARMS = {"sampled": "sampled", "repeat": "repeat", "ticket": "repeat", "offset": "sampled_offset1"}
PERTURBED = f"{W6}/noise_reachability_stage2_s3_kaggle/run"
# base-policy episodes on the first test's states before that test: the 16 draws that selected them, then 16 more
SELECTED_BY = (f"{S}0_kaggle/nas10_all_tasks/per_episode.csv", f"{S}1_kaggle/nas10_step1/per_episode.csv")
CHECKED_BY = f"{S}6_kaggle/run/eval/per_episode_base.csv"
SAC = {i: f"{W6}/sac_residual_task6_nas10_run{i}" for i in (1, 2, 3)}
REPORTS = (SENSITIVITY, PERSISTENCE, CENSUS, PI0_REST, SENSITIVITY_1, *STEP.values(), PUSH, f"{HELD_OUT}/s2_report.txt.json",
           f"{PERTURBED}/s3_report.txt.json",
           *(f"{folder}/{report}" for folder, report, *_ in DISTILLED.values()), XVLA_CENSUS, XVLA_TEST)
# T3's arms: (step, family) -> the per-episode files of the test itself (no screen, control, harness or jitter episodes)
ARMS = {
    **{("5a", f): f"{S}5a_colab/run/per_episode_{f}_state[25678].csv" for f in ("sampled", "full", "repeat")},
    **{("7", f): (f"{S}7_kaggle/run/task_4/per_episode_{f}_state2.csv", f"{S}7_kaggle/run/task_6/per_episode_{f}_state8.csv",
                  f"{S}7_kaggle/run/task_8/per_episode_{f}_state4.csv") for f in ("sampled", "full", "repeat")},
    **{("8", f): f"{S}8_kaggle/run/task_*/test/per_episode_{f}_state*.csv" for f in ("sampled", "repeat")},
    ("11", "sampled"): f"{S}11_kaggle/run/task_*/test/sampled/per_episode_sampled_state*.csv",
    ("11", "repeat"): f"{S}9_kaggle/run/task_*/test/random/per_episode_repeat_state*.csv",      # run first, in step 9
}
# T3b's conditions: step -> labels; every condition ran on the same eight states
CONDITIONS = {"18": ("repeat", "ar_repeat_rho0.9", "scaled_sigma0.5", "ar_repeat_rho0.5", "ar_repeat_rho0", "scaled_sigma1"),
              "19": ("sampled_offset1", "sampled_offset2"),
              "20": ("sampled_offset1", "sampled_offset1_rho0.5", "sampled_offset1_rho0")}
# key, name, sensitivity provenance, P1 folder, P2 folders (several runs may share the screen)
POLICIES = (
    ("smolvla", "SmolVLA", f"{XVLA_RUN}/smolvla", f"{W6}/smolvla_census/run1/p1", (f"{W6}/smolvla_census/run1/p2",)),
    ("pi0", "pi0", f"{W6}/pi0_second_vla/noise_sensitivity_run1/pi0", f"{W6}/pi0_second_vla/main_run1/p1",
     (f"{W6}/pi0_second_vla/main_run1/p2", f"{W6}/pi0_second_vla/rest_run1/p2")),
    ("pi05", "pi0.5", f"{XVLA_RUN}/pi05", f"{W6}/pi05_second_vla/p1_run1/p1", (f"{W6}/pi05_second_vla/main_run1/p2",)),
    ("xvla", "X-VLA", f"{XVLA_RUN}/xvla", f"{W6}/xvla_census/run1/p1", (f"{W6}/xvla_census/run1/p2",)),
)
TASKS, STATES = range(10), range(30)
FIRST, SECOND = 8, 24          # sampled draws in the first and second screen
NOT_RUN = "not run"


def episodes(root, folder, pattern) -> list[dict]:
    files = sorted((Path(root) / folder).glob(pattern))
    if not files:
        raise ValueError(f"no per-episode files: {folder}/{pattern}")
    return [r for f in files for r in csv.DictReader(f.read_text().splitlines())]


def success(row) -> bool:
    if row["success"] not in ("0", "1"):
        raise ValueError(f"success is not 0 or 1: {row}")
    return row["success"] == "1"


def load_p1(root, folder, states=STATES) -> dict[tuple[int, int], tuple[int, bool]]:
    """(task, state) -> (seed, success); one episode for each pair, 300 in the census."""
    out = {}
    for r in episodes(root, folder, "task_*/per_episode_base.csv"):
        key = (int(r["task_id"]), int(r["init_state"]))
        if key in out:
            raise ValueError(f"P1 {folder}: {key} twice")
        out[key] = (int(r["seed"]), success(r))
    if set(out) != {(t, s) for t in TASKS for s in states}:
        raise ValueError(f"P1 {folder}: not the {len(TASKS) * len(states)} (task, state) pairs")
    return out


def load_screen(root, folders, name, draws) -> dict[tuple[int, int], dict[int, bool]]:
    """(task, state) -> {seed: success} of one screen, over all runs that share it."""
    out = {}
    for folder in folders:
        here = {}
        for r in episodes(root, folder, f"task_*/{name}/state*/per_episode_sampled_state*.csv"):
            seeds = here.setdefault((int(r["task_id"]), int(r["init_state"])), {})
            if int(r["seed"]) in seeds:
                raise ValueError(f"{folder} {name}: an episode twice, {r}")
            seeds[int(r["seed"])] = success(r)
        if set(here) & set(out):
            raise ValueError(f"{name}: states screened in two runs")
        out.update(here)
    wrong = [k for k, v in out.items() if len(v) != draws]
    if wrong:
        raise ValueError(f"{name}: not {draws} draws on {wrong}")
    return out


def census(root, p1_folder, p2_folders, states=STATES) -> dict:
    """Per task: failed states, those at 0 of 8, those at 0 of 32. Refuses a screen that does not follow the rule."""
    p1 = load_p1(root, p1_folder, states)
    first = load_screen(root, p2_folders, "screen1", FIRST)
    second = load_screen(root, p2_folders, "screen2", SECOND)
    failed = {k for k, (_, ok) in p1.items() if not ok}
    if set(first) != failed:
        raise ValueError(f"{p1_folder}: the first screen is not on exactly the failed states")
    zero8 = {k for k, v in first.items() if not any(v.values())}
    if set(second) != zero8:
        raise ValueError(f"{p1_folder}: the second screen is not on exactly the states at 0 of {FIRST}")
    if any(set(first[k]) & set(second[k]) or p1[k][0] in {*first[k], *second[k]} for k in zero8):
        raise ValueError(f"{p1_folder}: a seed was used twice on a state")
    zero32 = {k for k in zero8 if not any(second[k].values())}
    draws = {k: {p1[k][0], *first[k], *second[k]} for k in zero8}
    return {"zero32": zero32, "draws": draws, "pairs": {(*k, seed) for k, (seed, _) in p1.items()}, "successes": len(p1) - len(failed),
            "episodes": len(p1),
            **{name: [sum(k[0] == t for k in keys) for t in TASKS]
               for name, keys in (("failed", failed), ("at_0_of_8", zero8), ("at_0_of_32", zero32))}}


def constant_noise_test(root, folder, report, zero32, draws) -> dict:
    """{"t/s": {family: (successes, episodes)}} in the report's order, recounted, with the pre-registered test."""
    per, seeds = {}, {}
    for family in ("repeat", "sampled"):
        for r in episodes(root, folder, f"task_*/{family}/state*_block*/per_episode_{family}_state*.csv"):
            key = (int(r["task_id"]), int(r["init_state"]))
            here = seeds.setdefault(key, {}).setdefault(family, {})
            if int(r["seed"]) in here:
                raise ValueError(f"{folder} {family}: an episode twice, {r}")
            here[int(r["seed"])] = success(r)
    if not set(seeds) <= zero32:
        raise ValueError(f"{folder}: a tested state is not at 0 of {FIRST + SECOND}")
    for key, arms in seeds.items():
        if set(arms) != {"repeat", "sampled"} or any(len(v) != EPISODES for v in arms.values()):
            raise ValueError(f"{folder}: not {EPISODES} episodes of both families on {key}")
        if set(arms["repeat"]) != set(arms["sampled"]) or set(arms["sampled"]) & draws[key]:
            raise ValueError(f"{folder}: the families' seeds on {key} differ, or a selection seed was used again")
        per["{}/{}".format(*key)] = {f: (sum(v.values()), len(v)) for f, v in arms.items()}
    reported = json.loads((Path(root) / report).read_text())
    if per != {k: {f: tuple(v) for f, v in a.items()} for k, a in reported["per_state"].items()}:
        raise ValueError(f"{folder}: recounted {per}, reported {reported['per_state']}")
    per = {k: per[k] for k in reported["per_state"]}
    test = rule(per)
    if abs(test["p"] - reported["rule"]["p"]) > 1e-12:
        raise ValueError(f"{folder}: p {test['p']}, reported {reported['rule']['p']}")
    return {"per_state": per, "p": test["p"], "pooled": test["pooled"]}


def step_episodes(root, patterns) -> dict[tuple[int, int], dict[int, bool]]:
    """(task, state) -> {seed: success}, from one arm's per-episode files."""
    out = {}
    for pattern in (patterns,) if isinstance(patterns, str) else patterns:
        for r in episodes(root, ".", pattern):
            seeds = out.setdefault((int(r["task_id"]), int(r["init_state"])), {})
            if int(r["seed"]) in seeds:
                raise ValueError(f"{pattern}: an episode twice, {r}")
            seeds[int(r["seed"])] = success(r)
    return out


def total(arm, states=None) -> tuple[int, int]:
    """(successes, episodes) over the given states (default: all)."""
    chosen = [arm[k] for k in (arm if states is None else states)]
    return sum(sum(v.values()) for v in chosen), sum(map(len, chosen))


def smolvla_tests(root=ROOT) -> dict:
    """T3's rows, recounted per state and family; refuses counts, or a Fisher p, that the committed reports do not give."""
    report = {k: json.loads((Path(root) / STEP[k]).read_text()) for k in ("5a", "7", "8", "11")}
    mine, reported = {k: step_episodes(root, v) for k, v in ARMS.items()}, {}
    for f in ("sampled", "full", "repeat"):
        reported["5a", f] = {(0, int(s)): (v["per_family"][f], v["episodes"] // 3) for s, v in report["5a"]["states"].items()}
        reported["7", f] = {(int(t), v["state"]): (v["per_family"][f], v["episodes"] // 3) for t, v in report["7"]["states"].items()}
        if f != "full":
            for k in ("8", "11"):
                reported[k, f] = {(v["task"], v["state"]): (v[f], v["episodes"]) for v in report[k]["states"]}
    for k, arm in mine.items():
        counts = {s: total(arm, [s]) for s in arm}
        if counts != reported[k]:
            raise ValueError(f"step {k[0]} {k[1]}: recounted {counts}, reported {reported[k]}")
    for k in ("5a", "7", "8", "11"):
        arms = [mine[a] for a in mine if a[0] == k]
        if any({s: set(v) for s, v in a.items()} != {s: set(v) for s, v in arms[0].items()} for a in arms):
            raise ValueError(f"step {k}: the arms did not run the same seeds")
    first = [(6, 8)]
    others = [s for s in mine["8", "repeat"] if s not in first]
    new = list(mine["11", "repeat"])
    rows = {"search": ("5a", list(mine["5a", "repeat"]), None), "first": ("7", list(mine["7", "repeat"]), report["7"]["rate"]["p"]),
            "second_68": ("8", first, report["8"]["tests"]["test 1"]["p"]), "second_new": ("8", others, report["8"]["tests"]["test 2"]["p"]),
            "replication": ("11", new, report["11"]["test A"]["p"]),
            "replication_no7": ("11", [s for s in new if s[0] != 7], report["11"]["test B"]["p"])}
    out = {}
    for name, (k, states, p) in rows.items():
        counts = {f: total(mine[k, f], states) for f in ("sampled", "full", "repeat") if (k, f) in mine}
        if p is not None:
            (a, n), (b, m) = counts["repeat"], counts["sampled"]
            again = fisher_greater(a, n, b, m)
            if abs(again - p) > 1e-9 * p:
                raise ValueError(f"{name}: p {again}, reported {p}")
        out[name] = {"states": sorted(states), "counts": counts, "p": p,
                     "per_state": {f: {s: total(mine[k, f], [s]) for s in states} for f in counts}}
    return out


def before_first_test(root=ROOT) -> dict[tuple[int, int], tuple[int, int, int, int]]:
    """The first test's states -> (successes, episodes) of the draws that selected them and of the 16 run after that."""
    selected, checked = step_episodes(root, SELECTED_BY), step_episodes(root, CHECKED_BY)
    out = {}
    for s in step_episodes(root, ARMS["7", "sampled"]):
        if set(selected[s]) & set(checked[s]) or any(selected[s].values()):
            raise ValueError(f"first test {s}: a seed was used twice, or the state did not fail the draws that selected it")
        out[s] = (*total(selected, [s]), *total(checked, [s]))
    return out


def held_out_test(root=ROOT) -> dict:
    """Stage 2 S2: four arms on the states 30-49 that failed 32 draws, recounted; same layout as smolvla_tests' rows."""
    report = json.loads((Path(root) / HELD_OUT / "s2_report.txt.json").read_text())
    if not report["rule"]["read"] or not report["rule"]["intervals_read"]:
        raise ValueError("S2: not read")
    arms = {a: step_episodes(root, f"{HELD_OUT}/task_*/{a}/state*_block*/per_episode_{label}_state*.csv")
            for a, label in HELD_OUT_ARMS.items()}
    states = [tuple(s) for s in report["selected"]]
    per = {a: {s: total(arm, [s]) for s in arm} for a, arm in arms.items()}
    if per != {a: {s: tuple(report["per_state"]["{}/{}".format(*s)][a]) for s in states} for a in arms}:
        raise ValueError(f"S2: recounted {per}, reported {report['per_state']}")
    screen = [step_episodes(root, f"{HELD_OUT}/task_*/screen{i}/state*/per_episode_sampled_state*.csv") for i in (1, 2)]
    for s in states:
        draws = {**screen[0][s], **screen[1][s]}
        if len(draws) != FIRST + SECOND or any(draws.values()) or any(set(draws) & set(arm[s]) for arm in arms.values()):
            raise ValueError(f"S2 {s}: not at 0 of {FIRST + SECOND}, or a selection seed was used again")
    p = exact_stratified_greater([(*per["repeat"][s], *per["sampled"][s]) for s in states])
    if not math.isclose(p, report["rule"]["t1_p"], rel_tol=1e-9):
        raise ValueError(f"S2: p {p}, reported {report['rule']['t1_p']}")
    return {"states": sorted(states), "counts": {a: total(arm) for a, arm in arms.items()}, "p": p, "per_state": per,
            "ratio": report["rule"]["ratio_to_repeat"]}


def perturbed_scenes(root=ROOT) -> dict:
    """Stage 2 S3, analysed again from its raw episodes; refuses a result that the committed report does not give."""
    folder = Path(root) / PERTURBED
    r, _ = analyze_stage2_s3.analyse(folder)
    r = json.loads(json.dumps(r))
    reported = json.loads((folder / "s3_report.txt.json").read_text())
    for k in ("pairs", "valid_pairs", "scenes", "levels", "rule"):
        if r[k] != reported[k]:
            raise ValueError(f"S3 {k}: recounted {r[k]}, reported {reported[k]}")
    return {**r, "states": {f: sum(bool(v[f]) for v in r["scenes"].values()) for f in r["levels"]}}


def residual_sac(root=ROOT) -> dict[int, dict]:
    """The three residual-SAC runs on task 6: held-out episodes of the base and of the three residuals, paired, two-sided."""
    out = {}
    for i, folder in SAC.items():
        arms = [step_episodes(root, tuple(f"{folder}/eval/seed_{s}/per_episode_{a}.csv" for s in TRAIN_SEEDS)) for a in ("base", "residual")]
        base, residual = ({(*s, seed): ok for s, v in arm.items() for seed, ok in v.items()} for arm in arms)
        if set(base) != set(residual):
            raise ValueError(f"SAC run {i}: base and residual did not run the same episodes")
        out[i] = paired([base], [residual], list(base), two_sided=True)
        text = (Path(root) / folder / "eval/comparison_pooled.txt").read_text()
        v = out[i]
        if (f"A {v['first']}/{v['n']} (" not in text or f"B {v['second']}/{v['n']} (" not in text
                or f"succeeding only in A: {v['first_only']}, only in B: {v['second_only']}; exact McNemar p = {v['p']:.4f}" not in text):
            raise ValueError(f"SAC run {i}: recounted {v}, reported {text}")
    return out


def what_varies(root=ROOT) -> dict:
    """T3b: (step, condition) -> (successes, episodes) over the eight states, recounted; "18/subset": step 18's conditions
    on the seeds that all of its noise-correlation conditions ran."""
    out, states = {}, set()
    for k, labels in CONDITIONS.items():
        report = json.loads((Path(root) / STEP[k]).read_text())
        if not report["rule"].get("read") or len(report["kept"]) != 8:
            raise ValueError(f"step {k}: not read, or not on eight states")
        states.add(tuple(sorted(map(tuple, report["kept"]))))
        arms = {c: step_episodes(root, f"{S}{k}_kaggle/run/task_*/{c}/state*_block*/per_episode_{c}_state*.csv") for c in labels}
        for c, arm in arms.items():
            if tuple(sorted(arm)) not in states or len({len(v) for v in arm.values()}) != 1:
                raise ValueError(f"step {k} {c}: not the same number of episodes on the eight states")
            if total(arm) != tuple(report["pooled"][c]):
                raise ValueError(f"step {k} {c}: recounted {total(arm)}, reported {report['pooled'][c]}")
            out[k, c] = total(arm)
        if k == "18":
            shared = {s: set.intersection(*(set(a[s]) for a in arms.values())) for s in arms["repeat"]}
            for c, arm in arms.items():
                out["18/subset", c] = total({s: {i: v for i, v in e.items() if i in shared[s]} for s, e in arm.items()})
            out["report18"] = report
        else:
            out[f"report{k}"] = report
    if len(states) != 1:
        raise ValueError("steps 18-20 did not run on the same states")
    out["states"] = states.pop()
    return out


def push_test(root=ROOT) -> dict:
    """T5: the push test's report, with each task's states and successes recounted from the map and the census. Refuses
    a report whose per-task values do not give its two test statistics, or whose resistant states are not the census's."""
    report = json.loads((Path(root) / PUSH).read_text())
    if not report["gate"]["passes"]:
        raise ValueError("push test: the gate did not pass")
    wins = {}
    with open(Path(root) / PUSH_MAP) as f:
        for r in csv.DictReader(f):
            noises = wins.setdefault((int(r["task_id"]), int(r["init_state"])), {})
            if r["noise_id"] in noises:
                raise ValueError(f"push test: an episode twice, {r}")
            noises[r["noise_id"]] = int(r["success"])
    if set(wins) != {(int(t), s) for t in report["describe"] for s in STATES} or {len(v) for v in wins.values()} != {50}:
        raise ValueError("push test: the map is not 50 noises on each of 30 states per task")
    wins = {k: sum(v.values()) for k, v in wins.items()}
    zero32 = census(root, *next((p1, p2) for key, _, _, p1, p2 in POLICIES if key == "smolvla"))["zero32"]
    tasks = {}
    for t, d in report["describe"].items():
        resistant = [s for s in STATES if (int(t), s) in {tuple(z) for z in zero32}]
        if [f"{t}/{s}" for s in resistant] != list(d["resistant_auroc"]):
            raise ValueError(f"push test, task {t}: the resistant states are not the census's")
        ordinary = [s for s in STATES if s not in resistant and s not in PUSH_STATES]
        auroc = {k: v for k, v in d["resistant_auroc"].items() if v is not None}
        if set(auroc) != {f"{t}/{s}" for s in resistant if 0 < wins[int(t), s] < 50}:
            raise ValueError(f"push test, task {t}: the states with an AUROC are not those with both outcomes")
        tasks[t] = {"P": report["gate"]["per_task"][t]["P"], "R2": d["R2"], "R2_loo": d["R2_leave_one_out"],
                    "size_spearman": d["size_spearman"], "push_mm": d["push_rms_mm"], "auroc": auroc,
                    "ordinary": (sum(wins[int(t), s] for s in ordinary), 50 * len(ordinary)), "ordinary_states": len(ordinary),
                    "resistant": (sum(wins[int(t), s] for s in resistant), 50 * len(resistant)), "resistant_states": len(resistant)}
    t1, t2 = report["tests"]["T1"], report["tests"]["T2"]
    values = [v for d in tasks.values() for v in d["auroc"].values()]
    if abs(statistics.mean(d["R2"] for d in tasks.values()) - t1["stat"]) > 1e-9:
        raise ValueError("push test: the tasks' R^2 do not give the reported mean")
    if len(values) != t2["states"] or abs(statistics.mean(values) - 0.5 - t2["stat"]) > 1e-9:
        raise ValueError("push test: the states' AUROC do not give the reported mean")
    return {"tasks": tasks, "T1": t1, "T2": t2, "gate": report["gate"]["per_task"]}


def policy_names(arms, base) -> list[str]:
    return [*(("base",) if base else ()), *(f"{a}{i}" for a in arms for i in TRAIN_SEEDS)]


def mcnemar(b, c, two_sided=False) -> float:
    """Exact McNemar p from the discordant pairs: b won only by the first policy, c only by the second. One-sided: first better."""
    n = b + c
    tail = lambda k: sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return min(1.0, 2 * tail(max(b, c))) if two_sided else tail(b)


def paired(first, second, keys, two_sided=False) -> dict:
    """Two policies on the same episodes; ``first`` and ``second`` are lists of the same length, one pair of adapters each
    (several: their episodes are pooled)."""
    pairs = [(x[k], y[k]) for x, y in zip(first, second, strict=True) for k in keys]
    b, c = sum(x > y for x, y in pairs), sum(x < y for x, y in pairs)
    return {"n": len(pairs), "first": sum(x for x, _ in pairs), "second": sum(y for _, y in pairs), "first_only": b,
            "second_only": c, "p": mcnemar(b, c, two_sided)}


def agrees(name, mine, reported, p="p"):
    if any(mine[k] != reported[k] for k in ("n", "first", "second", "first_only", "second_only")) or not math.isclose(
            mine["p"], reported[p], rel_tol=1e-9):
        raise ValueError(f"{name}: recounted {mine}, reported {reported}")
    return mine


def distillation(root=ROOT) -> dict:
    """T6 to T6c and the second round: every evaluation episode of steps 10, 12, 13 and S4, and their tests, recounted.
    Refuses counts or p-values that the committed reports do not give. run -> {"episodes": {policy: {(task, state, seed):
    success}}, "tests": ..., "report": ...}."""
    out = {}
    for run, (folder, report, pattern, arms, base) in DISTILLED.items():
        ev = {}
        for p in policy_names(arms, base):
            ev[p] = {}
            for r in episodes(root, folder, pattern.format(p=p)):
                key = (int(r["task_id"]), int(r["init_state"]), int(r["seed"]))
                if key in ev[p]:
                    raise ValueError(f"{run} {p}: an episode twice, {r}")
                ev[p][key] = success(r)
        out[run] = {"episodes": ev, "report": json.loads((Path(root) / folder / report).read_text())}
    ev13 = out["13"]["episodes"]
    for i in TRAIN_SEEDS:          # step 12 found no new success on task 7, so R's task-7 adapter is N's and was not run
        if any(k[0] == 7 for k in ev13[f"R{i}"]):
            raise ValueError(f"13 R{i}: task 7 was run")
        ev13[f"R{i}"].update({k: v for k, v in ev13[f"N{i}"].items() if k[0] == 7})
    for run, d in out.items():
        ev = d["episodes"]
        for p, v in ev.items():
            other = set(ev["N0"])
            if run == "10" and p[0] == "A":        # task 0 only, and read on states 0-9: A was trained on 10-49
                other = {k for k in other if k[0] == 0}
            if set(v) != other:
                raise ValueError(f"{run} {p}: not the episodes of the policies it is compared with")

    for i in TRAIN_SEEDS:
        out["10"]["episodes"][f"A{i}"] = {k: v for k, v in out["10"]["episodes"][f"A{i}"].items() if k[1] < 10}

    def by_state(run):
        ev = out[run]["episodes"]
        return {s: {p: sum(v[k] for k in v if k[:2] == s) for p, v in ev.items() if any(k[:2] == s for k in v)}
                for s in sorted({k[:2] for k in ev["N0"]})}

    for run, d in out.items():
        d["states"], r = by_state(run), d["report"]
        if run == "S4":
            reported = {tuple(map(int, k.split("/"))): v for k, v in r["per_state"].items()}
        else:
            reported = {(s["task"], s["state"]): {p: s[p][0] for p in d["episodes"] if p in s} for s in r["states"]}
        if d["states"] != reported:
            raise ValueError(f"{run}: the recounted successes per state are not the reported ones")

    d, r = out["10"], out["10"]["report"]
    ev, role = d["episodes"], {(s["task"], s["state"]): s["role"] for s in r["states"]}
    trained = [k for k in ev["base"] if role[k[:2]] == "trained"]
    systematic = [k for k in ev["A0"] if role[k[:2]] == "trained"]
    d["tests"] = {
        "learned": [agrees(f"10 N{i}", paired([ev[f"N{i}"]], [ev["base"]], trained), r["tests"]["test 1"]["per_seed"][str(i)])
                    for i in TRAIN_SEEDS],
        "own": agrees("10 N against A", paired(*([ev[f"{a}{i}"] for i in TRAIN_SEEDS] for a in "NA"), systematic),
                      r["tests"]["test 2"]),
        "own_per_seed": [paired([ev[f"N{i}"]], [ev[f"A{i}"]], systematic) for i in TRAIN_SEEDS]}
    d["role"], d["train"] = role, {}
    for task in sorted({t for t, _ in role}):
        counts = []
        for i in TRAIN_SEEDS:
            lines = (Path(root) / DISTILLED["10"][0] / f"runs/N{task}_{i}/provenance.jsonl").read_text().splitlines()
            counts.append(train_counts(json.loads(lines[-1])))
        if any(c != counts[0] for c in counts):
            raise ValueError(f"10: task {task}'s adapters did not train on the same episodes")
        d["train"].update({(task, s): n for s, n in counts[0].items()})
    if any(role.get(s) != "trained" for s in d["train"]):          # 0/5 is "trained", but none of its replays succeeded
        raise ValueError("10: a training episode is from a state that is not a trained one")

    d, r = out["12"], out["12"]["report"]
    ev, d["role"] = d["episodes"], {(s["task"], s["state"]): s["role"] for s in r["states"]}
    searched = [k for k in ev["N0"] if d["role"][k[:2]] == "searched"]
    d["tests"] = [agrees(f"12 R{i}", paired([ev[f"R{i}"]], [ev[f"N{i}"]], searched), r["tests"]["test 1"]["per_seed"][str(i)])
                  for i in TRAIN_SEEDS]
    d["search"] = {tuple(map(int, k.split("/"))): (v["hits"], v["episodes"]) for k, v in r["search"].items()}

    d, r = out["13"], out["13"]["report"]
    ev = d["episodes"]
    d["tests"] = {a: [agrees(f"13 {a}{i}", paired([ev[f"{a}{i}"]], [ev["base"]], list(ev["base"]), two_sided=True),
                             r["tests"][f"{a} against base"]["per_seed"][str(i)], p="p_two_sided") for i in TRAIN_SEEDS]
                  for a in "NR"}

    d, r = out["S4"], out["S4"]["report"]["rule"]
    ev, keys = d["episodes"], list(d["episodes"]["base"])
    both = [[ev[f"{a}{i}"] for i in TRAIN_SEEDS] for a in "ON"]
    pooled = {**r["test2"], "first": r["test2"]["O"], "second": r["test2"]["N"], "first_only": r["test2"]["O_only"],
              "second_only": r["test2"]["N_only"]}
    d["tests"] = {
        **{a: [agrees(f"S4 {a}{i}", paired([ev[f"{a}{i}"]], [ev["base"]], keys), r[name]["per_seed"][str(i)]) for i in TRAIN_SEEDS]
           for a, name in (("O", "test1"), ("N", "control"))},
        "teachers": agrees("S4 O against N", paired(*both, keys, two_sided=True), pooled),
        "without": {s: paired(*both, [k for k in keys if k[:2] != s], two_sided=True) for s in d["states"]}}
    d["matched"] = {tuple(map(int, k.split("/"))): v["matched"] for k, v in out["S4"]["report"]["per_state_replay"].items()}
    return out


def checkpoint(root, sensitivity_folder, folders) -> tuple[str, str, str]:
    """(hub name, revision, control mode), the same in every provenance record of the policy's runs."""
    models, modes = set(), set()
    for folder in (sensitivity_folder, *folders):
        files = sorted((Path(root) / folder).glob("**/provenance.jsonl"))
        # only the folders the tables read: the census runs also hold scene checks and test episodes
        files = [f for f in files if "scene" not in f.parts]
        if not files:
            raise ValueError(f"no provenance: {folder}")
        for line in (line for f in files for line in f.read_text().splitlines()):
            r = json.loads(line)
            if r["git_dirty"]:
                raise ValueError(f"{folder}: a record from uncommitted code")
            if r["settings"]["n_action_steps"] != 10:
                raise ValueError(f"{folder}: n_action_steps is not 10")
            models.add(re.search(r"models--(.+?)--(.+?)/snapshots/([0-9a-f]{40})$", r["settings"]["policy_path"]).groups())
            if r.get("control_mode"):          # not recorded by the earlier runs
                modes.add(r["control_mode"])
    if len(models) != 1 or len(modes) != 1:
        raise ValueError(f"{sensitivity_folder}: checkpoint or control mode differs between runs: {models} {modes}")
    (org, name, revision), = models
    return f"{org}/{name}", revision, modes.pop()


def load_all(root=ROOT) -> dict:
    sensitivity, persistence, report, _, first = (json.loads((Path(root) / f).read_text()) for f in REPORTS[:5])
    observations = {**first["observations"], "pi0": sensitivity["observations"]}
    counts = {key: census(root, p1, p2) for key, _, _, p1, p2 in POLICIES}
    if len({frozenset(c["pairs"]) for c in counts.values()}) != 1:
        raise ValueError("P1 did not run the same (task, state, seed) on every policy")
    reported = {"smolvla": report["census"], **report["others_census"],
                "xvla": json.loads((Path(root) / XVLA_CENSUS).read_text())["census"]}
    extra = {key: census(root, p1, p2, states) for key, (p1, p2, states, _) in EXTRA.items()}
    for key, c, r in (*((k, c, reported[k]) for k, c in counts.items()),
                      *((k, c, json.loads((Path(root) / EXTRA[k][3]).read_text())["screen"]) for k, c in extra.items())):
        mine = {k: sum(c[k]) for k in ("failed", "at_0_of_8", "at_0_of_32")}
        if mine != {k: r[k] for k in mine}:
            raise ValueError(f"{key}: recounted {mine}, reported {r}")
    out = {}
    for key, name, sens, p1, p2 in POLICIES:
        s, p = sensitivity["summary"][key], persistence["per_policy"][key]
        if s["observations"] != 30 or p["observations"] != 30:
            raise ValueError(f"{key}: not 30 observations")
        spreads = [o["s_mm"] for o in observations[key].values()]
        if len(spreads) != 30 or statistics.median(spreads) != s["median_mm"]:
            raise ValueError(f"{key}: the observations do not give the reported median spread")
        out[key] = {"name": name, "checkpoint": checkpoint(root, sens, (p1, *p2, *((EXTRA[key][0], *EXTRA[key][1]) if key in EXTRA else ()),
                                                                *(f for k, f, _ in TESTS if k == key))),
                    "census": counts[key], "sensitivity": s, "persistence": p,
                    "spreads_mm": spreads}
    for key, folder, rep in TESTS:
        more = extra.get(key, {"zero32": set(), "draws": {}})
        out[key]["test"] = constant_noise_test(root, folder, rep, counts[key]["zero32"] | more["zero32"],
                                               {**counts[key]["draws"], **more["draws"]})
        if key in extra:
            out[key]["extra"] = more
    return out


def mm(x) -> str:
    """Two significant digits below 1 mm, two decimals above."""
    return f"{x:.2g}" if x < 1 else f"{x:.2f}"


def policies_table(data) -> str:
    rows = []
    for d in data.values():
        name, revision, mode = d["checkpoint"]
        c, s, p = d["census"], d["sensitivity"], d["persistence"]
        rows.append([d["name"], f"`{name}` ({revision[:7]})", mode, rate(c["successes"], c["episodes"]),
                     f"{mm(s['median_mm'])} ({mm(s['min_mm'])}-{mm(s['max_mm'])})", f"{p['P']:.2f}"])
    null = [d["persistence"]["null_mean"] for d in data.values()]
    return table(["VLA", "Checkpoint (revision)", "Control", "Success, 300 episodes (exact 95%)",
                  "Hand spread per axis, mm: median (range)", "Persistent share"], rows) + (
        "\nLIBERO-10, 10 actions executed per chunk. Success: one episode per initial state 0-29 of each task, the same "
        "(task, state, seed) for every VLA; one draw each, so not a seed variance. Hand spread: standard deviation "
        "(root mean square over x, y, z) of the measured hand position after one chunk, across 32 noises from the same "
        "simulator state; 30 observations per VLA. Persistent share: "
        f"part of a noise's effect that is the same at every observation; {max(null):.3f} expected by chance.\n")


def census_table(data) -> str:
    rows = []
    for d in data.values():
        c = d["census"]
        failed = sum(c["failed"])
        rows.append([d["name"], f"{c['successes']}/{c['episodes']}", failed, rate(sum(c["at_0_of_8"]), failed),
                     rate(sum(c["at_0_of_32"]), failed)])
    return table(["VLA", "Success", "Failed states", "Also 0 of 8 sampled (exact 95%)", "Also 0 of 32 sampled (exact 95%)"],
                 rows) + ("\nEvery failed state got 8 new sampled draws; states at 0 of 8 got 24 more. The intervals treat "
                          "the failed states as independent; states of one task are not, see the counts per task.\n")


def census_by_task_table(data) -> str:
    rows = [[d["name"], label, *d["census"][k], sum(d["census"][k])] for d in data.values()
            for k, label in (("failed", "failed"), ("at_0_of_8", "0 of 8"), ("at_0_of_32", "0 of 32"))]
    return table(["VLA", "States", *(f"Task {t}" for t in TASKS), "All"], rows) + "\n30 initial states per task.\n"


def constant_noise_table(data) -> str:
    rows = []
    for d in data.values():
        if "test" not in d:
            continue
        t = d["test"]
        rows += [[d["name"], k, *("{}/{}".format(*a[f]) for f in ("sampled", "repeat")), ""]
                 for k, a in t["per_state"].items()]
        rows.append([d["name"], f"all {len(t['per_state'])}", *(rate(*t["pooled"][f]) for f in ("sampled", "repeat")),
                     f"{t['p']:.1e}" if t["p"] < 0.001 else f"{t['p']:.3g}"])
    new = [data["smolvla"]["test"]["per_state"][k] for k in UNSEARCHED]
    sampled, repeat = ("{}/{}".format(*(sum(a[f][i] for a in new) for i in (0, 1))) for f in ("sampled", "repeat"))
    return table(["VLA", "Task/state", "`sampled`", "`repeat`", "p (one-sided)"], rows) + (
        "\nStates at 0 of 32 sampled draws; new seeds. `sampled`: new noise at every chunk; `repeat`: one random noise "
        "vector per episode, the same at every action step and chunk. Pooled rows: exact 95% interval; p: exact test stratified by state, `repeat` above "
        "`sampled`, fixed before the runs; it does not test the reverse, which pi0's counts suggest. Other steps had searched all SmolVLA states here but "
        f"{', '.join(UNSEARCHED)}; on these three (post hoc): `sampled` {sampled}, `repeat` {repeat}. "
        "X-VLA's 1/49 comes from a screen of states 30-49, run to find more such states. pi0.5 had no state at 0 of 32.\n")


def p_value(p) -> str:
    return f"{p:.1e}" if p < 0.001 else f"{p:.2g}"


TEST_LABELS = {"search": "Search, task 0", "first": "First test", "second_68": "Second test, 1", "second_new": "Second test, 2",
               "replication": "Replication, A", "replication_no7": "Replication, B", "held_out": "Unsearched states"}


def smolvla_tests_table(tests, before) -> str:
    solved = {s: v for s, v in before.items() if v[2]}
    k, n = sum(v[2] for v in before.values()), sum(v[3] for v in before.values())
    if {v[1] for v in before.values()} != {16} or len(solved) != 1:
        raise ValueError(f"T3: the note does not fit the draws before the first test, {before}")
    rows = [[TEST_LABELS[k], ", ".join("{}/{}".format(*s) for s in v["states"]),
             *(rate(*v["counts"][f]) if f in v["counts"] else "not run" for f in ("sampled", "full", "repeat")),
             "no test" if v["p"] is None else p_value(v["p"])] for k, v in tests.items()]
    return table(["Experiment", "States", "`sampled`", "`full`", "`repeat`", "p (one-sided)"], rows) + (
        "\nPooled successes with exact 95% intervals. p: Fisher's exact test (last row: exact test stratified by state), `repeat` "
        "above `sampled`, fixed before the runs. The two tests of the second experiment, and tests A and B, are each Holm-corrected at 0.05, and all four pass; "
        "test B is test A without task 7, so the two are not independent. States of the search and of the first test were selected for failing "
        f"16 sampled draws, the others for failing 32; {n} further draws on the first test's states gave {k} success, on "
        f"{'{}/{}'.format(*next(iter(solved)))}. No draw from before a test is counted here.\n")


WHAT_VARIES = (("1", "noise: constant (`repeat`)", ("18", "repeat"), 100),
               ("1", "noise: drifting, correlation 0.9", ("18", "ar_repeat_rho0.9"), 100),
               ("1", "noise: redrawn, half temperature", ("18", "scaled_sigma0.5"), 100),
               ("1, subset", "noise: constant (`repeat`)", ("18/subset", "repeat"), 20),
               ("1, subset", "noise: drifting, correlation 0.9", ("18/subset", "ar_repeat_rho0.9"), 20),
               ("1, subset", "noise: drifting, correlation 0.5", ("18/subset", "ar_repeat_rho0.5"), 20),
               ("1, subset", "noise: redrawn, `repeat` form", ("18/subset", "ar_repeat_rho0"), 20),
               ("1, subset", "noise: redrawn (`sampled`)", ("18/subset", "scaled_sigma1"), 20),
               ("2", "arm offset: constant", ("19", "sampled_offset1"), 100),
               ("2", "arm offset: constant, twice the size", ("19", "sampled_offset2"), 100),
               ("3", "arm offset: constant", ("20", "sampled_offset1"), 50),
               ("3", "arm offset: drifting, correlation 0.5", ("20", "sampled_offset1_rho0.5"), 50),
               ("3", "arm offset: redrawn", ("20", "sampled_offset1_rho0"), 50))


def what_varies_table(v) -> str:
    rows = []
    for run, label, key, per_state in WHAT_VARIES:
        if v[key][1] != 8 * per_state:
            raise ValueError(f"{key}: {v[key][1]} episodes, not {per_state} on each of eight states")
        rows.append([run, label, per_state, rate(*v[key])])
    return table(["Run", "Perturbation at each inference", "Draws per state", "Successes (exact 95%)"], rows) + (
        "\nStates " + ", ".join("{}/{}".format(*s) for s in v["states"]) + ". The subset is the 20 of run 1's 100 draws "
        "per state on which all its conditions ran. Offsets are added to the arm actions under `sampled` noise.\n")


def push_table(v) -> str:
    def states(kind, label, ds):
        return f"{label} ({sum(d[kind][0] for d in ds)}/{sum(d[kind][1] for d in ds)})"

    t1, t2, ds = v["T1"], v["T2"], list(v["tasks"].values())
    rows = [[t, f"{d['P']:.2f}", states("ordinary", d["ordinary_states"], [d]), f"{d['R2']:.2f} ({d['R2_loo']:.2f})",
             states("resistant", f"{len(d['auroc'])} of {d['resistant_states']}", [d]),
             f"{statistics.mean(d['auroc'].values()):.2f}"] for t, d in v["tasks"].items()]
    rows.append(["all", "", states("ordinary", sum(d["ordinary_states"] for d in ds), ds), f"{t1['stat']:.2f}",
                 states("resistant", f"{t2['states']} of {sum(d['resistant_states'] for d in ds)}", ds), f"{t2['stat'] + 0.5:.2f}"])
    return table(["Task", "Share", "Ordinary states", "R2 (left out)", "Resistant states", "AUROC"], rows) + (
        "\n50 constant noises, one episode per noise and state; in brackets, successes over all episodes on the states. Share: "
        "persistent share of these noises. R2: a noise's success rate on the ordinary states, fitted on its push (left out: "
        f"predicted without the noise itself); mean by chance {t1['null_mean']:.2f}, p {p_value(t1['p'])}. AUROC: the fit's ranking of "
        "the noises on the resistant states with both a success and a failure (the first number); mean by chance "
        f"{t2['null_mean'] + 0.5:.2f}, p {p_value(t2['p'])}. Last row: mean over tasks for R2, over states for AUROC.\n")


def seeds(d, arm, states) -> str:
    """One arm's successes on the given states, one count per training seed; "--" if it did not run there."""
    if any(f"{arm}0" not in d["states"][s] for s in states):
        return "--"
    return ", ".join(str(sum(d["states"][s][f"{arm}{i}"] for s in states)) for i in TRAIN_SEEDS)


def episodes_on(d, states) -> int:
    return sum(k[:2] in states for k in d["episodes"]["N0"])


def ps(tests) -> str:
    return ", ".join(p_value(t["p"]) for t in tests)


def distilled_table(v) -> str:
    d = v["10"]
    if sorted(s for *_, keys in STEP10_ROWS for s in keys) != sorted(d["states"]):
        raise ValueError("T6: the rows are not the states of step 10")
    rows = []
    for label, role, keys in STEP10_ROWS:
        if any(d["role"][s] != role for s in keys):
            raise ValueError(f"T6: {keys} are not {role}")
        rows.append([{"Easy": "Other"}.get(label, label), ", ".join("{}/{}".format(*s) for s in keys), sum(d["train"].get(s, 0) for s in keys),
                     episodes_on(d, keys), sum(d["states"][s]["base"] for s in keys), seeds(d, "N", keys), seeds(d, "A", keys)])
    t = d["tests"]
    return table(["States", "Task/state", "Training", "Episodes", "Base", "Noise", "Own"], rows) + (
        "\nSuccesses with `sampled` noise; one count per training seed. Noise: trained on constant-noise successes, Training of "
        "them on the row's states; Own: the same training on the base's own successes, run on task 0 only. Episodes: per policy. p, one-sided "
        f"McNemar: Noise above base on the trained states {ps(t['learned'])}; Noise above Own on the first row {ps(t['own_per_seed'])} per seed.\n")


def teachers_table(v) -> str:
    d = v["S4"]
    rows = [["{}/{}".format(*s), d["matched"][s], c["base"], *(x for a in "ON" for x in (
        seeds(d, a, [s]), sum(c[f"{a}{i}"] for i in TRAIN_SEEDS)))] for s, c in d["states"].items()]
    n = len(d["episodes"]["base"])
    every = list(d["states"])
    rows.append(["all", sum(d["matched"].values()), sum(c["base"] for c in d["states"].values()), *(x for a in "ON" for x in (
        seeds(d, a, every), sum(t["first"] for t in d["tests"][a])))])
    if {episodes_on(d, [s]) for s in every} != {32} or n != 256:
        raise ValueError("T6b: not 32 episodes on each of eight states")
    t = d["tests"]["teachers"]
    return table(["Task/state", "Training", "Base", "Offset", "sum", "Noise", "sum"], rows) + (
        "\nSuccesses with `sampled` noise and no offset, of 32 episodes per state and policy; one count per training seed, and their sum. Training: "
        f"successful episodes per state in each training set. Offset against Noise, seeds pooled: two-sided McNemar p {p_value(t['p'])}, which treats the "
        f"{t['n']} pairs as independent although the seeds share their episodes.\n")


def unseen_table(v) -> str:
    d, rows = v["13"], []
    for t in (*sorted({s[0] for s in d["states"]}), "all"):
        states = [s for s in d["states"] if t in ("all", s[0])]
        rows.append([t, len(states), episodes_on(d, states), sum(d["states"][s]["base"] for s in states), seeds(d, "N", states),
                     seeds(d, "R", states)])
    return table(["Task", "States", "Episodes", "Base", "Round 1", "Round 2"], rows) + (
        "\nSuccesses with `sampled` noise; one count per training seed; Episodes: per policy. Initial states 30-49 without those in any "
        f"training set. Against the base, all tasks, two-sided McNemar p: round 1 {ps(d['tests']['N'])}; round 2 {ps(d['tests']['R'])}. "
        "On task 7 round 2 found no new success, so its adapters are round 1's.\n")


def perturbed_table(r) -> str:
    primary = f"{analyze_stage2_s3.PRIMARY:g}"
    rows = [[f"{f} (test)" if f == primary else f, r["states"][f], *(rate(*v["pooled"][a]) for a in ("hit", "control")), p_value(v["p"])]
            for f, v in r["levels"].items()]
    return table(["Size of change", "States", "Successful noise", "Failed noise", "p (one-sided)"], rows) + (
        f"\n{r['valid_pairs']} pairs of constant noises, one that solved the state's exact scene and one that failed on it, each run on "
        "the same changed scenes, up to 4 per state and size. Size: in standard deviations of LIBERO's own initial states. States: with "
        "at least one usable scene. Exact 95% intervals treat episodes as independent. p: sign-flip test over states; only the row "
        "marked test was tested, and it did not pass.\n")


def build(root=ROOT) -> dict[str, str]:
    data = load_all(root)
    return {"T1_policies.md": policies_table(data), "T2_census.md": census_table(data),
            "T2b_census_by_task.md": census_by_task_table(data), "T3_smolvla_tests.md": smolvla_tests_table(
                {**smolvla_tests(root), "held_out": held_out_test(root)}, before_first_test(root)),
            "T3b_what_varies.md": what_varies_table(what_varies(root)), "T4_constant_noise.md": constant_noise_table(data),
            "T5_push.md": push_table(push_test(root)), **distillation_tables(distillation(root)),
            "T6d_perturbed.md": perturbed_table(perturbed_scenes(root))}


def distillation_tables(v) -> dict[str, str]:
    return {"T6_distilled.md": distilled_table(v), "T6b_teachers.md": teachers_table(v), "T6c_unseen.md": unseen_table(v)}


def tex(md: str) -> str:
    """to_tex, plus escaped underscores in checkpoint names and the policies' Greek letters."""
    s = re.sub(r"\\texttt\{([^}]*)\}", lambda m: m.group(0).replace("_", "\\_"), to_tex(md))
    s = re.sub(r"\bR2\b", "$R^2$", s)
    return re.sub(r"\bpi0(\.5)?(?=[\s&,;.']|$)", lambda m: "$\\pi_{0.5}$" if m.group(1) else "$\\pi_0$", s)


def input_files(root=ROOT) -> list[Path]:
    root = Path(root)
    files = [root / f for f in (*REPORTS, PUSH_MAP)]
    for _, _, sens, p1, p2 in POLICIES:
        for folder in (sens, p1, *p2):
            files += [f for pat in ("**/provenance.jsonl", "**/per_episode_*.csv") for f in (root / folder).glob(pat)
                      if "scene" not in f.parts]
    for p1, p2, _, _ in EXTRA.values():
        files += [f for folder in (p1, *p2) for pat in ("**/provenance.jsonl", "**/per_episode_*.csv") for f in (root / folder).glob(pat)
                  if "scene" not in f.parts]
    for _, folder, _ in TESTS:
        files += [f for pat in ("**/provenance.jsonl", "**/per_episode_*.csv") for f in (root / folder).glob(pat)]
    for patterns in ARMS.values():
        files += [f for pat in ((patterns,) if isinstance(patterns, str) else patterns) for f in root.glob(pat)]
    for k, labels in CONDITIONS.items():
        files += [f for c in labels for f in root.glob(f"{S}{k}_kaggle/run/task_*/{c}/state*_block*/per_episode_{c}_state*.csv")]
    for run, (folder, _, pattern, arms, base) in DISTILLED.items():
        files += [f for p in policy_names(arms, base) for f in (root / folder).glob(pattern.format(p=p))]
        if run == "10":
            files += (root / folder).glob("runs/N*_*/provenance.jsonl")
    files += [root / f for f in (*SELECTED_BY, CHECKED_BY)]
    files += (root / HELD_OUT).glob("task_*/*/*/per_episode_*.csv")
    files += [f for pat in ("**/provenance*.jsonl", "**/per_episode_*.csv", "**/perturb*.csv", "**/perturbed_scene*.jsonl")
              for f in (root / PERTURBED).glob(pat)]
    for folder in SAC.values():
        files += [root / folder / "eval/comparison_pooled.txt", *(root / folder / "eval").glob("seed_[012]/per_episode_*.csv")]
    return sorted(set(files))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tex_dir", help="also write each table as a booktabs tabular (<name>.tex) here")
    a = ap.parse_args(argv)
    tables = build()               # everything is checked before anything is written
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in tables.items():
        (out / name).write_text(text)
        print(f"== {name}\n{text}")
        if a.tex_dir:
            Path(a.tex_dir).mkdir(parents=True, exist_ok=True)
            (Path(a.tex_dir) / name.replace(".md", ".tex")).write_text(tex(text))
    files = input_files()
    listing = "".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(ROOT)}\n" for f in files)

    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()

    code = ["noise_reachability/full_paper_tables.py", "noise_reachability/paper_tables.py",
            "noise_reachability/analyze_step*.py", "noise_reachability/analyze_stage2_s*.py"]
    folders = sorted({str(f.parent.relative_to(ROOT)) for f in files})
    prov = {"command": "python -S noise_reachability/full_paper_tables.py " + " ".join(argv or sys.argv[1:]),
            "git_commit": git("rev-parse", "HEAD"), "inputs_dirty": bool(git("status", "--porcelain", "--", *folders, *code)),
            "tables": sorted(tables), "reports": {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in REPORTS},
            "input_files": len(files), "input_files_sha256": hashlib.sha256(listing.encode()).hexdigest()}
    (out / "tables.json").write_text(json.dumps(prov, indent=1) + "\n")


if __name__ == "__main__":
    main()
