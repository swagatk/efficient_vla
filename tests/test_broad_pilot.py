"""Broad distillation pilot: layouts, collection rule, gates, analysis and the notebook. CPU only, no simulator, no model."""
import json
import random
import shlex
import subprocess
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "noise_reachability"), str(ROOT / "self_filtered_bc"), str(ROOT / "tests")]
import analyze_broad_pilot as a  # noqa: E402
import layout_search as ls  # noqa: E402
import make_layouts as ml  # noqa: E402
import self_filtered_bc as sfbc  # noqa: E402
from test_analyze_stage2_s2 import record, write_harness  # noqa: E402
from vla_core.evaluation import append_episode_row, episode_seed  # noqa: E402


# ---- layouts --------------------------------------------------------------------------------------------------------

def test_select_skips_layouts_near_an_official_one_and_numbers_the_rest():
    official = np.array([[[0.0, 0.0], [100.0, 0.0]]])                        # one layout, two objects, mm
    cands = {0: [5, 0, 100, 0], 1: [0, 1.9, 100, 0], 2: [0, 0, 100, 2.1]}    # moved 5 mm; 1.9 mm; second object 2.1 mm
    xy = lambda s: np.asarray(s, float).reshape(len(s), 2, 2)                # noqa: E731
    states, numbers, skipped = ml.select(2, lambda c: np.array(cands[c]), official, xy, 2.0, 3)
    assert numbers == [0, 2] and skipped == [1] and states.tolist() == [cands[0], cands[2]]
    with pytest.raises(RuntimeError, match="only 2 of 3"):
        ml.select(3, lambda c: np.array(cands[c]), official, xy, 2.0, 3)


def test_displacement_is_the_largest_over_objects_for_every_pair():
    first = np.array([[[0, 0], [0, 0], [0, 0]], [[9, 9], [0, 0], [0, 0]]], float)                 # 2 layouts, 3 objects
    second = np.array([[[3, 4], [0, 1], [0, 0]], [[0, 0], [0, 0], [6, 8]], [[0, 0], [0, 0], [0, 0]], [[9, 9], [0, 0], [0, 2]]], float)
    d = ml.displacement(first, second)
    assert d.shape == (2, 4) and d[0].tolist() == pytest.approx([5, 10, 0, 162 ** .5]) and d[1, 3] == 2


def test_a_layout_near_any_official_one_is_skipped():
    official = np.array([[[0.0, 0.0]], [[50.0, 0.0]]])
    draw = lambda c: np.array([[49.0, 0.0], [25.0, 0.0], [52.0, 0.0]][c])       # 1 mm from the second; far; exactly 2 mm  # noqa: E731
    assert ml.select(2, draw, official, lambda s: np.asarray(s).reshape(-1, 1, 2), 2.0, 3)[1:] == ([1, 2], [0])


def test_unlike_finds_a_shifted_a_wider_and_an_out_of_range_dimension_but_not_normal_tails():
    rng = np.random.default_rng(0)
    off = np.column_stack([rng.normal(0, .02, 50), rng.uniform(0, .1, 50), np.full(50, .5)])
    new = np.column_stack([rng.normal(0, .02, 360), rng.uniform(0, .1, 360), np.full(360, .5)])
    assert ml.unlike(off, new, normal=[0]) == {}
    for d, change, why in ((1, lambda x: x + .05, "mean"), (1, lambda x: (x - .05) * 2 + .05, "spread"),
                           (2, lambda x: x + .01, "mean"), (0, lambda x: x * 2, "spread")):
        bad = new.copy()
        bad[:, d] = change(bad[:, d])
        assert ml.unlike(off, bad, normal=[0]) == {d: why}
    moving = new.copy()
    moving[:, 2] += rng.uniform(-.1, .1, 360) * np.repeat([1, -1], 180)          # fixed officially, moving here
    assert ml.unlike(off, moving, normal=[0]).keys() == {2}
    low = new.copy()
    low[7, 1] = -.1
    assert ml.unlike(off, low, normal=[0]) == {1: "range"}
    within = new.copy()
    within[7, 1] = off[:, 1].max() + .24 * np.ptp(off[:, 1])                    # slack: a quarter of the official range
    assert ml.unlike(off, within, normal=[0]) == {}
    far = new.copy()
    far[7, 1] = .2
    far[7, 0] = .09
    assert ml.unlike(off, far, normal=[0]) == {1: "range"}


@pytest.mark.parametrize("t", a.TASKS)
def test_committed_layouts(t):
    states = ls.load_layouts(ROOT / a.LAYOUT_DIR / f"task_{t}.npz", t)
    assert len(states) == a.ORDINARY[-1] + 1 == 360 and len(np.unique(states, axis=0)) == 360
    with np.load(ROOT / a.LAYOUT_DIR / f"task_{t}.npz") as z:
        meta = json.loads(str(z["meta"]))
    assert meta["nearest_official_mm"]["min"] >= meta["min_mm"] == 2.0 and meta["seed_base"] == 910_000 + 1000 * t
    with pytest.raises(SystemExit, match="layouts of task"):
        ls.load_layouts(ROOT / a.LAYOUT_DIR / f"task_{t}.npz", t + 1)


def test_use_init_states_and_restore():
    from vla_core import envs

    class E:
        _init_states = np.zeros((50, 3))
    e, new = E(), np.arange(360 * 3.0).reshape(360, 3)
    envs.use_init_states(e, new)
    assert e._init_states[359].tolist() == new[359].tolist()
    with pytest.raises(ValueError, match="expected"):
        envs.use_init_states(e, new[:, :2])
    envs.restore_init_states(e)
    assert e._init_states.shape == (50, 3)


# ---- collection rule --------------------------------------------------------------------------------------------------

def play(stage, layouts, succeeds, target=None, t=0):
    rows, order = {}, []
    while (job := a.walk(stage, t, layouts, rows, target)["next"]) is not None:
        layout, noise, seed = job
        order.append(job)
        rows[seed, layout] = int(succeeds(layout, noise, seed))
    return rows, order


def test_walk_stops_each_layout_at_its_first_success():
    rows, order = play("retry", [3, 5], lambda i, n, s: i == 3 and s == a.DRAW_SEED + 2)
    assert order == [(3, None, 96001), (3, None, 96002)] + [(5, None, 96000 + j) for j in range(1, 8)]
    w = a.walk("retry", 0, [3, 5], rows)
    assert w["solved"] == {3: (None, 96002)} and w["used"] == set(rows)
    _, order = play("constant", [0, 1], lambda i, n, s: False, t=4)
    assert len(order) == 48 and all(n == s for _, n, s in order)
    assert [n for _, n, _ in order][:2] == [340_000, 340_001] and order[24][1] == 340_024


def test_ordinary_stops_at_its_target_and_runs_one_draw_per_layout():
    _, order = play("ordinary", range(60, 360), lambda i, n, s: i % 2, target=3)
    assert [i for i, _, _ in order] == [60, 61, 62, 63, 64, 65] and {s for *_, s in order} == {96000}
    assert play("ordinary", range(60, 360), lambda *x: True, target=0)[1] == []


def made(first, retry, constant, ordinary):
    """A collection with these solved layouts, the same on every task."""
    solved = {"first": {i: (None, 96000, i % 2) for i in first}, "retry": {i: (None, 96001, 0) for i in retry},
              "constant": {i: (300_000, 300_000, 1) for i in constant}, "ordinary": {i: (None, 96000, 0) for i in ordinary}}
    return {"solved": {s: dict.fromkeys(a.TASKS, v) for s, v in solved.items()}}


def test_match_takes_the_smaller_arm_and_the_first_ordinary_layouts():
    m = a.match(made(range(20), range(20, 35), range(35, 40), range(60, 71)))              # S 40, O 31
    assert m["passes"] and m["per_task"]["6"] == {"first": 20, "retry": 15, "constant": 5, "unsolved": 20, "ordinary": 11,
                                                  "matched": 31, "in_both": m["per_task"]["6"]["in_both"]}
    layouts = lambda arm, t: [int(x["name"].split("_l")[1][:3]) for x in m["train"][arm] if x["name"].startswith(f"t{t}_")]  # noqa: E731
    assert layouts("O", 0) == [*range(20), *range(60, 71)]
    assert all(len(layouts("S", t)) == 31 and set(layouts("S", t)) <= set(range(40)) for t in a.TASKS)
    assert layouts("S", 0) != layouts("S", 4) and m["per_task"]["0"]["in_both"] == len(set(layouts("S", 0)) & set(range(20)))
    assert all(20 <= i < 40 for v in m["trained"].values() for i in v)
    o = a.match(made(range(20), range(20, 35), (), range(60, 90)))                          # O the larger: its first 35
    assert [int(x["name"].split("_l")[1][:3]) for x in o["train"]["O"] if x["name"].startswith("t0_")] == [*range(20), *range(60, 75)]
    assert m["train"]["S"][0]["src"].startswith("collect/")


def test_match_fails_if_one_task_has_too_few():
    c = made(range(20), range(20, 30), (), range(60, 70))
    assert a.match(c)["passes"]                                                              # exactly 30
    c["solved"]["retry"][8] = {20: (None, 96001, 0)}
    assert not a.match(c)["passes"]


def test_no_two_episodes_share_a_noise_and_seeds_are_valid():
    ids = [(t, i, n) for t in a.TASKS for i in a.SHARED for n, _ in a.draws("constant", t, i)]
    assert len({n for *_, n in ids}) == len(ids) == 4 * 60 * 24
    seeds = {episode_seed(s, i) for t in a.TASKS for i in a.SHARED for _, s in a.draws("constant", t, i)}
    assert max(seeds) < 2 ** 32                                # np.random.seed's limit
    evals = a.ids_of(a.EVAL_SEEDS) | {a.TRAINED_SEED, int(a.GUARD_SEED)}
    assert not evals & {s for st in ("first", "retry", "ordinary") for _, s in a.draws(st, 0, 0)}


# ---- the tests --------------------------------------------------------------------------------------------------------

def test_sign_flip_is_the_enumerated_probability():
    for d in ([3, -1, 2, 0, 1], [-2, -2, 1], [0, 0], [6, 6, 6, -5]):
        nz = [abs(x) for x in d if x]
        sums = [sum(s * x for s, x in zip(signs, nz)) for signs in product((1, -1), repeat=len(nz))]
        assert a.sign_flip_greater(d) == pytest.approx(sum(x >= sum(d) for x in sums) / len(sums))


KEYS = [(t, s) for t in a.TASKS for s in range(50)]


def evals(**up):
    """Base solves 1 of 2 everywhere; a policy named in ``up`` solves one more on that many states."""
    return {p: {k: 1 + (i < up.get(p, 0)) for i, k in enumerate(random.Random(0).sample(KEYS, 200))} for p in a.POLICIES}


def guard_of(change):
    return {p: {(t, s): int(s < 25 + (0 if p == "base" else change)) for t in a.OTHER_TASKS for s in range(50)} for p in a.S_POLICIES}


def test_rule():
    r = a.rule(evals(), None)
    assert not r["test1"]["passes"] and r["ten_tasks"] == "no: test 1 fails" and not r["test2"]["run"]
    r = a.rule(evals(S0=60, S1=60, S2=0), guard_of(0))
    assert r["test1"]["p"] < .05 and not r["test1"]["passes"]                   # one adapter not above the base
    r = a.rule(evals(S0=40, S1=40, S2=40), guard_of(0))
    for t in ("test1", "test2"):                                                 # 40 of 200 states gain 1 of 2: 10 +- 2.8 points
        lo, hi = r[t]["interval"]
        assert .06 < lo < .08 and .12 < hi < .14 and r[t]["gain"] == pytest.approx(.1)
    assert r["control_above_base"]["interval"] == (0, 0)
    assert r["test1"]["gain"] == pytest.approx(.1) and r["test2"]["passes"] and r["ten_tasks"] == "yes, with searched successes (S)"
    r = a.rule(evals(S0=40, S1=40, S2=40, O0=40, O1=40, O2=40), guard_of(0))
    assert not r["test2"]["passes"] and "not shown that the search" in r["reading"] and "(O)" in r["ten_tasks"]
    r = a.rule(evals(S0=20, S1=20, S2=20), guard_of(-2))                          # gain exactly 5 points, other tasks -4
    assert r["ten_tasks"].startswith("yes")
    assert r["guard"]["change"] == pytest.approx(-.04) and r["guard"]["totals"] == {"base": 150, "S0": 138, "S1": 138, "S2": 138}
    r = a.rule(evals(S0=20, S1=20, S2=19), guard_of(-3))
    assert r["ten_tasks"] == "no: the gain is under 5 points and the other tasks lose more than 5 points"
    assert a.rule(evals(S0=40, S1=40, S2=40), None)["ten_tasks"].startswith("open")


def test_the_gates_include_their_limits():
    def first(k):
        return a.first_gate({"solved": {"first": {t: [0] * (k if t == 0 else 0) for t in a.TASKS}}})["passes"]
    assert [first(k) for k in (59, 60, 132, 133)] == [False, True, True, False]            # 25% and 55% of 240
    up = dict(S0=40, S1=40, S2=40)
    lose = [a.rule(evals(**up), {p: {(t, s): int(p == "base" or i >= n) for i, (t, s) in
                                     enumerate((t, s) for t in a.OTHER_TASKS for s in range(50))} for p in a.S_POLICIES})
            ["guard"]["passes"] for n in (15, 16)]
    assert lose == [True, False]                                                           # 15 of 300 is 5 points


def test_bootstrap_interval():
    lo, hi = a.bootstrap_interval({k: 1 for k in KEYS}, 2, runs=100)
    assert lo == hi == .5
    lo, hi = a.bootstrap_interval({k: i % 2 for i, k in enumerate(KEYS)}, 1, runs=2000)
    assert .41 < lo < .45 and .55 < hi < .59                                     # 0.5 +- 1.96 x 0.5 / sqrt(200)


# ---- the notebook's own cells, run with a fake executor ----------------------------------------------------------------

POLICY = record({})["settings"]["policy_path"]


def build(tmp_path, ref="c" * 40):
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, "noise_reachability/build_broad_pilot_notebook.py", ref, str(out)], cwd=ROOT, check=True,
                   capture_output=True)
    return ["".join(c["source"]) for c in json.loads(out.read_text())["cells"] if c["cell_type"] == "code"]


class Kaggle:
    """Parses each command with its program's own parser and writes what the program would write."""

    def __init__(self, root, learn=.25, first=.4):
        self.root, self.learn, self.first, self.n, self.commands, self.budget = Path(root), learn, first, 0, [], None

    def chance(self, *key):
        return random.Random(repr(key)).random()

    def prov(self, folder, settings, **extra):
        folder.mkdir(parents=True, exist_ok=True)
        r = record({"n_action_steps": 10, "max_steps": 520, **settings, "policy_path": POLICY}) | {"git_dirty_sfbc": False} | extra
        with open(folder / "provenance.jsonl", "a") as f:
            f.write(json.dumps(r, default=str) + "\n")

    def run(self, cmd):
        self.commands.append(cmd)
        prog, argv = cmd.split(".py ", 1)
        argv = shlex.split(argv)
        if "layout_search" in prog:
            return self.layouts(ls.parse_args(argv))
        args = sfbc.parse_args(argv)
        d = vars(args)
        if args.stage == "train":
            names = sorted(p.name for p in Path(args.data_dir, "episodes").glob("*.npz"))
            assert args.mmap_dir and names
            self.prov(Path(args.output_dir), d | {"train_episodes": names})
            (Path(args.output_dir) / "adapter").mkdir()
            (Path(args.output_dir) / "adapter" / "run_config.json").write_text("{}")
            return 0
        out, name = Path(args.eval_output_dir), args.eval_policies
        lora = name == "lora"
        assert not lora or (Path(args.lora_dir) / "run_config.json").exists()
        self.prov(out, d | {"policy": name})
        for seed, s in product(sorted(a.ids_of(args.eval_seeds)), sorted(a.ids_of(args.eval_init_states))):
            gain = self.learn if lora and "/S" in args.lora_dir and args.task_id in a.TASKS else 0
            y = int(self.chance("e", args.task_id, seed, s) < .4 + gain)
            append_episode_row(out / f"per_episode_{name}.csv", {"task_id": args.task_id, "seed": seed, "init_state": s, "success": y, "steps": 9})
        return 0

    def layouts(self, args):
        out = Path(args.output_dir)
        assert Path(args.layout_file).name == f"task_{args.task_id}.npz"
        self.prov(out, {k: v for k, v in vars(args).items() if k != "layout_ids"}, layout_sha256=a.layout_sha(args.task_id))
        rows = a.read_episodes(out / "per_episode.csv", args.task_id)
        while (job := a.walk(args.stage, args.task_id, args.layout_ids, rows, args.target)["next"]) is not None:
            if self.budget is not None:
                if self.budget == 0:
                    return None                                              # the deadline
                self.budget -= 1
            layout, noise, seed = job
            y = int(self.chance("l", args.task_id, layout, seed) < (self.first if noise is None else .05))
            if y and args.record:
                f = out / "record" / "episodes" / a.record_name(layout, noise, seed)
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(b"npz")
            append_episode_row(out / "per_episode.csv", {"task_id": args.task_id, "seed": seed, "init_state": layout, "success": y, "steps": 9})
            rows[seed, layout] = y
        return 0


def session(cells, tmp_path, kaggle, number=0):
    """Run the notebook's helper and work cells as Kaggle would; returns their namespace."""
    root, ns = kaggle.root, {}
    (root / "logs").mkdir(parents=True, exist_ok=True)
    with open(root / "repo_commit.txt", "a") as f:
        f.write("c" * 40 + "\n")
    exec(cells[0][cells[0].index("import csv"):], ns)
    ns.update(OUT_ROOT=str(root), POLICY_PATH=POLICY, REPO=str(ROOT), PY="python", RUN_ENV={}, MMAP_DIR=str(tmp_path / "mmap"))

    class Done:
        returncode, stdout, stderr = 0, "sec_per_step=1.5", ""

    def sh(cmd, check=True, env=None):
        r = Done()
        if "analyze_broad_pilot.py" in cmd:
            try:
                r.returncode = a.main(shlex.split(cmd.split("analyze_broad_pilot.py ")[1]))
            except ValueError as e:
                print(e)
                r.returncode = 1
        elif "--stage train" in cmd:
            assert sfbc.parse_args(shlex.split(cmd.split(".py ")[1])).train_steps == 20
        return r

    def run_jobs(jobs, max_parallel, **_):
        assert {g for _, g in jobs.values()} <= {0, 1}
        out = {}
        for name, (cmd, _) in jobs.items():
            if name == "harness":
                write_harness(root, number)
                out[name] = 0
            else:
                out[name] = kaggle.run(cmd)
        return out
    helper = next(c for c in cells if "def run_stage(" in c).replace('"/tmp/train_data"', repr(str(tmp_path / "train_data")))
    exec(helper, ns)
    ns.update(sh=sh, run_jobs=run_jobs, CHECK_DONE=True, hours_left=lambda: 10.0)
    first = next(i for i, c in enumerate(cells) if "HARNESS_DONE = False" in c)
    for c in cells[first:-1]:
        exec(c.replace("/tmp/train_data", str(tmp_path / "train_data")), ns)
    return ns


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """One whole run over two sessions, the first cut in the middle of the collection."""
    tmp = tmp_path_factory.mktemp("pilot")
    cells, k = build(tmp), Kaggle(tmp / "broad_pilot")
    k.budget = 333
    ns = session(cells, tmp, k, 0)
    assert not ns["ALL_DONE"] and ns["FAILURE"] is None and ns["MATCHED"] is None
    k.budget = None
    ns = session(cells, tmp, k, 1)
    assert ns["ALL_DONE"] and ns["FAILURE"] is None
    return tmp, cells, k, ns


@pytest.fixture
def run(finished, tmp_path):
    import shutil
    return Path(shutil.copytree(finished[2].root, tmp_path / "run"))


def test_the_notebook_runs_the_whole_pilot(finished):
    _, _, k, _ = finished
    r = json.loads((k.root / "broad_pilot_report.txt.json").read_text())
    assert all(n == 400 for _, n in r["totals"].values()) and set(r["totals"]) == set(a.POLICIES)
    for folder, totals in (("eval", r["totals"]), ("trained", r["trained_layouts"]), ("guard", r["rule"]["guard"]["totals"])):
        for p, v in totals.items():                                            # counted again from the raw rows
            rows = [x.split(",") for f in (k.root / folder / p).rglob("*.csv") for x in f.read_text().splitlines()[1:]]
            assert (v if folder == "guard" else v[0]) == sum(x[3] == "1" for x in rows)
            assert len(rows) == {"eval": 400, "trained": 80, "guard": 300}[folder]
    assert sum(r["per_task"]["4"].values()) == sum(
        x.split(",")[3] == "1" for f in (k.root / "eval").glob("*/task_4/*/*.csv") for x in f.read_text().splitlines()[1:])
    assert r["base_failed_twice"]["base"] == 0 < r["base_failed_twice"]["S0"]
    assert r["rule"]["test1"]["passes"] and r["rule"]["test2"]["passes"] and r["rule"]["guard"]["change"] == 0
    assert r["rule"]["ten_tasks"] == "yes, with searched successes (S)"
    for v in r["collection"].values():
        assert v["first"] + v["retry"] + v["constant"] + v["unsolved"] == 60 and v["matched"] >= 30
        assert v["ordinary"] == v["retry"] + v["constant"]
    text = (k.root / "broad_pilot_report.txt").read_text()
    assert "test 1, S above the base" in text and "READING: broad distillation raises" in text


def test_interrupted_equals_uninterrupted_and_a_finished_run_starts_nothing(finished, tmp_path):
    tmp, cells, k, _ = finished
    k2 = Kaggle(tmp_path / "broad_pilot")
    session(cells, tmp_path, k2, 0)
    files = sorted(p.relative_to(k.root) for p in k.root.rglob("per_episode*.csv") if "harness" not in str(p))
    assert files and all((k.root / f).read_text() == (k2.root / f).read_text() for f in files)
    n = len(k2.commands)
    assert session(cells, tmp_path, k2, 1)["ALL_DONE"] and len(k2.commands) == n


def test_training_data_is_matched_and_every_listed_recording_exists(finished):
    _, _, k, ns = finished
    m = ns["MATCHED"]
    for t in a.TASKS:
        names = {arm: [x["name"] for x in m["train"][arm] if x["name"].startswith(f"t{t}_")] for arm in a.ARMS}
        layouts = {arm: [n.split("_l")[1][:3] for n in v] for arm, v in names.items()}
        assert len(names["S"]) == len(names["O"]) == m["per_task"][str(t)]["matched"]
        assert all(len(set(v)) == len(v) for v in layouts.values()) and all(int(i) < 60 for i in layouts["S"])
        assert all(n.split("_")[1] == "sampled" for n in names["O"])
        first = ns["json"].loads((k.root / "gate_first.json").read_text())["layouts"][str(t)]
        assert set(m["trained"][str(t)]) <= {i for part in first for i in part}      # layouts that failed first
    assert all((k.root / x["src"]).exists() for arm in a.ARMS for x in m["train"][arm])


def test_no_guard_when_test_1_fails_and_the_first_gate_stops_the_run(tmp_path):
    cells = build(tmp_path)
    k = Kaggle(tmp_path / "x" / "broad_pilot", learn=0)
    ns = session(cells, tmp_path / "x", k)
    assert ns["ALL_DONE"] and not (k.root / "guard").exists()
    assert "TEN TASKS: no: test 1 fails" in (k.root / "broad_pilot_report.txt").read_text()
    k = Kaggle(tmp_path / "y" / "broad_pilot", first=.9)
    ns = session(cells, tmp_path / "y", k)
    assert ns["FAILURE"] == "the first gate failed" and not (k.root / "collect" / "retry").exists()


def change(f, **settings):
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    for key, v in settings.items():
        (rows[-1] if key in rows[-1] else rows[-1]["settings"])[key] = v
    f.write_text("".join(json.dumps(x) + "\n" for x in rows))


@pytest.mark.parametrize("where, settings, match", [
    ("harness/session1", {"action_offset_scale": 1.0}, "harness settings"),
    ("harness/session0", {"family": "sampled"}, "harness settings"),
    ("collect/first/task_0/part0", {"lora_dir": "x"}, "adapter"),
    ("collect/first/task_4/part1", {"layouts": "0-29"}, "layouts"),
    ("collect/retry/task_6/part0", {"layout_sha256": "0"}, "layout file"),
    ("collect/ordinary/task_8/part0", {"target": 1}, "target"),
    ("collect/first/task_0/part0", {"record": 0}, "recording"),
    ("runs/S1", {"train_steps": 2000}, "training settings"),
    ("runs/O1", {"seed": 2}, "training seed"),
    ("runs/O2", {"train_episodes": ["a"]}, "matched list"),
    ("eval/S0/task_0/part0", {"lora_dir": "runs/O0/adapter"}, "policy"),
    ("eval/base/task_0/part1", {"eval_seeds": "1"}, "evaluation episodes"),
    ("eval/O0/task_4/part1", {"lora_other_tasks": 1}, "lora_other_tasks"),
    ("trained/S2/task_0", {"layouts": "1"}, "layouts"),
    ("trained/S2/task_4", {"lora_dir": None}, "adapter"),
    ("guard/S0/task_1", {"lora_other_tasks": 0}, "lora_other_tasks"),
    ("guard/base/task_9", {"n_action_steps": 1}, "n_action_steps"),
    ("eval/S0/task_0/part0", {"git_dirty": True}, "dirty"),
    ("eval/S0/task_0/part0", {"git_dirty_sfbc": True}, "dirty"),
    ("eval/S0/task_0/part0", {"gpus": ["Tesla T4", "A100"]}, "GPUs"),
    ("eval/S0/task_0/part0", {"git_commit": "d"}, "2 commits"),
    ("eval/S0/task_0/part0", {"gpus": ["A100"]}, "GPUs"),
])
def test_wrong_settings_are_refused(run, where, settings, match):
    change(run / where / "provenance.jsonl", **settings)
    with pytest.raises(ValueError, match=match):
        a.analyse(run)


def test_records_in_unexpected_folders_are_refused(run):
    import shutil
    for source, folder in (("collect/first/task_0/part0", "collect/first/task_0/part2"), ("eval/S0/task_0/part0", "eval/S0/task_0/part2"),
                           ("eval/S0/task_0/part0", "eval/S0/task_1/part0"), ("trained/S0/task_0", "trained/O0/task_0"),
                           ("guard/S0/task_1", "guard/S0/task_0"), ("runs/S0", "other/S0"), ("runs/S0", "runs/Sx")):
        shutil.copytree(run / source, run / folder)
        with pytest.raises(ValueError, match="provenance"):
            a.analyse(run)
        shutil.rmtree(run / folder)
    a.analyse(run)


@pytest.mark.parametrize("edit, match", [
    (lambda r: (r / "trained/S0/task_6/provenance.jsonl").unlink(), "no record"),
    (lambda r: (r / "gate_match.json").write_text("{}"), "gate_match"),
    (lambda r: (r / "eval/S0/task_0/part0/per_episode_lora.csv").write_text("task_id,seed,init_state,success,steps\n"), "0 of 50"),
    (lambda r: open(r / "eval/S0/task_0/part0/per_episode_lora.csv", "a").write("0,95000,49,1,5\n"), "1 others"),
    (lambda r: open(r / "collect/first/task_0/part0/per_episode.csv", "a").write("0,96001,0,1,5\n"), "stopping rule"),
    (lambda r: open(r / "collect/first/task_0/part0/per_episode.csv", "a").write("4,96001,0,1,5\n"), "foreign"),
    (lambda r: write_harness(r, 0, flip=2), "harness"),
])
def test_broken_runs_are_refused(run, edit, match):
    edit(run)
    with pytest.raises(ValueError, match=match):
        a.analyse(run)


def test_a_session_on_another_stack_stops_at_its_harness(run):
    gate = ["--root", str(run), "--gate", "harness"]
    assert a.main(gate) == 0
    f = run / "harness" / "session1" / "provenance.jsonl"
    good = f.read_text()
    for settings, match in (({"packages": {"torch": "other"}}, "2 package sets"), ({"git_commit": "d"}, "2 commits"), ({"gpus": []}, "GPUs"),
                            ({"git_dirty": True}, "dirty"), ({"policy_path": "x"}, "2 policy paths")):
        change(f, **settings)
        with pytest.raises(ValueError, match=match):
            a.main(gate)
        f.write_text(good)


def test_wrong_settings_stop_the_run_before_training_and_before_the_guard(run):
    change(run / "collect/first/task_0/part0/provenance.jsonl", record=0)
    for gate in ("match", "main"):
        with pytest.raises(ValueError, match="recording"):
            a.main(["--root", str(run), "--gate", gate])
    a.main(["--root", str(run), "--gate", "harness"])                    # a setting is not the session's stack


def test_training_steps_are_those_of_the_listed_episodes(run):
    m = json.loads((run / "gate_match.json").read_text())
    got = a.train_steps_per_arm(run, m)
    assert got == {arm: {str(t): 9 * m["per_task"][str(t)]["matched"] for t in a.TASKS} for arm in a.ARMS}
    x = next(x for x in m["train"]["S"] if "_repeat_" in x["name"])                # a longer searched episode counts in S only
    layout, seed = x["name"].split("_l")[1].removesuffix(".npz").split("_seed")
    f = (run / x["src"]).parents[2] / "per_episode.csv"
    t = x["name"][1:].split("_")[0]
    old = f"{t},{seed},{int(layout)},1,9"
    assert f.read_text().count(old) == 1
    f.write_text(f.read_text().replace(old, f"{t},{seed},{int(layout)},1,109"))
    new = a.train_steps_per_arm(run, m)
    assert new["S"][t] == got["S"][t] + 100 and new["O"] == got["O"]


def test_a_failed_nvidia_smi_call_is_repeated(monkeypatch):
    from types import SimpleNamespace

    from vla_core import provenance as prov
    bad, good = SimpleNamespace(returncode=9, stdout=""), SimpleNamespace(returncode=0, stdout="Tesla T4\nTesla T4\n")
    answers = [bad, bad, good]
    monkeypatch.setattr(prov.subprocess, "run", lambda *_, **__: answers.pop(0))
    assert prov.gpu_names(wait_s=0) == ["Tesla T4", "Tesla T4"] and not answers
    answers += [bad] * 5
    assert prov.gpu_names(attempts=4, wait_s=0) == [] and len(answers) == 1


def test_too_little_space_for_the_images_stops_the_run_before_the_collection(tmp_path, monkeypatch):
    import shutil
    from types import SimpleNamespace
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=29e9))
    with pytest.raises(AssertionError, match="/tmp"):
        session(build(tmp_path), tmp_path, Kaggle(tmp_path / "broad_pilot"))


def test_every_folder_that_ran_needs_a_record_and_one_that_had_no_work_does_not(tmp_path):
    def folders(c, m, guard):
        """The folders asked for, found by adding each one that check_complete misses."""
        root, found = tmp_path / str(len(list(tmp_path.iterdir()))), set()
        root.mkdir()
        while True:
            try:
                a.check_complete(root, c, m, guard)
                return found
            except ValueError as e:
                d = Path(str(e).split("no record in ")[1])
                assert d not in found
                found.add(d)
                d.mkdir(parents=True)
                (d / "provenance.jsonl").write_text("{}\n")
    full = {"layouts": {s: {t: [0, 1, 2, 3] for t in a.TASKS} for s in a.STAGES}, "target": {t: 2 for t in a.TASKS}}
    m = {"trained": {str(t): [1] for t in a.TASKS}}
    n = len(a.TASKS) * sum(a.PARTS[s] for s in a.STAGES) + len(a.ADAPTERS) + len(a.POLICIES) * 8 + len(a.S_POLICIES) * 4
    assert len(folders(full, m, False)) == n and len(folders(full, m, True)) == n + len(a.S_POLICIES) * 6
    # task 8: every first draw succeeds, so no search, no control and no hard layout to evaluate
    easy = {"layouts": {s: dict(v) for s, v in full["layouts"].items()}, "target": full["target"] | {8: 0}}
    easy["layouts"]["retry"][8] = easy["layouts"]["constant"][8] = []
    got = folders(easy, {"trained": m["trained"] | {"8": []}}, False)
    left = a.PARTS["retry"] + a.PARTS["constant"] + a.PARTS["ordinary"] + len(a.S_POLICIES)
    assert len(got) == n - left and not [d for d in got if d.parts[-2:] == ("S0", "task_8") and "trained" in d.parts]
    assert a.load_once(tmp_path, "trained", "base", (8,), lambda t: set()) == {}


def test_collection_arguments():
    base = ["--task_id", "0", "--layouts", "0-2", "--layout_file", "f", "--output_dir", "o"]
    for bad in (["--stage", "ordinary"], ["--stage", "first", "--target", "3"], ["--stage", "first", "--lora_dir", "x"], ["--stage", "trained"]):
        with pytest.raises(SystemExit):
            ls.parse_args(bad + base)


def test_collection_needs_its_arguments_and_defaults_are_the_protocol():
    full = {"--stage": "first", "--task_id": "0", "--layouts": "0-2", "--layout_file": "f", "--output_dir": "o"}
    args = ls.parse_args([x for kv in full.items() for x in kv])
    assert (args.record, args.frame_stride, args.n_action_steps, args.max_steps, args.max_episodes_per_process) == (1, 2, 10, 520, 10)
    for missing in full:
        with pytest.raises(SystemExit):
            ls.parse_args([x for k, v in full.items() if k != missing for x in (k, v)])


def test_the_wrapper_check_knows_that_task_8s_scene_varies(tmp_path):
    from types import SimpleNamespace
    cell = next(c for c in build(tmp_path) if "CHECK_DONE = True" in c)
    for bad in (None, 4):
        commands, failures = {}, []

        def sh(cmd, **_):
            t = int(cmd.split("--task_id ")[1].split()[0])
            commands[t] = cmd
            return SimpleNamespace(returncode=int(t == bad))
        ns = {"sh": sh, "fail": failures.append, "TASKS": a.TASKS, "REPO": "r", "PY": "p", "POLICY_PATH": POLICY, "N_ACTION_STEPS": 10, "RUN_ENV": {}}
        exec(cell, ns)
        assert set(commands) == set(a.TASKS) and {t for t, c in commands.items() if c.endswith(" --n_action_steps 10 --scene_varies")} == {8}
        assert ns["CHECK_DONE"] == (bad is None) and len(failures) == (bad is not None)


def test_the_notebook_runs_every_test_file_once_and_stops_if_a_part_fails(tmp_path):
    cell = next(c for c in build(tmp_path) if "RUN_ENV = dict(os.environ" in c)
    part = cell[cell.index("PARTS = ["):cell.index("r = sh(")].replace("/tmp/tests", f"{tmp_path}/tests")
    (tmp_path / "repo" / "tests").mkdir(parents=True)
    for i in range(9):
        (tmp_path / "repo" / "tests" / f"test_{i}.py").write_text("def test_a():\n    assert True\n" + "#" * i)
    import glob
    import os
    ns = {"glob": glob, "os": os, "subprocess": subprocess, "Path": Path, "REPO": str(tmp_path / "repo"), "PY": sys.executable, "RUN_ENV": dict(os.environ)}
    exec(part, ns)
    assert sorted(x for p in ns["PARTS"] for x in p) == sorted(map(str, (tmp_path / "repo" / "tests").glob("*.py")))
    (tmp_path / "repo" / "tests" / "test_5.py").write_text("def test_a():\n    assert False\n")
    with pytest.raises(AssertionError, match="tests failed"):
        exec(part, ns)


def test_an_unpinned_notebook_refuses_to_run(tmp_path):
    assert 'assert REPO_REF != "SET_AFTER_COMMIT"' in build(tmp_path, "SET_AFTER_COMMIT")[0]


# ---- the search loop with a fake simulator and policy ------------------------------------------------------------------

def test_search_loop_records_successes_and_resumes(tmp_path, monkeypatch):
    import types

    import deep_noise_search as d
    import vla_core.evaluation as ev
    from rollout_data import load_episode
    from test_self_filtered_bc import fake_env_obs
    installed, log = [], []
    monkeypatch.setattr(d, "install_fixed_noise", lambda p, z: installed.append(z))
    monkeypatch.setattr(d, "uninstall_fixed_noise", lambda p: installed.clear())
    rng = np.random.default_rng(0)
    base = types.SimpleNamespace(policy=types.SimpleNamespace(config=types.SimpleNamespace(chunk_size=50, max_action_dim=32)),
                                 reset=lambda: None, act=lambda obs, task: (np.zeros(7, np.float32), fake_env_obs(rng)))

    def run_episode(env, layout, seed, act, max_steps):
        log.append((layout, seed, len(installed)))
        if installed:
            assert np.allclose(installed[0], d.make_noise("repeat", seed, 50, 32))
        for _ in range(3):
            act(None)
        return {"success": layout == 7 and seed == 300_000 + 24 * 7 + 1, "steps": 3}
    monkeypatch.setattr(ev, "run_episode", run_episode)
    args = ls.parse_args(["--stage", "constant", "--task_id", "0", "--layouts", "7,9", "--layout_file", "f", "--output_dir", str(tmp_path)])
    env, path = types.SimpleNamespace(task_description="do it"), tmp_path / "per_episode.csv"
    calls = 0
    while True:
        calls += 1
        if ls.run(args, env, base, a.read_episodes(path, 0), path):
            break
    assert calls == 3 and len(log) == 26 and all(n == 1 for *_, n in log) and not installed     # 10, 10, 6 episodes
    saved = list((tmp_path / "record" / "episodes").glob("*.npz"))
    assert [p.name for p in saved] == ["repeat_l007_seed300169.npz"]
    meta = load_episode(saved[0])["meta"]
    assert meta["init_state"] == 7 and meta["noise_id"] == 300_169 and meta["noise_family"] == "repeat" and meta["task"] == "do it" and meta["success"] is True
    sfbc.check_episode_metas([meta], sfbc.parse_args(["--stage", "train", "--task_id", "0", "--task_ids", "0,4,6,8"]))


def test_memory_mapped_training_samples_equal_those_in_ram(tmp_path):
    import torch
    from rollout_data import RolloutDataset
    from test_self_filtered_bc import save_fake_episodes
    save_fake_episodes(tmp_path, [(10, True), (11, True)])
    paths = sorted((tmp_path / "episodes").glob("*.npz"))
    ram, disk = RolloutDataset(paths, 5), RolloutDataset(paths, 5, mmap_dir=tmp_path / "m")
    again = RolloutDataset(paths, 5, mmap_dir=tmp_path / "m")
    assert isinstance(disk.episodes[0]["image"], np.memmap) and len(list((tmp_path / "m").glob("*.npy"))) == 4
    for ds in (disk, again):
        assert len(ds) == len(ram) > 0
        for i in range(len(ram)):
            assert all(torch.equal(x, y[k]) if torch.is_tensor(x) else x == y[k] for y in [ds[i]] for k, x in ram[i].items())


def test_an_adapter_runs_on_another_task_only_when_asked(tmp_path):
    from test_sfbc_multitask import COMMON
    for extra, error, match in (([], SystemExit, "trained on tasks"),
                                (["--lora_other_tasks", "1"], AttributeError, "policy")):     # past the checks: no base here
        args = sfbc.parse_args(["--stage", "eval", "--task_id", "1"] + extra + COMMON)
        config = {k: getattr(args, k) for k in sfbc.BASE_KEYS} | {"task_id": 0, "task_ids": [0, 4, 6, 8]}
        (tmp_path / "run_config.json").write_text(json.dumps(config))
        with pytest.raises(error, match=match):
            sfbc.attach_lora(None, tmp_path, args)
