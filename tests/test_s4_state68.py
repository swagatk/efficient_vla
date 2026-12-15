"""Stage 2 S4 follow-up on 6/8: the grasp/stage rule, the refusals, the step log and the notebook."""
import ast
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "noise_reachability"))
sys.path.insert(0, str(ROOT / "self_filtered_bc"))
import analyze_s4_state68 as a  # noqa: E402
import analyze_step16 as s16  # noqa: E402
import record_s4_state68 as rec  # noqa: E402
from analyze_step15 import parse_ids  # noqa: E402

PLATE = (0.5, 0.0, 0.9)


def track(n=200, close=(50, 90), lift=None, down=None, down_xy=(0.5, 0.0), rise=0.05):
    """Gripper closed over ``close``; the mug rises at ``lift`` and is back at start height at ``down``, at down_xy."""
    act = np.full((n, 7), -1.0)
    if close:
        act[close[0]:close[1], 6] = 1.0
    mug = np.tile([0.0, 0.0, 0.9], (n, 1))
    if lift is not None:
        mug[lift:, 2] += rise
    if down is not None:
        mug[down:] = (*down_xy, 0.9)
    return act, mug, np.tile(PLATE, (n, 1))


def test_closed_runs_must_last_longer_than_five_steps():
    g = -np.ones(40)
    g[3:8] = 1           # 5 steps: too short
    g[20:26] = 1         # 6 steps
    g[34:] = 1           # open-ended, 6 steps
    assert a.closed_runs(g) == [(20, 26), (34, 40)]


@pytest.mark.parametrize("lift,missed", [(60, False), (90, False), (91, True), (None, True)])
def test_missed_is_no_rise_within_40_steps_of_the_first_closing(lift, missed):
    assert a.classify(*track(lift=lift), False)["missed"] is missed


def test_rise_must_exceed_three_cm():
    assert a.classify(*track(lift=60, rise=0.0299), False)["stage"] == "never lifted"
    assert a.classify(*track(lift=60, rise=0.0301), False)["stage"] == "lifted, not on plate"


def test_stages():
    assert a.classify(*track(lift=60, down=120), False)["stage"] == "mug placed, pudding not"
    assert a.classify(*track(lift=60, down=120, down_xy=(0.551, 0.0)), False)["stage"] == "lifted, not on plate"
    assert a.classify(*track(lift=60, down=120, down_xy=(0.549, 0.0)), False)["stage"] == "mug placed, pudding not"
    assert a.classify(*track(lift=60, down=120), True)["stage"] == "success"
    act, mug, plate = track(lift=60)     # over the plate but still held up is not placed
    mug[100:, :2] = PLATE[:2]
    assert a.classify(act, mug, plate, False)["stage"] == "lifted, not on plate"
    none = a.classify(*track(close=None), False)
    assert none["missed"] and none["first_close"] is None


def make_run(tmp_path, flip=0, gpu="Tesla T4", dirty=False):
    """A run and an S4 table: O holds its first grasp and succeeds, N misses it and never lifts the mug."""
    run, s4 = tmp_path / "run", tmp_path / "s4"
    left = flip
    for p in a.POLICIES:
        ok = p[0] == "O"
        old = s4 / "eval" / p / "task_6" / "part0"
        old.mkdir(parents=True)
        rows = []
        for j, part in enumerate(a.SEED_PARTS):
            d = run / "record68" / p / f"part{j}"
            (d / "episodes").mkdir(parents=True)
            lo, hi = map(int, part.split("-"))
            new = []
            for s in range(lo, hi + 1):
                act, mug, plate = track(lift=60 if ok else None, down=120 if ok else None)
                np.savez(d / "episodes" / f"seed{s}.npz", actions=act, names=[a.PLATE, a.MUG],
                         objects=np.stack([plate, mug], axis=1))
                new.append([6, s, 8, int(ok), 200])
                steps = 200
                if left:
                    steps, left = 199, left - 1
                rows += [[6, s, 8, int(ok), steps], [6, s, 12, 0, 520]]
            write(d / "per_episode_lora.csv", new)
            (d / "provenance.jsonl").write_text(json.dumps(
                {"git_commit": "c" * 40, "git_dirty": dirty, "git_dirty_self_filtered_bc": False, "gpus": [gpu, gpu],
                 "settings": {"seeds": part, "lora_dir": f"/kaggle/input/x/stage2_s4/runs/{p}/adapter"}}) + "\n")
        write(old / "per_episode_lora.csv", rows)
    harness_session(run, 0)
    return run, s4


def harness_session(run, k, flip=0):
    """Step 16's committed 7/38 harness rows, the first ``flip`` of them changed."""
    import analyze_step16 as s16
    old = s16.committed_harness(s16.STEP15)
    d = run / "s4_harness" / "harness" / f"session{k}"
    d.mkdir(parents=True)
    rows = [[7, e[0] if isinstance(e, tuple) else e, 38, *v] for e, v in old.items()]
    write(d / f"per_episode_repeat_state{s16.HARNESS_STATE}.csv", [r[:3] + [r[3], r[4] + (i < flip)] for i, r in enumerate(rows)])


def write(path, rows):
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([["task_id", "seed", "init_state", "success", "steps"], *rows])


def test_a_reproduced_run_is_read_per_arm(tmp_path):
    r = a.analyse(*make_run(tmp_path))
    assert r["same"] == 192 and r["read"]
    assert r["arms"]["O"]["success"] == 96 and r["arms"]["O"]["missed"] == 0
    n = r["arms"]["N"]
    assert (n["n"], n["missed"], n["fail_missed"], n["fail_held"], n["missed_lifted_later"]) == (96, 96, 96, 0, 0)
    assert "mostly follow a missed first grasp" in a.format_report(r)


@pytest.mark.parametrize("flip,read", [(16, True), (17, False)])
def test_fewer_than_176_reproduced_episodes_are_not_read(tmp_path, flip, read):
    r = a.analyse(*make_run(tmp_path, flip=flip))
    assert r["same"] == 192 - flip and r["read"] is read
    assert ("not S4's episodes" in a.format_report(r)) is not read


def reading(o_missed, held, missed):
    arm = {"n": 96, "success": 0, "missed_success": 0, "missed_lifted_later": 0, "stages": {}}
    r = {"commit": "c", "same": 192, "episodes": 192, "read": True, "policies": {},
         "arms": {"O": dict(arm, missed=o_missed, fail_missed=0, fail_held=0),
                  "N": dict(arm, missed=missed, fail_missed=missed, fail_held=held)}}
    return "mostly follow" in a.format_report(r)


def test_the_reading_needs_a_majority_and_more_misses_than_o():
    assert reading(10, 40, 41)
    assert not reading(10, 40, 40)       # half is not "most"
    assert not reading(41, 40, 41)       # N must miss more often than O


def test_refusals(tmp_path):
    with pytest.raises(ValueError, match="GPUs"):
        a.analyse(*make_run(tmp_path / "gpu", gpu="Tesla P100"))
    with pytest.raises(ValueError, match="clean commit"):
        a.analyse(*make_run(tmp_path / "dirty", dirty=True))
    run, s4 = make_run(tmp_path / "missing")
    f = run / "record68/N1/part2/per_episode_lora.csv"
    f.write_text("\n".join(f.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(ValueError, match="31 of 32"):
        a.analyse(run, s4)
    run, s4 = make_run(tmp_path / "short")
    f = run / "record68/O0/part0/episodes/seed16.npz"
    z = dict(np.load(f))
    np.savez(f, **{**z, "objects": z["objects"][:-1]})
    with pytest.raises(ValueError, match="logged steps"):
        a.analyse(run, s4)


def test_s4s_committed_table_is_the_reference():
    got = {p: sum(x[0] for x in a.rows_of(a.S4_RUN / "eval" / p / "task_6").values()) for p in a.POLICIES}
    assert got == {"O0": 17, "O1": 19, "O2": 14, "N0": 2, "N1": 1, "N2": 4}


def test_the_step_log_keeps_the_policys_action_and_round_trips(tmp_path):
    import torch

    class Base:
        def act(self, obs, task):
            return np.arange(7, dtype=np.float32) + obs, {"observation.state": torch.ones(1, 8) * obs}

    class Sim:
        obj_body_id = {"plate_1": 1, "porcelain_mug_1": 0}

        class sim:
            class data:
                body_xpos = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])

    import vla_core.envs as envs
    log = rec.StepLog(None, Base(), "t")
    real, envs.task_sim = envs.task_sim, lambda env: Sim
    try:
        for k in range(3):
            assert np.array_equal(log.choose(k), np.arange(7) + k)
            log.on_step(None)
            Sim.sim.data.body_xpos = Sim.sim.data.body_xpos + 1     # the log must hold copies
    finally:
        envs.task_sim = real
    log.save(tmp_path / "episodes/seed1.npz", {"seed": 1})
    z = np.load(tmp_path / "episodes/seed1.npz")
    assert list(z["names"]) == ["plate_1", "porcelain_mug_1"] and z["objects"].shape == (3, 2, 3)
    assert np.allclose(z["objects"][:, 1, 0], [0.1, 1.1, 2.1]) and np.allclose(z["state"][:, 0], [0, 1, 2])


def test_notebook_settings_and_commands(tmp_path):
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, "noise_reachability/build_s4_state68_notebook.py", "SET_AFTER_COMMIT", str(out)],
                   cwd=ROOT, check=True, capture_output=True)
    cells = ["".join(c["source"]) for c in json.loads(out.read_text())["cells"] if c["cell_type"] == "code"]
    for c in cells:
        ast.parse(c)
    ns = {}
    exec(cells[0].split("print(f\"S4 state")[0].replace(
        'assert REPO_REF != "SET_AFTER_COMMIT", "this notebook has no reviewed commit yet"', ""), ns)
    assert ns["TASKS"] == [6] and ns["SEED_PARTS"] == list(a.SEED_PARTS) and ns["N_ACTION_STEPS"] == rec.N_ACTION_STEPS
    assert (ns["HARNESS_TASK"], ns["HARNESS_STATE"]) == (s16.HARNESS_TASK, s16.HARNESS_STATE)
    assert parse_ids(ns["HARNESS_SPEC"]) == list(s16.HARNESS_IDS)
    assert ns["OUT_NAME"] == "s4_state68" and "= \"\n      f\"192 episodes" in cells[0]
    jobs = next(c for c in cells if "record_s4_state68.py" in c)
    flags = set(re.findall(r"--(\w+)", jobs))
    args = rec.parse_args([x for f in sorted(flags) for x in (f"--{f}", "1")])
    assert flags == {"lora_dir", "policy_path", "seeds", "output_dir"} and args.max_episodes_per_process == 10
    assert '{OUT_ROOT}/record68/{name}/part{j}' in jobs
    assert sum(len(range(int(p.split("-")[0]), int(p.split("-")[1]) + 1)) for p in a.SEED_PARTS) == len(a.SEEDS) == 32


def test_first_close_and_lift_steps():
    c = a.classify(*track(lift=60, down=120), False)
    assert (c["first_close"], c["lift"]) == (50, 60)


def test_summary_of_mixed_episodes():
    def ep(missed, lift, stage):
        return {"missed": missed, "first_close": 50, "lift": lift, "stage": a.STAGES[stage]}
    r = a.summary([ep(True, None, 0), ep(True, 100, 1), ep(True, 100, 3), ep(False, 60, 2), ep(False, 60, 3), ep(False, 60, 3)])
    assert (r["n"], r["success"], r["missed"], r["fail_missed"], r["fail_held"]) == (6, 3, 3, 2, 1)
    assert (r["missed_success"], r["missed_lifted_later"]) == (1, 2)
    assert list(r["stages"].values()) == [1, 1, 1, 3]


def test_one_wrong_gpu_of_two_is_refused(tmp_path):
    run, s4 = make_run(tmp_path)
    f = run / "record68/N2/part3/provenance.jsonl"
    f.write_text(f.read_text().replace('["Tesla T4", "Tesla T4"]', '["Tesla T4", "Tesla P100"]'))
    with pytest.raises(ValueError, match="GPUs"):
        a.analyse(run, s4)


def test_command_line_exit_codes_and_files(tmp_path, monkeypatch):
    for flip, code in ((0, 0), (17, 1)):
        run, s4 = make_run(tmp_path / str(flip), flip=flip)
        monkeypatch.setattr(a.analyse, "__defaults__", (s4,))
        assert a.main(["--root", str(run), "--out", str(run / "r.txt")]) == code
        assert "READING" in (run / "r.txt").read_text() and json.loads((run / "r.txt.json").read_text())["episodes"] == 192
    with pytest.raises(SystemExit):
        a.main([])


def test_recorder_runs_s4s_episodes_resumes_and_asks_to_be_called_again(tmp_path, monkeypatch):
    import torch

    import self_filtered_bc as sf
    import vla_core.envs as envs
    import vla_core.evaluation as ev
    import vla_core.provenance as prov
    seen = {"episodes": [], "resets": 0, "closed": 0}

    class Env:
        task_description = "the task"

        def close(self):
            seen["closed"] += 1

    class Base:
        def reset(self):
            seen["resets"] += 1

        def act(self, obs, task):
            assert task == "the task"
            return np.zeros(7), {"observation.state": torch.zeros(1, 8)}

    class Sim:
        obj_body_id = {"plate_1": 0}

        class sim:
            class data:
                body_xpos = np.zeros((1, 3))

    def make(args, hard_reset=False):
        seen["setup"] = (args.task_id, args.n_action_steps, args.max_steps, args.policy_path, hard_reset)
        return Env(), Base(), None

    def run_episode(env, state, seed, choose, max_steps, on_step):
        seen["episodes"].append((state, seed, max_steps))
        for _ in range(4):
            choose({})
            on_step(None)
        return {"success": seed == 17, "steps": 4}

    monkeypatch.setattr(sf, "require_mujoco_patch", lambda: None)
    monkeypatch.setattr(sf, "make_env_and_base", make)
    monkeypatch.setattr(sf, "attach_lora", lambda base, path, args: seen.update(lora=path))
    monkeypatch.setattr(ev, "run_episode", run_episode)
    monkeypatch.setattr(envs, "task_sim", lambda env: Sim)
    monkeypatch.setattr(prov, "collect", lambda root, settings: {"settings": settings, "root": root})
    cmd = ["--lora_dir", "L", "--policy_path", "P", "--seeds", "16-18", "--output_dir", str(tmp_path / "x/y"),
           "--max_episodes_per_process", "2"]
    assert rec.main(cmd) == 3 == sf.EXIT_MORE_EPISODES
    assert seen["setup"] == (6, 10, 520, "P", True) and seen["lora"] == "L"
    assert rec.main(cmd) == 0                                    # the third episode
    assert seen["episodes"] == [(8, 16, 520), (8, 17, 520), (8, 18, 520)] and seen["resets"] == 3 and seen["closed"] == 2
    assert rec.main(cmd) == 0 and len(seen["episodes"]) == 3     # nothing left: no environment, no new record
    assert (tmp_path / "x/y/per_episode_lora.csv").read_text().split() == [
        "task_id,seed,init_state,success,steps", "6,16,8,0,4", "6,17,8,1,4", "6,18,8,0,4"]
    lines = [json.loads(x) for x in (tmp_path / "x/y/provenance.jsonl").read_text().splitlines()]
    assert len(lines) == 2 and lines[0]["root"] == str(ROOT) and lines[0]["settings"]["seeds"] == "16-18"
    assert {"git_dirty_self_filtered_bc", "git_dirty_vla_core", "git_dirty_noise_reachability"} <= set(lines[0])
    assert sorted(f.name for f in (tmp_path / "x/y/episodes").iterdir()) == ["seed16.npz", "seed17.npz", "seed18.npz"]
    assert np.load(tmp_path / "x/y/episodes/seed17.npz")["state"].shape == (4, 8)
    for flag in ("--lora_dir", "--policy_path", "--seeds", "--output_dir"):
        i = cmd.index(flag)
        with pytest.raises(SystemExit):
            rec.parse_args(cmd[:i] + cmd[i + 2:])


@pytest.mark.parametrize("flip,ok", [(1, True), (2, False)])
def test_every_harness_session_must_reproduce_11_of_12(tmp_path, flip, ok):
    run, s4 = make_run(tmp_path)
    harness_session(run, 1, flip=flip)
    if ok:
        assert a.analyse(run, s4)["read"]
    else:
        with pytest.raises(ValueError, match="harness"):
            a.analyse(run, s4)


def test_s4s_harness_gate_passes_with_this_runs_records_beside_it(tmp_path):
    """A resumed session: record68/ holds provenance records, and the gate runs on the harness folder only."""
    import analyze_stage2_s4 as s4a
    run, _ = make_run(tmp_path)
    src = ROOT / "week6/noise_reachability_stage2_s4_kaggle/run/harness/session0"
    d = run / "s4_harness/harness/session0"
    for f in ("per_episode_repeat_state38.csv", "provenance.jsonl"):
        (d / f).write_bytes((src / f).read_bytes())
    assert s4a.main(["--root", str(run / "s4_harness"), "--gate", "harness"]) == 0
    with pytest.raises(ValueError, match="unexpected folder"):
        s4a.main(["--root", str(run), "--gate", "harness"])


def test_notebook_harness_runs_in_its_own_folder(tmp_path):
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, "noise_reachability/build_s4_state68_notebook.py", "SET_AFTER_COMMIT", str(out)],
                   cwd=ROOT, check=True, capture_output=True)
    cells = ["".join(c["source"]) for c in json.loads(out.read_text())["cells"] if c["cell_type"] == "code"]
    helpers = next(c for c in cells if "def run_jobs" in c)
    assert helpers.rstrip().endswith('--root {HARNESS_ROOT}"') and 'HARNESS_ROOT = f"{OUT_ROOT}/s4_harness"' in helpers
    harness = next(c for c in cells if "HARNESS_DONE = False" in c)
    assert 'out = f"{HARNESS_ROOT}/harness/session{SESSION}"' in harness and "{OUT_ROOT}/harness" not in harness


def test_recorder_refuses_zero_episodes_per_process(tmp_path):
    with pytest.raises(SystemExit):
        rec.main(["--lora_dir", "L", "--policy_path", "P", "--seeds", "16", "--output_dir", str(tmp_path),
                  "--max_episodes_per_process", "0"])
