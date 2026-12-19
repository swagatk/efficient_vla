"""noise_reachability/build_colab_pi05_main_notebook.py: the notebook's cells, run for real from the resume cell to the end
against a fake program that writes what deep_noise_search.py, eval_noise_selection.py, check_scene.py and
check_step5a.py write (no simulator, no pi0.5). Checks that the cells and analyze_pi05_main.py's gates fit together:
every stage's jobs, folders and flags, a second session that resumes, an unfinished harness set aside, a harness that
does not repeat, a failed wrapper check, weights that did not load, out of time, fewer than 4 selected."""
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_pi05_main as m  # noqa: E402

FAKE = r'''
import argparse, csv, json, os, sys
from pathlib import Path
mode, rest = sys.argv[1], sys.argv[2:]
p = argparse.ArgumentParser()
for k in ("--policy_path", "--rename_map", "--n_action_steps", "--task_id", "--init_state", "--family", "--noise_ids",
          "--output_dir", "--policies", "--init_states", "--seeds"):
    p.add_argument(k)
a = p.parse_args(rest)
assert a.rename_map == "{}" and a.n_action_steps == "10", (a.rename_map, a.n_action_steps)
t = int(a.task_id)
if mode == "step5a":
    assert t == 0 and a.output_dir is None
    print("All keys loaded successfully!")
    if os.environ.get("FAKE_STEP5A_FAIL"):
        print("[check] FAIL the base's own noise, fixed, gives its chunk")
        print("[check] FAILED: ['the base own noise']")
        sys.exit(1)
    print("[check] ok   the base's own noise, fixed, gives its chunk")
    print("[check] all passed")
    sys.exit(0)
out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
print("Missing keys when loading state dict: 3 keys" if os.environ.get("FAKE_BAD_LOAD") == out.name
      else "All keys loaded successfully!")                # what lerobot's PI05Policy.from_pretrained prints
def ids(spec):
    r = []
    for part in spec.split(","):
        lo, hi = (part.split("-") + [part])[:2]
        r += list(range(int(lo), int(hi) + 1))
    return r
settings = {"policy_path": a.policy_path, "rename_map": {}, "n_action_steps": 10, "max_steps": 520,
            "task_id": t, "output_dir": a.output_dir, "max_episodes_per_process": 10}
ZERO = {(8, 2), (9, 10)} if os.environ.get("FAKE_FEW") else {(3, 23), (6, 14), (7, 3), (8, 2), (9, 10), (8, 5)}
def append(path, rows):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["task_id", "seed", "init_state", "success", "steps"])
        w.writerows(rows)
if mode == "search":
    s, fam = int(a.init_state), a.family
    settings.update({"init_state": s, "family": fam, "noise_ids": a.noise_ids, "jitter_seeds": None, "rho": None,
                     "sigma": None, "record_dir": None, "lora_dir": None, "feature_dir": None, "action_offset_scale": None,
                     "perturb_scale": None, "perturb_seeds": None, "offset_rho": None, "frame_stride": 2})
    rows = []
    for k in ids(a.noise_ids):
        seed = 1000 + k
        if k < 3:                                          # the harness's repeat episodes
            assert fam == "repeat" and (t, s) == (5, 0)
            y, n = {0: (0, 520), 1: (1, 301), 2: (1, 288)}[k]
            if os.environ.get("FAKE_DIFFER") == out.name and k == 2:
                n += 1
        elif k >= 90000:                                   # P3: repeat succeeds on every tenth id, sampled never
            y = int(fam == "repeat" and k % 10 == 0); n = 200 if y else 520
        else:                                              # P2: ZERO never in the first 8; (8, 5) once in the next 24
            assert fam == "sampled"
            y = int((t, s) not in ZERO and k % 8 == 0) or int((t, s) == (8, 5) and k % 40 == 20); n = 200 if y else 520
        rows.append([t, seed, s, y, n])
    append(out / f"per_episode_{fam}_state{s}.csv", rows)
elif mode == "eval":
    assert a.policies == "base" and t == 5 and a.init_states == "0" and a.seeds == "1000-1002"
    settings.update({"policies": "base", "init_states": a.init_states, "seeds": a.seeds})
    append(out / "per_episode_base.csv", [[5, 1000, 0, 1, 197], [5, 1001, 0, 1, 187], [5, 1002, 0, 1, 165]])
else:
    s = int(a.init_state)
    settings.update({"init_state": s})
    moved = {8: {"flat_stove_1_main": 0.012}, 9: {"microwave_1_main": 0.004}}.get(t, {})
    if (t, s) == (3, 23):
        moved = {"akita_black_bowl_1_main": 0.01}          # not a listed fixture: passed over
    (out / f"scene_state{s}.json").write_text(json.dumps({"task_id": t, "init_state": s, "same": not moved,
                                                          "moved": moved}))
rec = {"git_commit": os.environ["FAKE_COMMIT"], "git_dirty": False, "git_dirty_noise_reachability": False,
       "gpus": ["NVIDIA L4"], "packages": {"lerobot": "x"}, "settings": settings}
with open(out / "provenance.jsonl", "a") as f:
    f.write(json.dumps(rec) + "\n")
'''


def build(tmp_path, ref):
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, "noise_reachability/build_colab_pi05_main_notebook.py", ref, str(out)], cwd=REPO,
                   check=True, capture_output=True)
    return ["".join(c["source"]) for c in json.load(open(out))["cells"] if c["cell_type"] == "code"]


def cell(cells, marker):
    found = [c for c in cells if marker in c]
    assert len(found) == 1, marker
    return found[0]


def head():
    return subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%H"], capture_output=True,
                          text=True).stdout.strip()


def session(cells, out_root, fake, ref, stop_at_h=5.0, **fake_env):
    """Run the cells from the resume cell to 'Work left?' with the fake programs; returns the namespace."""
    real_time = __import__("time")
    ns = {}
    exec(cell(cells, "T_SESSION = time.time()"), ns)
    ns["time"] = types.SimpleNamespace(time=real_time.time, strftime=real_time.strftime,
                                       sleep=lambda s: real_time.sleep(0.01))
    py = sys.executable
    env = dict(os.environ, FAKE_COMMIT=ref, PYTHONPATH=str(REPO), **fake_env)
    ns.update({"OUT_ROOT": str(out_root), "REPO": str(REPO), "PY": py, "STOP_AT_H": stop_at_h, "PARALLEL": 2,
               "POLICY_PATH": f"/root/.cache/huggingface/hub/models--lerobot--pi05_libero_finetuned_v044/snapshots/"
                              f"{m.p.POLICY_REVISION}", "RUN_ENV": env})
    os.makedirs(f"{out_root}/logs", exist_ok=True)
    exec(cell(cells, "RESUMING"), ns)
    exec(cell(cells, "def run_jobs(jobs"), ns)
    for name, mode, script in (("SEARCH", "search", "deep_noise_search"), ("EVAL", "eval", "eval_noise_selection"),
                               ("SCENE", "scene", "check_scene"), ("STEP5A", "step5a", "check_step5a")):
        real = f"cd {REPO} && {py} -u noise_reachability/{script}.py"
        assert ns[name].startswith(real), ns[name]
        ns[name] = ns[name].replace(real, f"{py} -S {fake} {mode}")   # every flag of the real command goes through
    for marker in ("CHECK_DONE = False", "HARNESS_DONE = False", "SCREEN_DONE = False", "SELECTED = None",
                   "P3_DONE = False", "WORK REMAINS"):
        exec(cell(cells, marker), ns)
    return ns


@pytest.fixture
def setup(tmp_path):
    ref = head()
    cells = build(tmp_path, ref)
    fake = tmp_path / "fake.py"
    fake.write_text(FAKE)
    return cells, fake, ref, tmp_path / "run"


@pytest.mark.slow
def test_two_sessions_end_to_end(setup, capsys):
    cells, fake, ref, root = setup
    ns = session(cells, root, fake, ref)
    assert ns["FAILURE"] is None and ns["P3_DONE"] and ns["SESSION"] == 0
    assert ns["HARNESS_JOBS"] == ["repeat_a", "repeat_b", "base"]
    assert "[check] all passed" in (root / "harness" / "session0" / "check_step5a.txt").read_text()
    assert ns["SELECTED"]["eligible"] == [[3, 23], [6, 14], [7, 3], [8, 2], [9, 10]]
    assert ns["SELECTED"]["selected"] == [[6, 14], [7, 3], [8, 2], [9, 10]]       # 3/23's bowl moved
    report = (root / "pi05_report.txt").read_text()
    assert "P2: 15 states screened, 6 at 0 of 8, 5 eligible (0 of 32); selected after the scene check: 6/14, 7/3, " \
           "8/2, 9/10" in report
    assert "pooled: repeat 16/160, sampled 0/160" in report and "READING: passes" in report
    assert "task 8: 10 of the screened, 1 of the selected" in report
    out = capsys.readouterr().out
    assert "P2-P3 DONE: download pi05_main_results.zip; READING: passes" in out
    assert len((root / "pi05_table.csv").read_text().splitlines()) == 1 + 320
    # session 1 resumes: the check and the harness (base and repeat_a only), no episode job, the same report
    ns = session(cells, root, fake, ref)
    assert ns["FAILURE"] is None and ns["SESSION"] == 1 and ns["P3_DONE"] and ns["HARNESS_JOBS"] == ["repeat_a", "base"]
    assert not (root / "harness" / "session1" / "repeat_b").exists()
    out = capsys.readouterr().out
    assert "RESUMING - session 1" in out and "screen, first part: 0 of 15 jobs" in out and "P3: 0 of 32 jobs" in out
    again = (root / "pi05_report.txt").read_text().splitlines()
    assert "'session1': {'check_step5a': True, 'base': 3, 'repeat': 3}" in again[2]
    assert again[3:] == report.splitlines()[3:]
    assert (root / "repo_commit.txt").read_text().split() == [ref, ref]


@pytest.mark.slow
def test_an_unfinished_first_harness_is_set_aside_and_the_next_runs_both(setup, capsys):
    cells, fake, ref, root = setup
    session(cells, root, fake, ref, FAKE_FEW="1")
    (root / "harness" / "session0" / "repeat_b" / "per_episode_repeat_state0.csv").unlink()
    ns = session(cells, root, fake, ref, FAKE_FEW="1")
    assert ns["FAILURE"] is None and ns["HARNESS_JOBS"] == ["repeat_a", "repeat_b", "base"] and ns["P3_DONE"]
    assert (root / "harness" / "_aborted_session0").is_dir() and (root / "harness" / "session1" / "repeat_b").is_dir()
    text = (root / "pi05_report.txt").read_text()
    assert "'session1'" in text and "'session0'" not in text and "['_aborted_session0']" in text


@pytest.mark.slow
def test_fewer_than_four_selected_ends_after_p2(setup, capsys):
    cells, fake, ref, root = setup
    ns = session(cells, root, fake, ref, FAKE_FEW="1")
    assert ns["FAILURE"] is None and ns["P3_DONE"] and ns["SELECTED"]["selected"] == [[8, 2], [9, 10]]
    assert not (root / "p3").exists()
    assert "P2-P3 DONE: download pi05_main_results.zip; READING: not read: 2 selected states (< 4)" in \
        capsys.readouterr().out


@pytest.mark.slow
def test_a_harness_that_does_not_repeat_stops_before_p2(setup, capsys):
    cells, fake, ref, root = setup
    ns = session(cells, root, fake, ref, FAKE_DIFFER="repeat_b")
    assert ns["FAILURE"].startswith("the harness gate failed") and not ns["HARNESS_DONE"]
    assert not (root / "p2").exists()


@pytest.mark.slow
def test_a_failed_wrapper_check_stops_before_the_harness(setup, capsys):
    cells, fake, ref, root = setup
    ns = session(cells, root, fake, ref, FAKE_STEP5A_FAIL="1")
    assert ns["FAILURE"].startswith("check_step5a failed on pi0.5") and not ns["CHECK_DONE"]
    assert not (root / "harness" / "session0" / "base").exists() and not (root / "p2").exists()


@pytest.mark.slow
@pytest.mark.parametrize("fake_env, where", [({"FAKE_STEP5A_FAIL": "1"}, "check_step5a"),
                                             ({"FAKE_DIFFER": "repeat_b"}, "the harness gate")])
def test_a_failed_harness_is_not_set_aside_on_a_rerun(setup, capsys, fake_env, where):
    """Running the notebook again after a failed harness must stop at the resume cell, not set the session aside and
    try again (the fresh-context review, 2026-12-18)."""
    cells, fake, ref, root = setup
    ns = session(cells, root, fake, ref, **fake_env)
    assert ns["FAILURE"] and where in ns["FAILURE"]
    assert (root / "harness" / "session0" / "FAILED").read_text().strip() == ns["FAILURE"]
    with pytest.raises(AssertionError, match=r"the harness failed in \['session0'\]"):
        session(cells, root, fake, ref)                   # now without the fault: still stops
    assert not (root / "harness" / "_aborted_session0").exists() and not (root / "p2").exists()


@pytest.mark.slow
def test_weights_that_did_not_load_stop_the_run(setup, capsys):
    cells, fake, ref, root = setup
    ns = session(cells, root, fake, ref, FAKE_BAD_LOAD="state2")         # P2's screen job on 8/2
    assert ns["FAILURE"].startswith("pi0.5's weights did not load cleanly in screen1_task8_state2")
    assert ns["SELECTED"] is None and not (root / "p3").exists()


@pytest.mark.slow
def test_a_session_out_of_time_leaves_work(setup, capsys):
    cells, fake, ref, root = setup
    ns = session(cells, root, fake, ref, stop_at_h=0.0)
    assert ns["FAILURE"] is None and not ns["CHECK_DONE"] and not (root / "harness").exists()
    assert "WORK REMAINS" in capsys.readouterr().out


def test_settings_and_gpu_cells(tmp_path):
    cells = build(tmp_path, "f" * 40)
    settings = cell(cells, "T_SESSION = time.time()")
    assert 'REPO_REF = "' + "f" * 40 + '"' in settings and 'GPU_TYPE = "NVIDIA L4"' in settings
    assert f'"lerobot/pi05_libero_finetuned_v044", "{m.p.POLICY_REVISION}"' in settings
    assert 'OUT_ROOT = f"{DRIVE_DIR}/run1"' in settings and "efficient_vla_runs/pi05_main" in settings
    assert 'HARNESS_TASK, HARNESS_STATE, HARNESS_IDS, HARNESS_SEEDS = 5, 0, "0-2", "1000-1002"' in settings
    assert "N_ACTION_STEPS = 10" in settings and "CHECK_TASK = 0" in settings
    assert "P2 screen of \"\n      f\"15 P1 failures (8 + 24 sampled), up to 8 selected" in settings
    gpu = cell(cells, "drive.mount")
    assert "gpus[0][0] == GPU_TYPE" in gpu and "PARALLEL >= 2" in gpu
    ns = {}
    exec(gpu.split("smi = ")[0], ns)                       # the copied parallel rule: 2 on a Colab L4
    assert ns["choose_parallel"](23034, 53.7) == 2
    helpers = cell(cells, "def run_jobs(jobs")
    assert "--rename_map '{}'" in helpers and "check_step5a.py --task_id {CHECK_TASK} {COMMON}" in helpers
