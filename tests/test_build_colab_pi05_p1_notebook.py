"""noise_reachability/build_colab_pi05_p1_notebook.py: the notebook's cells, run for real from the resume cell to the end
against a fake eval_noise_selection.py (no simulator, no pi0.5). Checks that the cells and analyze_pi05_p1.py fit
together: the harness's a and b in the first session and a alone later, P1's jobs and flags, a second session that
resumes, an unfinished harness set aside, a harness that does not repeat, and the final report."""
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_pi05_p1 as p  # noqa: E402

FAKE = r'''
import argparse, csv, json, os, sys
from pathlib import Path
p = argparse.ArgumentParser()
for k in ("--policy_path", "--rename_map", "--n_action_steps", "--task_id", "--output_dir", "--policies",
          "--init_states", "--seeds"):
    p.add_argument(k)
a = p.parse_args(sys.argv[1:])
assert a.rename_map == "{}" and a.n_action_steps == "10" and a.policies == "base", (a.rename_map, a.n_action_steps)
out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
def ids(spec):
    r = []
    for part in spec.split(","):
        lo, hi = (part.split("-") + [part])[:2]
        r += list(range(int(lo), int(hi) + 1))
    return r
t = int(a.task_id)
print("Missing keys when loading state dict: 3 keys" if os.environ.get("FAKE_BAD_LOAD") == out.name
      else "All keys loaded successfully!")                # what lerobot's PI05Policy.from_pretrained prints
rows = []
for seed in ids(a.seeds):
    for s in ids(a.init_states):
        if t == 5 and seed < 1003:                         # the harness
            y, n = {1000: (1, 311), 1001: (0, 520), 1002: (1, 195)}[seed]
            if os.environ.get("FAKE_DIFFER") == out.name and seed == 1002:
                n += 1
        else:                                              # P1: state 0 of tasks 0-8 fails, all else succeeds
            y = int(not (s == 0 and t < 9)); n = 300 if y else 520
        rows.append([t, seed, s, y, n])
path = out / "per_episode_base.csv"
new = not path.exists()
with open(path, "a", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["task_id", "seed", "init_state", "success", "steps"])
    w.writerows(rows)
settings = {"policy_path": a.policy_path, "rename_map": {}, "n_action_steps": 10, "max_steps": 520, "task_id": t,
            "policies": "base", "init_states": a.init_states, "seeds": a.seeds, "output_dir": a.output_dir}
rec = {"git_commit": os.environ["FAKE_COMMIT"], "git_dirty": False, "git_dirty_noise_reachability": False,
       "gpus": ["NVIDIA L4"], "packages": {"lerobot": "x"}, "settings": settings}
with open(out / "provenance.jsonl", "a") as f:
    f.write(json.dumps(rec) + "\n")
'''


def build(tmp_path, ref):
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, "noise_reachability/build_colab_pi05_p1_notebook.py", ref, str(out)], cwd=REPO,
                   check=True, capture_output=True)
    return ["".join(c["source"]) for c in json.load(open(out))["cells"] if c["cell_type"] == "code"]


def cell(cells, marker):
    found = [c for c in cells if marker in c]
    assert len(found) == 1, marker
    return found[0]


def head():
    return subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%H"], capture_output=True,
                          text=True).stdout.strip()


def session(cells, out_root, fake, ref, stop_at_h=5.0, differ=None, bad_load=None):
    """Run the cells from the resume cell to 'Work left?' with the fake program; returns the namespace."""
    real_time = __import__("time")
    ns = {}
    exec(cell(cells, "T_SESSION = time.time()"), ns)
    ns["time"] = types.SimpleNamespace(time=real_time.time, strftime=real_time.strftime,
                                       sleep=lambda s: real_time.sleep(0.01))
    py = sys.executable
    env = dict(os.environ, FAKE_COMMIT=ref, PYTHONPATH=str(REPO))
    if differ:
        env["FAKE_DIFFER"] = differ
    if bad_load:
        env["FAKE_BAD_LOAD"] = bad_load
    ns.update({"OUT_ROOT": str(out_root), "REPO": str(REPO), "PY": py, "STOP_AT_H": stop_at_h, "PARALLEL": 2,
               "POLICY_PATH": f"/root/.cache/huggingface/hub/models--lerobot--pi05_libero_finetuned_v044/snapshots/"
                              f"{p.POLICY_REVISION}", "RUN_ENV": env})
    os.makedirs(f"{out_root}/logs", exist_ok=True)
    exec(cell(cells, "RESUMING"), ns)
    exec(cell(cells, "def run_jobs(jobs"), ns)
    real = f"cd {REPO} && {py} -u noise_reachability/eval_noise_selection.py"
    assert ns["EVAL"].startswith(real), ns["EVAL"]
    ns["EVAL"] = ns["EVAL"].replace(real, f"{py} -S {fake}")       # every flag of the real command goes through
    for marker in ("HARNESS_DONE = False", "P1_DONE = False", "WORK REMAINS"):
        exec(cell(cells, marker), ns)
    return ns


@pytest.mark.slow
def test_two_sessions_end_to_end(tmp_path, capsys):
    ref = head()
    cells = build(tmp_path, ref)
    fake = tmp_path / "fake.py"
    fake.write_text(FAKE)
    root = tmp_path / "run"
    ns = session(cells, root, fake, ref)
    assert ns["FAILURE"] is None and ns["P1_DONE"] and ns["SESSION"] == 0 and ns["HARNESS_JOBS"] == ["a", "b"]
    report = (root / "pi05_p1_report.txt").read_text()
    assert "P1: 291 of 300 (97.0%" in report and "gate >= 252: passes" in report
    assert "failed states (9): 0/0, 1/0, 2/0, 3/0, 4/0, 5/0, 6/0, 7/0, 8/0" in report
    assert "READING: 9 failed states (>= 8): P2 may run" in report
    assert ("P1 DONE: download pi05_p1_results.zip; READING: 9 failed states (>= 8): P2 may run"
            in capsys.readouterr().out)
    # session 1 resumes: harness a only, no P1 job, the same P1 report
    ns = session(cells, root, fake, ref)
    assert ns["FAILURE"] is None and ns["SESSION"] == 1 and ns["P1_DONE"] and ns["HARNESS_JOBS"] == ["a"]
    assert not (root / "harness" / "session1" / "b").exists()
    out = capsys.readouterr().out
    assert "RESUMING - session 1" in out and "P1: 0 of 10 jobs to run" in out
    again = (root / "pi05_p1_report.txt").read_text().splitlines()
    assert again[2].startswith("harness: {'session0': 3, 'session1': 3} of 3")
    assert again[3:] == report.splitlines()[3:]
    assert (root / "repo_commit.txt").read_text().split() == [ref, ref]


@pytest.mark.slow
def test_an_unfinished_first_harness_is_set_aside_and_the_next_runs_both(tmp_path, capsys):
    ref = head()
    cells = build(tmp_path, ref)
    fake = tmp_path / "fake.py"
    fake.write_text(FAKE)
    root = tmp_path / "run"
    session(cells, root, fake, ref)
    (root / "harness" / "session0" / "b" / "per_episode_base.csv").unlink()   # as if session 0 died inside it
    ns = session(cells, root, fake, ref)
    assert ns["FAILURE"] is None and ns["HARNESS_JOBS"] == ["a", "b"] and ns["P1_DONE"]
    assert (root / "harness" / "_aborted_session0").is_dir() and (root / "harness" / "session1" / "b").is_dir()
    text = (root / "pi05_p1_report.txt").read_text()
    assert "harness: {'session1': 3} of 3" in text and "['_aborted_session0']" in text


@pytest.mark.slow
def test_a_harness_that_does_not_repeat_stops_before_p1(tmp_path, capsys):
    ref = head()
    cells = build(tmp_path, ref)
    fake = tmp_path / "fake.py"
    fake.write_text(FAKE)
    root = tmp_path / "run"
    ns = session(cells, root, fake, ref, differ="b")
    assert ns["FAILURE"].startswith("the harness gate failed") and not ns["P1_DONE"]
    assert not (root / "p1").exists()
    assert "FAILED: the harness gate failed" in capsys.readouterr().out


@pytest.mark.slow
def test_a_session_out_of_time_leaves_work(tmp_path, capsys):
    ref = head()
    cells = build(tmp_path, ref)
    fake = tmp_path / "fake.py"
    fake.write_text(FAKE)
    ns = session(cells, tmp_path / "run", fake, ref, stop_at_h=0.0)
    assert ns["FAILURE"] is None and not ns["HARNESS_DONE"]
    assert "WORK REMAINS" in capsys.readouterr().out


def test_settings_and_gpu_cells(tmp_path):
    cells = build(tmp_path, "f" * 40)
    settings = cell(cells, "T_SESSION = time.time()")
    assert 'REPO_REF = "' + "f" * 40 + '"' in settings and 'GPU_TYPE = "NVIDIA L4"' in settings
    assert f'"lerobot/pi05_libero_finetuned_v044", "{p.POLICY_REVISION}"' in settings
    assert 'OUT_ROOT = f"{DRIVE_DIR}/run1"' in settings and "efficient_vla_runs/pi05_p1" in settings
    assert "P1_JOBS = {0: ('0-29', '71000')," in settings and "9: ('0-29', '71009')}" in settings
    assert "N_ACTION_STEPS = 10" in settings
    gpu = cell(cells, "drive.mount")
    assert "gpus[0][0] == GPU_TYPE" in gpu and "PARALLEL >= 2" in gpu
    ns = {}
    exec(gpu.split("smi = ")[0], ns)                       # the copied parallel rule: 2 on a Colab L4
    assert ns["choose_parallel"](23034, 53.7) == 2
    assert "--rename_map '{}'" in cell(cells, "def run_jobs(jobs")


@pytest.mark.slow
def test_weights_that_did_not_load_stop_before_p1(tmp_path, capsys):
    ref = head()
    cells = build(tmp_path, ref)
    fake = tmp_path / "fake.py"
    fake.write_text(FAKE)
    root = tmp_path / "run"
    ns = session(cells, root, fake, ref, bad_load="b")
    assert ns["FAILURE"] == "pi0.5's weights did not load cleanly in harness0_b: see logs/harness0_b.log"
    assert not ns["HARNESS_DONE"] and not (root / "p1").exists() and not (root / "gate_harness.json").exists()


@pytest.mark.slow
def test_a_failed_gate_is_shown_in_the_done_line(tmp_path, capsys):
    ref = head()
    cells = build(tmp_path, ref)
    fake = tmp_path / "fake.py"
    fake.write_text(FAKE.replace("y = int(not (s == 0 and t < 9))", "y = int(s >= 5)"))   # 250 of 300
    ns = session(cells, tmp_path / "run", fake, ref)
    assert ns["P1_DONE"] and ns["FAILURE"] is None
    assert "P1 DONE: download pi05_p1_results.zip; READING: gate fails: 250 of 300 is below 252" in capsys.readouterr().out
