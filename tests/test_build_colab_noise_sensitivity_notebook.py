"""noise_reachability/build_colab_noise_sensitivity_notebook.py: the notebook's cells, run for real from the resume cell to
the end against a fake measure_noise_sensitivity.py (no simulator, no policy). Checks that the cells and
analyze_noise_sensitivity.py fit together: one job per policy with its flags, the report and reading, a rerun that
resumes with nothing left, a failed job, a key warning, out of time."""
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_noise_sensitivity as a  # noqa: E402

FAKE = r'''
import argparse, json, os, sys
from pathlib import Path
p = argparse.ArgumentParser()
for k in ("--policy_path", "--rename_map", "--n_action_steps", "--output_dir"):
    p.add_argument(k)
x = p.parse_args(sys.argv[1:])
out = Path(x.output_dir); out.mkdir(parents=True, exist_ok=True)
name = out.name
if os.environ.get("FAKE_FAIL") == name:
    raise SystemExit(1)
if os.environ.get("FAKE_BAD_LOAD") == name:
    print("Unexpected key(s) in state_dict: model.x")
if name == "pi05" and os.environ.get("FAKE_NO_PI05_OK") is None:
    print("All keys loaded successfully!")
mode = "absolute" if name == "xvla" else "relative"
mm = {"xvla": 0.6, "pi05": 20.0, "smolvla": 30.0}[name]
osc = {"input_min": [-1.0] * 6, "input_max": [1.0] * 6, "output_min": [-0.05] * 3 + [-0.5] * 3,
       "output_max": [0.05] * 3 + [0.5] * 3}
rec = {"git_commit": os.environ["FAKE_COMMIT"], "git_dirty": False, "git_dirty_noise_reachability": False,
       "gpus": ["NVIDIA L4"], "packages": {"lerobot": {"version": "0.6.2", "commit": "b6ec0060779550c0a157ae34feb89e0cf86012a8"}},
       "control_mode": mode,
       "settings": {"policy_path": x.policy_path, "rename_map": json.loads(x.rename_map), "n_action_steps": int(x.n_action_steps),
                    "tasks": "0-9", "init_state": 0, "seed_base": 71000, "capture_steps": "0,50,150", "noise_ids": "0-31",
                    "output_dir": x.output_dir}}
with open(out / "provenance.jsonl", "a") as f:
    f.write(json.dumps(rec) + "\n")
with open(out / "actions.jsonl", "w") as f:
    for t in range(10):
        for s in (0, 50, 150):
            if t == 4 and s == 150:
                continue
            for j in range(32):
                v = mm / 1000 * (j % 2)
                acts = ([[0.4 + v, 0.1, 0.9, 3.0, 0, 0, -1]] * 10 if mode == "absolute"
                        else [[v / 0.05 / 10, 0, 0, 0, 0, 0, -1]] * 10)
                hand = [[0.4 + v * (k + 1) / 10, 0.1, 0.9] for k in range(10)]
                line = {"task_id": t, "init_state": 0, "step": s, "noise_id": j, "control_mode": mode,
                        "scaling": osc, "obs_hash": f"{t}/{s}", "actions": acts, "hand": hand}
                if j == 0:
                    line["restore_repeats"] = True
                f.write(json.dumps(line) + "\n")
with open(out / "ended.jsonl", "w") as f:
    f.write(json.dumps({"task_id": 4, "step": 150, "rollout": {"success": True, "steps": 120}}) + "\n")
print(f"[measure] {name} control={mode}")
'''


def build(tmp_path, ref):
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, "noise_reachability/build_colab_noise_sensitivity_notebook.py", ref, str(out)],
                   cwd=REPO, check=True, capture_output=True)
    return ["".join(c["source"]) for c in json.load(open(out))["cells"] if c["cell_type"] == "code"]


def cell(cells, marker):
    found = [c for c in cells if marker in c]
    assert len(found) == 1, marker
    return found[0]


def head():
    return subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%H"], capture_output=True,
                          text=True).stdout.strip()


def session(cells, out_root, fake, ref, stop_at_h=5.0, fail=None, bad_load=None, no_pi05_ok=False):
    real_time = __import__("time")
    ns = {}
    exec(cell(cells, "T_SESSION = time.time()"), ns)
    ns["time"] = types.SimpleNamespace(time=real_time.time, strftime=real_time.strftime,
                                       sleep=lambda s: real_time.sleep(0.01))
    py = sys.executable
    env = dict(os.environ, FAKE_COMMIT=ref, PYTHONPATH=str(REPO))
    if fail:
        env["FAKE_FAIL"] = fail
    if bad_load:
        env["FAKE_BAD_LOAD"] = bad_load
    if no_pi05_ok:
        env["FAKE_NO_PI05_OK"] = "1"
    paths = {name: f"/root/.cache/huggingface/hub/{snap}" for name, (snap, _, _) in a.POLICIES.items()}
    ns.update({"OUT_ROOT": str(out_root), "REPO": str(REPO), "PY": py, "STOP_AT_H": stop_at_h, "PARALLEL": 2,
               "PATHS": paths, "RUN_ENV": env})
    os.makedirs(f"{out_root}/logs", exist_ok=True)
    exec(cell(cells, "RESUMING"), ns)
    exec(cell(cells, "def run_jobs(jobs"), ns)
    real = f"cd {REPO} && {py} -u noise_reachability/measure_noise_sensitivity.py"
    assert ns["MEASURE"].startswith(real) and "--n_action_steps 10" in ns["MEASURE"], ns["MEASURE"]
    ns["MEASURE"] = ns["MEASURE"].replace(real, f"{py} -S {fake}")
    for marker in ("DONE = False", "WORK REMAINS"):
        exec(cell(cells, marker), ns)
    return ns


@pytest.fixture
def fake(tmp_path):
    f = tmp_path / "fake.py"
    f.write_text(FAKE)
    return f


@pytest.mark.slow
def test_a_run_end_to_end_and_a_rerun(tmp_path, fake, capsys):
    ref = head()
    cells = build(tmp_path, ref)
    root = tmp_path / "run"
    ns = session(cells, root, fake, ref)
    assert ns["FAILURE"] is None and ns["DONE"]
    report = (root / "noise_sensitivity_report.txt").read_text()
    assert "X-VLA: 29 observations" in report and "pi0.5: 29 observations" in report
    assert "READING: X-VLA nearly noise-insensitive" in report
    assert "DONE: download noise_sensitivity_results.zip; READING: X-VLA nearly noise-insensitive" in capsys.readouterr().out
    smol = json.loads((root / "smolvla" / "provenance.jsonl").read_text().splitlines()[0])
    assert smol["settings"]["rename_map"] == a.POLICIES["smolvla"][2]          # the camera renaming reached SmolVLA
    ns = session(cells, root, fake, ref)
    out = capsys.readouterr().out
    assert ns["DONE"] and "RESUMING - session 1" in out and "measure: 0 of 3 jobs to run" in out


@pytest.mark.slow
def test_a_failed_job_stops_before_the_analysis(tmp_path, fake, capsys):
    ref = head()
    ns = session(build(tmp_path, ref), tmp_path / "run", fake, ref, fail="pi05")
    assert ns["FAILURE"].startswith("measure failed") and not ns["DONE"]
    assert not (tmp_path / "run" / "noise_sensitivity_report.txt").exists()


@pytest.mark.slow
def test_a_key_warning_stops_before_the_analysis(tmp_path, fake, capsys):
    ref = head()
    ns = session(build(tmp_path, ref), tmp_path / "run", fake, ref, bad_load="xvla")
    assert ns["FAILURE"] == "weights did not load cleanly in measure_xvla: see logs/measure_xvla.log"
    assert not ns["DONE"]


@pytest.mark.slow
def test_out_of_time_leaves_work(tmp_path, fake, capsys):
    ref = head()
    ns = session(build(tmp_path, ref), tmp_path / "run", fake, ref, stop_at_h=0.0)
    assert ns["FAILURE"] is None and not ns["DONE"]
    assert "WORK REMAINS" in capsys.readouterr().out


def test_settings_and_download_cells(tmp_path):
    cells = build(tmp_path, "f" * 40)
    settings = cell(cells, "T_SESSION = time.time()")
    assert 'REPO_REF = "' + "f" * 40 + '"' in settings and 'GPU_TYPE = "NVIDIA L4"' in settings
    assert ("'xvla': ('lerobot/xvla-libero', '8e6aeef01f634f5d3b5be4340328f19cc2c25a65', '{}')" in settings)
    assert "'pi05': ('lerobot/pi05_libero_finetuned_v044', '7152f13e34c6c115d808aea0e5d08aca74eac14b', '{}')" in settings
    assert "'smolvla': ('lerobot/smolvla_libero', 'a24f1f380461b665158d52acd140152c79e8b36d'" in settings
    assert 'CHECKPOINT_REPO, CHECKPOINT_REVISION = "lerobot/xvla-libero", "8e6aeef01f634f5d3b5be4340328f19cc2c25a65"' in settings
    assert "N_ACTION_STEPS = 10" in settings and "efficient_vla_runs/noise_sensitivity" in settings
    sanity = cell(cells, "RUN_ENV = dict(os.environ")
    assert 'PATHS["xvla"] == POLICY_PATH' in sanity and "PI05_TOKENIZER_REVISION" in sanity


@pytest.mark.slow
def test_pi05_must_say_all_keys_loaded(tmp_path, fake, capsys):
    ref = head()
    ns = session(build(tmp_path, ref), tmp_path / "run", fake, ref, no_pi05_ok=True)
    assert ns["FAILURE"] == "weights did not load cleanly in measure_pi05: see logs/measure_pi05.log"


def test_ram_check_needs_room_for_pi05(tmp_path):
    gpu = cell(build(tmp_path, "f" * 40), "choose_parallel(")
    assert 'assert avail_gb - 2 >= GB_PER_JOB' in gpu and "GB_PER_JOB, GPU_MIB_PER_JOB, MAX_PARALLEL = 20," in gpu
