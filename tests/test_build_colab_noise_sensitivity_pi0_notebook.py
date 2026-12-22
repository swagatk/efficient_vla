"""noise_reachability/build_colab_noise_sensitivity_pi0_notebook.py: the notebook's cells, run for real from the resume
cell to the end against a fake measure_noise_sensitivity.py that writes run 1's committed pi0.5 measurement as pi0's (so
the real analysis, its step-0 check against run 1 included, runs end to end). One job with pi0's flags, the report, a
rerun that resumes with nothing left, a failed job, a load without "All keys loaded", out of time.
(Adapted from test_build_colab_noise_sensitivity_notebook.py.)"""
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_noise_sensitivity_pi0 as a  # noqa: E402

FAKE = r'''
import argparse, json, os, shutil, sys
from pathlib import Path
p = argparse.ArgumentParser()
for k in ("--policy_path", "--rename_map", "--n_action_steps", "--output_dir"):
    p.add_argument(k)
x = p.parse_args(sys.argv[1:])
out = Path(x.output_dir); out.mkdir(parents=True, exist_ok=True)
assert out.name == "pi0" and json.loads(x.rename_map) == {} and x.n_action_steps == "10", (out, x.rename_map)
if os.environ.get("FAKE_FAIL"):
    raise SystemExit(1)
if os.environ.get("FAKE_NO_OK") is None:
    print("All keys loaded successfully!")
src = Path(os.environ["RUN1"], "pi05")
shutil.copy(src / "actions.jsonl", out / "actions.jsonl")
rec = json.loads((src / "provenance.jsonl").read_text().splitlines()[0])
rec["git_commit"] = os.environ["FAKE_COMMIT"]
rec["settings"].update({"policy_path": x.policy_path, "rename_map": {}, "output_dir": x.output_dir})
with open(out / "provenance.jsonl", "a") as f:
    f.write(json.dumps(rec) + "\n")
print("[measure] pi0 control=relative")
'''


def build(tmp_path, ref):
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, "noise_reachability/build_colab_noise_sensitivity_pi0_notebook.py", ref, str(out)],
                   cwd=REPO, check=True, capture_output=True)
    return ["".join(c["source"]) for c in json.load(open(out))["cells"] if c["cell_type"] == "code"]


def cell(cells, marker):
    found = [c for c in cells if marker in c]
    assert len(found) == 1, marker
    return found[0]


def head():
    return subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%H"], capture_output=True,
                          text=True).stdout.strip()


def session(cells, out_root, fake, ref, stop_at_h=5.0, fail=False, no_ok=False):
    real_time = __import__("time")
    ns = {}
    exec(cell(cells, "T_SESSION = time.time()"), ns)
    ns["time"] = types.SimpleNamespace(time=real_time.time, strftime=real_time.strftime,
                                       sleep=lambda s: real_time.sleep(0.01))
    py = sys.executable
    env = dict(os.environ, FAKE_COMMIT=ref, PYTHONPATH=str(REPO), RUN1=str(a.RUN1))
    if fail:
        env["FAKE_FAIL"] = "1"
    if no_ok:
        env["FAKE_NO_OK"] = "1"
    ns.update({"OUT_ROOT": str(out_root), "REPO": str(REPO), "PY": py, "STOP_AT_H": stop_at_h, "PARALLEL": 2,
               "PATHS": {"pi0": f"/root/.cache/huggingface/hub/{a.PI0['pi0'][0]}"}, "RUN_ENV": env})
    os.makedirs(f"{out_root}/logs", exist_ok=True)
    exec(cell(cells, "RESUMING"), ns)
    exec(cell(cells, "def run_jobs(jobs"), ns)
    real = f"cd {REPO} && {py} -u noise_reachability/measure_noise_sensitivity.py"
    assert ns["MEASURE"].startswith(real) and "--n_action_steps 10" in ns["MEASURE"], ns["MEASURE"]
    ns["MEASURE"] = ns["MEASURE"].replace(real, f"{py} -S {fake}")
    assert "analyze_noise_sensitivity_pi0.py" in ns["ANALYZE"]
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
    report = (root / "pi0_sensitivity_report.txt").read_text()
    assert "pi0: 30 observations; spread s median 0.974 mm" in report
    assert "step-0 states equal to run 1's on 10 of 10 tasks" in report
    assert report.splitlines()[-1] == "READING: pi0 noise-sensitive (median >= 0.5 x pi0.5's)"
    assert "DONE: download pi0_sensitivity_results.zip; READING: pi0 noise-sensitive" in capsys.readouterr().out
    ns = session(cells, root, fake, ref)
    out = capsys.readouterr().out
    assert ns["DONE"] and "RESUMING - session 1" in out and "measure: 0 of 1 jobs to run" in out


@pytest.mark.slow
def test_a_failed_job_stops_before_the_analysis(tmp_path, fake):
    ref = head()
    ns = session(build(tmp_path, ref), tmp_path / "run", fake, ref, fail=True)
    assert ns["FAILURE"].startswith("measure failed") and not ns["DONE"]
    assert not (tmp_path / "run" / "pi0_sensitivity_report.txt").exists()


@pytest.mark.slow
def test_pi0_must_say_all_keys_loaded(tmp_path, fake):
    ref = head()
    ns = session(build(tmp_path, ref), tmp_path / "run", fake, ref, no_ok=True)
    assert ns["FAILURE"] == "weights did not load cleanly in measure_pi0: see logs/measure_pi0.log"


@pytest.mark.slow
def test_out_of_time_leaves_work(tmp_path, fake, capsys):
    ref = head()
    ns = session(build(tmp_path, ref), tmp_path / "run", fake, ref, stop_at_h=0.0)
    assert ns["FAILURE"] is None and not ns["DONE"]
    assert "WORK REMAINS" in capsys.readouterr().out


def test_settings_sanity_and_download_cells(tmp_path):
    cells = build(tmp_path, "f" * 40)
    settings = cell(cells, "T_SESSION = time.time()")
    assert 'REPO_REF = "' + "f" * 40 + '"' in settings and 'GPU_TYPE = "NVIDIA L4"' in settings
    assert "POLICY_JOBS = {'pi0': ('lerobot/pi0_libero_finetuned_v044', '45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f', '{}')}" in settings
    assert ('CHECKPOINT_REPO, CHECKPOINT_REVISION = "lerobot/pi0_libero_finetuned_v044", '
            '"45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f"') in settings
    assert "N_ACTION_STEPS = 10" in settings and "efficient_vla_runs/noise_sensitivity_pi0" in settings
    assert 'TOKENIZER_REVISION = "google/paligemma-3b-pt-224", "35e4f46485b4d07967e7e9935bc3786aad50687c"' in settings
    sanity = cell(cells, "RUN_ENV = dict(os.environ")
    assert 'PATHS["pi0"] == POLICY_PATH' in sanity and 'cfg["type"] == "pi0"' in sanity
    assert "model_info('{TOKENIZER_REPO}').sha" in sanity and "is now at" in sanity
    download = cell(cells, "files.download")
    assert "pi0_sensitivity_results.zip" in download and "noise_sensitivity_results" not in download.replace("pi0_sensitivity", "")
    gpu = cell(cells, "choose_parallel(")
    assert 'assert avail_gb - 2 >= GB_PER_JOB' in gpu and "GB_PER_JOB, GPU_MIB_PER_JOB, MAX_PARALLEL = 20," in gpu
