"""colab_pi0_lerobot_eval.ipynb end to end: its resume, run and analysis cells, the real evaluate_all.py and
analyze_pi0_lerobot_eval.py, a fake lerobot-eval (P1's outcomes, or a crash on one task) and a fake nvidia-smi (L4),
in a clean copy of the repo so provenance sees one clean commit."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
REV = "45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f"

FAKE_EVAL = r'''#!{py}
import csv, json, os, sys
a = dict(x[2:].split("=", 1) for x in sys.argv[1:])
t = int(a["env.task_ids"].strip("[]"))
assert a["policy.compile_model"] == "false" and a["policy.n_action_steps"] == "10" and a["eval.batch_size"] == "1"
if str(t) == os.environ.get("FAKE_FAIL_TASK"):
    print("fake lerobot-eval: crash on task", t, flush=True)
    sys.exit(1)
rows = {int(r["init_state"]): int(r["success"]) for r in csv.DictReader(open(os.path.join(
    os.environ["FAKE_P1"], f"task_{t}", "per_episode_base.csv")))}
os.makedirs(a["output_dir"], exist_ok=True)
succ = [bool(rows[i]) for i in range(int(a["eval.n_episodes"]))]
json.dump({"per_task": [{"task_group": "libero_10", "task_id": t, "metrics": {"successes": succ}}]},
          open(os.path.join(a["output_dir"], "eval_info.json"), "w"))
'''


def cells(nb_path):
    nb = json.loads(Path(nb_path).read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def find(code_cells, marker):
    found = [c for c in code_cells if marker in c]
    assert len(found) == 1, marker
    return found[0]


@pytest.fixture
def setup(tmp_path):
    repo = tmp_path / "repo"
    for rel in ("baseline_performance", "noise_reachability", "vla_core", "week6/pi0_second_vla/main_run1/p1",
                "week6/pi0_second_vla/p0_colab_v2"):
        shutil.copytree(ROOT / rel, repo / rel, ignore=shutil.ignore_patterns("__pycache__", "*.ipynb", "*.log"))
    (repo / ".gitignore").write_text("__pycache__/\n")
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(git + ["add", "."], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "x"], check=True)
    ref = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    nb = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, "noise_reachability/build_colab_pi0_lerobot_eval_notebook.py", ref, str(nb)],
                   cwd=ROOT, check=True, capture_output=True, env=dict(os.environ, PYTHONPATH=str(ROOT)))
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    fake = venv / "bin" / "lerobot-eval"
    fake.write_text(FAKE_EVAL.replace("{py}", sys.executable))
    fake.chmod(0o755)
    smi = venv / "bin" / "nvidia-smi"
    smi.write_text("#!/bin/sh\necho 'NVIDIA L4'\n")
    smi.chmod(0o755)
    libero = tmp_path / "libero_cfg"
    libero.mkdir()
    (libero / "config.yaml").write_text("benchmark_root: x\n")
    out = tmp_path / "drive" / "run1"
    out.mkdir(parents=True)
    (out / "environment_1.json").write_text(json.dumps({"gpus": [["NVIDIA L4", "23034 MiB", "8.9", "580"]]}))
    return {"repo": repo, "ref": ref, "nb": nb, "venv": venv, "libero": libero, "out": out}


def session(s, fail_task=None, hours=None):
    code_cells = cells(s["nb"])
    ns = {}
    exec(code_cells[0], ns)                       # settings: constants, sh, hours_left
    env = dict(os.environ, PATH=f"{s['venv']}/bin:" + os.environ["PATH"], LIBERO_CONFIG_PATH=str(s["libero"]),
               FAKE_P1=str(ROOT / "week6/pi0_second_vla/main_run1/p1"), PYTHONPATH=str(s["repo"]))
    env.pop("FAKE_FAIL_TASK", None)
    if fail_task is not None:
        env["FAKE_FAIL_TASK"] = str(fail_task)
    ns.update(REPO=str(s["repo"]), VENV=str(s["venv"]), PY=sys.executable, OUT_ROOT=str(s["out"]), PARALLEL=2,
              RUN_ENV=env, POLICY_PATH=f"/root/.cache/huggingface/hub/models--lerobot--pi0_libero_finetuned_v044/snapshots/{REV}")
    if hours is not None:                         # hours left at each run_eval call: smoke, then the tasks
        left = iter(hours)
        ns["hours_left"] = lambda: next(left)
    for marker in ('commits_file = Path(OUT_ROOT, "repo_commit.txt")', "baseline_performance/evaluate_all.py"):
        exec(find(code_cells, marker), ns)
    # This machine's lerobot is an editable install (no commit in its metadata); on Colab it is installed at P1's
    # commit. Record P1's packages, as the Colab run will (the refusal of other packages is tested in
    # test_analyze_pi0_lerobot_eval.py).
    prov = Path(s["out"], "lerobot_eval", "provenance.jsonl")
    if prov.exists():
        sys.path.insert(0, str(ROOT / "noise_reachability"))
        import analyze_pi0_lerobot_eval as x
        recs = [dict(json.loads(line), packages=x.p1_packages()) for line in prov.read_text().splitlines()]
        prov.write_text("".join(json.dumps(r) + "\n" for r in recs))
    exec(find(code_cells, "elif EVAL_CODE == 0:"), ns)
    return ns


@pytest.mark.slow
def test_out_of_time_then_resume_reads_agreement(setup, capsys):
    # session 0: the smoke run passes, then less than 30 min are left, so no task starts: work remains
    ns = session(setup, hours=[10.0, 0.4])
    out = capsys.readouterr().out
    assert "NEW RUN - session 0" in out and "0 runs already finished, 10 to run" in out
    assert ns["SMOKE_CODE"] == 0 and ns["EVAL_CODE"] == 2 and ns["EVAL_FAILED"] == [] and "WORK REMAINS" in out
    assert not (setup["out"] / "pi0_lerobot_eval_report.txt").exists()
    ns = session(setup)
    out = capsys.readouterr().out
    assert "RESUMING - session 1" in out and "1 runs already finished, 0 to run" in out   # the smoke run, kept
    assert "0 runs already finished, 10 to run" in out and ns["EVAL_CODE"] == 0 and "CROSS-CHECK DONE" in out
    report = (setup["out"] / "pi0_lerobot_eval_report.txt").read_text().splitlines()
    assert report[1] == f"provenance: 2 records, commit {setup['ref']}"
    assert report[2] == "P1 (this harness): 147 of 300 (49.0%, exact 95% 43.2-54.8%)"
    assert report[3] == "lerobot-eval: 147 of 300 (49.0%, exact 95% 43.2-54.8%)"
    assert report[-1].startswith("READING: agrees")
    assert (setup["out"] / "repo_commit.txt").read_text().split() == [setup["ref"]] * 2
    rec = json.loads((setup["out"] / "lerobot_eval" / "provenance.jsonl").read_text().splitlines()[0])
    assert rec["settings"]["compile_model"] == "false" and rec["settings"]["jobs"] == 2 and rec["gpus"] == ["NVIDIA L4"]
    smoke = json.loads((setup["out"] / "_smoke" / "provenance.jsonl").read_text().splitlines()[0])
    assert smoke["settings"]["n_episodes"] == 1 and smoke["settings"]["tasks"] == [0]


@pytest.mark.slow
def test_a_crashed_task_is_a_failure_not_work_left(setup, capsys):
    ns = session(setup, fail_task=3)
    out = capsys.readouterr().out
    assert ns["EVAL_CODE"] == 2 and len(ns["EVAL_FAILED"]) == 1 and "task 3 seed 0: FAILED (exit 1)" in ns["EVAL_FAILED"][0]
    assert "FAILED:" in out and "WORK REMAINS" not in out and "fake lerobot-eval: crash on task 3" in out
    assert not (setup["out"] / "pi0_lerobot_eval_report.txt").exists()


@pytest.mark.slow
def test_a_failed_smoke_run_stops_before_the_tasks(setup, capsys):
    ns = session(setup, fail_task=0)
    out = capsys.readouterr().out
    assert ns["EVAL_CODE"] is None and ns["EVAL_FAILED"][0].startswith("smoke run: ")
    assert "FAILED:" in out and not (setup["out"] / "lerobot_eval").exists()


def test_settings_follow_the_analysis(setup):
    sys.path.insert(0, str(ROOT / "noise_reachability"))
    import analyze_pi0_lerobot_eval as x
    ns = {}
    code_cells = cells(setup["nb"])
    exec(code_cells[0], ns)
    s = x.SETTINGS
    assert (ns["TASKS"], ns["SEEDS"], ns["N_EPISODES"]) == (s["tasks"], s["seeds"], s["n_episodes"])
    assert (ns["N_ACTION_STEPS"], ns["EPISODE_LENGTH"], ns["OBSERVATION_SIZE"], ns["COMPILE_MODEL"]) == (
        s["n_action_steps"], s["episode_length"], s["observation_size"], s["compile_model"])
    assert ns["CHECKPOINT_REVISION"] == REV and ns["GPU_TYPE"] == "NVIDIA L4" and ns["REPO_REF"] == setup["ref"]
    gpu = find(code_cells, "choose_parallel(")
    assert 'gpus[0][0] == GPU_TYPE' in gpu
