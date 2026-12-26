"""noise_reachability/build_colab_xvla_census_notebook.py: the notebook's cells, run for real from the resume cell to the
end against a fake episode program (no simulator, no X-VLA): the jobs and their flags fit analyze_xvla_census.py's gates, a
session resumes, too few failures or a rerun that does not repeat P1 stop the right stage."""
import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_xvla_p1 as x  # noqa: E402

FAKE = r'''
import argparse, csv, json, os, sys
from pathlib import Path
mode = sys.argv[1]
p = argparse.ArgumentParser()
for k in ("--policy_path", "--rename_map", "--n_action_steps", "--task_id", "--output_dir", "--policies", "--init_states",
          "--seeds", "--init_state", "--family", "--noise_ids"):
    p.add_argument(k)
p.add_argument("--max_steps", type=int, default=520)
a = p.parse_args(sys.argv[2:])
assert a.rename_map == "{}" and a.n_action_steps == "10"
out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
def ids(spec):
    r = []
    for part in spec.split(","):
        lo, hi = (part.split("-") + [part])[:2]
        r += list(range(int(lo), int(hi) + 1))
    return r
t, rows = int(a.task_id), []
settings = {"policy_path": a.policy_path, "rename_map": {}, "n_action_steps": 10, "max_steps": a.max_steps, "task_id": t}
n_fail = int(os.environ.get("FAKE_FAILED_STATES", 2))
if mode == "eval":
    settings.update({"policies": a.policies, "init_states": a.init_states, "seeds": a.seeds})
    for seed in ids(a.seeds):
        for s in ids(a.init_states):
            if seed < 1003:
                y, n = {1000: (1, 311), 1001: (0, 520), 1002: (1, 195)}[seed]
            elif a.max_steps == 800:                       # reruns: 4/1 is slow; 0/0 may contradict P1
                y, n = (1, 700) if (t, s) == (4, 1) else (0, 800)
                if os.environ.get("FAKE_CONTRADICT") and (t, s) == (0, 0):
                    y, n = 1, 400
            else:                                          # P1: the first states fail (task 9 never)
                y = int(s >= n_fail or t == 9 or (t > 0 and "FAKE_ONLY_TASK_0" in os.environ)); n = 300 if y else 520
            rows.append([t, seed, s, y, n])
            print(f"[eval] base task {t} seed {seed} init {s}: success={y} steps={n} control=absolute time=1s")
    path = out / "per_episode_base.csv"
else:
    s = int(a.init_state)
    settings.update({"init_state": s, "family": a.family, "noise_ids": a.noise_ids, **{k: None for k in (
        "jitter_seeds", "rho", "sigma", "record_dir", "lora_dir", "feature_dir", "action_offset_scale", "perturb_scale",
        "perturb_seeds", "offset_rho")}})
    assert a.family == "sampled" and a.max_steps == 520
    for k in ids(a.noise_ids):
        j = (k - 80000) % 40                               # 2/0 is rescued by draw 3, 6/1 by draw 20
        y = int((t, s, j) in {(2, 0, 3), (6, 1, 20)})
        rows.append([t, 1000 + k, s, y, 250 if y else 520])
    path = out / f"per_episode_sampled_state{s}.csv"
new = not path.exists()
with open(path, "a", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["task_id", "seed", "init_state", "success", "steps"])
    w.writerows(rows)
rec = {"git_commit": os.environ["FAKE_COMMIT"], "git_dirty": False, "git_dirty_noise_reachability": False,
       "gpus": ["NVIDIA L4"], "packages": {"lerobot": {"version": "0.6.2", "commit": "b6ec0060779550c0a157ae34feb89e0cf86012a8"}},
       "settings": settings, "control_mode": "absolute"}
with open(out / "provenance.jsonl", "a") as f:
    f.write(json.dumps(rec) + "\n")
'''


def build(tmp_path, ref="f" * 40):
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, "noise_reachability/build_colab_xvla_census_notebook.py", ref, str(out)], cwd=REPO,
                   check=True, capture_output=True)
    return ["".join(c["source"]) for c in json.load(open(out))["cells"] if c["cell_type"] == "code"]


def cell(cells, marker):
    found = [c for c in cells if marker in c]
    assert len(found) == 1, marker
    return found[0]


def session(cells, root, tmp_path, ref, stop_at_h=5.0, step5a_ok=True, **env):
    real_time = __import__("time")
    ns = {}
    exec(cell(cells, "T_SESSION = time.time()"), ns)
    ns["time"] = types.SimpleNamespace(time=real_time.time, strftime=real_time.strftime,
                                       sleep=lambda s: real_time.sleep(0.01))
    fake = tmp_path / "fake.py"
    fake.write_text(FAKE)
    py = sys.executable
    ns.update({"OUT_ROOT": str(root), "REPO": str(REPO), "PY": py, "STOP_AT_H": stop_at_h, "PARALLEL": 6,
               "POLICY_PATH": f"/root/.cache/huggingface/hub/{x.POLICY_SNAPSHOT}",
               "RUN_ENV": dict(os.environ, FAKE_COMMIT=ref, PYTHONPATH=str(REPO), **env)})
    os.makedirs(f"{root}/logs", exist_ok=True)
    exec(cell(cells, "RESUMING"), ns)
    exec(cell(cells, "def run_jobs(jobs"), ns)
    for name, mode, script in (("SEARCH", "search", "deep_noise_search"), ("EVAL", "eval", "eval_noise_selection")):
        real = f"cd {REPO} && {py} -u noise_reachability/{script}.py"
        assert ns[name].startswith(real), ns[name]
        ns[name] = ns[name].replace(real, f"{py} -S {fake} {mode}")
    assert ns["STEP5A"].startswith(f"cd {REPO} && {py} -u noise_reachability/check_step5a.py --task_id 0 "
                                   "--min_noise_change 0.0001 --policy_path"), ns["STEP5A"]
    ns["STEP5A"] = "echo '[check] all passed'" if step5a_ok else "echo '[check] FAIL x'; exit 1"
    for marker in ("CHECK_DONE = False\n", "HARNESS_DONE = False\n", "P1 = None\n", "SLOW_DONE = False\n",
                   "CENSUS_DONE = False\n", "WORK REMAINS"):
        exec(cell(cells, marker), ns)
    return ns


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    ref = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%H"], capture_output=True, text=True).stdout.strip()
    return build(tmp_path_factory.mktemp("nb"), ref), ref


@pytest.mark.slow
def test_two_sessions_end_to_end(tmp_path, capsys, built):
    cells, ref = built
    root = tmp_path / "run"
    ns = session(cells, root, tmp_path, ref)
    assert ns["FAILURE"] is None and ns["CENSUS_DONE"]
    report = (root / "xvla_census_report.txt").read_text()
    assert "P1: 282 of 300" in report and "census: 18 failed states; at 0 of 8: 17/18" in report
    assert "at 0 of 32: 16/18" in report and "READING: most survive" in report
    assert "800-step rerun, slow: 4/1" in report and "2/0 1/8" in report and "6/1 1/32" in report
    assert "CENSUS DONE: download xvla_census_results.zip; READING: most survive" in capsys.readouterr().out
    assert not (root / "p3").exists() and len((root / "xvla_census_table.csv").read_text().splitlines()) == 19
    slow = json.loads((root / "slow/task_4/state1/provenance.jsonl").read_text())["settings"]
    assert slow["max_steps"] == 800 and slow["seeds"] == "71004"
    ns = session(cells, root, tmp_path, ref)                             # nothing left but the harness
    out = capsys.readouterr().out
    assert ns["CENSUS_DONE"] and ns["HARNESS_JOBS"] == ["a"]
    for stage, n in (("P1", 10), ("800-step reruns", 18), ("census, first part", 18), ("census, second part", 17)):
        assert f"{stage}: 0 of {n} jobs to run" in out
    assert (root / "xvla_census_report.txt").read_text().splitlines()[3:] == report.splitlines()[3:]


@pytest.mark.slow
def test_a_rerun_that_contradicts_p1_stops_before_the_census(tmp_path, built):
    cells, ref = built
    ns = session(cells, tmp_path / "run", tmp_path, ref, FAKE_CONTRADICT="1")
    assert ns["FAILURE"].startswith("the slow gate failed") and not (tmp_path / "run" / "p2").exists()


@pytest.mark.slow
def test_no_failures_ends_with_a_reading_and_a_low_p1_stops(tmp_path, built, capsys):
    cells, ref = built
    ns = session(cells, tmp_path / "none", tmp_path, ref, FAKE_FAILED_STATES="0")
    assert ns["FAILURE"] is None and ns["CENSUS_DONE"] and not (tmp_path / "none" / "p2").exists()
    assert "READING: 0 failed states (< 8): X-VLA fails too rarely" in capsys.readouterr().out
    ns = session(cells, tmp_path / "low", tmp_path, ref, FAKE_FAILED_STATES="7")
    assert ns["FAILURE"].startswith("the p1 gate failed") and not (tmp_path / "low" / "slow").exists()


@pytest.mark.slow
@pytest.mark.parametrize("n", [1, 7])
def test_too_few_failures_end_with_the_reading_in_every_session(tmp_path, built, capsys, n):
    cells, ref = built
    root = tmp_path / "run"
    for _ in range(2):
        ns = session(cells, root, tmp_path, ref, FAKE_FAILED_STATES=str(n), FAKE_ONLY_TASK_0="1")
        assert ns["FAILURE"] is None and ns["CENSUS_DONE"] and not (root / "p2").exists() and not (root / "slow").exists()
        assert f"CENSUS DONE: download xvla_census_results.zip; READING: {n} failed states (< 8)" in capsys.readouterr().out


@pytest.mark.slow
def test_a_failed_adapter_check_or_no_time_runs_nothing(tmp_path, built, capsys):
    cells, ref = built
    ns = session(cells, tmp_path / "a", tmp_path, ref, step5a_ok=False)
    assert "check_step5a failed" in ns["FAILURE"] and not (tmp_path / "a" / "harness").exists()
    ns = session(cells, tmp_path / "b", tmp_path, ref, stop_at_h=0.0)
    assert ns["FAILURE"] is None and not ns["CENSUS_DONE"] and "WORK REMAINS" in capsys.readouterr().out


def test_settings_and_no_p1_leftovers(tmp_path):
    cells = build(tmp_path)
    s = cell(cells, "T_SESSION = time.time()")
    assert 'REPO_REF = "' + "f" * 40 + '"' in s and "efficient_vla_runs/xvla_census" in s
    assert "MIN_NOISE_CHANGE = 0.0001" in s and "SLOW_STEPS = 800" in s and "N_ACTION_STEPS = 10" in s
    assert f'"lerobot/xvla-libero", "{x.POLICY_REVISION}"' in s and 'GPU_TYPE = "NVIDIA L4"' in s
    everything = "\n".join(cells)
    assert not re.search(r"analyze_xvla_p1|xvla_p1_results|runs/xvla_p1", everything)
    assert "--family repeat" not in everything                           # no constant-noise test
    assert "xvla_census_results.zip" in cell(cells, "files.download")
    for source in cells:
        if not source.lstrip().startswith(("%", "!")):
            compile(source, "cell", "exec")
