"""noise_reachability/build_colab_xvla_census_notebook.py: the notebook's cells, run for real from the resume cell to the
end against a fake episode program (no simulator, no X-VLA): the jobs and their flags fit analyze_xvla_census.py's gates, a
session resumes, run 1's real P1 and reruns are continued, rescues are replayed, too few failures stop the right stage."""
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_xvla_census as c  # noqa: E402
import analyze_xvla_p1 as x  # noqa: E402

PACKAGES = json.loads((c.RUN1_BASE / "p1/task_0/provenance.jsonl").read_text().splitlines()[0])["packages"]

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
                if seed == 1002 and a.output_dir.endswith(tuple(os.environ.get("FAKE_ODD_HARNESS", "never").split(","))):
                    n = 196
            elif a.max_steps == 800:                       # reruns: 4/1 is slow; 0/0 may contradict P1
                y, n = (1, 700) if (t, s) == (4, 1) else (0, 800)
                if os.environ.get("FAKE_CONTRADICT") and (t, s) == (0, 0):
                    y, n = 1, 400
            else:                                          # P1: the first states fail (task 9 never)
                y = int(s >= n_fail or t == 9 or (t > 0 and "FAKE_ONLY_TASK_0" in os.environ)); n = 300 if y else 520
            rows.append([t, seed, s, y, n])
    path = out / "per_episode_base.csv"
else:
    s = int(a.init_state)
    settings.update({"init_state": s, "family": a.family, "noise_ids": a.noise_ids, **{k: None for k in (
        "jitter_seeds", "rho", "sigma", "record_dir", "lora_dir", "feature_dir", "action_offset_scale", "perturb_scale",
        "perturb_seeds", "offset_rho")}})
    assert a.family == "sampled" and a.max_steps == 520
    for k in ids(a.noise_ids):
        j = (k - 80000) % 40                               # 2/0 is rescued by draw 3, 6/1 by draw 20
        y = int((t, s, j) in {(2, 0, 3), (6, 1, 20)} or f"{t},{s},{j}" == os.environ.get("FAKE_HIT"))
        if a.output_dir.endswith(os.environ.get("FAKE_NO_REPEAT", "never")):
            y = 0
        rows.append([t, 1000 + k, s, y, 250 if y else 520])
    path = out / f"per_episode_sampled_state{s}.csv"
# like the real programs: finished episodes are skipped, provenance comes first, at most 10 episodes a process (exit 3: more)
have = {(int(r["seed"]), int(r["init_state"])) for r in csv.DictReader(open(path))} if path.exists() else set()
todo = [r for r in rows if (r[1], r[2]) not in have]
if not todo:
    sys.exit(0)
rec = {"git_commit": os.environ["FAKE_COMMIT"], "git_dirty": False, "git_dirty_noise_reachability": False,
       "gpus": ["NVIDIA L4"], "packages": json.loads(os.environ["FAKE_PACKAGES"]),
       "settings": settings, "control_mode": "absolute"}
with open(out / "provenance.jsonl", "a") as f:
    f.write(json.dumps(rec) + "\n")
new = not path.exists()
control = "relative" if a.output_dir.endswith(os.environ.get("FAKE_RELATIVE", "never")) else "absolute"
with open(path, "a", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["task_id", "seed", "init_state", "success", "steps"])
    for r in todo[:10]:
        w.writerow(r)
        print(f"[eval] base task {t} seed {r[1]} init {r[2]}: success={r[3]} steps={r[4]} control={control} time=1s")
sys.exit(3 if len(todo) > 10 else 0)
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


def session(cells, root, tmp_path, ref, stop_at_h=5.0, step5a_ok=True, changed="", earlier=None, **env):
    """One session; ``earlier``: the commits of the sessions before the first one (default one of run 1's)."""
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
               "RUN_ENV": dict(os.environ, FAKE_COMMIT=ref, FAKE_PACKAGES=json.dumps(PACKAGES), PYTHONPATH=str(REPO), **env)})
    os.makedirs(f"{root}/logs", exist_ok=True)
    if not Path(root, "repo_commit.txt").exists() and earlier != []:
        Path(root, "repo_commit.txt").write_text("".join(f"{q}\n" for q in earlier or [c.RUN1_COMMIT]))
    real_sh, asked = ns["sh"], []

    def sh(cmd, *a_, **k):                       # what changed since run 1 is the test's, not this checkout's
        if " diff --name-only " in cmd:
            asked.append(cmd)
            return types.SimpleNamespace(stdout=changed, stderr="", returncode=0)
        return real_sh(cmd, *a_, **k)
    ns["sh"] = sh
    exec(cell(cells, "RESUMING"), ns)
    assert len(asked) == 1 and f"--name-only {c.RUN1_COMMIT} HEAD -- '*.py' '*requirements*'" in asked[0]
    exec(cell(cells, "def run_jobs(jobs"), ns)
    for name, mode, script in (("SEARCH", "search", "deep_noise_search"), ("EVAL", "eval", "eval_noise_selection")):
        real = f"cd {REPO} && {py} -u noise_reachability/{script}.py"
        assert ns[name].startswith(real), ns[name]
        ns[name] = ns[name].replace(real, f"{py} -S {fake} {mode}")
    assert ns["STEP5A"].startswith(f"cd {REPO} && {py} -u noise_reachability/check_step5a.py --task_id 0 "
                                   "--min_noise_change 0.0001 --policy_path"), ns["STEP5A"]
    ns["STEP5A"] = "echo '[check] all passed'" if step5a_ok else "echo '[check] FAIL x'; exit 1"
    for marker in ("CHECK_DONE = False\n", "HARNESS_DONE = False\n", "P1 = None\n", "SLOW_DONE = False\n",
                   "DRAWS_DONE = False\n", "CENSUS_DONE = False\n", "WORK REMAINS"):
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
    assert "replays of 6/1: draw 80620 succeeds in 3 of 3, the P1 seed in 0 of 3: confirmed" in report
    assert "SEC. 4 SENTENCE: withdraw it or limit it to one chunk: 1 of 1 rescues confirmed" in report
    again = tmp_path / "run_replays"
    assert len(list(again.rglob("per_episode_*.csv"))) == 6 and not (again / "task_2").exists()
    assert json.loads((again / "task_6/state1/p1seed/rep3/provenance.jsonl").read_text())["settings"]["max_steps"] == 520
    assert not (root / "p3").exists() and len((root / "xvla_census_table.csv").read_text().splitlines()) == 19
    slow = json.loads((root / "slow/task_4/state1/provenance.jsonl").read_text())["settings"]
    assert slow["max_steps"] == 800 and slow["seeds"] == "71004"
    ns = session(cells, root, tmp_path, ref)                             # nothing left but the harness
    out = capsys.readouterr().out
    assert ns["CENSUS_DONE"] and ns["HARNESS_JOBS"] == ["a"]
    for stage, n in (("P1", 10), ("800-step reruns", 18), ("census, first part", 18), ("census, second part", 17), ("replays", 6)):
        assert f"{stage}: 0 of {n} jobs to run" in out
    assert (root / "xvla_census_report.txt").read_text().splitlines()[3:] == report.splitlines()[3:]


@pytest.mark.slow
def test_a_rerun_that_contradicts_p1_no_longer_stops_the_census(tmp_path, built):
    cells, ref = built                                                   # amendment of 2026-12-28, point 2
    ns = session(cells, tmp_path / "run", tmp_path, ref, FAKE_CONTRADICT="1", FAKE_NO_REPEAT="draw/rep2")
    report = (tmp_path / "run" / "xvla_census_report.txt").read_text()
    assert ns["FAILURE"] is None and ns["CENSUS_DONE"] and "800-step rerun, not repeated: 0/0" in report
    assert "draw 80620 succeeds in 2 of 3, the P1 seed in 0 of 3: not confirmed" in report
    assert "SEC. 4 SENTENCE: not decided by this run: 1 of" in report


@pytest.mark.slow
def test_the_real_run_1_is_continued(tmp_path, built, capsys):
    cells, ref = built
    root = tmp_path / "run"
    shutil.copytree(c.RUN1_BASE, root)
    fake = tmp_path / "fake.py"
    fake.write_text(FAKE)
    for job in "ab":                                                     # run 1's harness, at its commit
        subprocess.run([sys.executable, "-S", str(fake), "eval", "--policy_path", f"/root/.cache/huggingface/hub/{x.POLICY_SNAPSHOT}",
                        "--rename_map", "{}", "--n_action_steps", "10", "--policies", "base", "--task_id", "5", "--init_states",
                        "0", "--seeds", "1000-1002", "--output_dir", str(root / "harness/session0" / job)], check=True,
                       env=dict(os.environ, FAKE_COMMIT=c.RUN1_COMMIT, FAKE_PACKAGES=json.dumps(PACKAGES)))
    before = {f: f.read_bytes() for part in ("p1", "slow") for f in (root / part).rglob("*") if f.is_file()}
    ns = session(cells, root, tmp_path, ref, earlier=[c.RUN1_COMMIT], FAKE_HIT="0,14,9", FAKE_FAILED_STATES="30")
    out, report = capsys.readouterr().out, (root / "xvla_census_report.txt").read_text()
    assert ns["FAILURE"] is None and ns["CENSUS_DONE"] and ns["HARNESS_JOBS"] == ["a"] and "RESUMING - session 1" in out
    assert "P1: 0 of 10 jobs to run" in out and "800-step reruns: 0 of 30 jobs to run" in out
    assert "census, first part: 30 of 30" in out and "replays: 6 of 6" in out
    assert "P1: 270 of 300" in report and "at 0 of 32: 29/30" in report and f"commit {ref} (P1 and reruns: {c.RUN1_COMMIT})" in report
    assert "replays of 0/14: draw 80369 succeeds in 3 of 3, the P1 seed in 0 of 3: confirmed" in report
    assert {f: f.read_bytes() for f in before} == before                 # run 1's files are not touched
    assert (root / "repo_commit.txt").read_text().split() == [c.RUN1_COMMIT, ref]


@pytest.mark.slow
def test_a_harness_that_differs_gets_one_second_try(tmp_path, built, capsys):
    cells, ref = built
    root = tmp_path / "run"
    few = {"FAKE_FAILED_STATES": "1", "FAKE_ONLY_TASK_0": "1"}
    assert session(cells, root, tmp_path, ref, **few)["CENSUS_DONE"]                                # session 1: a and b
    ns = session(cells, root, tmp_path, ref, **few, FAKE_ODD_HARNESS="session2/a")
    out = capsys.readouterr().out
    assert ns["FAILURE"] is None and ns["CENSUS_DONE"] and "harness, second try: 1 of 1 jobs to run" in out
    assert (root / "logs/harness2_retry.log").exists()
    ns = session(cells, root, tmp_path, ref, **few)                      # the resolved session does not come up again
    assert ns["CENSUS_DONE"] and "second try: " not in capsys.readouterr().out
    ns = session(cells, root, tmp_path, ref, **few, FAKE_ODD_HARNESS="session4/a,session4/retry")
    assert ns["FAILURE"].startswith("the harness gate failed") and not ns["HARNESS_DONE"]


@pytest.mark.slow
def test_a_second_try_left_by_a_dead_session_is_run_by_the_next(tmp_path, built, capsys):
    cells, ref = built
    root = tmp_path / "run"
    few = {"FAKE_FAILED_STATES": "1", "FAKE_ONLY_TASK_0": "1"}
    session(cells, root, tmp_path, ref, **few)
    session(cells, root, tmp_path, ref, **few, FAKE_ODD_HARNESS="session2/a")
    shutil.rmtree(root / "harness/session2/retry")                       # as if the session had ended before it
    ns = session(cells, root, tmp_path, ref, **few)
    assert ns["CENSUS_DONE"] and (root / "harness/session2/retry/per_episode_base.csv").exists()


@pytest.mark.slow
def test_a_second_try_cut_off_by_a_dead_session_starts_again(tmp_path, built, capsys):
    cells, ref = built
    root = tmp_path / "run"
    few = {"FAKE_FAILED_STATES": "1", "FAKE_ONLY_TASK_0": "1"}
    session(cells, root, tmp_path, ref, **few)
    session(cells, root, tmp_path, ref, **few, FAKE_ODD_HARNESS="session2/a")
    f = root / "harness/session2/retry/per_episode_base.csv"
    whole = f.read_text()
    for kept in (0, 20, len(whole) - 20, len(whole) - 2):                # nothing, no row, part of a row, all but the line end
        f.write_text(whole[:kept])
        (root / "logs/harness2_retry.log").unlink()                      # Drive may lose the log and keep the rows
        ns = session(cells, root, tmp_path, ref, **few)
        assert ns["FAILURE"] is None and ns["CENSUS_DONE"] and "removed an unfinished second" in capsys.readouterr().out
        assert f.read_text() == whole and len((f.parent / "provenance.jsonl").read_text().splitlines()) == 1


@pytest.mark.slow
def test_a_first_try_with_a_cut_off_last_row_is_set_aside(tmp_path, built):
    cells, ref = built
    root = tmp_path / "run"
    few = {"FAKE_FAILED_STATES": "1", "FAKE_ONLY_TASK_0": "1"}
    session(cells, root, tmp_path, ref, **few)
    session(cells, root, tmp_path, ref, **few)
    f = root / "harness/session2/a/per_episode_base.csv"
    f.write_text(f.read_text()[:-2])
    assert session(cells, root, tmp_path, ref, **few)["CENSUS_DONE"] and (root / "harness/_aborted_session2").exists()


@pytest.mark.slow
def test_the_second_trys_log_is_checked(tmp_path, built):
    cells, ref = built
    root = tmp_path / "run"
    few = {"FAKE_FAILED_STATES": "1", "FAKE_ONLY_TASK_0": "1"}
    session(cells, root, tmp_path, ref, **few)
    ns = session(cells, root, tmp_path, ref, **few, FAKE_ODD_HARNESS="session2/a", FAKE_RELATIVE="session2/retry")
    assert ns["FAILURE"].startswith("harness2_retry did not run on absolute control") and not ns["HARNESS_DONE"]


@pytest.mark.slow
def test_cut_off_screens_are_finished_and_damaged_ones_stop_the_session(tmp_path, built, capsys):
    cells, ref = built
    root = tmp_path / "run"
    ns = session(cells, root, tmp_path, ref)
    report = (root / "xvla_census_report.txt").read_text()
    files = [root / f"p2/task_{t}/screen{part}/state{s}/per_episode_sampled_state{s}.csv"
             for part, t, s, in ((1, 0, 0), (1, 6, 1), (2, 6, 1), (2, 8, 0))]
    whole = {f: f.read_text() for f in files}
    for f, rows in zip(files, (1, 7, 1, 23)):
        f.write_text("".join(whole[f].splitlines(keepends=True)[:rows + 1]))
    ns = session(cells, root, tmp_path, ref)
    out = capsys.readouterr().out
    assert ns["CENSUS_DONE"] and "census, first part: 2 of 18" in out and "census, second part: 2 of 17" in out
    assert {f: f.read_text() for f in files} == whole
    assert (root / "xvla_census_report.txt").read_text().splitlines()[3:] == report.splitlines()[3:]
    files[0].write_text(whole[files[0]][:-6])                            # a row cut off: nothing may be appended to it
    before = files[0].read_text()
    ns = session(cells, root, tmp_path, ref)
    assert ns["FAILURE"].startswith("the harness gate failed") and str(files[0]) in capsys.readouterr().out
    assert files[0].read_text() == before


@pytest.mark.parametrize("earlier, changed, match", [
    ([], "", "must not start a new one"), (["e" * 40], "", "does not start"), (["REF", c.RUN1_COMMIT], "", "does not start"),
    (["REF"], "", "does not start with run 1"), ([c.RUN1_COMMIT, "e" * 40], "", "was run at"),
    ([c.RUN1_COMMIT], "hybrid_diffusion/requirements-colab.txt", "requirements-colab.txt"),
    ([c.RUN1_COMMIT], "noise_reachability/full_paper_tables.py week6/x/y.py", "full_paper_tables.py', 'week6/x/y.py"),
    ([c.RUN1_COMMIT], "tests/test_x.py vla_core/envs.py", "vla_core/envs.py"),
    ([c.RUN1_COMMIT], "noise_reachability/eval_noise_selection.py", "eval_noise_selection.py")])
def test_the_resume_cell_refuses(tmp_path, built, earlier, changed, match):
    cells, ref = built
    with pytest.raises(AssertionError, match=match):
        session(cells, tmp_path / "run", tmp_path, ref, changed=changed, earlier=[ref if q == "REF" else q for q in earlier])


def test_the_allowed_changes_are_not_episode_code(built):
    may = re.search(r"^MAY_DIFFER = (\(.*?\))", cell(built[0], "RESUMING"), re.M).group(1)
    may = ast.literal_eval(may)
    for f in ("eval_noise_selection.py", "deep_noise_search.py", "check_step5a.py", "noise_selection.py", "sampler_call.py",
              "noise_processes.py", "action_offset.py"):
        assert (REPO / "noise_reachability" / f).exists() and not f"noise_reachability/{f}".startswith(may)
    for f in ("vla_core/envs.py", "vla_core/policy.py", "robosuite_mujoco_patch.py", "sitecustomize.py"):
        assert not f.startswith(may)
    assert "noise_reachability/analyze_xvla_census.py".startswith(may)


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
    assert f'RUN1_COMMIT = "{c.RUN1_COMMIT}"' in s
    down = cell(cells, "files.download")
    assert "cd '{DRIVE_DIR}' && zip -q -r /content/xvla_census_results.zip run1 run1_replays -x" in down
    assert "xvla_p1_results" not in down
    for source in cells:
        if not source.lstrip().startswith(("%", "!")):
            compile(source, "cell", "exec")
