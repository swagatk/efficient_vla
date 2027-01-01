"""noise_reachability/build_colab_xvla_p3_notebook.py: the notebook's cells, run for real from the resume cell to the end against a
fake episode program (no simulator, no X-VLA): the jobs fit analyze_xvla_p3.py's gates, sessions resume, second tries, stops."""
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
import analyze_xvla_p1 as x  # noqa: E402
import analyze_xvla_p3 as q  # noqa: E402

FAKE = r'''
import argparse, csv, json, os, sys
from pathlib import Path
mode = sys.argv[1]
p = argparse.ArgumentParser()
for k in ("--policy_path", "--rename_map", "--n_action_steps", "--output_dir", "--policies", "--init_states", "--seeds", "--family",
          "--noise_ids"):
    p.add_argument(k)
p.add_argument("--task_id", type=int); p.add_argument("--init_state", type=int); p.add_argument("--max_steps", type=int, default=520)
a = p.parse_args(sys.argv[2:])
assert a.rename_map == "{}" and a.n_action_steps == "10"
env = os.environ.get
odd = a.output_dir.endswith(tuple(env("FAKE_ODD", "never").split(",")))
if a.output_dir.endswith(env("FAKE_CRASH", "never")):
    sys.exit(1)
out, t = Path(a.output_dir), a.task_id
out.mkdir(parents=True, exist_ok=True)
def ids(spec):
    r = []
    for part in spec.split(","):
        lo, hi = (part.split("-") + [part])[:2]
        r += list(range(int(lo), int(hi) + 1))
    return r
settings = {"policy_path": a.policy_path, "rename_map": {}, "n_action_steps": 10, "max_steps": a.max_steps, "task_id": t}
rec = {"git_commit": env("FAKE_COMMIT"), "git_dirty": False, "git_dirty_noise_reachability": False, "gpus": ["NVIDIA L4"],
       "packages": json.loads(env("FAKE_PACKAGES")), "settings": settings, "control_mode": "absolute"}
def provenance():
    with open(out / "provenance.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
resistant = [tuple(map(int, k.split("/"))) for k in env("FAKE_RESISTANT", "0/40,8/49").split(",") if k]
failed = resistant + [tuple(map(int, k.split("/"))) for k in env("FAKE_RESCUED", "0/33,2/31").split(",") if k]
if mode == "scene":
    path = out / f"scene_state{a.init_state}.json"
    if path.exists():
        sys.exit(0)
    settings["init_state"] = a.init_state
    provenance()
    if env("FAKE_NO_SCENE"):
        sys.exit(0)
    moved = {"plate_1_main": 0.1} if f"{t}/{a.init_state}" in env("FAKE_MOVED", "").split(",") else {}
    path.write_text(json.dumps({"task_id": t, "init_state": a.init_state, "same": not moved, "moved": moved,
                                "noise_id": 3000, "seeds": [7000, 7001]})[:int(env("FAKE_CUT", "9999"))])
    sys.exit(0)
rows = []
if mode == "eval":
    settings.update({"policies": a.policies, "init_states": a.init_states, "seeds": a.seeds})
    for seed in ids(a.seeds):
        for s in ids(a.init_states):
            if seed < 1003:
                y, n = {1000: (0, 520), 1001: (1, 206), 1002: (1, 206 + odd)}[seed]
            else:
                y = int((t, s) not in failed); n = 300 if y else a.max_steps
            rows.append([t, seed, s, y, n])
    path = out / "per_episode_base.csv"
else:
    s = a.init_state
    settings.update({"init_state": s, "family": a.family, "noise_ids": a.noise_ids, **{k: None for k in (
        "jitter_seeds", "rho", "sigma", "record_dir", "lora_dir", "feature_dir", "action_offset_scale", "perturb_scale",
        "perturb_seeds", "offset_rho")}})
    assert a.max_steps == 520
    for k in ids(a.noise_ids):
        if k < 3:
            y, n = int(k == 1), 210 + odd
        elif k < 90000:                                    # a rescued state succeeds in draw 2; 2/31 only in draw 20
            y = int((t, s) not in resistant and (k - 81200) % 40 == (20 if (t, s) == (2, 31) else 2)); n = 250 if y else 520
        else:                                              # the test: repeat solves 1 id in 5
            y = int(a.family == "repeat" and k % 5 == 0); n = 250 if y else 520
        rows.append([t, 1000 + k, s, y, n])
    path = out / f"per_episode_{a.family}_state{s}.csv"
have = {(int(r["seed"]), int(r["init_state"])) for r in csv.DictReader(open(path))} if path.exists() else set()
todo = [r for r in rows if (r[1], r[2]) not in have]
if not todo:
    sys.exit(0)
provenance()
new = not path.exists()
control = "relative" if a.output_dir.endswith(env("FAKE_RELATIVE", "never")) else "absolute"
with open(path, "a", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["task_id", "seed", "init_state", "success", "steps"])
    for r in todo[:10]:
        w.writerow(r)
        print(f"[eval] base task {t} seed {r[1]} init {r[2]}: success={r[3]} steps={r[4]} control={control} time=1s" if mode == "eval"
              else f"[search] {a.family} noise {r[1] - 1000} seed {r[1]} init {r[2]}: success={r[3]} steps={r[4]} time=1.0s")
sys.exit(3 if len(todo) > 10 else 0)
'''


def build(tmp_path, ref="f" * 40):
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, "noise_reachability/build_colab_xvla_p3_notebook.py", ref, str(out)], cwd=REPO,
                   check=True, capture_output=True)
    return ["".join(k["source"]) for k in json.load(open(out))["cells"] if k["cell_type"] == "code"]


def cell(cells, marker):
    found = [k for k in cells if marker in k]
    assert len(found) == 1, marker
    return found[0]


STAGES = ("CHECK_DONE = False\n", "HARNESS_DONE = False\n", "SCENES_DONE = False\n", "P1 = None\n", "DRAWS_DONE = False\n", "SELECTED = None\n",
          "SLOW_DONE = False\n", "P3_DONE = False\n", "WORK REMAINS")


def session(cells, root, tmp_path, ref, stop_at_h=5.0, changed="", until=None, **env):
    """One session, up to and without the stage ``until``."""
    real_time = __import__("time")
    ns = {}
    exec(cell(cells, "T_SESSION = time.time()"), ns)
    ns["time"] = types.SimpleNamespace(time=real_time.time, strftime=real_time.strftime, sleep=lambda s: real_time.sleep(0.01))
    fake, py = tmp_path / "fake.py", sys.executable
    fake.write_text(FAKE)
    ns.update({"OUT_ROOT": str(root), "REPO": str(REPO), "PY": py, "STOP_AT_H": stop_at_h, "PARALLEL": 6,
               "POLICY_PATH": f"/root/.cache/huggingface/hub/{x.POLICY_SNAPSHOT}",
               "RUN_ENV": dict(os.environ, FAKE_COMMIT=ref, FAKE_PACKAGES=q.census_stamp()[0], PYTHONPATH=str(REPO), **env)})
    os.makedirs(f"{root}/logs", exist_ok=True)
    real_sh, asked = ns["sh"], []

    def sh(cmd, *a_, **k):                       # what changed since the census is the test's, not this checkout's
        if " diff --name-only " in cmd:
            asked.append(cmd)
            return types.SimpleNamespace(stdout=changed, stderr="", returncode=0)
        return real_sh(cmd, *a_, **k)
    ns["sh"] = sh
    exec(cell(cells, "RESUMING"), ns)
    assert len(asked) == 1 and "--name-only 113eed6d02241a398a35fa16c441a17d538e0628 HEAD -- '*.py' '*requirements*'" in asked[0]
    exec(cell(cells, "def run_jobs(jobs"), ns)
    for name, mode, script in (("SEARCH", "search", "deep_noise_search"), ("EVAL", "eval", "eval_noise_selection"),
                               ("SCENE", "scene", "check_scene")):
        real = f"cd {REPO} && {py} -u noise_reachability/{script}.py"
        assert ns[name].startswith(real), ns[name]
        ns[name] = ns[name].replace(real, f"{py} -S {fake} {mode}")
    assert "check_step5a.py --task_id 0 --min_noise_change 0.0001 --policy_path" in ns["STEP5A"]
    ns["STEP5A"] = "echo '[check] all passed'"
    for marker in STAGES:
        if marker == until:
            break
        exec(cell(cells, marker), ns)
    return ns


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    ref = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%H"], capture_output=True, text=True).stdout.strip()
    return build(tmp_path_factory.mktemp("nb"), ref), ref


FEW = {"FAKE_RESISTANT": "", "FAKE_RESCUED": ""}                         # no new failure: the census's four states


@pytest.mark.slow
def test_end_to_end_and_again(tmp_path, built, capsys):
    cells, ref = built
    root = tmp_path / "run"
    ns = session(cells, root, tmp_path, ref)
    assert ns["FAILURE"] is None and ns["P3_DONE"]
    report = (root / "xvla_p3_report.txt").read_text()
    assert "P1, states 30-49: 196 of 200" in report and "at 0 of 8: 3/4" in report and "at 0 of 32: 2/4" in report
    assert "selected: 0/40, 1/18, 6/14, 8/49, 9/13, 6/20" in report and "0/40 failed" in report
    assert "pooled: repeat 48/240" in report and "sampled 0/240" in report and "READING: passes" in report
    assert "DONE: download xvla_p3_results.zip; READING: passes" in capsys.readouterr().out
    assert len(list((root / "p3").rglob("per_episode_*.csv"))) == 48 and len(list((root / "slow").rglob("*.csv"))) == 2
    assert json.loads((root / "slow/task_0/state40/provenance.jsonl").read_text())["settings"]["max_steps"] == 800
    ns = session(cells, root, tmp_path, ref)                             # nothing left but the harness
    out = capsys.readouterr().out
    assert ns["P3_DONE"] and ns["HARNESS_JOBS"] == ["base_a", "repeat_a"] and "RESUMING - session 1" in out
    for stage, n in (("P1", 10), ("screen, first part", 4), ("screen, second part", 3), ("800-step reruns", 2), ("the test", 48)):
        assert f"{stage}: 0 of {n} jobs to run" in out
    assert "scene check 0/40" not in out and (root / "xvla_p3_report.txt").read_text().splitlines()[4:] == report.splitlines()[4:]


@pytest.mark.slow
def test_cut_off_files_are_finished(tmp_path, built):
    cells, ref = built
    root = tmp_path / "run"
    session(cells, root, tmp_path, ref)
    files = [root / f for f in ("p1/task_4/per_episode_base.csv", "p2/task_0/screen2/state40/per_episode_sampled_state40.csv",
                                "p3/task_1/repeat/state18_block1/per_episode_repeat_state18.csv")]
    whole = {f: f.read_text() for f in files}
    for f in files:
        f.write_text("".join(whole[f].splitlines(keepends=True)[:4]))
    shutil.rmtree(root / "p3/task_9/sampled/state13_block3")
    assert session(cells, root, tmp_path, ref)["P3_DONE"] and {f: f.read_text() for f in files} == whole


@pytest.mark.slow
@pytest.mark.parametrize("job", ["base", "repeat"])
def test_the_second_try(tmp_path, built, capsys, job):
    cells, ref = built
    root = tmp_path / "run"
    run = dict(until="P1 = None\n")
    assert session(cells, root, tmp_path, ref, **run)["HARNESS_DONE"]
    ns = session(cells, root, tmp_path, ref, **run, FAKE_ODD=f"session1/{job}_a")
    assert ns["HARNESS_DONE"] and "harness, second try: 1 of 1 jobs" in capsys.readouterr().out
    f = root / f"harness/session1/{job}_retry" / ns["HARNESS_FILES"][job]
    whole = f.read_text()
    for kept in (0, len(whole) - 20, len(whole) - 2):                    # a second try cut off by a dead session starts again
        f.write_text(whole[:kept])
        (root / f"logs/harness1_{job}_retry.log").unlink()
        assert session(cells, root, tmp_path, ref, **run)["HARNESS_DONE"] and f.read_text() == whole
        assert "removed an unfinished second" in capsys.readouterr().out
    ns = session(cells, root, tmp_path, ref, **run, FAKE_ODD=f"session5/{job}_a,session5/{job}_retry")
    assert ns["FAILURE"].startswith("the harness gate failed") and not ns["HARNESS_DONE"]


@pytest.mark.slow
def test_the_first_sessions_repeat_and_an_unfinished_harness(tmp_path, built):
    cells, ref = built
    run = dict(until="P1 = None\n")
    ns = session(cells, tmp_path / "a", tmp_path, ref, **run, FAKE_ODD="repeat_b")
    assert ns["HARNESS_DONE"] and (tmp_path / "a/harness/session0/repeat_retry").exists()
    root = tmp_path / "b"
    session(cells, root, tmp_path, ref, **run)
    f = root / "harness/session0/repeat_b/per_episode_repeat_state0.csv"
    f.write_text(f.read_text()[:-2])
    ns = session(cells, root, tmp_path, ref, **run)
    assert ns["HARNESS_DONE"] and ns["HARNESS_JOBS"] == ["base_a", "repeat_a", "repeat_b"]
    assert (root / "harness/_aborted_session0").exists()


@pytest.mark.slow
def test_stops(tmp_path, built, capsys):
    cells, ref = built
    ns = session(cells, tmp_path / "a", tmp_path, ref, FAKE_RELATIVE="base_a")
    assert ns["FAILURE"].startswith("harness0_base_a did not run on absolute control") and ns["P1"] is None
    ns = session(cells, tmp_path / "b", tmp_path, ref, FAKE_RESISTANT=",".join(f"{t}/{s}" for t in range(3) for s in range(30, 43)))
    assert ns["FAILURE"].startswith("the p1 gate failed") and not list((tmp_path / "b/p2").glob("*/screen*"))   # 39 failures
    ns = session(cells, tmp_path / "c", tmp_path, ref, stop_at_h=0.0)
    assert ns["FAILURE"] is None and not ns["P3_DONE"] and "WORK REMAINS" in capsys.readouterr().out
    ns = session(cells, tmp_path / "d", tmp_path, ref, **FEW, FAKE_CRASH="p3/task_6/repeat/state14_block2")
    assert "p3_repeat_task6_state14_block2" in ns["FAILURE"] and not ns["P3_DONE"]


@pytest.mark.slow
def test_the_census_states_scenes_come_before_the_long_part(tmp_path, built, capsys):
    cells, ref = built
    ns = session(cells, tmp_path / "a", tmp_path, ref, until="P1 = None\n")
    assert ns["SCENES_DONE"] and "scene checks of the census's states: 4 of 4" in capsys.readouterr().out
    assert sorted(f.name for f in (tmp_path / "a/p2").rglob("*.json")) == [f"scene_state{s}.json" for s in (13, 14, 18, 20)]
    for env, match in (({"FAKE_CRASH": "p2/task_9/scene"}, "failed: {'scene_task9_state13'"), ({"FAKE_NO_SCENE": "1"}, "wrote no result")):
        root = tmp_path / match[:6].strip()
        ns = session(cells, root, tmp_path, ref, **env)
        assert match in ns["FAILURE"] and ns["P1"] is None and not (root / "p1").exists()
    ns = session(cells, tmp_path / "cut", tmp_path, ref, FAKE_CUT="20")  # written, but not whole
    assert ns["FAILURE"].startswith("the scenes gate failed") and not (tmp_path / "cut/p1").exists()
    assert "is empty or cut off: delete it on Drive" in capsys.readouterr().out


@pytest.mark.slow
def test_too_few_states_end_with_the_reading(tmp_path, built, capsys):
    cells, ref = built
    ns = session(cells, tmp_path / "run", tmp_path, ref, **FEW, FAKE_MOVED="6/14")
    assert ns["P3_DONE"] and ns["FAILURE"] is None and not (tmp_path / "run/p3").exists()
    assert "READING: not read: 3 selected states (< 4)" in capsys.readouterr().out


@pytest.mark.parametrize("changed, match", [("tests/test_x.py vla_core/envs.py", "vla_core/envs.py"),
                                            ("noise_reachability/deep_noise_search.py", "deep_noise_search.py"),
                                            ("hybrid_diffusion/requirements-colab.txt", "requirements-colab.txt")])
def test_changed_episode_code_is_refused(tmp_path, built, changed, match):
    with pytest.raises(AssertionError, match=match):
        session(built[0], tmp_path / "run", tmp_path, built[1], changed=changed)


def test_another_commits_folder_is_refused(tmp_path, built):
    (tmp_path / "run").mkdir()
    (tmp_path / "run/repo_commit.txt").write_text("e" * 40 + "\n")
    with pytest.raises(AssertionError, match="a new run needs a new folder"):
        session(built[0], tmp_path / "run", tmp_path, built[1])


def test_what_really_changed_since_the_census_is_allowed(built):
    # the commit the run's notebook is pinned to, not HEAD: work after the run does not bear on it
    ran = json.loads((REPO / "noise_reachability" / "colab_xvla_p3.ipynb").read_text())
    pin = re.search(r'^REPO_REF = "([0-9a-f]{40})"', "\n".join("".join(c["source"]) for c in ran["cells"]), re.M).group(1)
    r = subprocess.run(["git", "-C", str(REPO), "diff", "--name-only", "113eed6d02241a398a35fa16c441a17d538e0628", pin, "--", "*.py",
                        "*requirements*"], capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("no git history here")
    may = ast.literal_eval(re.search(r"^MAY_DIFFER = (\(.*?\))", cell(built[0], "RESUMING"), re.M).group(1))
    changed = r.stdout.split()
    assert changed and [f for f in changed if not f.startswith(may)] == []


def test_settings_and_no_census_leftovers(tmp_path):
    cells = build(tmp_path)
    s = cell(cells, "T_SESSION = time.time()")
    assert 'REPO_REF = "' + "f" * 40 + '"' in s and 'efficient_vla_runs/xvla_p3"' in s and 'GPU_TYPE = "NVIDIA L4"' in s
    assert "MIN_NOISE_CHANGE = 0.0001" in s and "SLOW_STEPS = 800" in s and "N_ACTION_STEPS = 10" in s
    assert f'"lerobot/xvla-libero", "{x.POLICY_REVISION}"' in s and "9: ('30-49', '71009')" in s
    everything = "\n".join(cells)
    assert not re.search(r"analyze_xvla_census|analyze_xvla_p1|xvla_census_|runs/xvla_census|RUN1_COMMIT|_replays", everything)
    assert "cd '{DRIVE_DIR}' && zip -q -r /content/xvla_p3_results.zip run1 -x" in cell(cells, "files.download")
    for source in cells:
        compile(source, "cell", "exec")
