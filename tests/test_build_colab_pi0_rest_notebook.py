"""noise_reachability/build_colab_pi0_rest_notebook.py: the notebook's cells, run for real from the resume cell to the
end against a fake episode program that writes what deep_noise_search.py, eval_noise_selection.py and check_scene.py
write (no simulator, no pi0), on the real screen states of the committed P1 run 1. Checks that the cells and
analyze_pi0_rest.py's gates fit together: no P1 episode, the 113 screen jobs and their ids, the second part's cap of 40,
the scene checks, P3, a second session that resumes, an unfinished harness set aside, and the final report.
(Adapted from test_build_colab_pi0_main_notebook.py.)"""
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_pi0_main as a  # noqa: E402
import analyze_pi0_rest as rest  # noqa: E402

FAKE = r'''
import argparse, csv, json, os, socket, sys
from pathlib import Path
mode, rest = sys.argv[1], sys.argv[2:]
p = argparse.ArgumentParser()
for k in ("--policy_path", "--rename_map", "--n_action_steps", "--task_id", "--init_state", "--family", "--noise_ids",
          "--output_dir", "--policies", "--init_states", "--seeds"):
    p.add_argument(k)
a = p.parse_args(rest)
assert a.rename_map == "{}" and a.n_action_steps == "10", (a.rename_map, a.n_action_steps)
out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
def ids(spec):
    r = []
    for part in spec.split(","):
        lo, hi = (part.split("-") + [part])[:2]
        r += list(range(int(lo), int(hi) + 1))
    return r
settings = {"policy_path": a.policy_path, "rename_map": {}, "n_action_steps": 10, "max_steps": 520,
            "task_id": int(a.task_id), "output_dir": a.output_dir, "max_episodes_per_process": 10}
t = int(a.task_id)
P0 = {"sampled": {1000: (1, 311), 1001: (1, 207), 1002: (1, 195)}, "repeat": {k: (0, 520) for k in (1000, 1001, 1002)}}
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
        if k < 3:
            y, n = P0[fam][seed]
        elif k >= 90000:                                   # P3: repeat succeeds on every tenth id, sampled never
            y = int(fam == "repeat" and k % 10 == 0); n = 200 if y else 520
        else:                                              # screen: tasks 0, 1, 5, 8 never succeed
            assert 81600 <= k <= 86111, k                  # this run's ids only
            y = int(t not in (0, 1, 5, 8) and k % 8 == 0); n = 200 if y else 520
        rows.append([t, seed, s, y, n])
    append(out / f"per_episode_{fam}_state{s}.csv", rows)
elif mode == "eval":
    assert t == 5 and a.seeds == "1000-1002", "only the harness runs eval_noise_selection: no P1 episode"
    assert a.policies == "base"
    settings.update({"policies": "base", "init_states": a.init_states, "seeds": a.seeds})
    rows = []
    for seed in ids(a.seeds):
        for s in ids(a.init_states):
            if t == 5 and seed < 1003:
                y, n = P0["sampled"][seed]
            else:
                y = int(s >= 17); n = 300 if y else 520
            rows.append([t, seed, s, y, n])
    append(out / "per_episode_base.csv", rows)
else:
    s = int(a.init_state)
    settings.update({"init_state": s})
    moved = {5: {"desk_caddy_1_main": 0.0018}, 8: {"flat_stove_1_main": 0.012}}.get(t, {})
    if (t, s) == (1, 13):                                  # task 1's first screen state: a body moves
        moved = {"wooden_cabinet_1_main": 0.01}
    (out / f"scene_state{s}.json").write_text(json.dumps({"task_id": t, "init_state": s, "same": not moved,
                                                          "moved": moved}))
rec = {"git_commit": os.environ["FAKE_COMMIT"], "git_dirty": False, "git_dirty_noise_reachability": False,
       "gpus": ["NVIDIA L4"], "packages": {"lerobot": "x"}, "settings": settings}
with open(out / "provenance.jsonl", "a") as f:
    f.write(json.dumps(rec) + "\n")
'''


def build(tmp_path, ref):
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, "noise_reachability/build_colab_pi0_rest_notebook.py", ref, str(out)], cwd=REPO,
                   check=True, capture_output=True)
    return ["".join(c["source"]) for c in json.load(open(out))["cells"] if c["cell_type"] == "code"]


def cell(cells, marker):
    found = [c for c in cells if marker in c]
    assert len(found) == 1, marker
    return found[0]


def session(cells, out_root, fake, ref, stop_at_h=5.0):
    """Run the cells from the resume cell to 'Work left?' with the fake programs; returns the namespace."""
    real_time = __import__("time")
    ns = {}
    exec(cell(cells, "T_SESSION = time.time()"), ns)
    ns["time"] = types.SimpleNamespace(time=real_time.time, strftime=real_time.strftime, sleep=lambda s: real_time.sleep(0.01))
    py = sys.executable
    ns.update({"OUT_ROOT": str(out_root), "REPO": str(REPO), "PY": py, "STOP_AT_H": stop_at_h, "PARALLEL": 4,
               "POLICY_PATH": f"/x/snapshots/{a.POLICY_REVISION}",
               "RUN_ENV": dict(os.environ, FAKE_COMMIT=ref, PYTHONPATH=str(REPO))})
    os.makedirs(f"{out_root}/logs", exist_ok=True)
    exec(cell(cells, "RESUMING"), ns)
    exec(cell(cells, "def run_jobs(jobs"), ns)
    for name, mode, script in (("SEARCH", "search", "deep_noise_search"), ("EVAL", "eval", "eval_noise_selection"),
                               ("SCENE", "scene", "check_scene")):
        real = f"cd {REPO} && {py} -u noise_reachability/{script}.py"
        assert ns[name].startswith(real), ns[name]
        ns[name] = ns[name].replace(real, f"{py} -S {fake} {mode}")   # every flag of the real command goes through
    ns["CHECK_DONE"] = True                               # check_step5a needs pi0: not run here
    for marker in ("HARNESS_DONE = False", "P1 = None", "SCREEN_DONE = False", "SELECTED = None", "P3_DONE = False",
                   "WORK REMAINS"):
        exec(cell(cells, marker), ns)
    return ns


@pytest.mark.slow
def test_two_sessions_end_to_end(tmp_path, capsys):
    ref = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%H"], capture_output=True, text=True).stdout.strip()
    cells = build(tmp_path, ref)
    fake = tmp_path / "fake.py"
    fake.write_text(FAKE)
    root = tmp_path / "run"
    ns = session(cells, root, fake, ref)
    assert ns["FAILURE"] is None and ns["P3_DONE"] and ns["SESSION"] == 0
    order = rest.full_order()
    assert ns["P1"]["screen"] == [list(k) for k in rest.rest(order)] and len(ns["P1"]["screen"]) == 113
    assert not (root / "p1").exists()                                     # P1 is not rerun
    screened = sorted((int(p.parts[-3].split("_")[1]), int(p.name[5:])) for p in root.glob("p2/task_*/screen1/state*"))
    assert screened == sorted(rest.rest(order))
    zero = [k for k in rest.rest(order) if k[0] in (0, 1, 5, 8)]           # 47 at 0 of 8: the second part takes 40
    second = sorted((int(p.parts[-3].split("_")[1]), int(p.name[5:])) for p in root.glob("p2/task_*/screen2/state*"))
    assert len(zero) == 47 and second == sorted(zero[:40])
    sel = [tuple(k) for k in ns["SELECTED"]["selected"]]
    assert len(sel) == 8 and (1, 13) not in sel and {t for t, _ in sel} == {0, 1, 5, 8}
    assert sel == rest.selection(root, order)[0]
    report = (root / "pi0_rest_report.txt").read_text()
    assert "screen: 113 states (positions 40-152); at 0 of 8: 47/113" in report
    assert "with run 1's 40: at 0 of 8 51/153" in report and "eligible 40/153" in report
    assert "(the last 7 not given the second part: cap 40)" in report
    assert "eligible 40-47 of 113 in this run, 40-47 of 153 with run 1" in report
    assert "pooled: repeat 32/320, sampled 0/320" in report and "READING: passes" in report
    assert "DONE: download pi0_rest_results.zip; READING: passes" in capsys.readouterr().out
    # session 1: session 0's harness looks unfinished (as if that session had died in it): it is set aside, a new
    # harness runs, nothing else does, and the report is the same
    (root / "harness" / "session0" / "base" / "per_episode_base.csv").unlink()
    ns = session(cells, root, fake, ref)
    assert ns["FAILURE"] is None and ns["SESSION"] == 1 and ns["P3_DONE"]
    assert (root / "harness" / "_aborted_session0").is_dir() and (root / "harness" / "session1" / "base").is_dir()
    assert (root / "repo_commit.txt").read_text().split() == [ref, ref]
    out = capsys.readouterr().out
    assert "RESUMING - session 1" in out and "screen, first part: 0 of 113 jobs to run" in out
    assert "screen, second part: 0 of 40 jobs to run" in out and "P3: 0 of 64 jobs to run" in out
    again = (root / "pi0_rest_report.txt").read_text().splitlines()
    assert again[2] == ("harness (P0's 9 episodes repeated, per session): {'session1': 9}; set aside: "
                        "['_aborted_session0']")
    assert again[3:] == report.splitlines()[3:]


@pytest.mark.slow
def test_a_session_out_of_time_leaves_work(tmp_path, capsys):
    ref = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%H"], capture_output=True, text=True).stdout.strip()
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
    assert 'OUT_ROOT = f"{DRIVE_DIR}/run1"' in settings
    assert "P1_JOBS" not in settings and "efficient_vla_runs/pi0_rest" in settings
    assert "screen of 113 states (8 episodes, then 24 more on at most 40 at 0)" in settings
    assert not any("p1_task" in c or 'gate("p1")' in c for c in cells)
    gpu = cell(cells, "drive.mount")
    assert "gpus[0][0] == GPU_TYPE" in gpu
    ns = {}
    exec(gpu.split("smi = ")[0], ns)                       # the copied parallel rule: 2 on a Colab L4
    assert ns["choose_parallel"](23034, 53.7) == 2
