"""noise_reachability/build_colab_smolvla_census_notebook.py: the notebook's cells, run for real from the resume cell to
the end against a fake episode program that writes what deep_noise_search.py, eval_noise_selection.py and check_scene.py
write (no simulator, no SmolVLA). Checks that the cells and analyze_smolvla_census.py's gates fit together: P1, the
uncapped screen and the second part's cap of 40, a scene that moves, P3, a second session that resumes, a first session
set aside (the next one runs a and b), and the final report. (Adapted from test_build_colab_pi0_rest_notebook.py.)"""
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_smolvla_census as m  # noqa: E402

FAKE = r'''
import argparse, csv, json, os, sys
from pathlib import Path
mode, rest = sys.argv[1], sys.argv[2:]
p = argparse.ArgumentParser()
for k in ("--policy_path", "--rename_map", "--n_action_steps", "--task_id", "--init_state", "--family", "--noise_ids",
          "--output_dir", "--policies", "--init_states", "--seeds"):
    p.add_argument(k)
a = p.parse_args(rest)
RENAME = {"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}
assert json.loads(a.rename_map) == RENAME and a.n_action_steps == "10", (a.rename_map, a.n_action_steps)
out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
def ids(spec):
    r = []
    for part in spec.split(","):
        lo, hi = (part.split("-") + [part])[:2]
        r += list(range(int(lo), int(hi) + 1))
    return r
settings = {"policy_path": a.policy_path, "rename_map": RENAME, "n_action_steps": 10, "max_steps": 520,
            "task_id": int(a.task_id), "output_dir": a.output_dir, "max_episodes_per_process": 10}
t = int(a.task_id)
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
        if k < 3:                                          # the harness: the same in a and b, in every session
            assert t == 5 and s == 0 and fam == "repeat"
            y = int(k != 1); n = 250 if y else 520
        elif k >= 90000:                                   # P3: repeat succeeds on every tenth id, sampled never
            y = int(fam == "repeat" and k % 10 == 0); n = 200 if y else 520
        else:                                              # screen: tasks 0, 1, 2, 5, 8, 9 never succeed
            assert 80000 <= k < 80000 + 40 * 80, k
            y = int(t not in (0, 1, 2, 5, 8, 9) and k % 8 == 0); n = 200 if y else 520
        rows.append([t, seed, s, y, n])
    append(out / f"per_episode_{fam}_state{s}.csv", rows)
elif mode == "eval":
    assert a.policies == "base"
    settings.update({"policies": "base", "init_states": a.init_states, "seeds": a.seeds})
    rows = []
    for seed in ids(a.seeds):
        for s in ids(a.init_states):
            if t == 5 and a.seeds == "1000-1002":          # the harness
                y = int(seed != 1001); n = 250 if y else 520
            else:                                          # P1: states 0-7 fail (220 of 300)
                assert seed == 71000 + t, seed
                y = int(s >= 8); n = 300 if y else 520
            rows.append([t, seed, s, y, n])
    append(out / "per_episode_base.csv", rows)
else:
    s = int(a.init_state)
    settings.update({"init_state": s})
    moved = {5: {"desk_caddy_1_main": 0.0018}, 8: {"flat_stove_1_main": 0.012}}.get(t, {})
    if (t, s) == (1, 0):                                   # task 1's first eligible state: a body moves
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
    subprocess.run([sys.executable, "noise_reachability/build_colab_smolvla_census_notebook.py", ref, str(out)], cwd=REPO,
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
               "POLICY_PATH": f"/x/hub/{m.POLICY_REPO_DIR}/snapshots/{m.POLICY_REVISION}",
               "RUN_ENV": dict(os.environ, FAKE_COMMIT=ref, PYTHONPATH=str(REPO))})
    os.makedirs(f"{out_root}/logs", exist_ok=True)
    exec(cell(cells, "RESUMING"), ns)
    exec(cell(cells, "def run_jobs(jobs"), ns)
    for name, mode, script in (("SEARCH", "search", "deep_noise_search"), ("EVAL", "eval", "eval_noise_selection"),
                               ("SCENE", "scene", "check_scene")):
        real = f"cd {REPO} && {py} -u noise_reachability/{script}.py"
        assert ns[name].startswith(real), ns[name]
        ns[name] = ns[name].replace(real, f"{py} -S {fake} {mode}")   # every flag of the real command goes through
    ns["CHECK_DONE"] = True                               # check_step5a needs SmolVLA: not run here
    for marker in ("HARNESS_DONE = False", "P1 = None", "SCREEN_DONE = False", "SELECTED = None", "P3_DONE = False",
                   "WORK REMAINS"):
        exec(cell(cells, marker), ns)
    return ns


def _states(root, part):
    return sorted((int(q.parts[-3].split("_")[1]), int(q.name[5:])) for q in root.glob(f"p2/task_*/screen{part}/state*"))


@pytest.mark.slow
def test_two_sessions_end_to_end(tmp_path, monkeypatch, capsys):
    ref = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%H"], capture_output=True, text=True).stdout.strip()
    cells = build(tmp_path, ref)
    fake = tmp_path / "fake.py"
    fake.write_text(FAKE)
    root = tmp_path / "run"
    ns = session(cells, root, fake, ref)
    assert ns["FAILURE"] is None and ns["P3_DONE"] and ns["SESSION"] == 0 and ns["HARNESS_XS"] == ("a", "b")
    assert ns["P1"]["p1"]["successes"] == 220 and len(ns["P1"]["screen"]) == 80
    order = m.screen_order(root)
    assert _states(root, 1) == sorted(order)                              # every failure screened: no cap
    zero = [k for k in order if k[0] in (0, 1, 2, 5, 8, 9)]                # 48 at 0 of 8: the second part takes 40
    assert len(zero) == 48 and _states(root, 2) == sorted(zero[:40])
    sel = [tuple(k) for k in ns["SELECTED"]["selected"]]
    assert sel == [(0, 0), (2, 0), (5, 0), (8, 0), (9, 0), (0, 1), (1, 1), (2, 1)]   # (1, 0)'s scene moved
    report = (root / "smolvla_census_report.txt").read_text()
    assert "P1: 220 of 300 (73.3%" in report and "gate 186-246: passes" in report
    assert "census: 80 failed states; at 0 of 8: 48/80" in report and "at 0 of 32: 40/80" in report
    assert "the second part's cap (40) left 8 states at 0 of 8 not asked: at 0 of 32 is 40 to 48" in report
    assert "(a lower bound: the second part's cap was hit)" in report
    assert "pi0: 153 failed states; at 0 of 8 27; at 0 of 32 5" in report
    assert "pi05: 15 failed states; at 0 of 8 1; at 0 of 32 0" in report
    assert "pooled: repeat 32/320, sampled 0/320" in report and "READING: passes" in report
    assert "CENSUS DONE: download smolvla_census_results.zip" in capsys.readouterr().out
    # session 1: session 0's harness looks unfinished (as if that session had died in it): it is set aside, the new
    # session is the first kept one and runs a and b, nothing else runs, and the report is the same
    (root / "harness" / "session0" / "repeat_b" / "per_episode_repeat_state0.csv").unlink()
    ns = session(cells, root, fake, ref)
    assert ns["FAILURE"] is None and ns["SESSION"] == 1 and ns["P3_DONE"] and ns["HARNESS_XS"] == ("a", "b")
    assert (root / "harness" / "_aborted_session0").is_dir() and (root / "harness" / "session1" / "repeat_b").is_dir()
    out = capsys.readouterr().out
    assert "RESUMING - session 1" in out and "screen, first part: 0 of 80 jobs to run" in out
    assert "screen, second part: 0 of 40 jobs to run" in out and "P3: 0 of 64 jobs to run" in out
    assert "P1: 0 of 10 jobs to run" in out
    # session 2: a kept session exists, so only a runs
    ns = session(cells, root, fake, ref)
    assert ns["FAILURE"] is None and ns["SESSION"] == 2 and ns["HARNESS_XS"] == ("a",)
    assert not (root / "harness" / "session2" / "base_b").exists()
    again = (root / "smolvla_census_report.txt").read_text().splitlines()
    assert again[2] == ("harness: {'session1': 6, 'session2': 6} of 6 equal to the first session's a per session; "
                        "set aside (a session ended inside its harness): ['_aborted_session0']")
    assert again[3:] == report.splitlines()[3:]
    assert (root / "repo_commit.txt").read_text().split() == [ref, ref, ref]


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
    assert 'OUT_ROOT = f"{DRIVE_DIR}/run1"' in settings and "efficient_vla_runs/smolvla_census" in settings
    assert f'CHECKPOINT_REPO, CHECKPOINT_REVISION = "lerobot/smolvla_libero", "{m.POLICY_REVISION}"' in settings
    ns = {}
    exec(settings.split("REPO_URL")[0].replace("T_SESSION = time.time()", ""), ns)   # imports only
    rename = [line for line in settings.splitlines() if line.startswith("RENAME_MAP = ")]
    assert len(rename) == 1 and json.loads(eval(rename[0].split(" = ", 1)[1].split("   #")[0])) == m.RENAME_MAP
    assert '; P1 300 episodes "' in settings and "(gate 186-246), screen of every P1 failure (second part on at most 40)" in settings
    assert not any("TOKENIZER" in c or "paligemma" in c for c in cells)
    assert not any("analyze_pi0_main.py" in c for c in cells)
    gpu = cell(cells, "drive.mount")
    assert "gpus[0][0] == GPU_TYPE" in gpu and "SmolVLA process(es) at once" in gpu
    ns = {}
    exec(gpu.split("smi = ")[0], ns)                       # the parallel rule: 4 on a Colab L4 with High-RAM
    assert ns["choose_parallel"](23034, 53.7) == 4
    assert ns["choose_parallel"](23034, 14.0) == 2         # 12 GB of RAM for processes: two
    assert ns["choose_parallel"](5000, 53.7) == 1          # one by GPU memory
