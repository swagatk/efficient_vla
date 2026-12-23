"""The push-and-success notebook: settings are the analysis's constants, the measurement command parses to the protocol,
and the measurement and report cells run against a fake program (no simulator, no policy)."""
import ast
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "noise_reachability"))
import analyze_noise_sensitivity as ns  # noqa: E402
import analyze_shift_success as a  # noqa: E402
import measure_noise_sensitivity as m  # noqa: E402


@pytest.fixture(scope="module")
def cells(tmp_path_factory):
    out = tmp_path_factory.mktemp("nb") / "nb.ipynb"
    subprocess.run([sys.executable, "noise_reachability/build_shift_success_notebook.py", "SET_AFTER_COMMIT", str(out)],
                   cwd=ROOT, check=True, capture_output=True)
    return ["".join(c["source"]) for c in json.loads(out.read_text())["cells"] if c["cell_type"] == "code"]


def cell(cells, marker):
    found = [c for c in cells if marker in c]
    assert len(found) == 1, marker
    return found[0]


def settings(cells):
    d = {}
    exec(cells[0].split("print(f\"shift and success")[0].replace(
        'assert REPO_REF != "SET_AFTER_COMMIT", "this notebook has no reviewed commit yet"', ""), d)
    return d


def test_cells_parse_and_settings_are_the_constants(cells):
    for c in cells:
        ast.parse(c)
    d = settings(cells)
    assert d["TASKS"] == list(a.TASKS) and d["N_ACTION_STEPS"] == 10 and d["SEED_BASE"] == 71000
    assert sorted(map(tuple, d["MEASURE_JOBS"])) == sorted((t, s) for t in a.TASKS for s in a.MEASURED)
    assert d["CHECKPOINT_REVISION"] == "a24f1f380461b665158d52acd140152c79e8b36d"
    assert d["NOISE_IDS"] == "10000-10049" and d["N_NOISES"] == 50 and d["CAPTURE_STEPS"] == [0, 50, 150]
    assert "20 jobs, at most 60 observations" in cells[0]


def test_unreviewed_notebook_refuses_and_commit_must_be_full(cells, tmp_path):
    assert 'assert REPO_REF != "SET_AFTER_COMMIT"' in cells[0]
    r = subprocess.run([sys.executable, "noise_reachability/build_shift_success_notebook.py", "abc", str(tmp_path / "x")],
                       cwd=ROOT, capture_output=True)
    assert r.returncode != 0


def test_order(cells):
    src = "\n".join(cells)
    pos = [src.index(x) for x in ("CHECK_DONE = True", "MEASURE_DONE = False", "analyze_shift_success.py --root",
                                  "shift_success_results.zip .")]
    assert pos == sorted(pos) and "step8" not in src and "step 8" not in src


def run_cells(cells, tmp_path, codes=None, short=(), check=True, hours=5.0):
    """Runs the measurement and report cells with a fake run_jobs that writes each job's lines."""
    d = settings(cells)
    ran, shell, failure = [], [], {}

    def run_jobs(jobs, max_parallel):
        assert max_parallel == 4
        for name, (cmd, gpu) in jobs.items():
            args = m.parse_args(cmd.split("measure_noise_sensitivity.py ")[1].split())
            ran.append((name, args, gpu))
            out = Path(args.output_dir)
            out.mkdir(parents=True, exist_ok=True)
            ended = name.endswith("state28")
            n = 100 if ended else 150
            (out / "actions.jsonl").write_text("{}\n" * (n - (name in short)))
            if ended:
                (out / "ended.jsonl").write_text("{}\n")
        return codes or dict.fromkeys(jobs, 0)

    def fail(msg):
        d["FAILURE"] = msg

    def sh(cmd, check=True, env=None):
        shell.append(cmd)
        return subprocess.CompletedProcess(cmd, failure.get("rc", 0), "", "")

    d.update({"os": os, "time": time, "REPO": "/r", "PY": "py", "POLICY_PATH": "/p", "OUT_ROOT": str(tmp_path), "FAILURE": None,
              "CHECK_DONE": check, "RUN_ENV": {}, "run_jobs": run_jobs, "fail": fail, "sh": sh,
              "hours_left": lambda: hours, "failed": lambda c: {k: v for k, v in c.items() if v not in (0, None)}})
    exec(cell(cells, "MEASURE_DONE = False"), d)
    exec(cell(cells, "WORK REMAINS"), d)
    return d, ran, shell


def test_measurement_commands_carry_the_protocol(cells, tmp_path):
    d, ran, shell = run_cells(cells, tmp_path)
    assert d["MEASURE_DONE"] and d["FAILURE"] is None and len(ran) == 20 and len(shell) == 1
    assert f"--root {tmp_path} --out {tmp_path}/shift_success_report.txt" in shell[0]
    seen = set()
    for _, args, gpu in ran:
        t, s = int(args.tasks), args.init_state
        seen.add((t, s))
        assert (args.family, args.noise_ids, args.capture_steps, args.seed_base, args.n_action_steps, args.policy_path) == \
            ("repeat", "10000-10049", "0,50,150", ns.SEED_BASE, 10, "/p")
        assert Path(args.output_dir) == a.push_dir(tmp_path, t, s) and gpu in (0, 1)
        assert args.rename_map == ns.POLICIES["smolvla"][2]
    assert seen == {(t, s) for t in a.TASKS for s in a.MEASURED} and sum(g for _, _, g in ran) == 10


def test_resume_runs_only_unfinished_jobs(cells, tmp_path):
    run_cells(cells, tmp_path)
    f = a.push_dir(tmp_path, 4, 9) / "actions.jsonl"
    f.write_text("{}\n" * 149)
    _, ran, _ = run_cells(cells, tmp_path)
    assert [name for name, _, _ in ran] == ["push_task4_state9"]


def test_failures_stop_before_the_analysis(cells, tmp_path):
    d, _, shell = run_cells(cells, tmp_path / "a", codes={"push_task0_state3": 1})
    assert "measurement failed" in d["FAILURE"] and not shell
    d, _, shell = run_cells(cells, tmp_path / "b", short=("push_task0_state3",))
    assert "without all its lines" in d["FAILURE"] and not shell
    d, _, shell = run_cells(cells, tmp_path / "c", short=("push_task0_state3",), hours=0.0)
    assert d["FAILURE"] is None and not d["MEASURE_DONE"] and not shell      # deadline: work remains
    d, ran, shell = run_cells(cells, tmp_path / "d", check=False)
    assert not ran and not shell and not d["MEASURE_DONE"]
