"""noise_reachability/build_colab_xvla_repeat_notebook.py: the notebook's cells from the resume cell to the report, run for
real against a fake replay_trace (no simulator, no X-VLA), over several sessions."""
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
sys.path.insert(0, str(REPO / "tests"))
import analyze_xvla_repeat as r  # noqa: E402

FAKE = f'''
import json, os, sys, time
sys.path[:0] = [{str(REPO / "noise_reachability")!r}, {str(REPO / "tests")!r}, {str(REPO)!r}]
import replay_trace as rt
import test_analyze_xvla_repeat as h
args = rt.parse_args(sys.argv[1:])
name = os.path.basename(args.output_dir)
assert args.images_dir.endswith("/xvla_repeat_images/" + name)
states, out = rt.prepare(args)
with open(os.environ["FAKE_ORDER"], "a") as f:
    f.write(name + "\\n")
rec = h.provenance({{"task": 0, "states": "", "probe": 0}}, git_commit=os.environ["FAKE_COMMIT"], host=os.environ.get("FAKE_HOST", os.uname().nodename))
rec["settings"] = vars(args)
(out / "provenance.jsonl").write_text(json.dumps(rec) + "\\n")
if name == os.environ.get("FAKE_CRASH"):
    sys.exit(1)
for position, s in enumerate(states, 1):
    t = h.trace(args.task_id, s, position, *h.REF[(args.task_id, s)][-1])
    (out / f"trace_state{{s}}.json").write_text(json.dumps(t))
    if args.probe:
        (out / f"probe_state{{s}}.json").write_text(json.dumps([{{"step": i, "chunk_max_diff": [0.0] * 5, "image_max_diff": [0] * 5}}
                                                             for i in range(0, t["steps"], 10)]))
(out / "done.json").write_text("{{}}")
'''


def build(tmp_path, ref="f" * 40):
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, "noise_reachability/build_colab_xvla_repeat_notebook.py", ref, str(out)], cwd=REPO,
                   check=True, capture_output=True)
    return ["".join(c["source"]) for c in json.load(open(out))["cells"] if c["cell_type"] == "code"]


def cell(cells, marker):
    found = [c for c in cells if marker in c]
    assert len(found) == 1, marker
    return found[0]


def session(cells, root, tmp_path, ref, stop_at_h=5.0, **env):
    real_time = __import__("time")
    ns = {}
    exec(cell(cells, "T_SESSION = time.time()"), ns)
    ns["time"] = types.SimpleNamespace(time=real_time.time, strftime=real_time.strftime, sleep=lambda s: real_time.sleep(0.01))
    fake = tmp_path / "fake.py"
    fake.write_text(FAKE)
    order = tmp_path / "order.txt"
    order.write_text("")
    ns.update({"OUT_ROOT": str(root), "REPO": str(REPO), "PY": sys.executable, "STOP_AT_H": stop_at_h, "PARALLEL": 2,
               "POLICY_PATH": f"/x/{r.x.POLICY_REVISION}",
               "RUN_ENV": dict(os.environ, FAKE_COMMIT=ref, FAKE_ORDER=str(order), PYTHONPATH=str(REPO), **env)})
    os.makedirs(f"{root}/logs", exist_ok=True)
    exec(cell(cells, "RESUMING"), ns)
    exec(cell(cells, "def run_jobs(jobs"), ns)
    real = f"{sys.executable} -u noise_reachability/replay_trace.py"
    assert ns["TRACE"].count(real) == 1
    ns["TRACE"] = ns["TRACE"].replace(real, f"{sys.executable} {fake}")
    exec(cell(cells, "ALL_DONE = False\n"), ns)
    exec(cell(cells, "WORK REMAINS"), ns)
    return ns, order.read_text().split()


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    ref = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%H"], capture_output=True, text=True).stdout.strip()
    return build(tmp_path_factory.mktemp("nb"), ref), ref


@pytest.mark.slow
def test_a_crash_then_a_resumed_session(tmp_path, built, capsys):
    cells, ref = built
    root = tmp_path / "run"
    ns, order = session(cells, root, tmp_path, ref, FAKE_CRASH="p1order_4")
    assert ns["FAILURE"].startswith("stage 7 failed") and not ns["ALL_DONE"]
    assert "task3_1" not in order and not (root / "xvla_repeat_report.txt").exists()
    ns, order = session(cells, root, tmp_path, ref)
    assert ns["FAILURE"] is None and ns["ALL_DONE"]
    names = [n for stage in r.STAGES[6:] for n in stage]                  # the whole pair again, nothing before it
    assert sorted(order) == sorted(names) and set(order[:2]) == {"p1order_3", "p1order_4"}
    aborted = sorted(p.name for p in (root / "runs").glob("_aborted_*"))
    assert len(aborted) == 2 and aborted[0].startswith("_aborted_p1order_3_session1_") and aborted[1] == "_aborted_p1order_4_session1"
    report = (root / "xvla_repeat_report.txt").read_text()
    assert "non-repeats: 0 of 72" in report and "READING: repeatable here" in report and ref in report
    ns, order = session(cells, root, tmp_path, ref)                       # nothing left
    assert ns["ALL_DONE"] and ns["FAILURE"] is None and order == []


@pytest.mark.slow
def test_another_machine_starts_again_and_a_failed_stage_cell_can_be_run_again(tmp_path, built):
    cells, ref = built
    root = tmp_path / "run"
    session(cells, root, tmp_path, ref, FAKE_CRASH="alone_3", FAKE_HOST="other")
    ns, order = session(cells, root, tmp_path, ref, FAKE_CRASH="alone_2")
    assert order == ["alone_1", "alone_2"]                               # from the start, not from stage 5
    assert (root / "other_machine_session1" / "p1order_2" / "done.json").exists()
    ns["RUN_ENV"]["FAKE_CRASH"] = "p1order_1"
    ns["FAILURE"] = None
    exec(cell(cells, "ALL_DONE = False\n"), ns)                          # the same session, that cell alone
    assert ns["FAILURE"].startswith("stage 3 failed") and (root / "runs" / "alone_2" / "done.json").exists()


@pytest.mark.slow
def test_no_time_left_runs_nothing(tmp_path, built, capsys):
    cells, ref = built
    ns, order = session(cells, tmp_path / "run", tmp_path, ref, stop_at_h=0.0)
    assert ns["FAILURE"] is None and not ns["ALL_DONE"] and order == [] and "WORK REMAINS" in capsys.readouterr().out


def test_settings_and_no_census_leftovers(tmp_path):
    cells = build(tmp_path)
    s = cell(cells, "T_SESSION = time.time()")
    assert 'REPO_REF = "' + "f" * 40 + '"' in s and 'GPU_TYPE = "NVIDIA L4"' in s and "N_ACTION_STEPS = 10" in s
    ns = {}
    exec(s, ns)
    assert ns["STAGES"] == r.STAGES and ns["OUT_ROOT"].endswith("efficient_vla_runs/xvla_repeat/run1")
    assert ns["CHECKPOINT_REVISION"] == r.x.POLICY_REVISION
    everything = "\n".join(cells)
    assert not re.search(r"xvla_census|xvla_p1|deep_noise_search|eval_noise_selection|check_step5a|HARNESS|P1_JOBS", everything)
    for source in cells:
        compile(source, "cell", "exec")
