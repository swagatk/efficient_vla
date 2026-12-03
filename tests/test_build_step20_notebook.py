"""Step 20's notebook: built from analyze_step20's constants, every code cell parses, the commands carry each
condition's flags, and the run's order and gates are the README's."""
import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "noise_reachability"))
import action_offset  # noqa: E402
import analyze_step18 as s18  # noqa: E402
import analyze_step19 as s19  # noqa: E402
import analyze_step20 as a  # noqa: E402
import deep_noise_search as d  # noqa: E402
from analyze_step15 import parse_ids  # noqa: E402
from noise_processes import family_label  # noqa: E402

pytestmark = pytest.mark.skipif(action_offset.ACTION_STD is None, reason="calibration not copied into action_offset yet")


def build(tmp_path, ref="SET_AFTER_COMMIT"):
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, "noise_reachability/build_step20_notebook.py", ref, str(out)], cwd=ROOT, check=True,
                   capture_output=True)
    nb = json.loads(out.read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def settings(cells):
    ns = {}
    exec(cells[0].split("def sh(cmd")[0].split("print(f\"step 20")[0].replace(
        'assert REPO_REF != "SET_AFTER_COMMIT", "this notebook has no reviewed commit yet"', ""), ns)
    return ns


def test_cells_parse_and_settings_are_the_constants(tmp_path):
    cells = build(tmp_path)
    for c in cells:
        ast.parse(c)
    ns = settings(cells)
    assert ns["STATES"] == [list(x) for x in a.STATES] and ns["N_ACTION_STEPS"] == 10
    assert ns["CHECKPOINT_REVISION"] == "a24f1f380461b665158d52acd140152c79e8b36d"
    assert ns["OUT_NAME"] == "step20" and ns["STOP_AT_H"] == 11.0 and ns["TASKS"] == [0, 4, 6, 7]
    assert ns["CONDITIONS"] == list(a.CONDITIONS) and ns["TESTED"] == list(a.TESTED)
    assert ns["ACTION_STD"] == [float(x) for x in action_offset.ACTION_STD]
    for t, s in a.STATES:
        ids = [k for spec in ns["BLOCKS"][f"{t}/{s}"] for k in parse_ids(spec)]
        assert ids == a.condition_ids(t, s)
        assert all(len(parse_ids(spec)) <= a.BLOCK for spec in ns["BLOCKS"][f"{t}/{s}"])
    assert ns["HARNESS_IDS"] == {f"{t}/{s}": a.ids_spec(s18.harness_ids(t, s)) for t, s in a.STATES}


def test_flags_parse_to_the_condition_and_its_file_name(tmp_path):
    from action_offset import offset_label, rho_label

    ns = settings(build(tmp_path))
    assert set(ns["FLAGS"]) == set(a.CONDITIONS)
    for c, flags in list(ns["FLAGS"].items()) + [(ns["HARNESS_LABEL"], ns["HARNESS_FLAGS"])]:
        args = d.parse_args(flags.split() + ["--init_state", "0", "--noise_ids", "1", "--output_dir", "x"])
        label = family_label(args.family, args.rho, args.sigma) + offset_label(args.action_offset_scale)
        if args.offset_rho is not None:
            label += rho_label(args.offset_rho)
        assert label == c                       # deep_noise_search writes the file the analysis reads
        if c in a.CONDITIONS:
            assert args.family == "sampled" and args.action_offset_scale == a.SCALE and args.offset_rho == a.RHO[c]
    assert ns["HARNESS_LABEL"] == s19.HARNESS_LABEL == "repeat_offset0"


def test_unreviewed_notebook_refuses_to_run_and_commit_must_be_full(tmp_path):
    assert 'assert REPO_REF != "SET_AFTER_COMMIT"' in build(tmp_path)[0]
    r = subprocess.run([sys.executable, "noise_reachability/build_step20_notebook.py", "abc123", str(tmp_path / "x")],
                       cwd=ROOT, capture_output=True)
    assert r.returncode != 0


def test_order_and_gates(tmp_path):
    src = "\n".join(build(tmp_path))
    order = ["CHECK_DONE = True", "check_step5a.py", "check_step20_offsets.py", "HARNESS_DONE, KEPT = False, []",
             'run_stage("tested conditions"', 'run_stage("reported condition"', "--table"]
    pos = [src.index(m) for m in order]
    assert pos == sorted(pos)
    assert "--lora_dir" not in src and "--record_dir" not in src and "--jitter_seeds" not in src
    assert "check_noise_processes" not in src and "analyze_step18.py" not in src and "step18_" not in src
    assert "analyze_step19.py" not in src and "step19_" not in src
    assert "if CHECK_DONE and not FAILURE" in src and "if HARNESS_DONE and not FAILURE" in src
    assert "if TESTED_DONE and not FAILURE" in src            # the report needs only the tested conditions
    assert "TESTED_DONE = run_stage" in src and src.index("TESTED_DONE = run_stage") < src.index("REPORTED_DONE = run_stage")
    assert "for t, s in KEPT:" in src
    assert "(b + KEPT.index((t, s))) % 2" in src and "len(jobs) % 2)\n    return jobs" not in src   # GPU by block and state
    assert 'fail("step 20\'s offset check failed' in src
    assert "--gate harness" in src and "analyze_step20.py" in src
    assert 'f"{OUT_ROOT}/harness/session{SESSION}/task{t}_state{s}"' in src
    assert src.index('f.write(head + "\\n")') < src.index("SESSION = len(")


def test_first_line_counts(tmp_path):
    first = build(tmp_path)[0]
    assert "1200 episodes" in first and "120 jobs" in first and "16 harness" in first
