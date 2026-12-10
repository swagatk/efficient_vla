"""Stage 2 S2's notebook: built from analyze_stage2_s2's constants, every code cell parses, each arm's flags give the
result file the analysis reads, and the run's order and gates are the README's."""
import ast
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "noise_reachability"))
import analyze_stage2_s2 as a  # noqa: E402
import analyze_step16 as s16  # noqa: E402
import deep_noise_search as d  # noqa: E402
from action_offset import offset_label  # noqa: E402
from analyze_step15 import parse_ids  # noqa: E402
from noise_processes import family_label  # noqa: E402


def build(tmp_path, ref="SET_AFTER_COMMIT"):
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, "noise_reachability/build_stage2_s2_notebook.py", ref, str(out)], cwd=ROOT,
                   check=True, capture_output=True)
    return ["".join(c["source"]) for c in json.loads(out.read_text())["cells"] if c["cell_type"] == "code"]


def settings(cells):
    ns = {}
    exec(cells[0].split("def sh(cmd")[0].split('print(f"Stage 2 S2')[0].replace(
        'assert REPO_REF != "SET_AFTER_COMMIT", "this notebook has no reviewed commit yet"', ""), ns)
    return ns


def test_cells_parse_and_settings_are_the_constants(tmp_path):
    cells = build(tmp_path)
    for c in cells:
        ast.parse(c)
    ns = settings(cells)
    assert ns["CHECKPOINT_REVISION"] == "a24f1f380461b665158d52acd140152c79e8b36d" and ns["N_ACTION_STEPS"] == 10
    assert ns["OUT_NAME"] == "stage2_s2" and ns["STOP_AT_H"] == 11.0 and ns["TASKS"] == [0, 4, 6, 7]
    assert ns["SCREEN"] == [list(k) for k in a.screen_order()] and len(ns["SCREEN"]) == 77
    for t, s in a.screen_order():
        assert parse_ids(ns["SCREEN1"][f"{t}/{s}"]) == a.screen_ids(t, s, 1)
        assert parse_ids(ns["SCREEN2"][f"{t}/{s}"]) == a.screen_ids(t, s, 2)
    assert (ns["HARNESS_TASK"], ns["HARNESS_STATE"]) == (s16.HARNESS_TASK, s16.HARNESS_STATE)
    assert parse_ids(ns["HARNESS_SPEC"]) == list(s16.HARNESS_IDS)
    assert ns["ARMS"] == list(a.ARMS) and ns["FILE_LABEL"] == a.FILE_LABEL


def test_each_arms_flags_write_the_file_the_analysis_reads(tmp_path):
    ns = settings(build(tmp_path))
    for arm, flags in ns["FLAGS"].items():
        args = d.parse_args(flags.split() + ["--init_state", "30", "--noise_ids", "1", "--output_dir", "x"])
        label = family_label(args.family, args.rho, args.sigma)
        if args.action_offset_scale is not None:
            label += offset_label(args.action_offset_scale)
        assert label == a.FILE_LABEL[arm] == ns["FILE_LABEL"][arm]
        assert args.offset_rho is None and args.jitter_seeds is None
    assert ns["FLAGS"]["offset"] == "--family sampled --action_offset_scale 1"


def test_unreviewed_notebook_refuses_to_run_and_commit_must_be_full(tmp_path):
    assert 'assert REPO_REF != "SET_AFTER_COMMIT"' in build(tmp_path)[0]
    r = subprocess.run([sys.executable, "noise_reachability/build_stage2_s2_notebook.py", "abc123", str(tmp_path / "x")],
                       cwd=ROOT, capture_output=True)
    assert r.returncode != 0


def test_order_and_gates(tmp_path):
    src = "\n".join(build(tmp_path))
    order = ["CHECK_DONE = True", "HARNESS_DONE = False", '--gate harness"', 'run_stage("screen, first part"',
             'gate("second")', 'run_stage("screen, second part"', 'gate("select")', 'run_stage("scene checks"',
             'run_stage("arms"', "--table"]
    pos = [src.index(m) for m in order]
    assert pos == sorted(pos)
    assert "if CHECK_DONE and not FAILURE" in src and "if HARNESS_DONE and not FAILURE" in src
    assert "if SCREEN_DONE and not FAILURE" in src and "if SELECTED is not None and not FAILURE" in src
    assert 'f"{OUT_ROOT}/harness/session{SESSION}"' in src
    assert 'SELECTED["blocks"][f"{t}/{s}"][arm][b]' in src          # the blocks come from the analysis, not the notebook
    assert "--lora_dir" not in src and "--record_dir" not in src and "--jitter_seeds" not in src
    assert src.index('f.write(head + "\\n")') < src.index("SESSION = len(")


def test_arms_alternate_gpus_and_scene_loop_cannot_spin(tmp_path):
    src = "\n".join(build(tmp_path))
    arms = src[src.index("ARMS_DONE = False"):]
    assert "len(jobs) % 2)" in arms and "(b + e) % 2" not in arms
    assert 'if sel["pending_scene"] == last_pending:' in src and "wrote no result" in src
