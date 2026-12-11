"""Stage 2 S3's notebook: built from analyze_stage2_s3's constants, every code cell parses, the commands parse with the
scripts' own parsers, the file names it waits for are those the search writes and the analysis reads, and the run's
order and gates are the README's."""
import ast
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "noise_reachability"))
import analyze_stage2_s3 as a  # noqa: E402
import analyze_step16 as s16  # noqa: E402
import check_perturbed_scene as c  # noqa: E402
import deep_noise_search as d  # noqa: E402
from analyze_step15 import parse_ids  # noqa: E402


def build(tmp_path, ref="SET_AFTER_COMMIT"):
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, "noise_reachability/build_stage2_s3_notebook.py", ref, str(out)], cwd=ROOT,
                   check=True, capture_output=True)
    return ["".join(x["source"]) for x in json.loads(out.read_text())["cells"] if x["cell_type"] == "code"]


def settings(cells):
    ns = {}
    exec(cells[0].split("def sh(cmd")[0].split('print(f"Stage 2 S3')[0].replace(
        'assert REPO_REF != "SET_AFTER_COMMIT", "this notebook has no reviewed commit yet"', ""), ns)
    return ns


def test_cells_parse_and_settings_are_the_constants(tmp_path):
    cells = build(tmp_path)
    for x in cells:
        ast.parse(x)
    ns = settings(cells)
    pairs = a.design()
    assert ns["CHECKPOINT_REVISION"] == "a24f1f380461b665158d52acd140152c79e8b36d" and ns["N_ACTION_STEPS"] == 10
    assert ns["OUT_NAME"] == "stage2_s3" and ns["STOP_AT_H"] == 11.0 and ns["TASKS"] == [0, 4, 6, 7]
    assert ns["STATES"] == [list(k) for k in a.states(pairs)]
    for t, s in a.states(pairs):
        assert parse_ids(ns["REPLAY"][f"{t}/{s}"]) == a.state_ids(pairs, t, s)   # hits and their controls
    assert sum(len(parse_ids(v)) for v in ns["REPLAY"].values()) == 2 * 52
    assert ns["ORDER"][0] == a.scale_label(a.PRIMARY) and sorted(ns["ORDER"]) == sorted(a.scale_label(f) for f in a.SCALES)
    assert (ns["HARNESS_TASK"], ns["HARNESS_STATE"]) == (s16.HARNESS_TASK, s16.HARNESS_STATE)
    assert parse_ids(ns["HARNESS_SPEC"]) == list(s16.HARNESS_IDS)
    fs, per = c.parse_scale_seeds(ns["SCALE_FLAGS"], ns["POOLS"])
    assert fs == list(a.SCALES) and all(per[f] == a.SEED_POOL[f] for f in a.SCALES)
    assert ns["N_SCENE_ROWS"] == 1 + sum(len(v) for v in a.SEED_POOL.values())
    assert "1352 episodes" in cells[0]          # 2 x 52 x (1 + 4 x 3)


def test_commands_parse_and_file_names_agree(tmp_path):
    ns = settings(build(tmp_path))
    for f in ns["ORDER"]:
        args = d.parse_args(["--family", "repeat", "--task_id", "0", "--init_state", "33", "--noise_ids", "10003,60000",
                             "--perturb_scale", f, "--perturb_seeds", "300-303", "--output_dir", "x"])
        name = f"perturb_repeat_f{f}_n10003_state33.csv"                    # what the notebook waits for
        assert d.perturb_file(Path("x"), "repeat", args.perturb_scale, 10003, 33).name == name
        assert a.perturb_file("r", 0, 33, float(f), 10003).name == name
    sc = c.parse_args(["--task_id", "0", "--init_state", "33", "--scales", ns["SCALE_FLAGS"], "--seeds", ns["POOLS"],
                       "--output_dir", "x"])
    assert sc.scales == ns["SCALE_FLAGS"] and sc.seeds == ns["POOLS"]   # the analysis checks these strings


def test_unreviewed_notebook_refuses_to_run_and_commit_must_be_full(tmp_path):
    assert 'assert REPO_REF != "SET_AFTER_COMMIT"' in build(tmp_path)[0]
    r = subprocess.run([sys.executable, "noise_reachability/build_stage2_s3_notebook.py", "abc123", str(tmp_path / "x")],
                       cwd=ROOT, capture_output=True)
    assert r.returncode != 0


def test_order_and_gates(tmp_path):
    src = "\n".join(build(tmp_path))
    order = ["CHECK_DONE = True", "HARNESS_DONE = False", '--gate harness"', 'run_stage("replay"', 'gate("replay")',
             'run_stage("scene checks"', 'gate("scenes")', 'run_stage("perturbed"', "--table"]
    pos = [src.index(m) for m in order]
    assert pos == sorted(pos)
    assert "if CHECK_DONE and not FAILURE" in src and "if HARNESS_DONE and not FAILURE" in src
    assert "if REPLAYED is not None and not FAILURE" in src and "if SCENES is not None and not FAILURE" in src
    assert 'f"{OUT_ROOT}/harness/session{SESSION}"' in src
    assert 'run["noise_ids"]' in src and 'run[\'seeds\'][f]' in src         # what to run comes from the analysis
    assert "len(jobs) % 2)" in src.split('run_stage("perturbed"')[0].split("PERTURBED_DONE = False")[1]
    assert "--lora_dir" not in src and "--record_dir" not in src and "--jitter_seeds" not in src
    assert "analyze_stage2_s2.py" not in src and "check_scene.py " not in src
    assert src.index('f.write(head + "\\n")') < src.index("SESSION = len(")
