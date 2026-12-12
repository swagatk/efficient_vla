"""Stage 2 S4's notebook: built from analyze_stage2_s4's constants, every code cell parses, the commands parse with the
scripts' own parsers and give the settings the analysis checks, the file names it waits for are those the scripts
write and the analysis reads, and the run's order and gates are the README's."""
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "noise_reachability"))
sys.path.insert(0, str(ROOT / "self_filtered_bc"))
import analyze_stage2_s4 as a  # noqa: E402
import analyze_step16 as s16  # noqa: E402
import deep_noise_search as d  # noqa: E402
import self_filtered_bc as sfbc  # noqa: E402
from analyze_step15 import parse_ids  # noqa: E402


def build(tmp_path, ref="SET_AFTER_COMMIT"):
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, "noise_reachability/build_stage2_s4_notebook.py", ref, str(out)], cwd=ROOT,
                   check=True, capture_output=True)
    return ["".join(x["source"]) for x in json.loads(out.read_text())["cells"] if x["cell_type"] == "code"]


def settings(cells):
    ns = {}
    exec(cells[0].split("def sh(cmd")[0].split('print(f"Stage 2 S4')[0].replace(
        'assert REPO_REF != "SET_AFTER_COMMIT", "this notebook has no reviewed commit yet"', ""), ns)
    return ns


def test_cells_parse_and_settings_are_the_constants(tmp_path):
    cells = build(tmp_path)
    for x in cells:
        ast.parse(x)
    ns = settings(cells)
    assert ns["CHECKPOINT_REVISION"] == a.CHECKPOINT_REVISION and ns["N_ACTION_STEPS"] == 10
    assert ns["OUT_NAME"] == "stage2_s4" and ns["STOP_AT_H"] == 11.0 and ns["TASKS"] == [0, 4, 6, 7]
    assert ns["REPLAY_JOBS"] == a.replay_jobs()
    assert sum(len(parse_ids(j["ids"])) for j in ns["REPLAY_JOBS"]) == 115 + 138
    assert ns["TRAIN_SETTINGS"] == a.TRAIN_SETTINGS and ns["TRAIN_TASK_IDS"] == a.TRAIN_TASK_IDS
    assert ns["ADAPTERS"] == ["O0", "O1", "O2", "N0", "N1", "N2"] and ns["POLICIES"] == ["base"] + ns["ADAPTERS"]
    assert ns["EVAL_STATES"] == {0: "6,8", 4: "11,26", 6: "8,12", 7: "33,47"}
    assert [x for p in ns["EVAL_SEED_PARTS"] for x in parse_ids(p)] == list(a.EVAL_SEEDS)
    assert (ns["HARNESS_TASK"], ns["HARNESS_STATE"]) == (s16.HARNESS_TASK, s16.HARNESS_STATE)
    assert parse_ids(ns["HARNESS_SPEC"]) == list(s16.HARNESS_IDS)
    assert "253 successes in 24 recorded searches" in cells[0] and "(1792)" in cells[0]


def helpers(tmp_path):
    """The notebook's own command builders, run with stand-in paths."""
    cells = build(tmp_path)
    ns = settings(cells)
    ns.update(REPO="R", PY="py", POLICY_PATH="P", OUT_ROOT="/k/stage2_s4", read_csv=lambda p: [], Path=Path)
    helper = cells[6]
    exec(helper[helper.index("SEARCH = f"):helper.index("# this session's index")], ns)
    exec(helper[helper.index("def adapter_done"):], ns)
    return cells, ns


def test_replay_commands_parse_and_record_where_the_analysis_looks(tmp_path):
    cells, ns = helpers(tmp_path)
    cell = next(c for c in cells if "MATCHED = None" in c)
    for j in ns["REPLAY_JOBS"]:
        out = ns["replay_dir"](j)
        assert Path(out) == a.replay_dir("/k/stage2_s4", j["arm"], j["task"], j["state"], j["scale"])
        offset = "" if j["arm"] == "N" else f" --action_offset_scale {j['scale']:g}"
        cmd = (f"--family {'repeat' if j['arm'] == 'N' else 'sampled'}{offset} --task_id {j['task']} "
               f"--init_state {j['state']} --noise_ids {j['ids']} --output_dir {out} --record_dir {out}/record "
               f"--frame_stride 2 --record_successes_only 1")
        args = d.parse_args(cmd.split())
        assert args.record_successes_only == 1 and args.frame_stride == a.FRAME_STRIDE
        label = d.parse_args(cmd.split()).family + ("" if j["arm"] == "N" else f"_offset{j['scale']:g}")
        assert label == a.replay_label(j["arm"], j["scale"]) == ns["replay_label"](j)
        k = parse_ids(j["ids"])[0]
        assert Path(out, "record", "episodes", d.record_name(label, k, None, j["state"], 1000 + k)) == \
            a.record_file("/k/stage2_s4", j["arm"], j["task"], j["state"], k, j["scale"])
    for frag in ("--record_dir {out}/record", "--frame_stride {FRAME_STRIDE}", "--record_successes_only 1",
                 "--action_offset_scale {j['scale']:g}"):
        assert frag in cell


def test_train_and_eval_commands_parse_with_the_checked_settings(tmp_path):
    cells, ns = helpers(tmp_path)
    train = next(c for c in cells if "def train_cmd" in c)
    flags = " ".join(f"--{k} {v}" for k, v in a.TRAIN_SETTINGS.items())
    cmd = (f"--task_id 0 --n_action_steps 10 --policy_path P --stage train --task_ids 0,4,6,7 --seed 1 {flags} "
           f"--data_dir /k/stage2_s4/train_data/O --output_dir /k/stage2_s4/runs/O1")
    args = sfbc.parse_args(cmd.split())
    assert all(getattr(args, k) == v for k, v in a.TRAIN_SETTINGS.items()) and args.task_ids == a.TRAIN_TASK_IDS
    assert 'SETTING_FLAGS = " ".join(f"--{k} {v}" for k, v in TRAIN_SETTINGS.items())' in train
    assert "--task_ids {TRAIN_TASK_IDS} --seed {name[1:]} {SETTING_FLAGS}" in train
    ev = next(c for c in cells if "def eval_cmd" in c)
    ns2 = dict(ns, ids_of=lambda s: parse_ids(s))
    exec(ev[:ev.index("N_PER_POLICY")], ns2)
    for policy in ("base", "O2"):
        c = ns2["eval_cmd"](policy, 4, 3)
        args = sfbc.parse_args(c.split(" -u R/self_filtered_bc/self_filtered_bc.py ")[1].split())
        assert args.stage == "eval" and args.task_id == 4 and args.eval_seeds == a.EVAL_SEED_PARTS[3]
        assert args.eval_init_states == a.ids_spec(a.task_states(4))
        assert Path(args.eval_output_dir) == a.eval_dir("/k/stage2_s4", policy, 4, 3)
        if policy != "base":
            assert args.lora_dir.endswith("runs/O2/adapter") and args.eval_policies == "lora"
        else:
            assert args.eval_policies == "base"
    assert sum(ns2["part_size"](t, j) for t in a.TASKS for j in range(4)) == len(a.eval_keys()) == 256


def test_unreviewed_notebook_refuses_to_run_and_commit_must_be_full(tmp_path):
    assert 'assert REPO_REF != "SET_AFTER_COMMIT"' in build(tmp_path)[0]
    r = subprocess.run([sys.executable, "noise_reachability/build_stage2_s4_notebook.py", "abc123", str(tmp_path / "x")],
                       cwd=ROOT, capture_output=True)
    assert r.returncode != 0


def test_order_and_gates(tmp_path):
    src = "\n".join(build(tmp_path))
    order = ["CHECK_DONE = True", "HARNESS_DONE = False", 'gate("harness")', 'run_stage("replay"', 'gate("replay")',
             "DATA_READY = False", "train_timing.json", "def train_cmd", 'run_stage("evaluation"', "s4_report.txt"]
    pos = [src.index(m) for m in order]
    assert pos == sorted(pos)
    assert "if CHECK_DONE and not FAILURE" in src and "if HARNESS_DONE and not FAILURE" in src
    assert "if MATCHED is not None and not FAILURE" in src and "if DATA_READY" in src
    assert re.search(r"zip -q -r .*stage2_s4_results.zip . -x '\*.npz' '\*.safetensors' '\*.pt'", src)


def run_cell(cells, marker, ns):
    """Execute one notebook cell with its jobs captured instead of run; returns {job name: command}."""
    got = {}
    ns.update(run_stage=lambda name, jobs, total, max_parallel=4: got.update(jobs) or False,
              run_jobs=lambda jobs, max_parallel: got.update(jobs) or {k: 0 for k in jobs},
              failed=lambda codes: {}, hours_left=lambda: 10.0, FAILURE=None, gate=lambda w: {}, RUN_ENV={},
              done=lambda path, spec: False)
    exec(next(c for c in cells if marker in c), ns)
    return {k: v[0] for k, v in got.items()}


def test_the_replay_cell_itself_issues_the_planned_searches(tmp_path):
    cells, ns = helpers(tmp_path)
    ns["HARNESS_DONE"] = True
    cmds = run_cell(cells, "MATCHED = None", ns)
    jobs = a.replay_jobs()
    assert len(cmds) == len(jobs)                              # no two jobs share a name
    seen = set()
    for cmd in cmds.values():
        args = d.parse_args(cmd.split("deep_noise_search.py ")[1].split())
        arm = "N" if args.family == "repeat" else "O"
        seen.add((arm, args.task_id, args.init_state, args.action_offset_scale, args.noise_ids))
        assert Path(args.output_dir) == a.replay_dir("/k/stage2_s4", arm, args.task_id, args.init_state,
                                                     args.action_offset_scale)
        assert args.record_dir == args.output_dir + "/record" and args.record_successes_only == 1
        assert args.frame_stride == a.FRAME_STRIDE
    assert seen == {(j["arm"], j["task"], j["state"], j["scale"], j["ids"]) for j in jobs}


def test_the_training_cell_itself_trains_the_six_adapters(tmp_path):
    cells, ns = helpers(tmp_path)
    out = tmp_path / "out"
    (out / "logs").mkdir(parents=True)
    (out / "train_timing.json").write_text('{"sec_per_step": 1.0}')
    for p in ns["ADAPTERS"]:
        (out / "logs" / f"train_{p}.log").write_text("")
    ns.update(OUT_ROOT=str(out), DATA_READY=True, json=json, re=re)
    import shutil
    ns["shutil"] = shutil
    cmds = run_cell(cells, "def train_cmd", ns)
    assert sorted(cmds) == sorted(f"train_{p}" for p in a.POLICIES if p != "base")
    for name, cmd in cmds.items():
        arm, seed = name[-2], int(name[-1])
        args = sfbc.parse_args(cmd.split("self_filtered_bc.py ")[1].split())
        assert args.stage == "train" and args.seed == seed and args.data_dir.endswith(f"train_data/{arm}")
        assert args.output_dir.endswith(f"runs/{arm}{seed}") and args.task_ids == a.TRAIN_TASK_IDS
        assert all(getattr(args, k) == v for k, v in a.TRAIN_SETTINGS.items())
