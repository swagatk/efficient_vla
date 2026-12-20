"""Second VLA, P0: the timing analysis, the notebook, and the two pi0 facts the loader has to handle."""
import ast
import json
import subprocess
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "noise_reachability"))
import analyze_pi0_timing as a  # noqa: E402
import deep_noise_search as d  # noqa: E402
from rollout_data import IMAGE_KEYS, STATE_KEY, EpisodeRecorder, save_episode  # noqa: E402  (on the path via analyze_pi0_timing)

STEPS = 100


def record(path, job, k, success, steps, action_shift=0.0, state_shift=0.0, meta=None):
    """One recorded episode in the real format: actions a pure function of (id, step), so two stages agree unless shifted."""
    rec = EpisodeRecorder(a.FRAME_STRIDE)
    for t in range(steps):
        obs = {**{key: np.zeros((3, 4, 4), np.float32) for key in IMAGE_KEYS},
               STATE_KEY: np.full(8, k + t / 1000 + state_shift, np.float32)}
        action = np.full(7, k + t / 100, np.float32)
        if t == steps - 1:
            action[6] += action_shift   # one component only: an episode differs if any component does
        rec.add(obs, action)
    m = {"task_id": a.TASK, "seed": 1000 + k, "init_state": a.STATE, "success": bool(success), "steps": steps,
         "noise_family": job, "noise_id": k, **(meta or {})}
    save_episode(path / "record" / "episodes" / d.record_name(job, k, None, a.STATE, 1000 + k), rec, m)


def make_run(tmp_path, parallel=2, change=None, seconds=(10.0, 15.0), success=1, action=None, state=None, meta=None,
             gpu="NVIDIA L4"):
    """A finished run: one/ with the two jobs, many/ with ``parallel`` copies (``a.copy_names``).
    ``change``/``action``/``state`` = (stage, folder, id) whose steps / last action / states differ;
    ``meta`` overrides the record of one/repeat id 1."""
    (tmp_path / "logs").mkdir(parents=True)
    (tmp_path / "timing.json").write_text(json.dumps({"gpu": gpu, "parallel": parallel}))
    mem = ["stage,gpu_mib,ram_available_gb"]
    runs = {"one": [(j, j) for j in a.JOBS], "many": a.copy_names(parallel)}
    for (stage, folders), sec in zip(runs.items(), seconds):
        mem += [f"{stage},{9000 if stage == 'one' else 18000},30.5", f"{stage},100,40.0"]
        for folder, job in folders:
            (tmp_path / stage / folder).mkdir(parents=True)
            log, rows = ["[search] other line"], ["task_id,seed,init_state,success,steps"]
            for k in a.IDS:
                steps = STEPS + 1 if change == (stage, folder, k) else STEPS
                log.append(f"[search] {job} noise {k} seed {1000 + k} init {a.STATE}: success={success} steps={steps} "
                           f"time={sec}s")
                rows.append(f"{a.TASK},{1000 + k},{a.STATE},{success},{steps}")
                record(tmp_path / stage / folder, job, k, success, steps, 1e-6 if action == (stage, folder, k) else 0.0,
                       1e-6 if state == (stage, folder, k) else 0.0,
                       meta if (stage, folder, k) == ("one", "repeat", 1) else None)
            (tmp_path / "logs" / f"{stage}_{folder}.log").write_text("\n".join(log) + "\n")
            (tmp_path / stage / folder / f"per_episode_{job}_state{a.STATE}.csv").write_text("\n".join(rows) + "\n")
    (tmp_path / "memory.csv").write_text("\n".join(mem) + "\n")
    return tmp_path


@pytest.mark.parametrize("gpu_mib, ram, want", [
    (23034, 53.7, 2),     # Colab L4 (first P0 run: 23,034 MiB, 53.7 GB available)
    (23034, 41.9, 1),     # an L4 without the RAM for two: 39.9 // 20 = 1
    (23034, 42.5, 2),     # 2 GB kept free: 40.5 // 20 = 2 (3 GB kept free would give 1)
    (40960, 83.0, 3),     # A100 40 GB: 38,912 // 10,500 = 3
    (81920, 83.0, 4),     # A100 80 GB: capped at MAX_PARALLEL
    (81920, 70.0, 3),     # ... and by host RAM: 68 // 20 = 3
    (15360, 12.0, 1),     # too small for even one: still 1 (the notebook refuses it before)
])
def test_processes_at_once_follow_gpu_memory_and_ram(gpu_mib, ram, want):
    assert a.choose_parallel(gpu_mib, ram) == want


def test_copies_alternate_the_jobs_and_cover_both():
    assert a.copy_names(1) == [("sampled_0", "sampled"), ("repeat_1", "repeat")]
    assert a.copy_names(2) == [("sampled_0", "sampled"), ("repeat_1", "repeat")]
    assert a.copy_names(3) == [("sampled_0", "sampled"), ("repeat_1", "repeat"), ("sampled_2", "sampled")]
    assert len(a.copy_names(4)) == 4


def test_known_numbers(tmp_path):
    r = a.analyse(make_run(tmp_path))
    assert r["stages"]["one"] == {"sec_per_step": 0.1, "steps": 600, "successes": 6, "episodes": 6,
                                  "peak_gpu_mib": 9000, "min_ram_available_gb": 30.5}
    assert r["stages"]["many"]["sec_per_step"] == 0.15 and r["stages"]["many"]["peak_gpu_mib"] == 18000
    assert r["same"] == 6 and r["speedup"] == pytest.approx(2 * 0.1 / 0.15)
    assert r["plan_hours"]["one"] == pytest.approx(1740 * 520 * 0.1 / 3600)
    assert r["plan_hours"]["many"] == pytest.approx(1740 * 520 * 0.15 / 2 / 3600)
    text = a.format_report(r)
    assert "6 of 6 episodes of the second stage identical" in text and "P0: GO" in text
    assert text.splitlines()[1] == "GPU NVIDIA L4; task 5 state 0, noise ids 0-2, jobs sampled, repeat"
    assert "2 processes at once: 0.1500 s" in text and "2 processes do 1.33 x" in text
    assert text.splitlines()[-1] == ("P1-P3 at most (1740 episodes of at most 520 steps), an estimate from these speeds: "
                                     "25.1 h with one process, 18.9 h with 2 at once")


def test_four_copies_on_an_a100_are_each_checked_against_the_first_stage(tmp_path):
    r = a.analyse(make_run(tmp_path, parallel=4, gpu="NVIDIA A100-SXM4-80GB", action=("many", "sampled_2", 1)))
    assert len(r["episodes"]) == 12 and r["same"] == 11 and not r["episodes"][("sampled_2", 1)]["same_actions"]
    assert r["speedup"] == pytest.approx(4 * 0.1 / 0.15) and r["stages"]["many"]["episodes"] == 12
    text = a.format_report(r)
    assert "P0: NO-GO" in text and "sampled_2 id 1: actions differ" in text and "4 processes at once" in text


def test_an_episode_that_does_not_repeat_is_counted(tmp_path):
    r = a.analyse(make_run(tmp_path, change=("many", "repeat_1", 2)))
    assert r["same"] == 5 and "P0: NO-GO" in a.format_report(r)
    c = r["episodes"][("repeat_1", 2)]
    assert not c["same_outcome"] and not c["same_actions"] and c["first_differing_step"] == STEPS   # where the shorter ends


def test_episodes_that_all_time_out_but_move_differently_do_not_repeat(tmp_path):
    """The first P0 run's gap: every episode ran out of steps, so success and steps matched whatever the actions."""
    r = a.analyse(make_run(tmp_path, success=0, action=("many", "sampled_0", 1)))
    c = r["episodes"][("sampled_0", 1)]
    assert c["same_outcome"] and c["same_states"] and not c["same_actions"]
    assert c["first_differing_step"] == STEPS - 1 and c["max_action_diff"] == pytest.approx(1e-6, rel=0.2)
    text = a.format_report(r)
    assert r["same"] == 5 and "P0: NO-GO" in text and "sampled_0 id 1: actions differ (first at step 99" in text
    assert "0 of 6 episodes succeeded" in text


def test_a_recorded_state_that_differs_is_caught(tmp_path):
    r = a.analyse(make_run(tmp_path, state=("many", "repeat_1", 0)))
    c = r["episodes"][("repeat_1", 0)]
    assert c["same_actions"] and not c["same_states"] and r["same"] == 5


def test_records_that_do_not_match_the_log_or_the_job_are_refused(tmp_path):
    with pytest.raises(ValueError, match="record says"):
        a.analyse(make_run(tmp_path / "a", meta={"steps": STEPS + 5}))
    with pytest.raises(ValueError, match="need repeat task"):
        a.analyse(make_run(tmp_path / "b", meta={"noise_family": "sampled"}))
    with pytest.raises(ValueError, match="need repeat task"):
        a.analyse(make_run(tmp_path / "c", meta={"task_id": 0}))
    root = make_run(tmp_path / "d")
    next((root / "many/sampled_0/record/episodes").glob("*n2_*.npz")).unlink()
    with pytest.raises(ValueError, match="recorded noise ids"):
        a.analyse(root)


def test_when_only_one_process_fits_it_runs_both_jobs_again(tmp_path):
    r = a.analyse(make_run(tmp_path, parallel=1, change=("many", "sampled_0", 0)))
    text = a.format_report(r)
    assert r["same"] == 5 and "one process, second time" in text and "only one process fits" in text
    assert r["plan_hours"]["many"] == pytest.approx(1740 * 520 * (6 * 15.0 / 601) / 3600) and "at once" not in text.splitlines()[-1]


def test_missing_stages_copies_episodes_or_a_wrong_gpu_are_refused(tmp_path):
    import shutil
    root = make_run(tmp_path / "a")
    shutil.rmtree(root / "many")
    with pytest.raises(ValueError, match="need one and many"):
        a.analyse(root)
    root = make_run(tmp_path / "b", parallel=3)
    shutil.rmtree(root / "many" / "sampled_2")
    with pytest.raises(ValueError, match="3 at once needs"):
        a.analyse(root)
    root = make_run(tmp_path / "c")
    (root / "timing.json").write_text(json.dumps({"gpu": "NVIDIA L4", "parallel": 3}))   # the run had 2 copies
    with pytest.raises(ValueError, match="3 at once needs"):
        a.analyse(root)
    for k, (gpu, n) in enumerate([("Tesla T4", 2), ("NVIDIA L4", 0), ("NVIDIA L4", 5)]):
        root = make_run(tmp_path / f"g{k}")
        (root / "timing.json").write_text(json.dumps({"gpu": gpu, "parallel": n}))
        with pytest.raises(ValueError, match="need one of"):
            a.analyse(root)
    root = make_run(tmp_path / "e")
    log = root / "logs/one_repeat.log"
    log.write_text("\n".join(log.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(ValueError, match="need ids"):
        a.analyse(root)


def test_notebook_parses_and_its_search_command_is_the_protocols(tmp_path):
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, "noise_reachability/build_colab_pi0_timing_notebook.py", "SET_AFTER_COMMIT", str(out)],
                   cwd=ROOT, check=True, capture_output=True)
    nb = json.loads(out.read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for c in cells:
        ast.parse(c)
    assert "gpuType" not in nb["metadata"].get("colab", {})   # L4 or A100, chosen with the runtime
    bare = [line.split("#")[0] for c in cells for line in c.splitlines()]
    assert not any("print" in line and "HF_TOKEN" in line for line in bare)
    args = d.parse_args(("--policy_path P --rename_map {} --n_action_steps 10 --task_id 0 --init_state 0 "
                         "--family repeat --noise_ids 0-2 --output_dir o").split())
    assert args.rename_map == {} and args.n_action_steps == 10
    run = next(c for c in cells if "sample_memory" in c)
    for flag in ("--rename_map '{{}}'", "--n_action_steps {N_ACTION_STEPS}", "--family {family}", "--noise_ids {IDS}",
                 "--output_dir {OUT_ROOT}/{stage}/{folder}", "--record_dir {OUT_ROOT}/{stage}/{folder}/record",
                 "--frame_stride {FRAME_STRIDE}", '("many", COPIES, PARALLEL)'):
        assert flag in run
    gpu_cell = next(c for c in cells if "def choose_parallel" in c)
    ns = {}
    exec(gpu_cell[:gpu_cell.index("smi = sh(")], ns)   # the rule the notebook runs is the analysis's, same answers
    for args in [(23034, 53.7), (40960, 83.0), (81920, 83.0), (81920, 70.0), (23034, 41.9)]:
        assert ns["choose_parallel"](*args) == a.choose_parallel(*args)
    assert ns["copy_names"](3) == a.copy_names(3) and ns["GPUS"] == a.GPUS
    assert "timing.json" in gpu_cell and '"parallel": PARALLEL' in gpu_cell
    settings = next(c for c in cells if "TIMING_JOBS =" in c)
    assert f"TASK, STATE, IDS = {a.TASK}, {a.STATE}," in settings and f"FRAME_STRIDE = {a.FRAME_STRIDE}" in settings
    # task 5's caddy moves with the environment seed, so the seed check runs on task 0 (fixed scene), not on TASK
    assert "CHECK_TASK = 0 " in settings
    check = next(c for c in cells if "check_step5a.py" in c)
    assert "--task_id {CHECK_TASK}" in check and "--task_id {TASK}" not in check
    report = next(c for c in cells if "analyze_pi0_timing.py" in c)
    assert "{PY} noise_reachability/analyze_pi0_timing.py" in report and "python3 -S" not in report


def test_action_queue_takes_pi0s_own_queue_and_smolvlas():
    from lerobot.utils.constants import ACTION

    from vla_core.policy import BasePolicy, action_queue
    cfg = SimpleNamespace(n_action_steps=10)
    pi0 = SimpleNamespace(config=cfg, _action_queue=deque(range(9)), _queues={ACTION: deque()})
    smol = SimpleNamespace(config=cfg, _queues={ACTION: deque(range(4))})
    assert action_queue(pi0) is pi0._action_queue and action_queue(smol) is smol._queues[ACTION]
    assert BasePolicy(pi0, None, None, None, None).chunk_position() == 0
    assert BasePolicy(smol, None, None, None, None).chunk_position() == 5


@pytest.mark.parametrize("asked", [True, False])
def test_the_loader_never_compiles_the_policy(monkeypatch, asked):
    import lerobot.configs.policies as cp
    import lerobot.envs.factory as ef
    import lerobot.policies.factory as pf
    import torch

    from vla_core.policy import load_base_policy
    seen = {}

    def make_policy(cfg, env_cfg, rename_map):
        seen["compile"] = cfg.compile_model
        policy = torch.nn.Linear(1, 1)
        policy.config = cfg
        return policy

    monkeypatch.setattr(cp.PreTrainedConfig, "from_pretrained",
                        classmethod(lambda cls, path: SimpleNamespace(type="pi0", compile_model=asked,
                                                                     n_action_steps=50)))
    monkeypatch.setattr(pf, "make_policy", make_policy)
    monkeypatch.setattr(pf, "make_pre_post_processors", lambda **k: (None, None))
    monkeypatch.setattr(ef, "make_env_pre_post_processors", lambda **k: (None, None))
    # the loader now checks the env config's control mode against the policy type (relative for pi0)
    base = load_base_policy("p", SimpleNamespace(control_mode="relative"), device="cpu", n_action_steps=10)
    assert seen["compile"] is False and base.policy.config.n_action_steps == 10
    assert not any(p.requires_grad for p in base.policy.parameters())
