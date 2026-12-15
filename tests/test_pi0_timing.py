"""Second VLA, P0: the timing analysis, the notebook, and the two pi0 facts the loader has to handle."""
import ast
import json
import subprocess
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "noise_reachability"))
import analyze_pi0_timing as a  # noqa: E402
import deep_noise_search as d  # noqa: E402


def make_run(tmp_path, stages=("one", "two"), change=None, seconds=(10.0, 15.0)):
    (tmp_path / "logs").mkdir(parents=True)
    mem = ["stage,gpu_mib,ram_available_gb"]
    for stage, sec in zip(stages, seconds):
        mem += [f"{stage},{9000 if stage == 'one' else 18000},30.5", f"{stage},100,40.0"]
        for job in a.JOBS:
            (tmp_path / stage / job).mkdir(parents=True)
            log, rows = ["[search] other line"], ["task_id,seed,init_state,success,steps"]
            for k in a.IDS:
                steps = 101 if change == (stage, job, k) else 100
                log.append(f"[search] {job} noise {k} seed {1000 + k} init 0: success=1 steps={steps} time={sec}s")
                rows.append(f"0,{1000 + k},0,1,{steps}")
            (tmp_path / "logs" / f"{stage}_{job}.log").write_text("\n".join(log) + "\n")
            (tmp_path / stage / job / f"per_episode_{job}_state0.csv").write_text("\n".join(rows) + "\n")
    (tmp_path / "memory.csv").write_text("\n".join(mem) + "\n")
    return tmp_path


def test_known_numbers(tmp_path):
    r = a.analyse(make_run(tmp_path))
    assert r["stages"]["one"] == {"sec_per_step": 0.1, "steps": 600, "peak_gpu_mib": 9000, "min_ram_available_gb": 30.5}
    assert r["stages"]["two"]["sec_per_step"] == 0.15 and r["stages"]["two"]["peak_gpu_mib"] == 18000
    assert r["same"] == 6 and r["speedup"] == pytest.approx(2 * 0.1 / 0.15)
    assert "6 of 6 episodes identical" in a.format_report(r) and "P0: GO" in a.format_report(r)


def test_an_episode_that_does_not_repeat_is_counted(tmp_path):
    r = a.analyse(make_run(tmp_path, change=("two", "repeat", 2)))
    assert r["same"] == 5 and "P0: NO-GO" in a.format_report(r)


def test_without_ram_for_two_the_second_pass_still_checks_repeats(tmp_path):
    r = a.analyse(make_run(tmp_path, stages=("one", "again"), change=("again", "sampled", 0)))
    assert r["same"] == 5 and "speedup" not in r and "second time" in a.format_report(r)


def test_missing_stages_or_episodes_are_refused(tmp_path):
    for k, stages in enumerate([("one",), ("two",), ("two", "again")]):
        with pytest.raises(ValueError, match="need one"):
            a.analyse(make_run(tmp_path / str(k), stages=stages))
    root = make_run(tmp_path / "a")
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
    assert nb["metadata"]["colab"]["gpuType"] == "L4"
    bare = [line.split("#")[0] for c in cells for line in c.splitlines()]
    assert not any("print" in line and "HF_TOKEN" in line for line in bare)
    args = d.parse_args(("--policy_path P --rename_map {} --n_action_steps 10 --task_id 0 --init_state 0 "
                         "--family repeat --noise_ids 0-2 --output_dir o").split())
    assert args.rename_map == {} and args.n_action_steps == 10
    run = next(c for c in cells if "sample_memory" in c)
    for flag in ("--rename_map '{{}}'", "--n_action_steps {N_ACTION_STEPS}", "--family {family}", "--noise_ids {IDS}"):
        assert flag in run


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
                        classmethod(lambda cls, path: SimpleNamespace(compile_model=asked, n_action_steps=50)))
    monkeypatch.setattr(pf, "make_policy", make_policy)
    monkeypatch.setattr(pf, "make_pre_post_processors", lambda **k: (None, None))
    monkeypatch.setattr(ef, "make_env_pre_post_processors", lambda **k: (None, None))
    base = load_base_policy("p", None, device="cpu", n_action_steps=10)
    assert seen["compile"] is False and base.policy.config.n_action_steps == 10
    assert not any(p.requires_grad for p in base.policy.parameters())
