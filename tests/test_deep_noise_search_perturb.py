"""deep_noise_search's Stage 2 S3 options: --perturb_scale/--perturb_seeds go together, only with a fixed family and a
plain search; each noise id crosses every perturbation seed and has its own result file; without the flags nothing
changes."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "noise_reachability"))
import deep_noise_search as d  # noqa: E402

BASE = ["--init_state", "33", "--noise_ids", "5,9", "--output_dir", "x"]


def test_flags_parse_and_default_off():
    a = d.parse_args(["--family", "repeat"] + BASE)
    assert a.perturb_scale is None and a.perturb_seeds is None
    a = d.parse_args(["--family", "repeat", "--perturb_scale", "0.3", "--perturb_seeds", "300-303"] + BASE)
    assert a.perturb_scale == 0.3 and a.perturb_seeds == "300-303"


@pytest.mark.parametrize("extra", [
    ["--family", "repeat", "--perturb_scale", "0.3"],
    ["--family", "repeat", "--perturb_seeds", "1"],
    ["--family", "repeat", "--perturb_scale", "0", "--perturb_seeds", "1"],
    ["--family", "repeat", "--perturb_scale", "-1", "--perturb_seeds", "1"],
    ["--family", "repeat", "--perturb_scale", "0.3", "--perturb_seeds", ""],      # review 2026-12-11: ran unperturbed
    ["--family", "repeat", "--perturb_scale", "0.3", "--perturb_seeds", " "],
    ["--family", "sampled", "--perturb_scale", "0.3", "--perturb_seeds", "1"],
    ["--family", "repeat", "--perturb_scale", "0.3", "--perturb_seeds", "1", "--jitter_seeds", "5000"],
    ["--family", "repeat", "--perturb_scale", "0.3", "--perturb_seeds", "1", "--record_dir", "r"],
    ["--family", "repeat", "--perturb_scale", "0.3", "--perturb_seeds", "1", "--feature_dir", "r"],
    ["--family", "repeat", "--perturb_scale", "0.3", "--perturb_seeds", "1", "--lora_dir", "r"],
    ["--family", "repeat", "--perturb_scale", "0.3", "--perturb_seeds", "1", "--action_offset_scale", "0"],
])
def test_refused_combinations(extra):
    with pytest.raises(SystemExit):
        d.parse_args(extra + BASE)


def test_full_family_is_allowed():
    assert d.parse_args(["--family", "full", "--perturb_scale", "1", "--perturb_seeds", "1"] + BASE).family == "full"


def test_jobs_cross_ids_and_seeds_in_order_and_skip_done():
    assert d.perturb_jobs([5, 9], [300, 301], {}) == [(5, 300), (5, 301), (9, 300), (9, 301)]
    assert d.perturb_jobs([5, 9], [300, 301], {5: {301}, 9: {300, 301}}) == [(5, 300)]


def test_file_names():
    assert d.perturb_label(0.3) == "f0.3" and d.perturb_label(1.0) == "f1" and d.perturb_label(0.1) == "f0.1"
    assert d.perturb_file(Path("o"), "repeat", 0.3, 10009, 33) == Path("o/perturb_repeat_f0.3_n10009_state33.csv")


class FakeEnv:
    task_description = "fake"

    def __init__(self, states):
        self._init_states = states
        self.closed = False

    def close(self):
        self.closed = True


class FakeBase:
    policy = object()

    def reset(self):
        pass

    def act(self, obs, task):
        return "action", "env_obs"


def test_main_runs_each_noise_on_each_perturbed_scene(tmp_path, monkeypatch):
    """main() wiring with a fake env and policy: the episode starts from perturbed_init_state's vector for its
    (task, state, seed), other states stay the benchmark's, each id gets its own file whose seed column is the
    perturbation seed, the benchmark states are back afterwards, and a rerun skips finished episodes."""
    import numpy as np

    import vla_core.envs as e
    import vla_core.evaluation as ev
    import vla_core.policy as pol
    import vla_core.provenance as prov

    rng = np.random.default_rng(0)
    bench = rng.normal(size=(4, 12))
    bench[:, 0] = 0.0                                              # time does not vary
    env = FakeEnv(bench)
    seen = []

    def run_episode(env_, state, seed, choose, max_steps, control_mode=None):  # the real one checks the mode
        assert choose("obs") == "action"                              # the policy's action, not its observation
        seen.append((seed, np.array(env_._init_states, copy=True)))
        return {"success": seed % 2 == 0, "steps": 7}

    monkeypatch.setitem(sys.modules, "robosuite_mujoco_patch", object())
    monkeypatch.setattr(e, "make_libero_env", lambda cfg: env)
    monkeypatch.setattr(ev, "run_episode", run_episode)
    monkeypatch.setattr(pol, "load_base_policy", lambda *a, **k: FakeBase())
    monkeypatch.setattr(pol, "policy_control_mode", lambda path: "relative")  # no checkpoint config read
    monkeypatch.setattr(prov, "collect", lambda root, settings: {"settings": settings})
    monkeypatch.setattr(prov, "git_state", lambda root, paths: {"git_dirty": False})
    monkeypatch.setattr(d, "install_family", lambda *a, **k: None)
    monkeypatch.setattr(d, "uninstall_fixed_noise", lambda policy: None)
    args = ["--family", "repeat", "--task_id", "0", "--init_state", "2", "--noise_ids", "5,9", "--perturb_scale", "0.3",
            "--perturb_seeds", "300-302", "--output_dir", str(tmp_path), "--max_episodes_per_process", "4"]
    assert d.main(args) == d.EXIT_MORE_EPISODES
    assert [s for s, _ in seen] == [300, 301, 302, 300]          # ids in order, each crossed with every seed
    for seed, states in seen:
        want = e.perturbed_init_state(bench, 0, 2, 0.3, seed)
        assert np.array_equal(states[2], want) and not np.array_equal(want, bench[2])
        assert np.array_equal(np.delete(states, 2, axis=0), np.delete(bench, 2, axis=0))
    assert env._init_states is bench and env.closed
    rows = lambda k: (tmp_path / f"perturb_repeat_f0.3_n{k}_state2.csv").read_text().splitlines()[1:]  # noqa: E731
    assert [r.split(",")[1:4] for r in rows(5)] == [["300", "2", "1"], ["301", "2", "0"], ["302", "2", "1"]]
    assert [r.split(",")[1] for r in rows(9)] == ["300"]
    seen.clear()
    env.closed = False
    args[-1] = "2"                                                   # exactly the 2 episodes left: no "call again"
    assert d.main(args) == 0 and [s for s, _ in seen] == [301, 302]   # the rest of id 9 only
    assert len(rows(9)) == 3 and len(rows(5)) == 3
    seen.clear()
    assert d.main(args) == 0 and seen == []                           # nothing left: exit 0, no episode
