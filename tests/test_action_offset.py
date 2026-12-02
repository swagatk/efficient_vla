"""action_offset.py and deep_noise_search's --action_offset_scale: the step-19 control's offsets (CPU only)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "noise_reachability"))
import action_offset as ao  # noqa: E402

STD = [0.01, 0.02, 0.03, 0.004, 0.005, 0.006, 0.1]


def test_offset_is_scale_times_std_times_the_ids_own_normal_draw():
    xi = np.random.default_rng(ao.OFFSET_SEED_BASE + 30007).standard_normal(7)
    np.testing.assert_allclose(ao.make_offset(30007, 2.0, STD), (2.0 * np.array(STD) * xi).astype(np.float32))
    assert ao.make_offset(30007, 1.0, STD).dtype == np.float32 and ao.make_offset(30007, 1.0, STD).shape == (7,)


def test_same_id_same_direction_at_every_scale_and_other_ids_differ():
    a1, a2 = ao.make_offset(5, 1.0, STD), ao.make_offset(5, 2.0, STD)
    np.testing.assert_allclose(a2, 2 * a1, rtol=1e-6)
    assert not np.allclose(ao.make_offset(5, 1.0, STD), ao.make_offset(6, 1.0, STD))
    np.testing.assert_array_equal(ao.make_offset(5, 1.0, STD), ao.make_offset(5, 1.0, STD))   # deterministic


def test_scale_zero_is_exactly_zero_and_leaves_actions_untouched():
    z = ao.make_offset(5, 0.0, STD)
    assert not z.any()
    a = np.arange(7, dtype=np.float32) / 7
    chosen = ao.with_offset(lambda obs: a, z)
    assert chosen(None) is a                                  # the same object: bit-identical to the base


def test_offset_is_added_to_every_action_and_cannot_be_changed_afterwards():
    off = ao.make_offset(9, 1.0, STD)
    seen = []
    chosen = ao.with_offset(lambda obs: np.full(7, obs, dtype=np.float32), off)
    kept = off.copy()
    off[:] = 99                                               # the caller's array changes; the wrapper's must not
    for t in range(3):
        seen.append(chosen(float(t)))
    for t, a in enumerate(seen):
        np.testing.assert_allclose(a, np.full(7, t, dtype=np.float32) + kept, rtol=1e-6)


def test_refusals():
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ao.make_offset(1, bad, STD)
    with pytest.raises(ValueError):
        ao.make_offset(1, 1.0, STD[:6])
    with pytest.raises(ValueError):
        ao.make_offset(1, 1.0, [-0.1] + STD[1:])
    with pytest.raises(ValueError):
        ao.with_offset(lambda o: np.zeros(7, np.float32), np.zeros(6))
    with pytest.raises(ValueError):
        ao.with_offset(lambda o: np.zeros(6, np.float32), np.ones(7))(None)
    assert ao.offset_label(1.0) == "_offset1" and ao.offset_label(0) == "_offset0" and ao.offset_label(2) == "_offset2"


def test_action_std_matches_the_committed_calibration():
    f = ROOT / "week6" / "noise_reachability_step19" / "calibration" / "offset_scale.json"
    assert ao.ACTION_STD is not None, "copy the calibration's action_std into action_offset.ACTION_STD"
    want = json.loads(f.read_text())["action_std"]
    assert [round(x, 6) for x in ao.ACTION_STD] == [round(x, 6) for x in want]


def test_deep_noise_search_flag_checks():
    import deep_noise_search as d

    base = ["--init_state", "8", "--noise_ids", "30000-30009", "--output_dir", "x"]
    a = d.parse_args(["--family", "sampled", "--action_offset_scale", "1"] + base)
    assert a.action_offset_scale == 1.0
    assert d.parse_args(["--family", "repeat", "--action_offset_scale", "0"] + base).action_offset_scale == 0.0
    assert d.parse_args(["--family", "sampled"] + base).action_offset_scale is None
    for extra in (["--family", "full", "--action_offset_scale", "1"],
                  ["--family", "ar_repeat", "--rho", "0.5", "--action_offset_scale", "1"],
                  ["--family", "sampled", "--action_offset_scale", "-1"],
                  ["--family", "sampled", "--action_offset_scale", "1", "--record_dir", "r"],
                  ["--family", "sampled", "--action_offset_scale", "1", "--lora_dir", "l"],
                  ["--family", "sampled", "--action_offset_scale", "1", "--feature_dir", "f"]):
        with pytest.raises(SystemExit):
            d.parse_args(extra + base)


def test_std_edges_and_a_partly_zero_offset():
    with pytest.raises(ValueError):
        ao.make_offset(1, 1.0, STD[:6] + [float("nan")])          # one bad value is enough
    z = ao.make_offset(1, 1.0, [0.0] + STD[1:])                    # a zero std is allowed: that dimension stays put
    assert z[0] == 0 and z[1:].all()
    off = np.array([0, 0, 0, 0, 0, 0, 0.5], dtype=np.float32)       # zero on six dimensions, not all
    out = ao.with_offset(lambda o: np.zeros(7, np.float32), off)(None)
    np.testing.assert_array_equal(out, off)


class _Env:
    task_description = "fake"

    def __init__(self):
        self.actions = []

    def step(self, action):
        self.actions.append(np.array(action, copy=True))
        return {}, 0.0, False, False, {}

    def close(self):
        pass


class _Base:
    def __init__(self):
        self.policy = type("P", (), {"model": type("M", (), {})()})()

    def act(self, obs, task):
        return np.linspace(-0.5, 0.5, 7, dtype=np.float32), None

    def reset(self):
        pass


def _run_main(tmp_path, monkeypatch, flags):
    """deep_noise_search.main with a fake env and policy: returns the actions env.step received, per episode."""
    import deep_noise_search as d
    import vla_core.envs as envs
    import vla_core.policy as policy

    env = _Env()
    monkeypatch.setitem(sys.modules, "robosuite_mujoco_patch", sys.modules.get("robosuite_mujoco_patch", object()))
    monkeypatch.setattr(envs, "libero_env_config", lambda *a, **k: None)
    monkeypatch.setattr(envs, "make_libero_env", lambda cfg: env)
    monkeypatch.setattr(envs, "reset_to_init_state", lambda e, s, seed=None: ({}, {}))
    monkeypatch.setattr(policy, "load_base_policy", lambda *a, **k: _Base())
    monkeypatch.setattr(d, "install_family", lambda *a, **k: None)
    import vla_core.provenance as prov
    monkeypatch.setattr(prov, "gpu_names", lambda: [])        # no nvidia-smi in a CPU test
    monkeypatch.setattr(ao, "ACTION_STD", tuple(STD))
    assert d.main(flags + ["--task_id", "0", "--init_state", "8", "--max_steps", "4",
                           "--output_dir", str(tmp_path / "out")]) == 0
    return [env.actions[i:i + 4] for i in range(0, len(env.actions), 4)]


def test_the_offset_reaches_env_step_through_deep_noise_search(tmp_path, monkeypatch):
    base = np.linspace(-0.5, 0.5, 7, dtype=np.float32)
    eps = _run_main(tmp_path / "s1", monkeypatch, ["--family", "sampled", "--action_offset_scale", "2",
                                                   "--noise_ids", "30000-30001"])
    assert len(eps) == 2
    for k, ep in zip((30000, 30001), eps):
        for a in ep:                                            # the same offset at every step of the episode
            np.testing.assert_allclose(a, base + ao.make_offset(k, 2.0, STD), rtol=1e-6)
    assert not np.allclose(eps[0][0], eps[1][0])                # each id its own offset
    rec = json.loads((tmp_path / "s1" / "out" / "provenance.jsonl").read_text().splitlines()[-1])
    assert rec["action_offset_std"] == list(STD) and rec["settings"]["action_offset_scale"] == 2.0
    assert (tmp_path / "s1" / "out" / "per_episode_sampled_offset2_state8.csv").exists()
    h = _run_main(tmp_path / "h", monkeypatch, ["--family", "repeat", "--action_offset_scale", "0",
                                                "--noise_ids", "10000-10001"])
    assert all(np.array_equal(a, base) for ep in h for a in ep)
    assert (tmp_path / "h" / "out" / "per_episode_repeat_offset0_state8.csv").exists()
