"""action_offset.py and deep_noise_search's --action_offset_scale: the step-19 control's offsets (CPU only)."""
import json
import sys
import types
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
    # Stage 2 S4 (2026-12-12): a constant offset may be recorded (training on offset successes); a process may not
    assert d.parse_args(["--family", "sampled", "--action_offset_scale", "1", "--record_dir", "r"] + base).record_dir == "r"
    for extra in (["--family", "full", "--action_offset_scale", "1"],
                  ["--family", "ar_repeat", "--rho", "0.5", "--action_offset_scale", "1"],
                  ["--family", "sampled", "--action_offset_scale", "-1"],
                  ["--family", "sampled", "--action_offset_scale", "1", "--offset_rho", "0", "--record_dir", "r"],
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
        # the simulator's arm, as run_episode now reads it after the reset (relative control, as for SmolVLA)
        self._env = types.SimpleNamespace(robots=[types.SimpleNamespace(controller=types.SimpleNamespace(use_delta=True))])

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


def _run_main(tmp_path, monkeypatch, flags, base_cls=_Base):
    """deep_noise_search.main with a fake env and policy: returns the actions env.step received, per episode."""
    import deep_noise_search as d
    import vla_core.envs as envs
    import vla_core.policy as policy

    env = _Env()
    monkeypatch.setitem(sys.modules, "robosuite_mujoco_patch", sys.modules.get("robosuite_mujoco_patch", object()))
    monkeypatch.setattr(envs, "libero_env_config", lambda *a, **k: None)
    monkeypatch.setattr(envs, "make_libero_env", lambda cfg: env)
    monkeypatch.setattr(envs, "reset_to_init_state", lambda e, s, seed=None: ({}, {}))
    monkeypatch.setattr(policy, "load_base_policy", lambda *a, **k: base_cls())
    monkeypatch.setattr(policy, "policy_control_mode", lambda path: "relative")  # no checkpoint config read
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



class _RecBase(_Base):
    """_Base whose observation can be recorded (rollout_data's image and state keys)."""

    def act(self, obs, task):
        img = np.full((1, 3, 4, 4), 128 / 255, dtype=np.float32)
        env_obs = {"observation.images.image": img, "observation.images.image2": img,
                   "observation.state": np.zeros(8, np.float32)}
        return np.linspace(-0.5, 0.5, 7, dtype=np.float32), env_obs


def test_a_recorded_offset_episode_runs_the_same_actions_and_records_them_with_the_offset(tmp_path, monkeypatch):
    """Stage 2 S4 trains on offset successes: recording must not change the episode, and the recorded action is the
    executed one (policy action + the id's constant offset)."""
    sys.path.insert(0, str(ROOT / "self_filtered_bc"))
    from rollout_data import load_episode

    flags = ["--family", "sampled", "--action_offset_scale", "2", "--noise_ids", "30000-30001"]
    plain = _run_main(tmp_path / "plain", monkeypatch, flags, _RecBase)
    rec_dir = tmp_path / "rec" / "r"
    recorded = _run_main(tmp_path / "rec", monkeypatch, flags + ["--record_dir", str(rec_dir)], _RecBase)
    assert len(plain) == len(recorded) == 2
    for p_ep, r_ep in zip(plain, recorded):
        assert all(np.array_equal(x, y) for x, y in zip(p_ep, r_ep))
    base = np.linspace(-0.5, 0.5, 7, dtype=np.float32)
    for k, executed in zip((30000, 30001), recorded):
        ep = load_episode(rec_dir / "episodes" / f"sampled_offset2_n{k}_init08_seed{1000 + k}.npz")
        assert np.array_equal(ep["actions"], np.stack(executed))
        np.testing.assert_allclose(ep["actions"][0], base + ao.make_offset(k, 2.0, STD), rtol=1e-6)
        assert ep["meta"]["action_offset_scale"] == 2.0 and ep["meta"]["noise_id"] == k

# ---- Step 20: offsets that change at every inference --------------------------------------------------------------

def _xi(k, j):
    """The j-th innovation (j >= 1) of id k: draws 1..j of the id's innovation stream."""
    rng = np.random.default_rng(ao.OFFSET_INNOVATION_SEED_BASE + k)
    for _ in range(j - 1):
        rng.standard_normal(7)
    return rng.standard_normal(7)


def _offsets(k, scale, rho, n):
    p = ao.OffsetProcess(k, scale, rho, STD)
    return [p.advance().copy() for _ in range(n)]


def test_rho_one_is_step_19s_constant_offset_bit_for_bit():
    want = ao.make_offset(34001, 1.0, STD)
    for o in _offsets(34001, 1.0, 1.0, 6):
        assert o.dtype == np.float32
        np.testing.assert_array_equal(o, want)


def test_rho_zero_starts_from_the_ids_offset_then_redraws_from_its_own_stream():
    os_ = _offsets(34002, 1.0, 0.0, 4)
    np.testing.assert_array_equal(os_[0], ao.make_offset(34002, 1.0, STD))
    for j in (1, 2, 3):
        np.testing.assert_allclose(os_[j], (np.array(STD) * _xi(34002, j)).astype(np.float32), rtol=1e-6)
    assert not np.allclose(os_[1], os_[2])


def test_ar_recursion_and_shared_innovations():
    k, s, rho = 34003, 2.0, 0.5
    os_ = _offsets(k, s, rho, 3)
    o = ao.make_offset(k, s, STD).astype(np.float64)
    for j in (1, 2):
        o = rho * o + np.sqrt(1 - rho ** 2) * s * np.array(STD) * _xi(k, j)
        np.testing.assert_allclose(os_[j], o.astype(np.float32), rtol=1e-6)
    # the same innovation enters at every rho: o_1(rho) - rho * o_0 is proportional to sqrt(1 - rho^2)
    o0 = ao.make_offset(k, s, STD).astype(np.float64)
    d0 = _offsets(k, s, 0.0, 2)[1] - 0.0 * o0
    d9 = _offsets(k, s, 0.9, 2)[1] - 0.9 * o0
    np.testing.assert_allclose(d9, np.sqrt(1 - 0.81) * d0, rtol=1e-4, atol=1e-7)


def test_every_offset_has_the_same_spread_and_the_stated_correlation():
    """Over many ids: the std of o_j per dimension stays scale * ACTION_STD, and corr(o_j, o_{j-1}) is rho."""
    for rho in (0.0, 0.5):
        xs = np.array([_offsets(k, 1.0, rho, 4) for k in range(3000)], dtype=np.float64)   # (ids, inferences, 7)
        np.testing.assert_allclose(xs[:, 3].std(axis=0), STD, rtol=0.08)
        z = xs / np.array(STD)
        corr = np.mean(z[:, 1:] * z[:, :-1])
        assert abs(corr - rho) < 0.04


class _FakeModel:
    def __init__(self):
        self.calls = 0

    def sample_actions(self, *a, **k):
        self.calls += 1
        return self.calls


class _QueueBase:
    """A base whose act() runs an inference (model.sample_actions) every ``n`` steps, as select_action's queue does."""
    def __init__(self, n=3):
        self.n, self.queue = n, 0
        self.policy = type("P", (), {})()
        self.policy.model = _FakeModel()

    def act(self, obs, task):
        if self.queue == 0:
            self.policy.model.sample_actions(None, None, None, None, None)
            self.queue = self.n
        self.queue -= 1
        return np.linspace(-0.5, 0.5, 7, dtype=np.float32), None

    def reset(self):
        self.queue = 0


def test_the_offset_changes_exactly_at_inferences():
    import deep_noise_search as d

    base = _QueueBase(3)
    p = ao.OffsetProcess(34004, 1.0, 0.0, STD)
    ao.install_offset_process(base.policy, p)
    chosen = ao.with_offset_process(lambda o: base.act(o, "t")[0], p)
    acts = [chosen(None) for _ in range(9)]
    assert p.inferences == 3 == base.policy.model.calls
    for start in (0, 3, 6):
        for t in range(start + 1, start + 3):
            np.testing.assert_array_equal(acts[t], acts[start])      # constant within an inference's actions
    assert not np.allclose(acts[0], acts[3]) and not np.allclose(acts[3], acts[6])
    with pytest.raises(RuntimeError):
        ao.install_offset_process(base.policy, p)                   # one wrapper at a time
    d.uninstall_fixed_noise(base.policy)
    assert "sample_actions" not in vars(base.policy.model)


def test_with_offset_process_at_rho_one_equals_step_19s_wrapper():
    base = _QueueBase(3)
    p = ao.OffsetProcess(34005, 1.0, 1.0, STD)
    ao.install_offset_process(base.policy, p)
    new = ao.with_offset_process(lambda o: base.act(o, "t")[0], p)
    old = ao.with_offset(lambda o: np.linspace(-0.5, 0.5, 7, dtype=np.float32), ao.make_offset(34005, 1.0, STD))
    for _ in range(7):
        a, b = new(None), old(None)
        assert a.dtype == b.dtype == np.float32
        np.testing.assert_array_equal(a, b)


def test_process_refusals():
    with pytest.raises(RuntimeError):
        ao.with_offset_process(lambda o: np.zeros(7, np.float32), ao.OffsetProcess(1, 1.0, 0.0, STD))(None)
    p = ao.OffsetProcess(1, 1.0, 0.0, STD)
    p.advance()
    with pytest.raises(ValueError):
        ao.with_offset_process(lambda o: np.zeros(6, np.float32), p)(None)
    for bad in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            ao.OffsetProcess(1, 1.0, bad, STD)
    assert ao.rho_label(0) == "_rho0" and ao.rho_label(0.5) == "_rho0.5" and ao.rho_label(1.0) == "_rho1"


def test_offset_rho_flag_checks():
    import deep_noise_search as d

    base = ["--init_state", "8", "--noise_ids", "34000-34009", "--output_dir", "x"]
    a = d.parse_args(["--family", "sampled", "--action_offset_scale", "1", "--offset_rho", "0"] + base)
    assert a.offset_rho == 0.0
    assert d.parse_args(["--family", "sampled", "--action_offset_scale", "1"] + base).offset_rho is None
    for extra in (["--family", "sampled", "--offset_rho", "0"],                                  # no scale
                  ["--family", "repeat", "--action_offset_scale", "0", "--offset_rho", "0"],     # harness family
                  ["--family", "sampled", "--action_offset_scale", "1", "--offset_rho", "1.5"],
                  ["--family", "sampled", "--action_offset_scale", "1", "--offset_rho", "-0.5"]):
        with pytest.raises(SystemExit):
            d.parse_args(extra + base)


def _run_main_queue(tmp_path, monkeypatch, flags, max_steps=7):
    import deep_noise_search as d
    import vla_core.envs as envs
    import vla_core.policy as policy
    import vla_core.provenance as prov

    env = _Env()
    monkeypatch.setitem(sys.modules, "robosuite_mujoco_patch", sys.modules.get("robosuite_mujoco_patch", object()))
    monkeypatch.setattr(envs, "libero_env_config", lambda *a, **k: None)
    monkeypatch.setattr(envs, "make_libero_env", lambda cfg: env)
    monkeypatch.setattr(envs, "reset_to_init_state", lambda e, s, seed=None: ({}, {}))
    monkeypatch.setattr(policy, "load_base_policy", lambda *a, **k: _QueueBase(3))
    monkeypatch.setattr(policy, "policy_control_mode", lambda path: "relative")  # no checkpoint config read
    monkeypatch.setattr(d, "install_family", lambda *a, **k: None)      # --family sampled installs no noise
    monkeypatch.setattr(prov, "gpu_names", lambda: [])
    monkeypatch.setattr(ao, "ACTION_STD", tuple(STD))
    assert d.main(flags + ["--task_id", "0", "--init_state", "8", "--max_steps", str(max_steps),
                           "--output_dir", str(tmp_path / "out")]) == 0
    return [env.actions[i:i + max_steps] for i in range(0, len(env.actions), max_steps)]


def test_redrawn_offsets_reach_env_step_through_deep_noise_search(tmp_path, monkeypatch):
    base = np.linspace(-0.5, 0.5, 7, dtype=np.float32)
    eps = _run_main_queue(tmp_path / "r0", monkeypatch, ["--family", "sampled", "--action_offset_scale", "1",
                                                         "--offset_rho", "0", "--noise_ids", "34000-34001"])
    assert len(eps) == 2
    for k, ep in zip((34000, 34001), eps):
        want = _offsets(k, 1.0, 0.0, 3)
        for t, a in enumerate(ep):                               # inferences at steps 0, 3, 6 (queue of 3)
            np.testing.assert_allclose(a, base + want[t // 3], rtol=1e-6)
    assert (tmp_path / "r0" / "out" / "per_episode_sampled_offset1_rho0_state8.csv").exists()
    rec = json.loads((tmp_path / "r0" / "out" / "provenance.jsonl").read_text().splitlines()[-1])
    assert rec["settings"]["offset_rho"] == 0.0
    # rho = 1 through the process gives exactly step 19's constant-offset episode
    one = _run_main_queue(tmp_path / "r1", monkeypatch, ["--family", "sampled", "--action_offset_scale", "1",
                                                         "--offset_rho", "1", "--noise_ids", "34000"])
    const = _run_main_queue(tmp_path / "c", monkeypatch, ["--family", "sampled", "--action_offset_scale", "1",
                                                          "--noise_ids", "34000"])
    for a, b in zip(one[0], const[0]):
        np.testing.assert_array_equal(a, b)
    assert (tmp_path / "r1" / "out" / "per_episode_sampled_offset1_rho1_state8.csv").exists()
