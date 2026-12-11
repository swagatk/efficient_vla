"""vla_core.envs' perturbed init states (Stage 2 S3): only the dimensions that vary across the benchmark's states
change, by the seeded amount; scale 0 is the benchmark state bit for bit; the override touches one state only."""
import numpy as np
import pytest

from vla_core import envs


def fake_states(n=50, dim=30, seed=0):
    rng = np.random.default_rng(seed)
    s = np.zeros((n, dim))
    s[:, 1:8] = 0.1 + 0.02 * rng.standard_normal((n, 7))      # arm joints
    s[:, 10:12] = 0.014 * rng.standard_normal((n, 2))          # object x, y
    s[:, 12] = 0.9                                              # object z, fixed
    s[:, 13] = 1.0                                              # quaternion w, fixed
    return s


def test_spread_finds_only_the_varying_dimensions():
    idx, sd = envs.init_state_spread(fake_states())
    assert idx.tolist() == [1, 2, 3, 4, 5, 6, 7, 10, 11]
    assert np.all(sd > 0.005) and np.all(sd < 0.04)


def test_spread_needs_several_states():
    with pytest.raises(ValueError):
        envs.init_state_spread(fake_states()[:1])
    assert len(envs.init_state_spread(fake_states()[:2])[0]) == 9


def test_exactly_constant_dimensions_never_vary_even_at_threshold_zero():
    idx, _ = envs.init_state_spread(fake_states(), threshold=0.0)
    assert not {0, 8, 9, 14} & set(idx.tolist())                         # columns of exact zeros


def test_scale_zero_is_the_benchmark_state():
    s = fake_states()
    out = envs.perturbed_init_state(s, 0, 7, 0.0, 3)
    assert np.array_equal(out, s[7]) and out is not s[7]


def test_perturbation_changes_only_varying_dims_by_the_seeded_scaled_amount():
    s = fake_states()
    idx, sd = envs.init_state_spread(s)
    a = envs.perturbed_init_state(s, 4, 7, 0.3, 11)
    changed = np.flatnonzero(a != s[7])
    assert set(changed) <= set(idx.tolist()) and len(changed) == len(idx)
    rng = np.random.default_rng([envs.PERTURB_SEED_BASE, 4, 7, 11])
    assert np.allclose(a[idx] - s[7][idx], 0.3 * sd * rng.standard_normal(len(idx)))
    assert not np.array_equal(envs.perturbed_init_state(s, 4, 7, 1.0, 11), s[7])
    b = envs.perturbed_init_state(s, 4, 7, 0.6, 11)                      # same seed, twice the scale
    assert np.allclose(b[idx] - s[7][idx], 2 * (a[idx] - s[7][idx]))


def test_seed_task_and_state_name_the_scene():
    s = fake_states()
    a = envs.perturbed_init_state(s, 0, 3, 0.3, 1)
    assert np.array_equal(a, envs.perturbed_init_state(s, 0, 3, 0.3, 1))
    assert not np.array_equal(a, envs.perturbed_init_state(s, 0, 3, 0.3, 2))
    assert not np.array_equal(a - s[3], envs.perturbed_init_state(s, 4, 3, 0.3, 1) - s[3])
    assert not np.array_equal(a - s[3], envs.perturbed_init_state(s, 0, 4, 0.3, 1) - s[4])


def test_scale_must_be_non_negative():
    with pytest.raises(ValueError):
        envs.perturbed_init_state(fake_states(), 0, 0, -0.1, 0)
    with pytest.raises(ValueError):
        envs.perturbed_init_state(fake_states(), 0, 0, float("nan"), 0)


class FakeEnv:
    def __init__(self, states):
        self._init_states = states


def test_override_touches_one_state_and_restores():
    s = fake_states()
    s0 = s.copy()
    env = FakeEnv(s)
    v = envs.perturbed_init_state(s, 0, 5, 1.0, 0)
    envs.override_init_state(env, 5, v)
    assert np.array_equal(env._init_states[5], v)
    assert np.array_equal(np.delete(env._init_states, 5, 0), np.delete(s, 5, 0))
    envs.override_init_state(env, 6, s[6] + 1)                          # a second override starts from the benchmark
    assert np.array_equal(env._init_states[5], s[5])
    envs.restore_init_states(env)
    assert env._init_states is s and np.array_equal(s, s0)              # the benchmark array is never written
    with pytest.raises(ValueError):
        envs.override_init_state(env, 5, v[:-1])
