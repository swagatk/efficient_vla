"""calibration/broad_pilot_power.py and layout_check.py: the parts that the pilot's protocol relies on."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "noise_reachability/calibration"))
import broad_pilot_power as bp  # noqa: E402
import layout_check as lc  # noqa: E402


def test_concentration_recovers_a_known_spread():
    rng = np.random.default_rng(0)
    groups = {t: [(int(rng.binomial(8, p)), 8) for p in rng.beta(m * 2, (1 - m) * 2, 4000)] for t, m in ((0, 0.3), (1, 0.5))}
    assert bp.concentration(groups) == pytest.approx(2, rel=0.1)


def test_step13_base_is_the_committed_count():
    c = bp.step13_base()                                                     # T6c_unseen.md: 58, 89 and 106 of 160, 160, 152
    assert {t: (sum(k for k, _ in s), sum(n for _, n in s), len(s)) for t, s in c.items()} == {
        0: (58, 160, 20), 6: (89, 160, 20), 7: (106, 152, 19)}


def test_passes_needs_the_level_and_every_seed():
    base = np.zeros((1, 1, 200))
    good = np.zeros((1, 3, 200))
    good[:, :, :20] = 0.5
    assert bp.passes(good, base)[0] and not bp.passes(-good, base)[0] and not bp.passes(0 * good, base)[0]
    one_seed_level = good.copy()
    one_seed_level[:, 2] = 0
    assert not bp.passes(one_seed_level, base)[0]
    few = np.zeros((1, 3, 200))
    few[:, :, :2] = 0.5                                                      # z = sqrt(2) < 1.645
    assert not bp.passes(few, base)[0]


def test_shift_and_power_behave():
    logit = np.random.default_rng(1).normal(0, 2, (50, 200))
    mu = bp.shift_for(0.1, logit, 0 * logit)
    assert bp.expit(logit + mu).mean() - bp.expit(logit).mean() == pytest.approx(0.1, abs=1e-6)
    assert bp.power(2, 0.0, 1.26, 0.0, sims=1500) < 0.075 < 0.9 < bp.power(2, 0.1, 1.26, 0.0, sims=300)


def test_nearest_is_the_worst_object_of_the_closest_layout():
    a = np.array([[[0, 0], [0, 0]], [[10, 0], [0, 0]]], float)
    b = np.array([[[3, 4], [0, 1]]], float)
    assert lc.nearest(a, b).tolist() == [5] and lc.nearest(a, a, same=True).tolist() == [10, 10]
    assert "new, min 5.0 median 5.0; official, min 10.0 median 10.0" in lc.report(0, ["x", "y"], a, b)[-1]
