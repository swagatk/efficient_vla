"""calibration/xvla_p3_power.py: the exact power agrees with the run's own test and with the earlier simulated estimates."""
import re
import sys
from itertools import product
from math import comb
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "noise_reachability"), str(ROOT / "noise_reachability/calibration")]
import xvla_p3_power as xp  # noqa: E402
from stratified_tests import exact_stratified_greater  # noqa: E402


@pytest.mark.parametrize("n, pr, ps, alpha", [(4, 0.6, 0.2, 0.05), (4, 0.2, 0.6, 0.3), (5, 0.7, 0.1, 0.05)])
def test_equals_brute_force_over_every_outcome(n, pr, ps, alpha):
    """Every outcome of two states, judged by the test that the run used."""
    def b(k, p):
        return comb(n, k) * p ** k * (1 - p) ** (n - k)
    want = sum(b(a, pr) * b(c, pr) * b(d, ps) * b(e, ps) for a, c, d, e in product(range(n + 1), repeat=4)
               if exact_stratified_greater([(a, n, d, n), (c, n, e, n)]) <= alpha)
    assert 0 < want < 1 and xp.power(2, n, pr, ps, alpha, tail=0) == pytest.approx(want, abs=1e-9)


def test_agrees_with_the_estimate_made_before_the_run():
    text = (ROOT / "week6/pi0_second_vla/power.txt").read_text()          # 2000 simulated runs: standard error 0.011
    for rate in ("0.030", "0.055"):
        simulated = float(re.search(rf"^4 states x 40, sampled 0\.004:.* {rate}: ([\d.]+)", text, re.M).group(1))
        assert xp.power(4, 40, float(rate), 0.004, tail=1e-5) == pytest.approx(simulated, abs=0.035)


def test_no_effect_passes_at_most_at_the_level():
    assert 0 < xp.power(3, 40, 0.02, 0.02, tail=1e-6) <= 0.05


def test_main_writes_the_named_cells(tmp_path):
    out = tmp_path / "p.txt"
    xp.main(["--out", str(out), "--states", "2", "--n", "10", "--sampled", "0.1", "--repeat", "0.5", "0.8"])
    want = [f"{xp.power(2, 10, r, 0.1, tail=1e-5):.2f}" for r in (0.5, 0.8)]
    assert out.read_text().splitlines()[1] == f"2 states x 10, sampled 0.100: repeat 0.500: {want[0]}, 0.800: {want[1]}"


def test_committed_file_has_the_run_s_cell():
    text = (ROOT / "week6/xvla_p3/posthoc_power.txt").read_text()
    cell = re.search(r"^5 states x 40, sampled 0\.020:.* 0\.040: ([\d.]+)", text, re.M).group(1)
    assert f"{xp.power(5, 40, 0.04, 0.02, tail=1e-4):.2f}" == cell
