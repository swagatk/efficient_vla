"""Tests for noise_reachability/stratified_tests.py (Stage 2 S0)."""
import itertools
import sys
from pathlib import Path

import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "noise_reachability"))
import stratified_tests as st  # noqa: E402
from analyze_step7 import fisher_greater as fisher_equal_n  # noqa: E402


@pytest.mark.parametrize("a1,n1,a2,n2", [(10, 300, 2, 300), (38, 600, 1, 600), (3, 20, 9, 50), (0, 5, 0, 7),
                                         (5, 5, 0, 9), (1, 160, 9, 160)])
def test_one_stratum_is_fishers_test(a1, n1, a2, n2):
    p = st.fisher_greater(a1, n1, a2, n2)
    assert p == pytest.approx(stats.fisher_exact([[a1, n1 - a1], [a2, n2 - a2]], alternative="greater")[1], rel=1e-9)
    if n1 == n2:
        assert p == pytest.approx(fisher_equal_n(a1, a2, n1), rel=1e-12)


def _brute(strata):
    """P(sum of group-1 successes >= observed) by enumerating every stratum's table (scipy hypergeometric pmfs)."""
    per = []
    for a1, n1, a2, n2 in strata:
        m = a1 + a2
        ks = range(max(0, m - n2), min(n1, m) + 1)
        per.append([(k, stats.hypergeom.pmf(k, n1 + n2, n1, m)) for k in ks])
    obs = sum(s[0] for s in strata)
    total = 0.0
    for combo in itertools.product(*per):
        if sum(k for k, _ in combo) >= obs:
            prob = 1.0
            for _, q in combo:
                prob *= q
            total += prob
    return total


@pytest.mark.parametrize("strata", [
    [(3, 10, 1, 10), (2, 8, 2, 12)],
    [(0, 6, 3, 6), (4, 7, 0, 5), (1, 3, 1, 3)],
    [(5, 9, 0, 9), (0, 9, 0, 9), (2, 4, 3, 6)],
    [(1, 4, 1, 4)],
])
def test_stratified_matches_enumeration(strata):
    assert st.exact_stratified_greater(strata) == pytest.approx(_brute(strata), rel=1e-9)


def test_stratum_without_successes_changes_nothing():
    s = [(8, 100, 1, 100), (12, 100, 0, 100)]
    assert st.exact_stratified_greater(s + [(0, 100, 0, 100)]) == st.exact_stratified_greater(s)


def test_tails_add_up():
    """P(S >= obs) under group order plus P(S' >= obs') with the groups swapped is 1 + P(S = obs)."""
    s = [(4, 20, 1, 15), (2, 10, 3, 10), (0, 8, 2, 9)]
    swapped = [(a2, n2, a1, n1) for a1, n1, a2, n2 in s]
    upper, lower = st.exact_stratified_greater(s), st.exact_stratified_greater(swapped)
    obs_mass = upper - st.exact_stratified_greater([(a1 + (i == 0), n1, a2 - (i == 0), n2)
                                                    for i, (a1, n1, a2, n2) in enumerate(s)])
    assert upper + lower == pytest.approx(1 + obs_mass, rel=1e-12)


def test_stratification_differs_from_pooling_under_simpsons_paradox():
    """Group 1 is better within each stratum but worse pooled: the stratified p must be small, the pooled large."""
    s = [(19, 20, 60, 100), (40, 100, 1, 20)]
    a1, n1, a2, n2 = st.pooled(s)
    assert a1 / n1 < a2 / n2
    assert st.fisher_greater(a1, n1, a2, n2) > 0.5
    assert st.exact_stratified_greater(s) < 1e-4


def test_mantel_haenszel_or():
    # one stratum: the sample odds ratio
    assert st.mantel_haenszel_or([(10, 30, 5, 30)]) == pytest.approx((10 * 25) / (5 * 20))
    # two strata, hand-computed: sum(a1 (n2-a2)/N) / sum(a2 (n1-a1)/N)
    s = [(4, 10, 2, 10), (1, 5, 3, 15)]
    num = 4 * 8 / 20 + 1 * 12 / 20
    den = 2 * 6 / 20 + 3 * 4 / 20
    assert st.mantel_haenszel_or(s) == pytest.approx(num / den)
    assert st.mantel_haenszel_or([(3, 10, 0, 10)]) == float("inf")


def test_leave_one_out_and_share():
    s = [(3, 150, 0, 150), (25, 150, 0, 150), (7, 150, 1, 150)]
    labels = ["a", "b", "c"]
    loo = st.leave_one_out(s, labels)
    assert set(loo) == set(labels)
    assert loo["b"] == st.exact_stratified_greater([s[0], s[2]])
    assert st.largest_share(s, labels) == ("b", pytest.approx(25 / 35))
    assert st.favouring(s) == {"above": 3, "equal": 0, "below": 0}
    assert st.favouring([(1, 10, 2, 20), (0, 5, 1, 5)]) == {"above": 0, "equal": 1, "below": 1}


@pytest.mark.parametrize("bad", [[], [(3, 2, 0, 5)], [(1.5, 5, 0, 5)], [(-1, 5, 0, 5)], [(0, 0, 0, 0)]])
def test_rejects_bad_strata(bad):
    with pytest.raises(ValueError):
        st.exact_stratified_greater(bad)


@pytest.mark.parametrize("strata", [
    [(4, 6, 3, 4)],                       # 7 successes, group 2 holds 4: group 1 has at least 3 (lower bound > 0)
    [(4, 6, 3, 4), (5, 5, 2, 3)],
    [(2, 5, 3, 3), (1, 2, 1, 1)],         # a2 == n2 in both strata
])
def test_stratified_matches_enumeration_when_group1_has_a_floor(strata):
    assert st.exact_stratified_greater(strata) == pytest.approx(_brute(strata), rel=1e-9)


def test_edge_strata_are_accepted():
    assert st.exact_stratified_greater([(1, 1, 0, 0)]) == 1.0      # one episode in all: nothing to compare
    assert st.exact_stratified_greater([(0, 0, 1, 1)]) == 1.0
    assert st.check_strata([(3, 3, 2, 2)]) == [(3, 3, 2, 2)]


def test_mantel_haenszel_without_successes_is_undefined():
    assert st.mantel_haenszel_or([(0, 10, 0, 10)]) != st.mantel_haenszel_or([(0, 10, 0, 10)])   # nan
    assert st.mantel_haenszel_or([(0, 10, 2, 10)]) == 0.0
    assert st.mantel_haenszel_or([(1, 1, 0, 1)]) == float("inf")      # numerator 0.5: still infinite, not nan


def test_share_and_favouring_edges():
    assert st.largest_share([(0, 5, 1, 5), (0, 5, 0, 5)], ["a", "b"])[1] == 0.0
    assert st.favouring([(1, 2, 0, 1)]) == {"above": 1, "equal": 0, "below": 0}      # a1*n2 - a2*n1 == 1
    assert st.favouring([(0, 1, 1, 2)]) == {"above": 0, "equal": 0, "below": 1}
