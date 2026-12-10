"""noise_reachability/variance_decomposition.py: the nested method-of-moments split of single-episode success."""
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "noise_reachability"))
import variance_decomposition as vd  # noqa: E402


def simulate(task_p, state_sd_p, k, n, seed):
    """Cells with task rates task_p, each state's rate = task rate +- state_sd_p (half the states each way)."""
    rng = random.Random(seed)
    cells = {}
    for t, p in enumerate(task_p):
        for s in range(n):
            ps = min(max(p + (state_sd_p if s % 2 else -state_sd_p), 0.0), 1.0)
            cells[(t, s)] = [int(rng.random() < ps) for _ in range(k)]
    return cells


def test_hand_computed_example():
    # 2 tasks x 2 states x 2 runs. Cell means: (0,0) 1, (0,1) 0.5, (1,0) 0, (1,1) 0.5.
    cells = {(0, 0): [1, 1], (0, 1): [1, 0], (1, 0): [0, 0], (1, 1): [0, 1]}
    d = vd.decompose(cells)
    e = (0 + 2 * 0.25 + 0 + 2 * 0.25) / 4          # k/(k-1) m(1-m): 0, 0.5, 0, 0.5 -> mean 0.25
    within = (0.125 + 0.125) / 2                     # variance of (1, 0.5) and of (0, 0.5), unbiased
    s = within - e / 2
    t = 0.125 - (s + e / 2) / 2
    assert d["raw"]["execution"] == pytest.approx(e)
    assert d["raw"]["state"] == pytest.approx(s)
    assert d["raw"]["task"] == pytest.approx(t)
    assert sum(d["shares"].values()) == pytest.approx(1.0)


def test_pure_task_effect_goes_to_task():
    cells = {(t, s): [t % 2] * 4 for t in range(4) for s in range(5)}  # deterministic, differs only by task
    d = vd.decompose(cells)
    assert d["raw"]["execution"] == 0 and d["raw"]["state"] == pytest.approx(0)
    assert d["shares"]["task"] == pytest.approx(1.0)


def test_pure_state_effect_goes_to_state():
    cells = {(t, s): [s % 2] * 4 for t in range(4) for s in range(6)}  # same mix of states in every task
    d = vd.decompose(cells)
    assert d["shares"]["state"] == pytest.approx(1.0)
    assert d["shares"]["task"] == 0


def test_pure_execution_noise_is_mostly_execution():
    cells = simulate([0.5] * 6, 0.0, k=16, n=20, seed=1)
    d = vd.decompose(cells)
    assert d["shares"]["execution"] > 0.9


def test_recovers_known_components_on_average():
    # task rates 0.2 / 0.8 -> var(T) = 0.09; states +-0.1 -> var(S) = 0.01; execution E[p(1-p)] = 0.15
    est = {"task": [], "state": [], "execution": []}
    for seed in range(200):
        d = vd.decompose(simulate([0.2, 0.8] * 3, 0.1, k=8, n=10, seed=seed))
        for key in est:
            est[key].append(d["raw"][key])
    mean = {key: sum(v) / len(v) for key, v in est.items()}
    assert mean["execution"] == pytest.approx(0.15, abs=0.005)
    assert mean["state"] == pytest.approx(0.01 * 10 / 9, abs=0.004)   # sample variance of a +-0.1 split over 10 states
    assert mean["task"] == pytest.approx(0.09 * 6 / 5, abs=0.02)


def test_negative_estimate_is_truncated_for_shares_but_kept_raw():
    cells = {(0, 0): [1, 0], (0, 1): [0, 1], (1, 0): [1, 0], (1, 1): [1, 0]}
    d = vd.decompose(cells)
    assert d["raw"]["state"] < 0
    assert d["shares"]["state"] == 0


@pytest.mark.parametrize("cells", [
    {(0, 0): [1, 0], (0, 1): [1], (1, 0): [0, 1], (1, 1): [1, 1]},           # runs differ
    {(0, 0): [1, 0], (0, 1): [1, 0], (1, 0): [0, 1]},                         # states differ
    {(0, 0): [1, 0], (0, 1): [1, 0]},                                         # one task
    {(0, 0): [1], (0, 1): [0], (1, 0): [1], (1, 1): [0]},                     # one run
])
def test_refuses_unbalanced_or_degenerate(cells):
    with pytest.raises(ValueError):
        vd.decompose(cells)


def test_cells_from_rows():
    rows = [{"task_id": "0", "init_state": "1", "success": "1"}, {"task_id": "0", "init_state": "1", "success": "0"}]
    assert vd.cells_from_rows(rows) == {(0, 1): [1, 0]}


def test_bootstrap_is_seeded_and_brackets_the_estimate():
    cells = simulate([0.2, 0.8] * 3, 0.1, k=8, n=10, seed=3)
    a, b = vd.bootstrap(cells, reps=200, seed=5), vd.bootstrap(cells, reps=200, seed=5)
    assert a == b
    d = vd.decompose(cells)
    for key, (lo, hi) in a.items():
        assert lo <= hi
        assert lo - 0.05 <= d["shares"][key] <= hi + 0.05


def test_bootstrap_keeps_each_states_runs_whole():
    # One task's states always succeed, the other's alternate 1, 0: any resample of whole states keeps the
    # execution variance positive and never invents a state that mixes the two patterns.
    cells = {(0, s): [1, 1, 1] for s in range(4)} | {(1, s): [1, 0, 1] for s in range(4)}
    a = vd.bootstrap(cells, reps=300, seed=2)
    assert a["state"] == (0.0, 0.0)          # every state of a task is identical, so no within-task variance


def test_percentile_interval_positions():
    xs = [float(i) for i in range(101)]               # 0..100, shuffled order must not matter
    random.Random(0).shuffle(xs)
    assert vd.percentile_interval(xs, 0.95) == (2.0, 97.0)    # floor(0.025 * 100), floor(0.975 * 100)
    assert vd.percentile_interval(xs, 0.80) == (10.0, 90.0)
    assert vd.percentile_interval(list(range(11)), 0.5) == (2, 7)   # floor(0.25 * 10), floor(0.75 * 10)


def test_percentile_interval_drops_nan_and_handles_empty():
    nan = float("nan")
    assert vd.percentile_interval([nan, 1.0, nan, 3.0, 2.0], 0.0) == (2.0, 2.0)
    lo, hi = vd.percentile_interval([nan, nan])
    assert lo != lo and hi != hi
