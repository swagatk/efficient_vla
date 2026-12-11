"""check_perturbed_scene.py's pure parts: object indices from the varying dimensions, shifts and their excess over the
benchmark's, the reset plan (benchmark first) and the scale/seed parsing the analysis expects."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "noise_reachability"))
import check_perturbed_scene as c  # noqa: E402


def test_object_xyz_from_task0_layout():
    idx = list(range(1, 8)) + [10, 11, 17, 18, 59, 60]
    assert c.object_xyz(idx) == [(10, 11, 12), (17, 18, 19), (59, 60, 61)]


@pytest.mark.parametrize("idx", [[1, 2, 10], [10, 12], [10, 11, 13, 15], [10, 11, 17]])
def test_object_xyz_refuses_other_layouts(idx):
    with pytest.raises(ValueError):
        c.object_xyz(idx)


def test_shift_is_rest_minus_start():
    start, rest = np.arange(20.0), np.arange(20.0) + 0.5
    assert c.shifts(start, rest, [(10, 11, 12)]) == [[0.5, 0.5, 0.5]]
    with pytest.raises(ValueError):
        c.excess([[0, 0, 0], [0, 0, 0]], [[0, 0, 0]])


def test_shifts_and_excess():
    start = np.zeros(20)
    rest = np.zeros(20)
    rest[10:13] = [0.0, 0.0, 0.03]          # object A rises 3 cm, as in the benchmark
    rest[17:20] = [0.004, 0.0, 0.0]
    xyz = [(10, 11, 12), (17, 18, 19)]
    s = c.shifts(start, rest, xyz)
    assert s == [[0.0, 0.0, 0.03], [0.004, 0.0, 0.0]]
    assert c.excess(s, [[0.0, 0.0, 0.03], [0.0, 0.0, 0.0]]) == pytest.approx(0.004)
    assert c.excess(s, s) == 0.0
    assert c.excess([[0.12, -0.11, 0.0]], [[0.0, 0.0, 0.0]]) > c.MAX_EXCESS


def test_plan_puts_the_benchmark_first_and_skips_done():
    seeds = {0.3: [300, 301], 1.0: [1000]}
    assert c.plan([0.3, 1.0], seeds, {}) == [(0.0, 0), (0.3, 300), (0.3, 301), (1.0, 1000)]
    assert c.plan([0.3, 1.0], seeds, {(0.0, 0): 1, (0.3, 300): 1}) == [(0.3, 301), (1.0, 1000)]


def test_parse_scale_seeds():
    fs, per = c.parse_scale_seeds("0.1,0.3,1", "0.1:100-111;0.3:300-311;1:1000-1011")
    assert fs == [0.1, 0.3, 1.0] and per[1.0] == list(range(1000, 1012)) and per[0.1][0] == 100
    assert c.parse_scale_seeds("0.3", "0-1") == ([0.3], {0.3: [0, 1]})
    for scales, seeds in (("0,0.3", "1"), ("0.3,0.3", "1"), ("0.3,1", "0.3:1")):
        with pytest.raises(ValueError):
            c.parse_scale_seeds(scales, seeds)


def test_the_analysis_reads_the_checker_s_threshold_and_pools():
    import analyze_stage2_s3 as a

    assert a.MAX_EXCESS == c.MAX_EXCESS
    spec = ";".join(f"{a.scale_label(f)}:{a.ids_spec(a.SEED_POOL[f])}" for f in a.SCALES)
    fs, per = c.parse_scale_seeds(",".join(a.scale_label(f) for f in a.SCALES), spec)
    assert fs == list(a.SCALES) and all(per[f] == a.SEED_POOL[f] for f in a.SCALES)



def test_applied_tells_whether_the_perturbation_arrived():
    """Review 2026-12-11: a perturbation that never reached the simulator would pass the scene check at small scales."""
    xyz = [(10, 11, 12), (20, 21, 22)]
    bench = np.zeros(30)
    bench[[10, 11, 20, 21]] = [0.3, -0.2, 0.1, 0.25]                      # objects away from the origin
    start = bench.copy()
    start[[10, 11, 20, 21]] += [0.004, -0.003, 0.002, 0.005]
    drift = np.zeros(30)
    drift[[10, 11, 12, 21, 22]] = [0.008, -0.002, -0.05, 0.003, -0.04]   # settling moves objects, the same in both
    after0 = c.object_xy(bench + drift, xyz)
    assert c.object_xy(start, xyz) == pytest.approx([0.304, -0.203, 0.102, 0.255])
    r = c.applied(c.object_xy(start + drift, xyz), after0, c.object_xy(start, xyz), c.object_xy(bench, xyz))
    assert r["arrived"] and r["error"] == pytest.approx(0) and r["injected"] == pytest.approx(np.sqrt(54e-6))
    r = c.applied(after0, after0, c.object_xy(start, xyz), c.object_xy(bench, xyz))      # started from the benchmark
    assert not r["arrived"] and r["moved"] == 0 and r["error"] == pytest.approx(r["injected"])
    half = c.object_xy(bench + drift + (start - bench) / 2, xyz)                         # exactly half: arrived
    assert c.applied(half, after0, c.object_xy(start, xyz), c.object_xy(bench, xyz))["arrived"]
    less = c.object_xy(bench + drift + 0.49 * (start - bench), xyz)
    assert not c.applied(less, after0, c.object_xy(start, xyz), c.object_xy(bench, xyz))["arrived"]
    pushed = start + drift
    pushed[20] += 0.2                                       # smoke 0/33 f 1.0 seed 1004: pushed out of an overlap
    r = c.applied(c.object_xy(pushed, xyz), after0, c.object_xy(start, xyz), c.object_xy(bench, xyz))
    assert r["arrived"] and r["error"] == pytest.approx(0.2) and r["moved"] > 0.2
    assert not c.applied(after0, after0, after0, after0)["arrived"]                       # nothing injected


def test_constants_agree_with_the_analysis():
    import analyze_stage2_s3 as a

    assert (c.MAX_EXCESS, c.NOT_MOVED) == (a.MAX_EXCESS, a.NOT_MOVED)
