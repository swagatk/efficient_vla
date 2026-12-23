"""noise_reachability/analyze_noise_persistence.py: README "Diagnostic: does a fixed noise move the hand the same way at
every observation?". Known answers by hand (P, cosine, Holm, the action shift), the edges of P (1 when every noise
moves the hand the same way everywhere, about 1/O when unrelated), the permutation null, refusals, the committed run."""
import json
import random
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "noise_reachability"))
import analyze_noise_persistence as m  # noqa: E402
import analyze_noise_sensitivity_pi0 as ns0  # noqa: E402


def test_p_and_cosine_by_hand():
    d = [[[1, 0, 0], [-1, 0, 0]], [[0, 1, 0], [0, -1, 0]]]
    # j0: mean (0.5, 0.5, 0), |.|^2 0.5; j1 the same: 1.0; total: mean over o of (1 + 1) = 2 -> P = 0.5
    assert m.persistent_share(d) == pytest.approx(0.5)
    assert m.mean_cosine(d) == pytest.approx(0.0)
    d2 = [[[1, 0, 0], [-1, 0, 0]], [[2, 0, 0], [-2, 0, 0]]]       # same direction, different size: P < 1, cosine 1
    assert m.persistent_share(d2) == pytest.approx((1.5 ** 2 * 2) / ((2 + 8) / 2))
    assert m.mean_cosine(d2) == pytest.approx(1.0)
    assert m.persistent_share(d, perms=[[0, 1], [1, 0]]) == pytest.approx(0.5)   # swapping j at o=1: same by symmetry


def test_p_is_one_when_every_noise_moves_the_hand_the_same_way():
    rng = random.Random(1)
    v = [[rng.gauss(0, 1) for _ in range(3)] for _ in range(8)]
    mean = [sum(x[i] for x in v) / 8 for i in range(3)]
    v = [[x[i] - mean[i] for i in range(3)] for x in v]
    d = [v for _ in range(12)]
    assert m.persistent_share(d) == pytest.approx(1.0)
    res = m.permutation_test(d, n_perm=200, seed=0)
    assert res["P"] == pytest.approx(1.0) and res["p"] == pytest.approx(1 / 201)
    assert res["null_mean"] < 0.3 and m.mean_cosine(d) == pytest.approx(1.0)


def test_p_is_about_one_over_o_when_unrelated():
    rng = random.Random(2)
    d = []
    for _ in range(30):
        v = [[rng.gauss(0, 1) for _ in range(3)] for _ in range(32)]
        mean = [sum(x[i] for x in v) / 32 for i in range(3)]
        d.append([[x[i] - mean[i] for i in range(3)] for x in v])
    res = m.permutation_test(d, n_perm=300, seed=0)
    assert abs(res["null_mean"] - 1 / 30) < 0.01 and abs(res["P"] - 1 / 30) < 0.02 and res["p"] > 0.01
    assert m.permutation_test(d, n_perm=300, seed=0) == res                     # seeded: the same twice


def test_zero_spread_is_refused():
    with pytest.raises(ValueError, match="no spread"):
        m.persistent_share([[[0, 0, 0], [0, 0, 0]]])


def test_holm_by_hand():
    assert m.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    assert m.holm({"a": 0.6, "b": 0.5}) == pytest.approx({"b": 1.0, "a": 1.0})
    assert m.holm({"a": 0.02}) == {"a": 0.02}


def _line(hand_last, actions):
    return {"hand": [[0, 0, 0]] * 9 + [hand_last], "actions": actions}


def test_deviations_are_in_mm_from_the_noise_mean():
    obs = {(0, 0): [_line([0.001, 0.0, 0.5], []), _line([0.003, 0.002, 0.5], [])]}
    d = m.deviations(obs)
    assert d == [[pytest.approx([-1.0, -1.0, 0.0]), pytest.approx([1.0, 1.0, 0.0])]]


def test_action_shift_by_hand():
    a = lambda x: [[x, 0, 0, 0, 0, 0, 1]] * 2                          # noqa: E731  (2 executed steps)
    obs = {(0, 0): [_line([0, 0, 0], a(0.1)), _line([0, 0, 0], a(0.3))],     # centre 0.2: -0.1, +0.1
           (1, 0): [_line([0, 0, 0], a(0.2)), _line([0, 0, 0], a(0.2))]}     # centre 0.2: 0, 0
    # per noise, mean over observations: -0.05, +0.05 -> std (ddof 1) sqrt(2 x 0.05^2 / 1) on x, 0 elsewhere
    assert m.action_shift(obs) == pytest.approx([0.05 * 2 ** 0.5, 0, 0, 0, 0, 0])


def _obs(consistent: bool, seed: int, n_obs=12, n_j=8):
    rng = random.Random(seed)
    fixed = [[rng.gauss(0, 1e-3) for _ in range(3)] for _ in range(n_j)]
    out = {}
    for o in range(n_obs):
        vs = fixed if consistent else [[rng.gauss(0, 1e-3) for _ in range(3)] for _ in range(n_j)]
        out[(o, 0)] = [_line([0.4 + v[0], 0.1 + v[1], 0.9 + v[2]], [[0.0] * 6 + [1.0]] * 10) for v in vs]
    return out


def test_analyse_readings_follow_holm():
    r = m.analyse({"smolvla": _obs(True, 3), "pi05": _obs(False, 4)}, n_perm=200, seed=0)
    s, p = r["per_policy"]["smolvla"], r["per_policy"]["pi05"]
    assert s["P"] == pytest.approx(1.0) and s["p"] == pytest.approx(1 / 201) and s["p_holm"] == pytest.approx(2 / 201)
    assert s["reading"] == "a persistent component is shown" and p["reading"] == "not shown"
    assert p["p_holm"] == pytest.approx(max(2 / 201, p["p"]))              # Holm's second step: 1 x p, never below the first
    assert s["action_shift"] == pytest.approx([0.0] * 6) and "action_shift" not in p


def test_a_changed_committed_file_is_refused(tmp_path):
    for name in ("xvla", "pi05", "smolvla"):
        (tmp_path / name).mkdir()
        shutil.copy(ns0.RUN1 / name / "actions.jsonl", tmp_path / name / "actions.jsonl")
    with open(tmp_path / "pi05" / "actions.jsonl", "a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="not the committed file"):
        m.load(run1_root=tmp_path)


@pytest.mark.slow
def test_the_committed_run_end_to_end(tmp_path):
    data = m.load()
    assert set(data) == {"xvla", "pi05", "smolvla"} and all(len(v) == 30 for v in data.values())
    r = m.analyse(data, n_perm=50, seed=0)
    for name, v in r["per_policy"].items():
        assert 0 < v["P"] <= 1 and 1 / 51 <= v["p"] <= 1 and v["observations"] == 30
        assert v["reading"] in ("a persistent component is shown", "not shown")
    assert len(r["per_policy"]["smolvla"]["action_shift"]) == 6 and "action_shift" not in r["per_policy"]["pi05"]
    text = m.format_report(r)
    assert text.count("persistent share P") == 3 and "step 19's ACTION_STD: 0.0403 0.0190 0.0467" in text


def test_pi0_folder_goes_through_its_own_checks(tmp_path):
    d = tmp_path / "run" / "pi0"
    d.mkdir(parents=True)
    shutil.copy(ns0.RUN1 / "pi05" / "actions.jsonl", d / "actions.jsonl")
    r = json.loads((ns0.RUN1 / "pi05" / "provenance.jsonl").read_text().splitlines()[0])
    (d / "provenance.jsonl").write_text(json.dumps(r) + "\n")              # pi0.5's snapshot: refused as pi0's
    with pytest.raises(ValueError, match="policy"):
        m.load(tmp_path / "run", pi0_sha=None)
    r["settings"]["policy_path"] = "/root/.cache/huggingface/hub/" + ns0.PI0["pi0"][0]
    (d / "provenance.jsonl").write_text(json.dumps(r) + "\n")
    data = m.load(tmp_path / "run", pi0_sha=None)
    assert set(data) == {"xvla", "pi05", "smolvla", "pi0"} and data["pi0"] == data["pi05"]


# ---- added after the mutation check -------------------------------------------------------------------------------

def test_null_mean_is_the_mean_of_the_permuted_shares():
    d = [m.deviations(_obs(False, 5, n_obs=6, n_j=5))[o] for o in range(6)]
    res = m.permutation_test(d, n_perm=40, seed=7)
    rng = random.Random(7)
    vals = []
    for _ in range(40):
        perms = []
        for _o in d:
            q = list(range(5))
            rng.shuffle(q)
            perms.append(q)
        vals.append(m.persistent_share(d, perms))
    assert res["null_mean"] == pytest.approx(sum(vals) / 40, rel=1e-12)
    assert res["p"] == pytest.approx((1 + sum(v >= res["P"] for v in vals)) / 41)


def test_ties_count_against_the_observed_share():
    d = m.deviations(_obs(False, 6, n_obs=1, n_j=6))                     # one observation: every permutation ties
    res = m.permutation_test(d, n_perm=30, seed=0)
    assert res["P"] == pytest.approx(1.0) and res["p"] == 1.0


def test_holm_caps_at_one():
    assert m.holm({"a": 0.7, "b": 0.8}) == pytest.approx({"a": 1.0, "b": 1.0})


def test_reading_exactly_at_alpha_is_not_shown():
    r = m.analyse({"smolvla": _obs(True, 8)}, n_perm=19, seed=0)           # p = 1/20 = 0.05 exactly
    v = r["per_policy"]["smolvla"]
    assert v["p_holm"] == pytest.approx(0.05) and v["reading"] == "not shown"
    r = m.analyse({"smolvla": _obs(True, 8)}, n_perm=20, seed=0)           # 1/21 < 0.05
    assert r["per_policy"]["smolvla"]["reading"] == "a persistent component is shown"


def test_main_writes_the_report_and_json(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "load", lambda pi0=None: {"smolvla": _obs(True, 9), "pi05": _obs(False, 10)})
    orig = m.analyse
    monkeypatch.setattr(m, "analyse", lambda data: orig(data, n_perm=100, seed=0))   # Holm: 2/101 < 0.05
    out = tmp_path / "rep.txt"
    assert m.main(["--out", str(out)]) == 0
    text = out.read_text()
    assert text.startswith("Persistent part of a fixed noise's effect") and text.endswith("\n") and "SmolVLA: 12" in text
    j = json.loads(Path(str(out) + ".json").read_text())
    assert j["per_policy"]["smolvla"]["reading"] == "a persistent component is shown" and j["alpha"] == 0.05


# ---- added after the second review (normalisation, family, descriptive edges) -----------------------------------------

def test_normalise_by_hand():
    d = [[[3, 0, 0], [-3, 0, 0]], [[0, 0, 0], [0, 0, 0]], [[0, 1, 0], [0, -1, 0]]]
    e, dropped = m.normalise(d)
    assert dropped == 1 and e == [[[1, 0, 0], [-1, 0, 0]], [[0, 1, 0], [0, -1, 0]]]


def test_one_large_observation_does_not_dominate_the_primary_share():
    v = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]]
    w = [[0, 1, 0], [0, -1, 0], [1, 0, 0], [-1, 0, 0]]                  # unrelated to v at the other observations
    d = [[[100 * x for x in a] for a in v]] + [w] * 5
    # spread-weighted: per noise |(100 v_j + 5 w_j)/6|^2 = 10025/36, over 4 noises / mean spread (40000 + 20)/6
    assert m.persistent_share(d) == pytest.approx((4 * 10025 / 36) / (40020 / 6))   # 0.167: the five aligned barely count
    e, _ = m.normalise(d)
    assert m.persistent_share(e) == pytest.approx(26 / 36)              # each noise |(v_j + 5 w_j)/6|^2 = 26/36, spread 1


def test_pi0_is_tested_alone_outside_run_1s_family():
    r = m.analyse({"smolvla": _obs(True, 3), "pi05": _obs(True, 4), "pi0": _obs(True, 5)}, n_perm=40, seed=0)
    assert r["family"] == ["pi05", "smolvla"]
    assert r["per_policy"]["pi0"]["p_holm"] == r["per_policy"]["pi0"]["p"] == pytest.approx(1 / 41)
    assert r["per_policy"]["smolvla"]["p_holm"] == pytest.approx(2 / 41)
    text = m.format_report(r)
    assert "pi0: 12 observations; persistent share P 1.000" in text and "tested alone" in text and "Holm over 2" in text


def test_mean_cosine_unequal_by_hand_and_none_without_vectors():
    d = [[[1, 0, 0], [1, 0, 0]], [[1, 0, 0], [0, 1, 0]]]                # noise 0: cos 1; noise 1: cos 0 -> 0.5
    assert m.mean_cosine(d) == pytest.approx(0.5)
    d = [[[1, 0, 0], [0, 1, 0], [1, 1, 0]], [[1, 0, 0], [0, 1, 0], [1, 0, 0]]]
    assert m.mean_cosine(d) == pytest.approx((1 + 1 + 2 ** -0.5) / 3)
    assert m.mean_cosine([[[0, 0, 0]], [[0, 0, 0]]]) is None


def test_a_zero_spread_observation_is_left_out_and_reported():
    obs = _obs(True, 11)
    first = next(iter(obs))
    obs[first] = [_line([0.4, 0.1, 0.9], r["actions"]) for r in obs[first]]
    r = m.analyse({"smolvla": obs}, n_perm=20, seed=0)
    v = r["per_policy"]["smolvla"]
    assert v["observations"] == 11 and v["left_out_no_spread"] == 1
    assert "11 observations (1 with no spread left out)" in m.format_report(r)


def test_action_shift_ddof_one_with_three_noises():
    a = lambda x: [[x, 0, 0, 0, 0, 0, 1]] * 10                         # noqa: E731
    obs = {(0, 0): [_line([0, 0, 0], a(x)) for x in (0.0, 0.3, 0.6)]}  # centred -0.3, 0, 0.3 -> std sqrt(0.18 / 2)
    assert m.action_shift(obs) == pytest.approx([0.3, 0, 0, 0, 0, 0])


def test_report_lines_name_each_policys_adjustment_and_a_missing_cosine():
    r = m.analyse({"smolvla": _obs(True, 3), "pi0": _obs(True, 5)}, n_perm=40, seed=0)
    lines = m.format_report(r).splitlines()
    assert "tested alone" in lines[3] and lines[3].startswith("pi0:") and "Holm over 1" in lines[1]
    r["per_policy"]["pi0"]["mean_cosine"] = None
    assert m.format_report(r).splitlines()[3].endswith("mean cosine across observations n/a")


def test_pi0s_committed_file_is_sha_checked(tmp_path):
    assert m.load(m.PI0_RUN)["pi0"]                                     # the committed run passes its own checks
    d = tmp_path / "run" / "pi0"
    d.mkdir(parents=True)
    shutil.copy(m.PI0_RUN / "pi0" / "actions.jsonl", d / "actions.jsonl")
    shutil.copy(m.PI0_RUN / "pi0" / "provenance.jsonl", d / "provenance.jsonl")
    with open(d / "actions.jsonl", "a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="not the committed file"):
        m.load(tmp_path / "run")
