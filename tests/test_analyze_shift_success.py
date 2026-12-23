"""analyze_shift_success.py and measure_noise_sensitivity.py's --family (README "Diagnostic: does a noise's push on the
hand predict its success?"): statistics by hand and against scipy, planted and absent links, refusals, the report."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import linregress, mannwhitneyu

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_noise_persistence as pers  # noqa: E402
import analyze_noise_sensitivity as ns  # noqa: E402
import analyze_shift_success as a  # noqa: E402
import measure_noise_sensitivity as msr  # noqa: E402

OSC = {"input_min": [-1.0] * 6, "input_max": [1.0] * 6, "output_min": [-0.05] * 3 + [-0.5] * 3,
       "output_max": [0.05] * 3 + [0.5] * 3}


# ---- protocol constants -------------------------------------------------------------------------------------------

def test_state_sets_are_the_protocols():
    r = json.loads((REPO / "week6/smolvla_census/run1/smolvla_census_report.txt.json").read_text())
    assert {t: tuple(sorted(s for q, s in r["eligible"] if q == t)) for t in a.TASKS} == a.RESISTANT
    assert sum(map(len, a.RESISTANT.values())) == 17
    for t in a.TASKS:
        o = a.other_states(t)
        assert not set(a.MEASURED) & set(a.RESISTANT[t]) and len(o) == 25 - len(a.RESISTANT[t])
        assert sorted([*o, *a.MEASURED, *a.RESISTANT[t]]) == list(range(30))


def test_the_committed_map_loads_and_matches_the_runs_files():
    y = a.load_outcomes()
    assert {t: v.shape for t, v in y.items()} == dict.fromkeys(a.TASKS, (30, 50))
    assert sum(v.sum() for v in y.values()) == 2049                                      # README, step 16's result
    assert sum(y[t][list(a.RESISTANT[t])].sum() for t in a.TASKS) == 51                  # the protocol's count
    f = next((REPO / "week6/noise_reachability_step16_kaggle/run/task_6").rglob("per_episode_repeat_state8.csv"))
    import csv
    for r in csv.DictReader(open(f)):
        assert y[6][8, int(r["seed"]) - 1000 - 10000] == int(r["success"])


def small_map(tmp_path, rows):
    p = tmp_path / "map.csv"
    p.write_text("task_id,init_state,noise_id,success,steps\n" + "\n".join(rows) + "\n")
    return p


@pytest.mark.parametrize("rows, match", [
    (["0,0,10000,1,5"], "incomplete"), (["0,0,10000,1,5"] * 2, "twice"), (["1,0,10000,1,5"], "unexpected"),
    (["0,30,10000,1,5"], "unexpected"), (["0,0,10050,1,5"], "unexpected"), (["0,0,10000,2,5"], "unexpected"),
    (["0,-1,10000,1,5"], "unexpected"), (["0,0,10000,0,5"] * 2, "twice")])
def test_a_bad_map_is_refused(tmp_path, rows, match):
    with pytest.raises(ValueError, match=match):
        a.load_outcomes(small_map(tmp_path, rows), sha=None)
    with pytest.raises(ValueError, match="not the committed map"):
        a.load_outcomes(small_map(tmp_path, rows))


# ---- statistics ---------------------------------------------------------------------------------------------------

def test_r2_and_leave_one_out_against_direct_fits():
    rng = np.random.default_rng(1)
    m, y = rng.normal(size=(12, 3)), rng.random(12)
    x = np.column_stack([np.ones(12), m])
    fit = x @ np.linalg.lstsq(x, y, rcond=None)[0]
    assert a.t1_stat(a.hat(m), y) == pytest.approx(1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    loo = a.loo_scores(a.hat(m), y)
    for k in range(12):
        keep = np.arange(12) != k
        assert loo[k] == pytest.approx(x[k] @ np.linalg.lstsq(x[keep], y[keep], rcond=None)[0])
    assert a.loo_r2(a.hat(m), y) == pytest.approx(1 - ((y - loo) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    assert a.t1_stat(a.hat(m), np.ones(12)) == 0 and a.loo_r2(a.hat(m), np.ones(12)) is None
    one = rng.normal(size=(12, 1))
    assert a.t1_stat(a.hat(one), y) == pytest.approx(linregress(one[:, 0], y).rvalue ** 2)
    both = a.t1_stat(a.hat(m), np.stack([y, y[::-1]]))                                   # batched as single
    assert both[0] == pytest.approx(a.t1_stat(a.hat(m), y)) and both[1] == pytest.approx(a.t1_stat(a.hat(m), y[::-1]))


def test_aurocs_by_hand_and_against_mann_whitney():
    y = np.array([[1, 0, 0, 1], [0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 1, 0]], float)
    got = a.aurocs(np.array([0.9, 0.1, 0.5, 0.5]), y)
    # state 0: pairs 0.9 beats both, 0.5 beats 0.1 and ties 0.5 -> 3.5/4; state 3: 0.5 beats 0.1, ties one, loses one -> 1.5/3
    assert got[0] == pytest.approx(0.375) and np.isnan(got[1]) and np.isnan(got[2]) and got[3] == pytest.approx(0.0)
    rng = np.random.default_rng(2)
    s, z = rng.random(20), (rng.random((3, 20)) < 0.4).astype(float)
    for row, v in zip(z, a.aurocs(s, z)):
        u = mannwhitneyu(s[row == 1], s[row == 0]).statistic / (row.sum() * (1 - row).sum())
        assert v == pytest.approx(u - 0.5)
    assert a.aurocs(np.stack([s, -s]), np.stack([z, z]))[1] == pytest.approx(-a.aurocs(s, z))


def planted(rng, link, n=50):
    tasks = []
    for _ in range(4):
        m = rng.normal(size=(n, 3))
        b = 2.0 * (m[:, 0] if link else rng.normal(size=n))
        def draw(k, base):
            return (rng.random((k, n)) < 1 / (1 + np.exp(-(base + b)))).astype(float)
        tasks.append((m, draw(20, 0.0), draw(4, -2.0)))
    return tasks


def test_a_planted_link_is_found_and_an_absent_one_is_not():
    r = a.permutation_ps(planted(np.random.default_rng(3), True), 199, np.random.default_rng(0))
    assert r["T1"]["p"] == r["T2"]["p"] == 1 / 200 and r["T1"]["stat"] > 0.6 and r["T2"]["stat"] > 0.2
    assert abs(r["T1"]["null_mean"] - 3 / 49) < 0.02 and -0.1 < r["T2"]["null_mean"] < 0.02   # leaving a noise out biases its prediction against it


@pytest.mark.parametrize("shared", [False, True])
def test_level_when_quality_is_not_linked_to_the_push(shared):
    """Noises differ in quality, not through the push; also when pushes and quality are the same on every task (one
    permutation per task rejects far too often there)."""
    ps = []
    for s in range(150):
        tasks = planted(np.random.default_rng(s), False)
        if shared:
            tasks = [tasks[0]] * 4
        ps.append(a.permutation_ps(tasks, 99, np.random.default_rng(s)))
    for k in ("T1", "T2"):
        assert np.mean([r[k]["p"] <= 0.1 for r in ps]) <= 0.18            # 0.1 + 3.3 standard errors


def test_tasks_with_different_noises_are_refused():
    tasks = planted(np.random.default_rng(3), True)
    tasks[2] = planted(np.random.default_rng(3), True, n=49)[2]
    with pytest.raises(ValueError, match="same noises"):
        a.permutation_ps(tasks, 9, np.random.default_rng(0))


def test_the_observed_order_is_row_zero_and_statistics_are_the_stated_means():
    tasks = planted(np.random.default_rng(4), True)
    tasks[1][2][:] = 0                                      # a task without an informative resistant state
    r = a.permutation_ps(tasks, 20, np.random.default_rng(0))
    assert r["T1"]["stat"] == pytest.approx(np.mean([a.t1_stat(a.hat(m), o.mean(0)) for m, o, _ in tasks]))
    v = np.concatenate([a.aurocs(a.loo_scores(a.hat(m), o.mean(0)), res) for m, o, res in tasks])
    assert r["T2"]["stat"] == pytest.approx(np.nanmean(v)) and r["T2"]["states"] == (~np.isnan(v)).sum()
    for t in tasks:
        t[2][:] = 1
    with pytest.raises(ValueError, match="no resistant state"):
        a.permutation_ps(tasks, 20, np.random.default_rng(0))


def test_ties_count_against_the_observed_statistic():
    m = np.random.default_rng(5).normal(size=(6, 3))
    r = a.permutation_ps([(m, np.ones((2, 6)), np.array([[1.0, 0, 0, 0, 0, 0]]))], 30, np.random.default_rng(0))
    assert r["T1"]["p"] == 1.0 and r["T2"]["stat"] == pytest.approx(0) and r["T2"]["p"] == 1.0


def test_spearman_brown():
    x = np.array([1.0, 2, 3, 4])
    assert a.spearman_brown(x, x) == pytest.approx(1) and a.spearman_brown(x, np.ones(4)) is None
    assert a.spearman_brown(np.ones(4), x) is None and a.spearman_brown(x, -x) in (None, pytest.approx(None))
    y = np.array([1.0, 3, 2, 4])
    c = np.corrcoef(x, y)[0, 1]
    assert a.spearman_brown(x, y) == pytest.approx(2 * c / (1 + c))


def test_a_state_with_one_failure_is_informative():
    v = a.aurocs(np.array([0.1, 0.2, 0.3]), np.array([[0.0, 1, 1], [1, 0, 0]]))
    assert v[0] == pytest.approx(0.5) and v[1] == pytest.approx(-0.5)


# ---- a fake run ---------------------------------------------------------------------------------------------------

DIRS = np.random.default_rng(6).normal(size=(50, 3))       # each noise's push, the same at every observation


def prov(t, s):
    snapshot, mode, rename = ns.POLICIES["smolvla"]
    return {"git_commit": "c" * 40, "git_dirty": False, "git_dirty_noise_reachability": False, "gpus": ["Tesla T4"] * 2,
            "packages": {"lerobot": {"version": "0.6.2", "commit": "b6ec0060779550c0a157ae34feb89e0cf86012a8"}},
            "control_mode": mode,
            "settings": {"policy_path": f"/x/{snapshot}", "rename_map": rename, "n_action_steps": 10, "tasks": str(t),
                         "init_state": s, "seed_base": 71000, "capture_steps": "0,50,150", "noise_ids": "10000-10049",
                         "family": "repeat"}}


def write_run(root, ended=(), noise=0.2, persistent=True):
    rng = np.random.default_rng(7)
    for t in a.TASKS:
        for s in a.MEASURED:
            d = a.push_dir(root, t, s)
            d.mkdir(parents=True)
            (d / "provenance.jsonl").write_text(json.dumps(prov(t, s)) + "\n")
            lines = []
            for step in a.CAPTURE_STEPS:
                if (t, s, step) in ended:
                    with open(d / "ended.jsonl", "a") as f:
                        f.write(json.dumps({"task_id": t, "step": step}) + "\n")
                    continue
                move = (DIRS if persistent else rng.normal(size=(50, 3))) + noise * rng.normal(size=(50, 3))
                for k in range(50):
                    end = 0.001 * move[k]
                    line = {"task_id": t, "init_state": s, "step": step, "noise_id": 10000 + k, "family": "repeat",
                            "control_mode": "relative", "scaling": OSC, "obs_hash": f"{t}{s}{step}",
                            "actions": [[*map(float, move[k] / 100), 0, 0, 0, 1.0]] * 10,
                            "hand": [[float(v) * (i + 1) / 10 for v in end] for i in range(10)]}
                    if k == 0:
                        line["restore_repeats"] = True
                    lines.append(json.dumps(line))
            (d / "actions.jsonl").write_text("\n".join(lines) + "\n")
    return root


def outcomes(link=True):
    rng = np.random.default_rng(8)
    b = 2.0 * (DIRS[:, 1] if link else rng.normal(size=50))
    out = {}
    for t in a.TASKS:
        base = np.where(np.isin(np.arange(30), a.RESISTANT[t]), -2.0, 0.0)[:, None]
        out[t] = (rng.random((30, 50)) < 1 / (1 + np.exp(-(base + b)))).astype(float)
    return out


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    return write_run(tmp_path_factory.mktemp("good"), ended=((0, 3, 150), (6, 28, 50), (6, 28, 150)))


def edit(root, tmp_path, t, s, name, change):
    """A copy of the run with one file's parsed lines changed."""
    import shutil
    new = tmp_path / "run"
    shutil.copytree(root, new)
    f = a.push_dir(new, t, s) / name
    rows = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    rows = change(rows) or rows
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return new


def test_a_linked_run_passes_end_to_end(good):
    r = a.analyse(good, outcomes(), n_perm=199)
    assert r["provenance"] == {"records": 20, "commit": "c" * 40}
    assert {t: v["observations"] for t, v in r["gate"]["per_task"].items()} == {0: 14, 4: 15, 6: 13, 7: 15}
    assert r["tests"]["T1"]["passes"] and r["tests"]["T2"]["passes"] and r["tests"]["T1"]["p_holm"] == 2 / 200
    assert r["reading"].startswith("a noise's push predicts its success, also")
    d = r["describe"][4]
    assert d["direction_xyz"][1] > 0.9 and d["reliability_push"] > 0.9 and 0 < d["reliability_success"] <= 1
    assert d["R2"] > d["R2_leave_one_out"] > 0.5 and d["R2_leave_one_out_commanded"] is not None
    assert set(d["resistant_auroc"]) == {"4/11", "4/18", "4/26"}
    text = a.format_report(r)
    assert "gate, task 0: 14 observations" in text and text.splitlines()[-1].startswith("READING: a noise's push")
    json.dumps(r)


def test_push_is_the_mean_normalised_displacement(good):
    o = a.load_task(good, 4)
    m = a.push(o)
    e = np.array(pers.normalise(pers.deviations(o))[0])
    assert m.shape == (50, 3) and np.allclose(m, e.mean(0)) and np.allclose(m.mean(0), 0)
    want = DIRS - DIRS.mean(0)
    assert np.corrcoef(m.ravel(), want.ravel())[0, 1] > 0.99
    mm = a.describe(o, outcomes()[4], 4)["push_rms_mm"]
    assert mm == pytest.approx(np.sqrt((want ** 2).sum(1).mean()), rel=0.05)              # DIRS are in mm
    c = a.commanded_shift(o)
    assert c.shape == (50, 7) and np.allclose(c[:, 3:], 0) and np.corrcoef(c[:, 0], want[:, 0])[0, 1] > 0.99


def test_no_link_and_no_push(good, tmp_path):
    r = a.analyse(good, outcomes(link=False), n_perm=199)
    assert not r["tests"]["T1"]["passes"] and r["reading"] == "not shown that the push predicts success"
    r = a.analyse(write_run(tmp_path / "np", persistent=False), outcomes(), n_perm=99)
    assert "tests" not in r and r["reading"].startswith("not read") and "FAILS" in a.format_report(r)


def test_the_gate_needs_ten_observations_and_every_task(good):
    obs = {t: a.load_task(good, t) for t in a.TASKS}
    few = dict(obs)
    few[4] = dict(list(obs[4].items())[:10])
    assert a.gate(few, 99)["passes"]
    few[4] = dict(list(obs[4].items())[:9])
    g = a.gate(few, 99)
    assert not g["passes"] and [t for t, v in g["per_task"].items() if not v["passes"]] == [4]
    flat = copy.deepcopy(obs[7])
    for lines in flat.values():
        for r in lines:
            r["hand"] = [[0.0] * 3] * 10
    g = a.gate({**obs, 7: flat}, 99)
    assert not g["passes"] and g["per_task"][7]["left_out_no_spread"] == 15 and g["per_task"][7]["p"] == 1.0


def test_thresholds_are_strict_at_alpha(good, monkeypatch):
    """Holm p exactly 0.05 fails, just under passes: the gate (4 tasks) and the tests (2)."""
    obs = {t: a.load_task(good, t) for t in a.TASKS}
    for p, want in ((0.05 / 4, False), (0.0499 / 4, True)):
        monkeypatch.setattr(pers, "permutation_test", lambda e, n, s, p=p: {"P": 0.5, "p": p})
        assert a.gate(obs)["passes"] is want
    monkeypatch.setattr(a, "gate", lambda o, n: {"passes": True, "per_task": {}})
    for p, want in ((0.025, False), (0.0249, True)):
        monkeypatch.setattr(a, "permutation_ps", lambda *x, p=p: {k: {"stat": 0.1, "p": p, "null_mean": 0, "states": 3}
                                                                 for k in ("T1", "T2")})
        r = a.analyse(good, outcomes(), 9)
        assert r["tests"]["T1"]["passes"] is want and r["tests"]["T2"]["passes"] is want


def test_a_map_with_one_episode_missing_is_refused(tmp_path):
    lines = a.MAP.read_text().splitlines()
    p = tmp_path / "map.csv"
    p.write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(ValueError, match="incomplete"):
        a.load_outcomes(p, sha=None)


def test_descriptive_numbers_by_direct_computation(tmp_path):
    root = write_run(tmp_path / "noisy", noise=1.5)
    o, y = a.load_task(root, 4), outcomes()[4]
    d, m = a.describe(o, y, 4), a.push(o)
    e = np.array(pers.normalise(pers.deviations(o))[0])
    oth, res = a.other_states(4), list(a.RESISTANT[4])
    q = y[oth].mean(0)

    def sb(u, v):
        c = np.corrcoef(u.ravel(), v.ravel())[0, 1]
        return 2 * c / (1 + c)

    assert d["reliability_push"] == pytest.approx(sb(e[[0, 2, 4, 6, 8, 10, 12, 14]].mean(0), e[[1, 3, 5, 7, 9, 11, 13]].mean(0)))
    assert d["reliability_success"] == pytest.approx(sb(y[oth[0::2]].mean(0), y[oth[1::2]].mean(0)))
    keep = [s for s in range(30) if s not in (3, 9, 15, 21, 28)]
    assert d["R2_all_unmeasured_states"] == pytest.approx(a.t1_stat(a.hat(m), y[keep].mean(0)))
    from scipy.stats import spearmanr
    assert d["size_spearman"] == pytest.approx(spearmanr(np.sqrt((m ** 2).sum(1)), q)[0])
    pred = a.loo_scores(a.hat(m), q)
    for s in res:
        u = mannwhitneyu(pred[y[s] == 1], pred[y[s] == 0]).statistic / (y[s].sum() * (1 - y[s]).sum())
        assert d["resistant_auroc"][f"4/{s}"] == pytest.approx(u)
    flat = a.describe(o, np.zeros((30, 50)), 4)               # no success at all: undefined values are None, not a crash
    assert flat["direction_xyz"] is None or np.allclose(np.linalg.norm(flat["direction_xyz"]), 1)
    assert flat["size_spearman"] is None and flat["reliability_success"] is None
    assert set(flat["resistant_auroc"].values()) == {None}


def test_reading_rows():
    assert a.reading(True, True).startswith("a noise's push predicts its success, also")
    assert "not shown for the resistant" in a.reading(True, False)
    assert a.reading(False, True).startswith("T2 passes without T1")
    assert a.reading(False, False) == "not shown that the push predicts success"


@pytest.mark.parametrize("change, match", [
    (lambda r: r[1:], "49 of 50"),
    (lambda r: r + [r[3]], "twice"),
    (lambda r: r[50:], "missing"),
    (lambda r: r[0].update(restore_repeats=False), "did not repeat"),
    (lambda r: r[7].update(obs_hash="z"), "different kept states"),
    (lambda r: r[7].pop("family") and None, "unexpected line"),
    (lambda r: r[7].update(noise_id=9999), "unexpected line"),
    (lambda r: r[7].update(init_state=4), "unexpected line"),
    (lambda r: r[7].update(task_id=0), "unexpected line"),
    (lambda r: r[7].update(step=60), "unexpected line"),
    (lambda r: r[7].update(control_mode="absolute"), "unexpected line")])
def test_bad_measurements_are_refused(good, tmp_path, change, match):
    root = edit(good, tmp_path, 4, 9, "actions.jsonl", change)
    with pytest.raises(ValueError, match=match):
        a.load_task(root, 4)


def test_measured_and_ended_is_refused(good, tmp_path):
    root = edit(good, tmp_path, 4, 9, "ended.jsonl", lambda r: [{"task_id": 4, "step": 50}])
    with pytest.raises(ValueError, match="both measured"):
        a.load_task(root, 4)


def setting(**kw):
    return lambda r: r[0]["settings"].update(kw)


@pytest.mark.parametrize("change, match", [
    (setting(family="full"), "settings"), (setting(noise_ids="0-49"), "settings"), (setting(tasks="0"), "settings"),
    (setting(init_state=3), "settings"), (setting(seed_base=1000), "settings"), (setting(n_action_steps=1), "settings"),
    (setting(capture_steps="0,50"), "settings"), (setting(rename_map={}), "cameras"), (setting(policy_path="/x"), "policy"),
    (lambda r: r[0].update(control_mode="absolute"), "control mode"),
    (lambda r: r[0].update(gpus=["Tesla T4", "NVIDIA L4"]), "GPUs"), (lambda r: r[0].update(gpus=[]), "GPUs"),
    (lambda r: r[0].update(git_dirty=True), "dirty"),
    (lambda r: r[0].update(git_dirty_noise_reachability=True), "dirty"),
    (lambda r: r[0].update(git_dirty_sfbc=True), "dirty"),
    (lambda r: r[0].update(git_commit="d" * 40), "commits"), (lambda r: r[0].update(git_commit=None), "commits"),
    (lambda r: r[0].update(packages={"lerobot": {"commit": "0"}}), "lerobot"),
    (lambda r: r[0]["packages"].update(torch="x"), "packages changed"),
    (lambda r: r.clear(), "no provenance")])
def test_bad_provenance_is_refused(good, tmp_path, change, match):
    root = edit(good, tmp_path, 4, 9, "provenance.jsonl", change)
    with pytest.raises(ValueError, match=match):
        a.check_provenance(root)


def test_a_foreign_folder_is_refused(good, tmp_path):
    import shutil
    shutil.copytree(good, tmp_path / "run")
    shutil.copytree(a.push_dir(good, 4, 9), tmp_path / "run/push/task_4/state_10")
    with pytest.raises(ValueError, match="unexpected folders"):
        a.check_provenance(tmp_path / "run")


def test_main_writes_the_report_and_the_gate_reads_no_outcome(good, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(a, "gate", lambda obs, n_perm=None: {"passes": True, "per_task": {
        t: {"observations": 15, "P": 0.5, "p": 1e-4, "p_holm": 4e-4, "passes": True} for t in obs}})
    monkeypatch.setattr(a, "N_PERM", 50)
    monkeypatch.setattr(a.analyse, "__defaults__", (None, 50))
    out = tmp_path / "r.txt"
    assert a.main(["--root", str(good), "--out", str(out)]) == 0                        # the committed outcomes
    assert out.read_text().startswith("Does a noise's push") and "tests" in json.loads(Path(f"{out}.json").read_text())
    monkeypatch.setattr(a, "load_outcomes", lambda *x: pytest.fail("the gate read the outcomes"))
    assert a.main(["--root", str(good), "--gate"]) == 0
    monkeypatch.setattr(a, "gate", lambda obs: {"passes": False})
    assert a.main(["--root", str(good), "--gate"]) == 1


# ---- measure_noise_sensitivity.py --family ------------------------------------------------------------------------

def test_family_option_defaults_to_full():
    base = ["--policy_path", "p", "--output_dir", "o"]
    assert msr.parse_args(base).family == "full" and msr.parse_args([*base, "--family", "repeat"]).family == "repeat"
    with pytest.raises(SystemExit):
        msr.parse_args([*base, "--family", "sampled"])


def test_two_families_cannot_share_a_folder(tmp_path):
    p = tmp_path / "actions.jsonl"
    msr.check_one_family(p, "repeat")                                                     # nothing measured yet
    p.write_text('{"noise_id": 1}\n')                                                     # a line of the committed layout
    msr.check_one_family(p, "full")
    with pytest.raises(SystemExit, match="full"):
        msr.check_one_family(p, "repeat")
    p.write_text('{"noise_id": 1, "family": "repeat"}\n')
    msr.check_one_family(p, "repeat")
    with pytest.raises(SystemExit, match="repeat"):
        msr.check_one_family(p, "full")
