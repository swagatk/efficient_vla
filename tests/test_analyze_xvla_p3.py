"""noise_reachability/analyze_xvla_p3.py: README "Third VLA: X-VLA, does constant noise solve its resistant states?". The census's four
states, the harness against the census, states 30-49, ids, the selection, the test against scipy, and refusals."""
import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "noise_reachability"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_pi0_main as a  # noqa: E402
import analyze_xvla_census as c  # noqa: E402
import analyze_xvla_p3 as q  # noqa: E402
import test_analyze_pi0_main as tpm  # noqa: E402
import test_analyze_xvla_p1 as tx  # noqa: E402
from test_analyze_pi0_main import eval_settings, write_arms, write_csv, write_prov, write_search  # noqa: E402

PACKAGES = json.loads(q.census_stamp()[0])
CENSUS_HARNESS = {1000: (0, 520), 1001: (1, 206), 1002: (1, 206)}
OLD = [(1, 18), (6, 14), (6, 20), (9, 13)]


def xvla_record(settings, **over):
    r = tx.record({})
    r["settings"] = {**{k: v for k, v in r["settings"].items() if k != "policies"}, **settings}
    r["packages"] = PACKAGES
    r.update(over)
    return r


@pytest.fixture(autouse=True)
def xvla_records(monkeypatch):
    monkeypatch.setattr(tpm, "record", xvla_record)


def base_job(root, session, part="a", rows=CENSUS_HARNESS):
    d = root / f"harness/session{session}/base_{part}"
    write_csv(d / "per_episode_base.csv", [(5, seed, 0, y, n) for seed, (y, n) in rows.items()])
    write_prov(d, eval_settings(5, "0", "1000-1002"))


def repeat_job(root, session, part="a", wins=(0, 1, 0)):
    write_search(root / f"harness/session{session}/repeat_{part}", 5, 0, "repeat", dict(zip(range(3), wins)))


def write_harness(root, session=0):
    base_job(root, session)
    repeat_job(root, session)
    if session == 0:
        repeat_job(root, 0, "b")


def write_p1(root, failed=()):
    for t in range(10):
        d = root / f"p1/task_{t}"
        write_csv(d / "per_episode_base.csv", [(t, 71000 + t, s, int((t, s) not in failed), 520 if (t, s) in failed else 300)
                                               for s in range(30, 50)])
        write_prov(d, eval_settings(t, "30-49", str(71000 + t)))


def write_part(root, order, t, s, part, successes):
    ids = q.screen_ids(order, t, s, part)
    write_search(a.screen_dir(root, t, s, part), t, s, "sampled", {k: int(i < successes) for i, k in enumerate(ids)})


def write_scene(root, t, s, moved=None):
    tpm.write_scene(root, t, s, moved=moved)
    f = root / f"p2/task_{t}/scene/scene_state{s}.json"
    f.write_text(json.dumps({**json.loads(f.read_text()), "noise_id": 3000, "seeds": [7000, 7001]}))


def write_slow(root, t, s, y=0, steps=800):
    d = c.slow_dir(root, t, s)
    write_csv(d / "per_episode_base.csv", [(t, 71000 + t, s, y, steps)])
    write_prov(d, {**eval_settings(t, str(s), str(71000 + t)), "max_steps": 800})


FAILED = [(0, 33), (0, 40), (2, 31), (6, 30), (8, 49)]                   # 0/40 and 8/49 resistant, 6/30 hit in the second part


def make(root, failed=FAILED, resistant=((0, 40), (8, 49)), wins=None, moved=()):
    """A whole run; wins: {arm: [successes per selected state]}, default repeat 5 each, sampled 0."""
    write_harness(root)
    write_p1(root, failed)
    order = q.screen_order(root)
    for t, s in order:
        zero = (t, s) in resistant or (t, s) == (6, 30)
        write_part(root, order, t, s, 1, 0 if zero else 2)
        if zero:
            write_part(root, order, t, s, 2, 0 if (t, s) in resistant else 1)
        if (t, s) in resistant:
            write_slow(root, t, s, *((1, 700) if (t, s) == (8, 49) else (0, 800)))
    chosen = []
    for k in q.rounds([*OLD, *resistant]):
        if len(chosen) < 8:
            write_scene(root, *k, moved={"plate_1_main": 0.1} if k in moved else None)
            chosen += [k] * (k not in moved)
    if len(chosen) >= 4:
        write_arms(root, chosen, wins or {"repeat": [5] * len(chosen), "sampled": [0] * len(chosen)})
    return chosen


# ---- the census ----------------------------------------------------------------------------------------------------

def test_the_committed_census_gives_the_four_states_and_the_harness():
    assert q.census_resistant() == OLD
    assert q.census_stamp()[1] == {(k, 0): v for k, v in CENSUS_HARNESS.items()}


def test_another_census_is_refused(tmp_path, monkeypatch):
    shutil.copytree(q.CENSUS_ROOT, tmp_path / "run1")
    f = tmp_path / "run1/p2/task_9/screen2/state13/per_episode_sampled_state13.csv"
    f.write_text(f.read_text().replace(",0,520", ",1,300", 1))
    monkeypatch.setattr(q, "CENSUS_ROOT", tmp_path / "run1")
    with pytest.raises(ValueError, match="the committed census gives"):
        q.census_resistant()


def test_ids_are_new_and_do_not_collide():
    order = [(t, s) for s in range(30, 34) for t in range(10)][:38]      # the most failures the gate lets through
    ids = [k for t, s in order for part in (1, 2) for k in q.screen_ids(order, t, s, part)]
    assert (min(ids), max(ids), len(set(ids))) == (81200, 82711, 38 * 32) and max(ids) < a.ARM_ID_BASE
    census = c.m.screen_order(q.CENSUS_ROOT)
    assert max(a.screen_ids(census, *census[-1], 2)) == 81191


# ---- the whole analysis --------------------------------------------------------------------------------------------

def test_known_run(tmp_path):
    chosen = make(tmp_path, wins={"repeat": [6, 0, 9, 4, 1, 0], "sampled": [0, 1, 0, 0, 2, 0]})
    assert chosen == [(0, 40), (1, 18), (6, 14), (8, 49), (9, 13), (6, 20)]
    r, eps = q.analyse(tmp_path)
    assert r["p1"]["successes"] == 195 and r["screen"] == {
        "failed": 5, "at_0_of_8": 3, "at_0_of_32": 2, "interval_0_of_8": list(q.clopper_pearson(3, 5)),
        "interval_0_of_32": list(q.clopper_pearson(2, 5))}
    assert r["selected"] == [list(k) for k in chosen] and r["slow"] == {"0/40": "failed", "8/49": "slow"}
    assert r["per_state"]["6/14"] == {"repeat": [9, 40], "sampled": [0, 40]} and len(eps) == 480
    assert r["rule"]["pooled"] == {"repeat": [20, 240], "sampled": [3, 240]} and r["rule"]["passes"]
    g = r["rule"]["groups"]
    assert g["the census's states"]["pooled"] == {"repeat": [10, 160], "sampled": [3, 160]}
    assert g["new states (30-49)"]["pooled"] == {"repeat": [10, 80], "sampled": [0, 80]}
    assert g["only the noise changes (tasks 0, 1, 4, 6, 7)"]["states"] == 4
    assert g["only the noise changes (tasks 0, 1, 4, 6, 7)"]["pooled"] == {"repeat": [15, 160], "sampled": [1, 160]}
    from scipy.stats import fisher_exact
    one = {"6/14": (9, 0), "8/49": (4, 0), "9/13": (1, 2), "0/40": (6, 0), "1/18": (0, 1)}
    p = {k: q.st.exact_stratified_greater([(*one[s], 0, 0)[:1] + (40, one[s][1], 40) for s in one if s != k]) for k in one}
    worst = max(p, key=p.get)
    assert worst == "6/14" and r["rule"]["leave_one_out"][worst] == pytest.approx(p[worst])
    single = q.rule({"1/18": {"repeat": (5, 40), "sampled": (1, 40)}, **{f"6/{s}": {"repeat": (0, 40), "sampled": (0, 40)} for s in range(4)}})
    want = fisher_exact([[5, 35], [1, 39]], alternative="greater")[1]    # one state with successes: Fisher's test
    assert single["groups"]["the census's states"]["p"] == pytest.approx(want)
    assert single["groups"]["only the noise changes (tasks 0, 1, 4, 6, 7)"]["p"] == pytest.approx(want)
    text = q.format_report(r)
    assert f"largest p with one state left out: {p[worst]:.3g} (without 6/14)" in text
    assert "P1, states 30-49: 195 of 200 (97.5%" in text and "READING: passes: constant noise also solves" in text
    assert "8/49 slow, 0/40 failed" in text and "decided after X-VLA's census was seen" in text
    assert "coverage (states with a success): repeat 4, sampled 2" in text


@pytest.mark.parametrize("repeat, sampled, passes", [
    ([5] * 6, [0] * 6, True), ([0] * 6, [5] * 6, False), ([0] * 6, [0] * 6, False), ([1, 1, 1, 1, 0, 0], [0] * 6, False),
    ([1, 1, 1, 1, 1, 0], [0] * 6, True)])
def test_the_primary_test(tmp_path, repeat, sampled, passes):
    from scipy.stats import hypergeom
    make(tmp_path, wins={"repeat": repeat, "sampled": sampled})
    r, _ = q.analyse(tmp_path)
    assert r["rule"]["passes"] is passes and r["reading"].startswith("passes" if passes else "fails: not shown for X-VLA")
    if sampled == [0] * 6:                                               # then p is the product of each stratum's P(all in repeat)
        want = 1.0
        for k in repeat:
            want *= hypergeom.pmf(k, 80, k, 40)
        assert r["rule"]["p"] == pytest.approx(want)
    if repeat == [0] * 6 and sampled == [5] * 6:
        assert r["rule"]["p"] == 1 and r["rule"]["p_opposite"] < 1e-6


def test_no_new_failure_leaves_the_census_states(tmp_path):
    chosen = make(tmp_path, failed=(), resistant=())
    r, _ = q.analyse(tmp_path)
    assert chosen == [(1, 18), (6, 14), (9, 13), (6, 20)] and r["rule"]["read"]
    assert "no failed state" in q.format_report(r) and r["rule"]["groups"]["new states (30-49)"]["states"] == 0


def test_fewer_than_four_states_are_not_read(tmp_path):
    make(tmp_path, failed=(), resistant=(), moved=((6, 14),))
    r, eps = q.analyse(tmp_path)
    assert r["reading"] == "not read: 3 selected states (< 4)" and not eps and r["scene_failed"] == [[6, 14]]
    write_arms(tmp_path, [(1, 18)], {"repeat": [0], "sampled": [0]})     # nothing may run then
    with pytest.raises(ValueError, match="does not ask for"):
        q.analyse(tmp_path)


def test_at_most_eight_states_and_a_moved_one_is_passed_over(tmp_path):
    failed = [(t, 30) for t in range(9)]
    chosen = make(tmp_path, failed=failed, resistant=failed, moved=((0, 30),))
    assert chosen == [(1, 18), (2, 30), (3, 30), (4, 30), (5, 30), (6, 14), (7, 30), (8, 30)]
    r, _ = q.analyse(tmp_path)
    assert r["selected"] == [list(k) for k in chosen] and r["scene_failed"] == [[0, 30]] and len(r["eligible"]) == 13
    assert (6, 20) not in chosen
    write_scene(tmp_path, 6, 20, moved={"plate_1_main": 0.1})            # checked early, never reached by the selection
    assert q.analyse(tmp_path)[0]["scene_failed"] == [[0, 30]]


@pytest.mark.parametrize("n, ok", [(38, True), (39, False)])
def test_p1_gate_edge(tmp_path, n, ok):
    write_harness(tmp_path)
    write_p1(tmp_path, [(t, s) for s in range(30, 34) for t in range(10)][:n])
    res, passes = q.gate(tmp_path, "p1")
    assert passes is ok and len(res["screen"]) == (n if ok else 0)
    assert q.main(["--root", str(tmp_path), "--gate", "p1"]) == (0 if ok else 1)
    if not ok:
        assert q.analyse(tmp_path)[0]["reading"].startswith("not read: P1 161 of 200 is below 162")
        with pytest.raises(ValueError, match="161 of 200"):
            q.gate(tmp_path, "second")


def test_gates_give_the_jobs(tmp_path):
    write_harness(tmp_path)
    write_p1(tmp_path, FAILED)
    res, _ = q.gate(tmp_path, "p1")
    assert res["screen"] == [[0, 33], [2, 31], [6, 30], [8, 49], [0, 40]]
    assert (res["screen1"]["2/31"], res["screen2"]["2/31"]) == ("81240-81247", "81248-81271")
    make(tmp_path / "x")
    assert q.gate(tmp_path / "x", "second")[0]["second"] == [[6, 30], [8, 49], [0, 40]]
    f = tmp_path / "x/p2/task_1/scene/scene_state18.json"
    res, _ = q.gate(tmp_path / "x", "select")
    assert res["pending_scene"] is None and res["blocks"]["1/18"] == ["90100-90109", "90110-90119", "90120-90129", "90130-90139"]
    assert res["slow_seed"] == {"0/40": 71000, "8/49": 71008}
    for which in ("harness", "scenes", "p1", "second", "select"):                  # every gate of a sound run lets it go on
        assert q.main(["--root", str(tmp_path / "x"), "--gate", which, "--out", str(tmp_path / "g.json")]) == 0
        assert json.loads((tmp_path / "g.json").read_text())
    f.unlink()
    res, _ = q.gate(tmp_path / "x", "select")
    assert res["pending_scene"] == [1, 18] and res["selected"] == [[0, 40]]
    with pytest.raises(ValueError, match=r"scene check of \(1, 18\)"):
        q.analyse(tmp_path / "x")
    f.write_text('{"task_id": 1')
    with pytest.raises(ValueError, match="scene_state18.json is empty or cut off"):
        q.gate(tmp_path / "x", "select")


# ---- harness -------------------------------------------------------------------------------------------------------

ODD = {**CENSUS_HARNESS, 1002: (1, 207)}


def test_the_harness_is_compared_with_the_census_and_the_first_session(tmp_path):
    write_harness(tmp_path)
    write_harness(tmp_path, 1)
    h, ok = q.gate(tmp_path, "harness")
    assert ok and h["same"] == {"session0/base": 3, "session0/repeat": 3, "session1/base": 3, "session1/repeat": 3}


@pytest.mark.parametrize("session, job", [(0, "base"), (0, "repeat"), (1, "base"), (1, "repeat")])
def test_a_job_that_differs_gets_one_second_try(tmp_path, session, job):
    write_harness(tmp_path)
    write_harness(tmp_path, 1)
    key = f"session{session}/{job}"
    if job == "base":
        base_job(tmp_path, session, rows=ODD)
    else:
        repeat_job(tmp_path, session, "b" if session == 0 else "a", wins=(0, 1, 1))
    h, ok = q.gate(tmp_path, "harness")
    assert not ok and h["retry_needed"] == [[f"session{session}", job]] and h["same"][key] == 2
    again = {"base": lambda good: base_job(tmp_path, session, "retry", CENSUS_HARNESS if good else ODD),
             "repeat": lambda good: repeat_job(tmp_path, session, "retry", (0, 1, 0) if good else (0, 1, 1))}[job]
    again(True)
    h, ok = q.gate(tmp_path, "harness")
    assert ok and h["retry_needed"] == [] and h["first_try"] == {key: 2} and h["same"][key] == 3
    again(False)
    if job == "repeat":                                                  # episode 2 equal to neither run of the first session
        f = tmp_path / f"harness/session{session}/repeat_retry/per_episode_repeat_state0.csv"
        *rows, last = f.read_text().splitlines()
        f.write_text("\n".join([*rows, last.rsplit(",", 1)[0] + ",77"]) + "\n")
    h, ok = q.gate(tmp_path, "harness")
    assert not ok and h["retry_needed"] == [] and h["same"][key] == 2
    assert q.analyse(tmp_path)[0]["reading"].startswith("not read: the harness repeated")


def test_repeat_is_judged_episode_by_episode(tmp_path):
    """Either try may match either run of the first session; `base` still needs all three in one try."""
    write_harness(tmp_path)
    repeat_job(tmp_path, 0, "b", wins=(0, 1, 1))                         # the first session: episode 2 differs
    assert q.harness(tmp_path)["retry_needed"] == [["session0", "repeat"]]
    repeat_job(tmp_path, 0, "retry", wins=(1, 0, 1))                     # equals b in episode 2, and neither in 0 and 1
    h = q.harness(tmp_path)
    assert h["passes"] and h["same"]["session0/repeat"] == 3 and h["first_try"] == {"session0/repeat": 2}
    write_harness(tmp_path, 1)
    repeat_job(tmp_path, 1, wins=(0, 1, 1))                              # equals b: no second try
    assert q.harness(tmp_path)["passes"] and q.harness(tmp_path)["retry_needed"] == []
    repeat_job(tmp_path, 1, wins=(1, 1, 0))
    assert q.harness(tmp_path)["retry_needed"] == [["session1", "repeat"]]
    repeat_job(tmp_path, 1, "retry", wins=(0, 0, 0))                     # 0 from the second try, 1 from the first
    assert q.harness(tmp_path)["passes"]
    repeat_job(tmp_path, 1, "retry", wins=(1, 0, 0))                     # episode 0 differs in both
    h = q.harness(tmp_path)
    assert not h["passes"] and h["same"]["session1/repeat"] == 2 and h["retry_needed"] == []
    repeat_job(tmp_path, 1)
    shutil.rmtree(tmp_path / "harness/session1/repeat_retry")
    base_job(tmp_path, 1, rows={**CENSUS_HARNESS, 1000: (1, 300)})
    base_job(tmp_path, 1, "retry", ODD)                                  # each episode matched once, no try whole
    assert not q.harness(tmp_path)["passes"] and q.harness(tmp_path)["same"]["session1/base"] == 2


def test_the_early_scenes_gate(tmp_path):
    write_harness(tmp_path)
    for k in OLD[:3]:
        write_scene(tmp_path, *k)
    with pytest.raises(ValueError, match="without a result: .'9/13'"):
        q.gate(tmp_path, "scenes")
    write_scene(tmp_path, 9, 13, moved={"plate_1_main": 0.1, "robot0_base": 0.1})
    res, ok = q.gate(tmp_path, "scenes")                                 # a moved scene is a result, not an error
    assert ok and res == {"scenes": {"1/18": True, "6/14": True, "6/20": True, "9/13": False}}
    f = tmp_path / "p2/task_1/scene/scene_state18.json"
    good = f.read_text()
    for change in ({"noise_id": 3001}, {"seeds": [7000, 7002]}):
        f.write_text(json.dumps({**json.loads(good), **change}))
        with pytest.raises(ValueError, match="noise and seeds"):
            q.gate(tmp_path, "scenes")
    for bad in ("", good[:-20]):
        f.write_text(bad)
        with pytest.raises(ValueError, match="empty or cut off"):
            q.gate(tmp_path, "scenes")
    f.write_text(good)
    log = tmp_path / "p2/task_6/scene/provenance.jsonl"                  # 6/14's record stays, 6/20's goes
    log.write_text(log.read_text().splitlines(keepends=True)[0])
    with pytest.raises(ValueError, match="scene_state20.json: no provenance record"):
        q.gate(tmp_path, "scenes")
    log.unlink()
    with pytest.raises(ValueError, match="scene_state14.json: no provenance record"):
        q.gate(tmp_path, "scenes")


def test_a_cut_off_file_names_the_folder_to_delete(tmp_path):
    write_harness(tmp_path)
    write_p1(tmp_path)
    f = tmp_path / "p1/task_4/per_episode_base.csv"
    f.write_text(f.read_text()[:-5])
    with pytest.raises(ValueError, match="delete its folder .*p1/task_4 on Drive and Run all") as e:
        q.gate(tmp_path, "harness")
    assert "never do this" not in str(e.value) and "run 1" not in str(e.value)
    with pytest.raises(ValueError, match="never do this in p1/ or slow/, restore run 1's files"):
        c.check_files(tmp_path, c._limit)                                # the census's own advice is unchanged


def test_harness_refusals(tmp_path):
    with pytest.raises(ValueError, match="no session has run"):
        q.harness(tmp_path)
    write_harness(tmp_path)
    base_job(tmp_path, 0, "retry")
    with pytest.raises(ValueError, match="does not ask for"):
        q.harness(tmp_path)
    shutil.rmtree(tmp_path / "harness/session0/base_retry")
    write_harness(tmp_path, 1)
    repeat_job(tmp_path, 1, "b")
    with pytest.raises(ValueError, match="only the first session"):
        q.harness(tmp_path)
    shutil.rmtree(tmp_path / "harness/session1/repeat_b")
    f = tmp_path / "harness/session1/repeat_a/per_episode_repeat_state0.csv"
    f.write_text("".join(f.read_text().splitlines(keepends=True)[:3]))
    with pytest.raises(ValueError, match="session1/repeat_a: unfinished"):
        q.harness(tmp_path)
    (tmp_path / "harness/session1").rename(tmp_path / "harness/_aborted_session1")
    h, ok = q.gate(tmp_path, "harness")
    assert ok and h["aborted"] == ["_aborted_session1"]


# ---- refusals ------------------------------------------------------------------------------------------------------

def _edit(path, **settings):
    top = {k: settings.pop(k) for k in ("git_commit", "packages", "gpus", "control_mode") if k in settings}
    records = [json.loads(s) for s in path.read_text().splitlines()]
    path.write_text("".join(json.dumps({**r, "settings": {**r["settings"], **settings}, **top}) + "\n" for r in records))


@pytest.mark.parametrize("folder, change, match", [
    ("p1/task_3", {"init_states": "0-29"}, "eval_noise_selection settings"), ("p1/task_3", {"max_steps": 800}, "max_steps"),
    ("p2/task_0/screen1/state33", {"family": "repeat"}, "screen settings"), ("p2/task_0/screen2/state40", {"rho": 0.5}, "plain search"),
    ("p2/task_1/scene", {"init_state": 17}, "scene check"), ("slow/task_0/state40", {"max_steps": 520}, "max_steps"),
    ("slow/task_0/state40", {"seeds": "71001"}, "eval_noise_selection settings"),
    ("p3/task_1/repeat/state18_block2", {"family": "sampled"}, "arm settings"),
    ("p3/task_1/sampled/state18_block0", {"control_mode": "relative"}, "control_mode"),
    ("p3/task_1/sampled/state18_block0", {"git_commit": "d" * 40}, "commits"),
    ("p3/task_1/sampled/state18_block0", {"gpus": ["Tesla T4"]}, "GPUs"),
    ("harness/session0/repeat_b", {"noise_ids": "0-3"}, "harness settings"),
    ("harness/session0/base_a", {"seeds": "1000-1003"}, "eval_noise_selection settings")])
def test_wrong_settings_are_refused(tmp_path, folder, change, match):
    make(tmp_path)
    q.analyse(tmp_path)
    _edit(tmp_path / folder / "provenance.jsonl", **change)
    with pytest.raises(ValueError, match=match):
        q.analyse(tmp_path)


def test_other_packages_than_the_censuss_are_refused(tmp_path):
    make(tmp_path)
    for f in tmp_path.rglob("provenance.jsonl"):
        _edit(f, packages={**PACKAGES, "mujoco": {"version": "9"}})
    with pytest.raises(ValueError, match="than the census's"):
        q.check_provenance(tmp_path)


@pytest.mark.parametrize("rel, match", [
    ("p2/task_0/screen2/state40", "screen2 0/40 has not run"), ("p2/task_0/screen1/state33", "screen1 0/33 has not run"),
    ("p3/task_1/repeat/state18_block3", "repeat on 1/18: not every block"), ("slow/task_8/state49", "slow 8/49 has not run"),
    ("p1/task_7", "P1 task 7 has not run")])
def test_missing_parts_are_refused(tmp_path, rel, match):
    make(tmp_path)
    shutil.rmtree(tmp_path / rel)
    with pytest.raises(ValueError, match=match):
        q.analyse(tmp_path)


@pytest.mark.parametrize("name, kind", [("per_episode_sampled_state33.csv", "p2/task_0/screen1/state33"),
                                        ("per_episode_repeat_state18.csv", "p3/task_1/repeat/state18_block0"),
                                        ("per_episode_base.csv", "p1/task_2")])
def test_partial_foreign_or_damaged_rows_are_refused(tmp_path, name, kind):
    make(tmp_path)
    f = tmp_path / kind / name
    good = f.read_text()
    lines = good.splitlines(keepends=True)
    seed = lines[1].split(",")[1]
    for bad, match in (("".join(lines[:-1]), "finish the run"), (good.replace(f",{seed},", ",99999,"), "finish the run"),
                       (good[:-5], "cut off")):
        f.write_text(bad)
        with pytest.raises(ValueError, match=match):
            q.analyse(tmp_path)


def test_folders_outside_the_rule_are_refused(tmp_path):
    make(tmp_path)
    order = q.screen_order(tmp_path)
    write_part(tmp_path, order, 0, 33, 2, 0)                             # 24 more where one of the 8 succeeded
    with pytest.raises(ValueError, match="does not ask for"):
        q.analyse(tmp_path)
    shutil.rmtree(tmp_path / "p2/task_0/screen2/state33")
    write_slow(tmp_path, 0, 33)
    with pytest.raises(ValueError, match="does not ask for"):
        q.analyse(tmp_path)
    shutil.rmtree(tmp_path / "slow/task_0/state33")
    write_search(a.arm_file(tmp_path, 6, 30, "repeat", 0).parent, 6, 30, "repeat", {90600: 1})    # not a selected state
    with pytest.raises(ValueError, match="does not ask for"):
        q.analyse(tmp_path)
    shutil.rmtree(tmp_path / "p3/task_6/repeat/state30_block0")
    q.analyse(tmp_path)
    for rel, settings in (("p3/task_1/repeat/state17_block0", tpm.search_settings(1, 17, "repeat", [90000])),
                          ("p3/task_1/repeat/state18_block4", tpm.search_settings(1, 18, "repeat", [90000])),
                          ("p2/task_1/screen1/state18", tpm.search_settings(1, 18, "sampled", [90000])),
                          ("slow/task_1/state18", eval_settings(1, "18", "71001"))):
        write_prov(tmp_path / rel, settings)
        with pytest.raises(ValueError, match="unexpected folder"):
            q.analyse(tmp_path)
        shutil.rmtree(tmp_path / rel)


def test_main_writes_the_report_and_the_table(tmp_path, capsys):
    make(tmp_path / "run")
    assert q.main(["--root", str(tmp_path / "run"), "--out", str(tmp_path / "r.txt"), "--table", str(tmp_path / "t.csv")]) == 0
    assert (tmp_path / "r.txt").read_text() == capsys.readouterr().out
    assert json.loads((tmp_path / "r.txt.json").read_text())["rule"]["passes"] is True
    rows = (tmp_path / "t.csv").read_text().splitlines()
    assert rows[0] == "arm,task_id,init_state,noise_id,success,steps" and len(rows) == 481


def test_the_committed_result_reproduces():
    root = q.CENSUS_ROOT.parents[1] / "xvla_p3/run1"
    r, eps = q.analyse(root)
    assert q.format_report(r) + "\n" == (root / "xvla_p3_report.txt").read_text() and len(eps) == 400
    assert r["rule"]["pooled"] == {"repeat": [8, 200], "sampled": [4, 200]} and r["rule"]["passes"] is False
