"""noise_reachability/analyze_xvla_census.py: README "Diagnostic: X-VLA's base run and census". The reading at its edges
(against scipy), the uncapped second part, the 800-step reruns, the replays, run 1's files and commit, the subsets, the
committed results of the other VLAs, and refusals; and check_step5a.py's --min_noise_change on a fake policy."""
import csv
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "noise_reachability"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_pi0_main as a  # noqa: E402
import analyze_xvla_census as c  # noqa: E402
import test_analyze_pi0_main as tpm  # noqa: E402
import test_analyze_xvla_p1 as tx  # noqa: E402
from test_analyze_pi0_main import eval_settings, write_csv, write_prov, write_search  # noqa: E402


def xvla_record(settings, **over):
    r = tx.record({})
    base = {k: v for k, v in r["settings"].items() if k != "policies"}
    r["settings"] = {**base, **settings}
    r.update(over)
    return r


@pytest.fixture(autouse=True)
def xvla_records(monkeypatch):
    monkeypatch.setattr(tpm, "record", xvla_record)


def write_slow(root, t, s, y=0, steps=800, **settings):
    d = c.slow_dir(root, t, s)
    write_csv(d / "per_episode_base.csv", [(t, a.p1_seed(t), s, y, steps)])
    write_prov(d, {**eval_settings(t, str(s), str(a.p1_seed(t))), "max_steps": 800, **settings})


def write_part(root, order, t, s, part, successes):
    ids = a.screen_ids(order, t, s, part)
    write_search(a.screen_dir(root, t, s, part), t, s, "sampled", {k: int(i < successes) for i, k in enumerate(ids)})


def make(root, n_failed=20, first=None, second=None, slow=None):
    """``n_failed`` failures (tx.fail_first: state 0 of tasks 0-9, state 1, ...). first / second: {key: successes}, default 0;
    slow: {key: (success, steps)}, default a failure at 800."""
    first, second, slow = first or {}, second or {}, slow or {}
    tx.make_run(root, tx.fail_first(n_failed))
    order = c.m.screen_order(root)
    for t, s in order:
        write_slow(root, t, s, *slow.get((t, s), (0, 800)))
        write_part(root, order, t, s, 1, first.get((t, s), 0))
        if not first.get((t, s), 0):
            write_part(root, order, t, s, 2, second.get((t, s), 0))
    return order


def write_replays(replays, t, s, noise_id, draw=(1, 1, 1), p1seed=(0, 0, 0)):
    for i, y in enumerate(draw, 1):
        write_search(c.replay_dir(replays, t, s, "draw", i), t, s, "sampled", {noise_id: y})
    for i, y in enumerate(p1seed, 1):
        d = c.replay_dir(replays, t, s, "p1seed", i)
        write_csv(d / "per_episode_base.csv", [(t, a.p1_seed(t), s, y, 300 if y else 520)])
        write_prov(d, eval_settings(t, str(s), str(a.p1_seed(t))))


# ---- the reading --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("n", [8, 15, 27, 40, 57])
def test_reading_matches_scipy_for_every_k(n):
    from scipy.stats import binomtest
    for k in range(n + 1):
        r = c.rule(k, n)
        up = binomtest(k, n, 0.5, alternative="greater").pvalue
        down = binomtest(k, n, 0.5, alternative="less").pvalue
        assert r["p_most_survive"] == pytest.approx(up, rel=1e-9) and r["p_most_rescued"] == pytest.approx(down, rel=1e-9)
        want = "most survive" if up <= 0.05 else "most are rescued" if down <= 0.05 else "not shown"
        assert r["reading"].startswith(want)


def test_reading_edges_of_the_readme():
    assert [c.rule(k, 27)["reading"].split(":")[0] for k in (8, 9, 18, 19)] == [
        "most are rescued by a new draw", "not shown either way", "not shown either way", "most survive"]
    assert [c.rule(k, 8)["reading"].split(":")[0] for k in (1, 2, 6, 7)] == [
        "most are rescued by a new draw", "not shown either way", "not shown either way", "most survive"]
    assert not c.rule(7, 7)["read"] and c.rule(8, 8)["read"]
    assert "by a new draw" in c.rule(8, 27)["reading"] and "2, 3, 5, 8, 9 a new draw also moves a fixture" in c.rule(8, 27)["reading"]


def counts(k, n):
    return {"at_0_of_32": k, "failed": n}


@pytest.mark.parametrize("whole, without, want", [
    ((19, 27), (9, 17), "; CAVEAT: without the 10 slow states it is 9 of 17, not shown either way"),
    ((19, 27), (19, 27), ""),                                            # no slow state
    ((19, 27), (18, 26), ""),                                            # 18 of 26: p = 0.038, the reading stands
    ((8, 27), (7, 26), ""),
    ((10, 27), (3, 20), "; CAVEAT: without the 7 slow states it is 3 of 20, most are rescued"),
    ((8, 8), (7, 7), "; CAVEAT: without the 1 slow states it is 7 of 7, too few to read")])
def test_slow_caveat(whole, without, want):
    assert c.slow_caveat(counts(*whole), counts(*without)) == want


def test_sec4_is_judged_only_where_nothing_but_the_noise_changes(tmp_path):
    # every state of a moving-fixture task rescued: "most are rescued" may hold, but it says nothing about the noise
    fixed = {(t, s) for t in (0, 1, 4, 6, 7) for s in range(2)}
    moving = {(t, s) for t in (2, 3, 5, 8, 9) for s in range(6)}
    res = {**{k: (0, 32) for k in fixed}, **{k: (1, 8) for k in moving}}
    q = c.section4(sorted(res), res, {})
    assert (q["failed"], q["rescued"]) == (10, []) and q["text"].startswith("not contradicted: 0 of 10")
    assert c.rule(10, 40)["kind"] == "most are rescued"
    for t in (0, 1, 4, 6, 7):                                            # one confirmed rescue there is enough, in either part
        for hit in ((1, 8), (1, 32)):
            new = {**res, (t, 1): hit}
            q = c.section4(sorted(res), new, {(t, 1): {"confirmed": True}})
            assert q["rescued"] == q["confirmed"] == [[t, 1]]
            assert q["text"].startswith("withdraw it or limit it to one chunk: 1 of 1 rescues confirmed")
            q = c.section4(sorted(res), new, {(t, 1): {"confirmed": False}})
            assert q["confirmed"] == [] and q["text"].startswith("not decided by this run: 1 of 10")
            assert c.section4(sorted(res), new, None)["text"].startswith("NOT DECIDED YET: 1 of 10")
    two = {**res, (0, 0): (1, 8), (1, 0): (1, 8)}                        # one of two confirmed is enough
    q = c.section4(sorted(res), two, {(0, 0): {"confirmed": False}, (1, 0): {"confirmed": True}})
    assert q["confirmed"] == [[1, 0]] and "1 of 2 rescues confirmed by their replays (1/0)" in q["text"]
    assert c.section4(sorted(moving), res, {})["text"].startswith("not tested")


# ---- the whole analysis ---------------------------------------------------------------------------------------------

def test_known_run(tmp_path):
    # 20 failures: states 0 and 1 of every task. 0/0 and 3/1 rescued in the first 8, 2/0 and 8/0 in the next 24: 16 of 20.
    order = make(tmp_path, first={(0, 0): 2, (3, 1): 8}, second={(2, 0): 1, (8, 0): 24},
                 slow={(4, 0): (1, 521), (9, 1): (1, 520), (0, 0): (1, 800)})
    assert order[:11] == [(t, 0) for t in range(10)] + [(0, 1)] and len(order) == 20
    replays = tmp_path.parent / f"{tmp_path.name}_replays"               # only 0/0 is a rescue on a fixed-scene task
    write_replays(replays, 0, 0, 80000)
    r = c.analyse(tmp_path, replays)
    assert r["census"]["failed"] == 20 and r["census"]["at_0_of_8"] == 18 and r["census"]["at_0_of_32"] == 16
    assert r["census"]["interval_0_of_32"] == list(c.clopper_pearson(16, 20))
    assert r["reading"].startswith("most survive")                       # 16 of 20: p = 0.0059
    assert r["rule"]["p_most_survive"] == pytest.approx(6196 / 2**20)    # by hand: C(20,16..20) = 4845+1140+190+20+1
    per = {(d["task"], d["state"]): d for d in r["states"]}
    assert (per[(0, 0)]["successes"], per[(0, 0)]["draws"], per[(0, 0)]["rerun_800"]) == (2, 8, "slow")
    assert (per[(8, 0)]["successes"], per[(8, 0)]["draws"]) == (24, 32)
    assert per[(4, 0)]["rerun_800"] == "slow" and per[(9, 1)]["rerun_800"] == "not repeated"
    assert per[(4, 1)]["rerun_800"] == "failed"
    sub = {k.split(" (")[0]: (v["at_0_of_32"], v["failed"]) for k, v in r["subsets"].items()}
    assert sub == {"without the slow states": (15, 18), "fixed scene": (9, 10), "moving fixture": (7, 10)}
    assert r["per_task"][0] == [1, 2] and r["per_task"][5] == [2, 2]
    assert r["section4"]["rescued"] == [[0, 0]] and r["section4"]["failed"] == 10 and "CAVEAT" not in r["reading"]
    text = c.format_report(r)
    assert "SEC. 4 SENTENCE: withdraw it or limit it to one chunk: 1 of 1 rescues confirmed" in text and "(0/0)" in text
    assert "replays of 0/0: draw 80000 succeeds in 3 of 3, the P1 seed in 0 of 3: confirmed" in text
    assert "SEC. 4 SENTENCE: NOT DECIDED YET: 1 of 10" in c.format_report(c.analyse(tmp_path))
    assert "at 0 of 32: 16/20 (56.3-94.3%)" in text
    assert "fixed scene (tasks 0, 1, 4, 6, 7): 10 failed states" in text
    assert "moving fixture (tasks 2, 3, 5, 8, 9): 10 failed states" in text
    assert "800-step rerun, slow: 0/0, 4/0" in text and "800-step rerun, not repeated: 9/1" in text


def test_the_reading_carries_the_slow_caveat(tmp_path):
    # 12 failures, 10 at 0 of 32 (p = 0.019); 3 of those are slow: 7 of 9 without them (p = 0.09)
    make(tmp_path, 12, first={(2, 0): 1, (3, 0): 1}, slow={(0, 0): (1, 600), (1, 0): (1, 700), (4, 0): (1, 800)})
    text = c.format_report(c.analyse(tmp_path))
    assert "READING: most survive" in text and "CAVEAT: without the 3 slow states it is 7 of 9, not shown either way" in text
    assert "SEC. 4 SENTENCE: not contradicted: 0 of 7" in text


def test_the_other_vlas_are_the_committed_ones(tmp_path):
    make(tmp_path, 10)
    r = c.analyse(tmp_path)
    assert r["others_census"] == {"smolvla": {"failed": 102, "at_0_of_8": 36, "at_0_of_32": 23},
                                  "pi0": {"failed": 153, "at_0_of_8": 27, "at_0_of_32": 5},
                                  "pi05": {"failed": 15, "at_0_of_8": 1, "at_0_of_32": 0}}
    assert {k: v["other_successes"] for k, v in r["beside"].items()} == {"smolvla": 198, "pi0": 147, "pi05": 285}


def test_no_cap_on_the_second_part(tmp_path):
    make(tmp_path, 57)                                                   # the most failures the gate lets through
    r = c.analyse(tmp_path)
    assert r["census"]["at_0_of_8"] == r["census"]["at_0_of_32"] == 57   # above the other runs' cap of 40
    assert len(c.gate(tmp_path, "second")[0]["second"]) == 57
    assert max(a.screen_ids(c.m.screen_order(tmp_path), *c.m.screen_order(tmp_path)[-1], 2)) == 82271 < a.ARM_ID_BASE


@pytest.mark.parametrize("n, ok, screened", [(58, False, 0), (57, True, 57), (8, True, 8), (7, True, 0)])
def test_p1_gate_edges(tmp_path, n, ok, screened):
    tx.make_run(tmp_path, tx.fail_first(n))
    res, passes = c.gate(tmp_path, "p1")
    assert passes is ok and len(res["screen"]) == screened
    assert c.main(["--root", str(tmp_path), "--gate", "p1"]) == (0 if ok else 1)
    r = None if screened else c.analyse(tmp_path)
    if n == 58:
        assert r["reading"].startswith("not read: P1 242 of 300 is below 243")
    if n == 7:
        assert r["reading"] == "7 failed states (< 8): X-VLA fails too rarely here for the question"


@pytest.mark.parametrize("n", [0, 1, 7])
def test_too_few_failures_pass_every_gate_with_nothing_to_run(tmp_path, n):
    tx.make_run(tmp_path, tx.fail_first(n))
    assert c.gate(tmp_path, "slow") == ({"slow": {}}, True) and c.gate(tmp_path, "second") == ({"second": []}, True)
    assert c.gate(tmp_path, "replay") == ({"replays": 3, "replay": {}}, True)
    assert c.analyse(tmp_path)["reading"].startswith(f"{n} failed states (< 8)")


def test_a_low_p1_is_refused_by_the_later_gates(tmp_path):
    tx.make_run(tmp_path, tx.fail_first(58))
    for which in ("slow", "second"):
        with pytest.raises(ValueError, match="242 of 300 is below 243"):
            c.gate(tmp_path, which)


def test_exactly_eight_failures_are_read(tmp_path):
    make(tmp_path, 8, first={(0, 0): 1})
    r = c.analyse(tmp_path)
    assert r["census"]["at_0_of_32"] == 7 and r["reading"].startswith("most survive")
    for which in ("harness", "p1", "slow", "second", "replay"):          # every gate of a sound run lets it go on
        assert c.main(["--root", str(tmp_path), "--gate", which]) == 0


def test_p1_gate_lists_ids_and_seeds(tmp_path):
    tx.make_run(tmp_path, tx.fail_first(12))
    res, _ = c.gate(tmp_path, "p1")
    assert res["screen"][10] == [0, 1] and res["screen1"]["0/1"] == "80400-80407" and res["screen2"]["0/1"] == "80408-80431"
    assert res["slow_seed"]["9/0"] == 71009


def test_a_harness_that_differs_is_not_read(tmp_path):
    tx.harness_job(tmp_path, 0, "a")
    tx.harness_job(tmp_path, 0, "b", rows={**tx.HARNESS_OK, 1002: (1, 196)})
    assert c.analyse(tmp_path)["reading"].startswith("not read: the harness repeated")
    assert c.main(["--root", str(tmp_path), "--gate", "harness"]) == 1


def second_session(root, first_try, retry=None):
    """Session 0 agrees with itself; session 1 differs in ``first_try``; ``retry``: its second try's rows, or None."""
    tx.harness_job(root, 0, "a")
    tx.harness_job(root, 0, "b")
    tx.harness_job(root, 1, "a", rows={**tx.HARNESS_OK, **first_try})
    if retry is not None:
        tx.harness_job(root, 1, "retry", rows=retry)


ODD = {1002: (1, 196)}


@pytest.mark.parametrize("first_try, retry, passes, needed, same", [
    ({}, None, True, [], 3), (ODD, None, False, ["session1"], 2), (ODD, tx.HARNESS_OK, True, [], 3),
    (ODD, {**tx.HARNESS_OK, **ODD}, False, [], 2),                       # the same mismatch twice stops the run
    (ODD, {**tx.HARNESS_OK, 1000: (0, 520)}, False, [], 2)])
def test_the_harness_gets_one_second_try(tmp_path, first_try, retry, passes, needed, same):
    second_session(tmp_path, first_try, retry)
    h, ok = c.gate(tmp_path, "harness")
    assert (ok, h["passes"], h["retry_needed"], h["same"]) == (passes, passes, needed, {"session0": 3, "session1": same})
    assert h["first_try"] == ({"session1": 2} if retry else {})


def test_an_unfinished_second_try_is_asked_again_and_an_unasked_one_refused(tmp_path):
    second_session(tmp_path, ODD, tx.HARNESS_OK)
    f = tmp_path / "harness/session1/retry/per_episode_base.csv"
    f.write_text("\n".join(f.read_text().splitlines()[:2]) + "\n")
    assert c.harness(tmp_path)["retry_needed"] == ["session1"]
    second_session(tmp_path / "x", {}, tx.HARNESS_OK)
    with pytest.raises(ValueError, match="does not ask for"):
        c.harness(tmp_path / "x")
    second_session(tmp_path / "y", {})
    shutil.rmtree(tmp_path / "y/harness/session0/b")
    tx.harness_job(tmp_path / "y", 0, "b", rows={**tx.HARNESS_OK, **ODD})
    h = c.harness(tmp_path / "y")                                        # the first session has no second try
    assert not h["passes"] and h["retry_needed"] == []


def test_a_second_try_is_reported_and_its_settings_checked(tmp_path):
    make(tmp_path, 10)
    tx.harness_job(tmp_path, 1, "a", rows={**tx.HARNESS_OK, **ODD})
    assert c.analyse(tmp_path)["reading"].startswith("not read: the harness repeated")
    tx.harness_job(tmp_path, 1, "retry")
    r = c.analyse(tmp_path)
    assert r["reading"].startswith("most survive") and "second tries (equal in the first): {'session1': 2}" in c.format_report(r)
    _edit(tmp_path / "harness/session1/retry/provenance.jsonl", seeds="1000-1003")
    with pytest.raises(ValueError, match="eval_noise_selection settings"):
        c.analyse(tmp_path)


# ---- the reruns -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("task, y, steps, want", [
    (0, 0, 800, "failed"), (0, 1, 521, "slow"), (0, 1, 800, "slow"), (3, 1, 520, "not repeated"),
    (8, 1, 300, "not repeated"), (9, 1, 521, "slow"), (0, 1, 520, "not repeated"), (2, 1, 315, "not repeated"),
    (5, 1, 200, "not repeated"),
    (0, 0, 801, None), (0, 2, 600, None), (0, 0, 0, None), (3, 1, 1, "not repeated")])
def test_slow_status(tmp_path, task, y, steps, want):
    write_slow(tmp_path, task, 4, y, steps)
    if want is None:
        with pytest.raises(ValueError):
            c.slow_status(tmp_path, task, 4)
    else:
        assert c.slow_status(tmp_path, task, 4) == want


def test_a_missing_or_foreign_rerun_is_refused(tmp_path):
    make(tmp_path, 10)
    f = c.slow_dir(tmp_path, 4, 0) / "per_episode_base.csv"
    good = f.read_text()
    f.write_text(good.replace("71004", "71005"))
    with pytest.raises(ValueError, match="not the one episode"):
        c.analyse(tmp_path)
    f.write_text(good.replace("\n4,", "\n5,"))
    with pytest.raises(ValueError, match="another task"):
        c.analyse(tmp_path)
    f.unlink()
    with pytest.raises(ValueError, match="slow 4/0 has not run"):
        c.analyse(tmp_path)


def test_a_rerun_that_does_not_repeat_p1_is_reported_and_does_not_stop(tmp_path):
    make(tmp_path, 10, slow={(2, 0): (1, 315)})
    r = c.analyse(tmp_path)
    assert r["census"]["failed"] == r["census"]["at_0_of_32"] == 10      # P1 counts as run: the state stays failed
    assert r["subsets"]["without the slow states"]["failed"] == 10       # and it is not slow
    assert "800-step rerun, not repeated: 2/0" in c.format_report(r)
    assert c.main(["--root", str(tmp_path), "--gate", "slow"]) == 0


# ---- the replays ----------------------------------------------------------------------------------------------------

@pytest.fixture
def rescued(tmp_path):
    """10 failures; 0/0 rescued by draws 4 and later of the second part, 6/0 by its first draw alone, 2/0 where a fixture moves."""
    order = make(tmp_path / "run", 10, first={(6, 0): 1, (2, 0): 1})
    ids = a.screen_ids(order, 0, 0, 2)
    f = a.screen_dir(tmp_path / "run", 0, 0, 2)
    shutil.rmtree(f)
    write_search(f, 0, 0, "sampled", {k: int(k in (ids[4], ids[9])) for k in ids})
    write_replays(tmp_path / "again", 0, 0, 80012)
    write_replays(tmp_path / "again", 6, 0, 80240)
    return tmp_path / "run", tmp_path / "again"


def test_replay_gate_names_the_lowest_rescuing_draw_of_the_fixed_tasks(rescued):
    res, ok = c.gate(rescued[0], "replay")
    assert ok and res == {"replays": 3, "replay": {"0/0": {"id": 80012, "seed": 71000}, "6/0": {"id": 80240, "seed": 71006}}}


@pytest.mark.parametrize("draw, p1seed, confirmed", [
    ((1, 1, 1), (0, 0, 0), True), ((1, 1, 0), (0, 0, 0), False), ((1, 1, 1), (0, 1, 0), False), ((0, 0, 0), (0, 0, 0), False),
    ((1, 1, 1), (1, 1, 1), False)])
def test_a_rescue_is_confirmed_only_by_three_of_three_on_both_sides(rescued, draw, p1seed, confirmed):
    root, again = rescued
    shutil.rmtree(again)
    write_replays(again, 0, 0, 80012, (0, 0, 0))
    write_replays(again, 6, 0, 80240, draw, p1seed)
    r = c.analyse(root, again)
    q = r["replays"][1]
    assert (q["task"], q["draw"], q["p1seed"], q["confirmed"]) == (6, sum(draw), sum(p1seed), confirmed)
    assert r["section4"]["confirmed"] == ([[6, 0]] if confirmed else []) and not r["replays"][0]["confirmed"]
    text = c.format_report(r)
    assert ("SEC. 4 SENTENCE: withdraw it" in text) is confirmed
    assert ("SEC. 4 SENTENCE: not decided by this run: 2 of 5" in text) is not confirmed


def test_the_replays_do_not_touch_the_primary_reading(rescued):
    root, again = rescued
    with_, without = c.analyse(root, again), c.analyse(root)
    for k in ("reading", "rule", "census", "per_task", "states"):
        assert with_[k] == without[k]


def _edit(path, **settings):
    top = {k: settings.pop(k) for k in ("git_commit", "packages", "gpus") if k in settings}
    records = [json.loads(q) for q in path.read_text().splitlines()]
    path.write_text("".join(json.dumps({**r, "settings": {**r["settings"], **settings}, **top}) + "\n" for r in records))


@pytest.mark.parametrize("folder, change, match", [
    ("draw", {"noise_ids": "80013"}, "replay settings"), ("draw", {"family": "repeat"}, "replay settings"),
    ("draw", {"init_state": 1}, "replay settings"), ("draw", {"rho": 0.5}, "not a plain search"),
    ("draw", {"max_steps": 800}, "max_steps"), ("p1seed", {"max_steps": 800}, "max_steps"),
    ("p1seed", {"seeds": "71001"}, "eval_noise_selection settings"), ("p1seed", {"gpus": ["Tesla T4"]}, "GPUs"),
    ("p1seed", {"git_commit": "e" * 40}, "commit")])
def test_replays_with_other_settings_are_refused(rescued, folder, change, match):
    root, again = rescued
    _edit(c.replay_dir(again, 0, 0, folder, 2) / "provenance.jsonl", **change)
    with pytest.raises(ValueError, match=match):
        c.analyse(root, again)


def test_replays_at_another_commit_or_packages_than_the_draws_are_refused(rescued):
    root, again = rescued
    files = list(again.rglob("provenance.jsonl"))
    before = {f: f.read_text() for f in files}
    lerobot = json.loads(before[files[0]])["packages"]["lerobot"]
    for change in ({"git_commit": "e" * 40}, {"packages": {"lerobot": lerobot, "mujoco": {"version": "9"}}}):
        for f in files:
            f.write_text(before[f])
            _edit(f, **change)
        with pytest.raises(ValueError, match="than the draws"):
            c.analyse(root, again)


def test_missing_foreign_or_extra_replays_are_refused(rescued):
    root, again = rescued
    f = c.replay_dir(again, 6, 0, "p1seed", 3) / "per_episode_base.csv"
    good = f.read_text()
    for bad, match in ((good.replace("71006", "71007"), "not the one episode"), (good.replace("\n6,", "\n7,"), "not the one episode"),
                       (good.replace(",520", ",521"), "steps 521"), (good.replace(",0,520", ",2,520"), "success 2")):
        assert bad != good
        f.write_text(bad)
        with pytest.raises(ValueError, match=match):
            c.analyse(root, again)
    f.unlink()
    with pytest.raises(ValueError, match="p1seed/rep3 has not run"):
        c.analyse(root, again)
    f.write_text(good)
    prov = f.with_name("provenance.jsonl")
    text = prov.read_text()
    prov.unlink()
    with pytest.raises(ValueError, match="no provenance"):
        c.analyse(root, again)
    prov.write_text(text)
    c.analyse(root, again)
    write_replays(again, 2, 0, 80080)                                    # a rescue where a fixture moves is not replayed
    with pytest.raises(ValueError, match="does not ask for"):
        c.analyse(root, again)


def test_no_rescue_needs_no_replay(tmp_path):
    make(tmp_path / "run", 10, first={(2, 0): 1})
    (tmp_path / "again").mkdir()
    r = c.analyse(tmp_path / "run", tmp_path / "again")
    assert r["replays"] == [] and r["section4"]["text"].startswith("not contradicted: 0 of 5")
    write_replays(tmp_path / "again", 0, 0, 80000)
    with pytest.raises(ValueError, match="does not ask for"):
        c.analyse(tmp_path / "run", tmp_path / "again")


# ---- continuing run 1 -----------------------------------------------------------------------------------------------

@pytest.fixture
def continued(tmp_path):
    """Run 1's real P1 and reruns, with made-up harness sessions and draws (none succeeds) at a later commit."""
    root = tmp_path / "run"
    shutil.copytree(c.RUN1_BASE, root)
    first = json.loads((root / "p1/task_0/provenance.jsonl").read_text().splitlines()[0])
    packages, policy = first["packages"], first["settings"]["policy_path"]
    for k, (job, commit) in enumerate((("a", c.RUN1_COMMIT), ("b", c.RUN1_COMMIT), ("a", "d" * 40))):
        tx.harness_job(root, k // 2, job)
        _edit(root / f"harness/session{k // 2}/{job}/provenance.jsonl", git_commit=commit, packages=packages)
    order = c.m.screen_order(root)
    for t, s in order:
        for part in (1, 2):
            write_part(root, order, t, s, part, 0)
            _edit(a.screen_dir(root, t, s, part) / "provenance.jsonl", git_commit="d" * 40, packages=packages)
    for f in root.rglob("provenance.jsonl"):
        if f.relative_to(root).parts[0] in ("harness", "p2"):
            _edit(f, policy_path=policy)
    return root


def test_the_real_run_1_is_continued_at_a_later_commit(continued):
    r = c.analyse(continued)
    assert r["provenance"]["commit"] == f"{'d' * 40} (P1 and reruns: {c.RUN1_COMMIT})"
    assert r["p1"]["successes"] == 270 and r["census"]["failed"] == r["census"]["at_0_of_32"] == 30
    by = {st: [(d["task"], d["state"]) for d in r["states"] if d["rerun_800"] == st] for st in ("slow", "not repeated", "failed")}
    assert by["slow"] == [(0, 6), (0, 28)] and len(by["failed"]) == 20   # run 1's reruns, as recorded on 2026-12-27
    assert sorted(by["not repeated"]) == [(2, 5), (3, 2), (3, 12), (3, 13), (3, 23), (8, 3), (8, 7), (9, 19)]


def test_run_1_alone_passes_its_gates(tmp_path):
    root = tmp_path / "run"
    shutil.copytree(c.RUN1_BASE, root)
    assert len(c.gate(root, "p1")[0]["screen"]) == 30 and c.gate(root, "slow")[0]["slow"]["2/5"] == "not repeated"


@pytest.mark.parametrize("folder, commit", [("p1/task_4", "d" * 40), ("slow/task_2/state5", "d" * 40),
                                            ("p2/task_0/screen1/state6", None), ("harness/session1/a", "e" * 40)])
def test_a_wrong_mix_of_commits_is_refused(continued, folder, commit):
    _edit(continued / folder / "provenance.jsonl", git_commit=commit or c.RUN1_COMMIT)
    with pytest.raises(ValueError, match="provenance: "):
        c.check_provenance(continued)


def test_two_commits_without_run_1s_are_refused(tmp_path):
    make(tmp_path, 10)
    _edit(tmp_path / "p2/task_0/screen1/state0/provenance.jsonl", git_commit="e" * 40)
    with pytest.raises(ValueError, match="only run 1's and one later commit"):
        c.check_provenance(tmp_path)


def test_other_files_than_run_1s_are_refused(continued):
    f = continued / "slow/task_2/state5/per_episode_base.csv"
    good = f.read_bytes()
    f.write_bytes(good.replace(b"315", b"316"))
    with pytest.raises(ValueError, match="not run 1's P1 and reruns: slow/task_2/state5/per_episode_base.csv"):
        c.check_provenance(continued)
    f.write_bytes(good.replace(b"\r\n", b"\n"))                          # git may change the line ends
    c.check_provenance(continued)
    prov = continued / "p1/task_3/provenance.jsonl"                      # the provenance is compared too
    text = prov.read_text()
    _edit(prov, note="x")
    with pytest.raises(ValueError, match="not run 1's P1 and reruns: p1/task_3/provenance.jsonl"):
        c.check_provenance(continued)
    prov.write_text(text)
    c.check_provenance(continued)
    shutil.rmtree(f.parent)
    with pytest.raises(ValueError, match="not run 1's P1 and reruns"):
        c.check_provenance(continued)


def test_the_committed_result_reproduces():
    base = c.RUN1_BASE.parent
    r = c.analyse(base / "run1", base / "run1_replays")
    assert c.format_report(r) + "\n" == (base / "run1/xvla_census_report.txt").read_text()
    assert (r["census"]["at_0_of_32"], r["census"]["failed"], r["rule"]["kind"]) == (4, 30, "most are rescued")
    assert len(r["section4"]["confirmed"]) == 8 and r["section4"]["failed"] == 11


# ---- refusals -------------------------------------------------------------------------------------------------------

ROW = "0,81000,0,0,520\n"                                                # draw 80000 of 0/0


@pytest.mark.parametrize("old, new, match", [
    (ROW + "0,81001,0,0,520\n", "0,81000,0,1,81001,0,0,520\n", "the row '0,81000,0,1,81001,0,0,520'"),  # cut off, then joined
    (ROW, "0,81000,0,1,81001\n", "steps 81001"), (ROW, "0,81000,0,0,521\n", "steps 521"), (ROW, "0,81000,0,0,0\n", "steps 0"),
    (ROW, "0,81000,0,2,520\n", "success 2"), (ROW, "0,81000,0,0,\n", "the row"), (ROW, "0,81000,0,0\n", "the row"),
    (ROW, "1,81000,0,0,520\n", r"another task's rows \(1\)"), (ROW, "\n" + ROW, "the row ''"),
    ("0,81007,0,0,520\n", "0,81007,0,0,520", "empty or cut off"), ("0,81007,0,0,520\n", "0,81007,0,0,52", "empty or cut off"),
    ("task_id,", "", "empty or cut off"), (None, "", "empty or cut off")])
def test_a_damaged_draw_file_stops_every_gate_and_is_named(tmp_path, old, new, match):
    make(tmp_path, 10)
    f = a.screen_dir(tmp_path, 0, 0, 1) / "per_episode_sampled_state0.csv"
    good = f.read_text()
    assert old is None or good.count(old) == 1
    f.write_text("" if old is None else good.replace(old, new))
    for which in ("harness", "second"):                                  # already before the resumed job could append
        with pytest.raises(ValueError, match=match) as e:
            c.gate(tmp_path, which)
        assert str(f) in str(e.value) and "delete its folder" in str(e.value)
    with pytest.raises(ValueError, match=match):
        c.analyse(tmp_path)


def test_whole_files_at_the_limits_pass(tmp_path):
    make(tmp_path, 10, slow={(4, 0): (1, 800)})
    f = a.screen_dir(tmp_path, 0, 0, 1) / "per_episode_sampled_state0.csv"
    f.write_text(f.read_text().replace(ROW, "0,81000,0,0,1\n"))
    c.gate(tmp_path, "second")
    f.write_text("".join(f.read_text().splitlines(keepends=True)[:4]))   # an unfinished file with whole rows can be resumed
    assert c.gate(tmp_path, "harness")[1]
    with pytest.raises(ValueError, match="finish the run"):
        c.gate(tmp_path, "second")


@pytest.mark.parametrize("folder", ["p2/task_5/screen1/state0", "p2/task_5/screen2/state0", "slow/task_5/state0", "harness/session0/a"])
@pytest.mark.parametrize("damage", ["missing", "empty", "cut", "stray"])
def test_results_without_whole_provenance_are_refused(tmp_path, folder, damage):
    make(tmp_path, 10)
    f = tmp_path / folder / "provenance.jsonl"
    if damage == "missing":
        f.unlink()
    else:
        f.write_text({"cut": f.read_text()[:40], "empty": "", "stray": f.read_text() + "1\n"}[damage])
    with pytest.raises(ValueError, match="no provenance" if damage == "missing" else "empty or cut-off provenance") as e:
        c.gate(tmp_path, "harness")
    assert str(tmp_path / folder) in str(e.value)


def test_a_set_aside_harness_may_be_cut_off(tmp_path):
    make(tmp_path, 10)
    d = tmp_path / "harness/_aborted_session1/a"
    shutil.copytree(tmp_path / "harness/session0/a", d)
    (d / "per_episode_base.csv").write_text("task_id,se")
    assert c.gate(tmp_path, "harness")[1]


def test_a_cut_off_replay_is_refused(rescued):
    root, again = rescued
    f = c.replay_dir(again, 6, 0, "draw", 1) / "per_episode_sampled_state0.csv"
    f.write_text(f.read_text().rstrip("\r\n"))
    with pytest.raises(ValueError, match="empty or cut off"):
        c.analyse(root, again)


def test_an_unfinished_screen_is_refused(tmp_path):
    make(tmp_path, 10)
    shutil.rmtree(a.screen_dir(tmp_path, 6, 0, 2))
    with pytest.raises(ValueError, match="screen2 6/0 has not run"):
        c.analyse(tmp_path)
    shutil.rmtree(a.screen_dir(tmp_path, 6, 0, 1))
    with pytest.raises(ValueError, match="screen1 6/0 has not run"):
        c.analyse(tmp_path)


@pytest.mark.parametrize("extra", ["slow", "screen1", "screen2"])
def test_a_folder_outside_the_rule_is_refused(tmp_path, extra):
    order = make(tmp_path, 10, first={(6, 0): 1})
    if extra == "slow":
        write_slow(tmp_path, 0, 9)
    elif extra == "screen1":
        write_search(a.screen_dir(tmp_path, 0, 9, 1), 0, 9, "sampled", {85000: 0})
    else:
        write_part(tmp_path, order, 6, 0, 2, 0)                          # 24 more draws where one of the 8 succeeded
    with pytest.raises(ValueError, match="does not ask for"):
        c.analyse(tmp_path)


@pytest.mark.parametrize("folder, field, value, match", [
    ("slow/task_0/state0", "max_steps", 520, "max_steps"),
    ("p2/task_0/screen1/state0", "max_steps", 800, "max_steps"),
    ("p1/task_0", "max_steps", 800, "max_steps"),
    ("slow/task_0/state0", "seeds", "71001", "eval_noise_selection settings"),
    ("slow/task_0/state0", "init_states", "1", "eval_noise_selection settings"),
    ("p2/task_0/screen1/state0", "family", "repeat", "screen settings"),
    ("p2/task_0/screen2/state0", "rename_map", {"a": "b"}, "rename_map"),
    ("p2/task_0/screen2/state0", "n_action_steps", 30, "n_action_steps")])
def test_wrong_settings_are_refused(tmp_path, folder, field, value, match):
    make(tmp_path, 10)
    f = tmp_path / folder / "provenance.jsonl"
    r = json.loads(f.read_text())
    r["settings"][field] = value
    f.write_text(json.dumps(r) + "\n")
    with pytest.raises(ValueError, match=match):
        c.analyse(tmp_path)


def test_relative_control_and_p3_folders_are_refused(tmp_path):
    make(tmp_path, 10)
    f = tmp_path / "p2/task_3/screen1/state0/provenance.jsonl"
    good = f.read_text()
    f.write_text(json.dumps({**json.loads(good), "control_mode": "relative"}) + "\n")
    with pytest.raises(ValueError, match="control_mode"):
        c.gate(tmp_path, "slow")
    f.write_text(good)
    for rel in ("p3/task_0/repeat/state0_block0", "p2/task_0/scene"):
        d = tmp_path / rel
        write_prov(d, tpm.search_settings(0, 0, "repeat", [90000]))
        with pytest.raises(ValueError, match="unexpected folder"):
            c.analyse(tmp_path)
        shutil.rmtree(d)
    c.analyse(tmp_path)


def test_main_writes_the_report_and_the_table(tmp_path, capsys):
    make(tmp_path / "run", 10, first={(2, 0): 3})
    out, table = tmp_path / "r.txt", tmp_path / "t.csv"
    assert c.main(["--root", str(tmp_path / "run"), "--out", str(out), "--table", str(table)]) == 0
    assert "READING: most survive" in out.read_text()                    # 9 of 10: p = 11/1024
    assert json.loads(Path(f"{out}.json").read_text())["census"]["at_0_of_32"] == 9
    rows = list(csv.DictReader(open(table)))
    assert len(rows) == 10 and rows[2] == {"task": "2", "state": "0", "successes": "3", "draws": "8", "rerun_800": "failed"}


def test_the_design_file_agrees_with_the_rule():
    sys.path.insert(0, str(a.REPO_ROOT / "week6" / "xvla_third_vla"))
    import census_design as d
    for n in (8, 15, 27, 40, 57):
        k = d.threshold(n)
        assert c.rule(k, n)["reading"].startswith("most survive") and not c.rule(k - 1, n)["reading"].startswith("most survive")
        assert c.rule(n - k, n)["reading"].startswith("most are rescued")


# ---- check_step5a.py ------------------------------------------------------------------------------------------------

def run_step5a(monkeypatch, scale, argv=(), ignore_seed=False):
    """check_step5a.main on a fake policy whose chunk moves by ``scale`` x the noise."""
    import check_step5a
    import torch
    import vla_core.envs as envs
    import vla_core.policy as policy_mod
    chunk_size, dim = 6, 4

    class Model:
        config = SimpleNamespace(chunk_size=chunk_size, max_action_dim=dim)

        def sample_noise(self, shape, device):
            return torch.randn(shape, device=device)

        def sample_actions(self, images, img_masks, lang_tokens, lang_masks, state, noise=None):
            if noise is None:
                noise = self.sample_noise((1, chunk_size, dim), state.device)
                noise = torch.zeros_like(noise) if ignore_seed else noise
            return scale * noise

    class Base:
        def __init__(self):
            self.policy = SimpleNamespace(model=Model(), config=Model.config, queue=[])

        def reset(self):
            self.policy.queue.clear()

        def act(self, obs, task):
            if not self.policy.queue:
                s = torch.zeros(1, 8)
                self.policy.queue.extend(self.policy.model.sample_actions(None, None, None, None, s)[0])
            return self.policy.queue[0]

    monkeypatch.setitem(sys.modules, "robosuite_mujoco_patch", SimpleNamespace())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(envs, "libero_env_config", lambda *a_, **k: None)
    monkeypatch.setattr(envs, "make_libero_env", lambda cfg: SimpleNamespace(task_description="t", close=lambda: None))
    monkeypatch.setattr(envs, "reset_to_init_state", lambda env, i, seed: ({}, {}))
    monkeypatch.setattr(policy_mod, "load_base_policy", lambda *a_, **k: Base())
    monkeypatch.setattr(policy_mod, "policy_control_mode", lambda p: "relative")
    monkeypatch.setattr(policy_mod, "action_queue", lambda p: p.queue)
    return check_step5a.main(list(argv))


def test_step5a_threshold(monkeypatch, capsys):
    assert run_step5a(monkeypatch, 1.0) == 0                             # the other VLAs' default is unchanged
    assert "sampled: two torch seeds give different chunks" in capsys.readouterr().out
    # a chunk that moves by about 0.0005, as X-VLA's: fails at the default, passes at the README's 0.0001
    assert run_step5a(monkeypatch, 2e-4) == 1
    out = capsys.readouterr().out
    assert "FAIL full: another noise changes the chunk" in out and "(more than 0.001 needed)" in out
    run_step5a(monkeypatch, 2e-4, ["--min_noise_change", "0.0001"])
    out = capsys.readouterr().out
    assert "ok   full: another noise changes the chunk" in out and "(more than 0.0001 needed)" in out


def test_step5a_catches_a_noise_that_never_arrives(monkeypatch, capsys):
    assert run_step5a(monkeypatch, 0.0, ["--min_noise_change", "0.0001"]) == 1
    out = capsys.readouterr().out
    assert "FAIL full: another noise changes the chunk" in out and "FAIL sampled: two torch seeds" in out
    assert run_step5a(monkeypatch, 1.0, ignore_seed=True) == 1
    assert "FAIL sampled: two torch seeds" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        run_step5a(monkeypatch, 1.0, ["--min_noise_change", "0"])
