"""noise_reachability/analyze_xvla_census.py: README "Diagnostic: X-VLA's base run and census". The reading at its edges
(against scipy), the uncapped second part, the 800-step reruns, the subsets, the committed results of the other VLAs, and
refusals; and check_step5a.py's --min_noise_change on a fake policy."""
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
    q = c.section4(sorted(res), res)
    assert (q["failed"], q["rescued"]) == (10, []) and q["text"].startswith("not contradicted: 0 of 10")
    assert c.rule(10, 40)["kind"] == "most are rescued"
    for t in (0, 1, 4, 6, 7):                                            # one rescue there is enough, in either part
        for hit in ((1, 8), (1, 32)):
            q = c.section4(sorted(res), {**res, (t, 1): hit})
            assert q["rescued"] == [[t, 1]] and q["text"].startswith("withdraw it or limit it to one chunk: 1 of 10")
    assert c.section4(sorted(moving), res)["text"].startswith("not tested")


# ---- the whole analysis ---------------------------------------------------------------------------------------------

def test_known_run(tmp_path):
    # 20 failures: states 0 and 1 of every task. 0/0 and 3/1 rescued in the first 8, 2/0 and 8/0 in the next 24: 16 of 20.
    order = make(tmp_path, first={(0, 0): 2, (3, 1): 8}, second={(2, 0): 1, (8, 0): 24},
                 slow={(4, 0): (1, 521), (9, 1): (1, 520), (0, 0): (1, 800)})
    assert order[:11] == [(t, 0) for t in range(10)] + [(0, 1)] and len(order) == 20
    r = c.analyse(tmp_path)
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
    assert "SEC. 4 SENTENCE: withdraw it or limit it to one chunk: 1 of 10" in text and "(0/0)" in text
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
    for which in ("harness", "p1", "slow", "second"):                    # every gate of a sound run lets it go on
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


# ---- the reruns -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("task, y, steps, want", [
    (0, 0, 800, "failed"), (0, 1, 521, "slow"), (0, 1, 800, "slow"), (3, 1, 520, "not repeated"),
    (8, 1, 300, "not repeated"), (9, 1, 521, "slow"), (0, 1, 520, None), (2, 1, 520, None), (5, 1, 200, None),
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


# ---- refusals -------------------------------------------------------------------------------------------------------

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
