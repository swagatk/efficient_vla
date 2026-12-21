"""noise_reachability/analyze_pi0_rest.py: README "Second VLA: pi0, the rest of the screen". Known answers on the
committed P1 run 1 (order, the first 40 = run 1's screened states, the 113, their ids) and run 1's report; a fake run
(a fake P1 with sha checks off): the second part's cap, eligibility, selection, P3 and the rule, refusals, gates."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "noise_reachability"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_pi0_main as a  # noqa: E402
import analyze_pi0_rest as m  # noqa: E402
import stratified_tests as st  # noqa: E402
from test_analyze_pi0_main import write_arms, write_harness, write_p1, write_prov, write_scene, write_search  # noqa: E402


# ---- the committed files ------------------------------------------------------------------------------------------

def test_the_full_order_extends_run_1():
    order = m.full_order()
    assert len(order) == 153 and len(set(order)) == 153
    assert order[:40] == a.screen_order(m.RUN1)                           # run 1's capped order
    run1 = sorted((int(p.parts[-3].split("_")[1]), int(p.name[5:])) for p in m.RUN1.glob("p2/task_*/screen1/state*"))
    assert sorted(order[:40]) == run1                                     # what run 1 actually screened
    rest = m.rest(order)
    assert len(rest) == 113 and not set(rest) & set(order[:40])
    assert {t: sum(x == t for x, _ in rest) for t in a.TASKS} == {0: 17, 1: 7, 2: 4, 3: 7, 4: 17, 5: 6, 6: 17, 7: 17,
                                                                 8: 17, 9: 4}
    p1 = m.p1_rows()
    assert sum(p1.values()) == 147 and all(p1[k] == 0 for k in order)
    # P1's failed states: task 0 0, 2, 4, 5, 6, ...; task 1 6, 8, 9, 10, 13, ...: the fifth of each comes first
    assert rest[:3] == [(0, 6), (1, 13), (2, 18)]


def test_ids_are_new_and_below_p3():
    order = m.full_order()
    rest = m.rest(order)
    ids = [i for t, s in rest for part in (1, 2) for i in a.screen_ids(order, t, s, part)]
    run1 = [i for t, s in order[:40] for part in (1, 2) for i in a.screen_ids(order, t, s, part)]
    assert min(ids) == 81600 and max(ids) == 86111 and len(set(ids)) == 113 * 32
    assert max(run1) < min(ids) and max(ids) < a.ARM_ID_BASE
    assert a.screen_ids(order, *rest[0], 1) == list(range(81600, 81608))
    assert a.screen_ids(order, *rest[0], 2) == list(range(81608, 81632))


def test_run_1_screen_from_its_report():
    assert m.run1_screen() == {"screened": 40, "second": 4, "eligible": 0}


def test_a_changed_committed_file_is_refused(tmp_path):
    shutil.copytree(m.RUN1 / "p1", tmp_path / "p1")
    m.p1_rows(tmp_path)                                                   # an exact copy passes
    f = a.p1_file(tmp_path, 3)
    f.write_text(f.read_text().replace("\n3,", "\n3,", 1) + "\n")
    with pytest.raises(ValueError, match="not the committed file"):
        m.p1_rows(tmp_path)
    rep = tmp_path / "rep.json"
    rep.write_text((m.RUN1 / "pi0_report.txt.json").read_text() + " ")
    with pytest.raises(ValueError, match="not the committed file"):
        m.run1_screen(rep)
    assert m.P1_SHA256[3] == hashlib.sha256(a.p1_file(m.RUN1, 3).read_bytes()).hexdigest()


# ---- a fake run (fake P1: states 0-16 of every task fail, 170; positions 0-39 are states 0-3) --------------------

_FULL_ORDER = m.full_order


def fake_order(p1_root):
    return _FULL_ORDER(p1_root, sha=None)


def write_rest(root, order, zero_first=(), hits_second=None):
    """Screen part 1 on every rest state (1 hit unless in zero_first), part 2 on second_states (hits default 0)."""
    hits_second = hits_second or {}
    for t, s in m.rest(order):
        ids = a.screen_ids(order, t, s, 1)
        h = 0 if (t, s) in zero_first else 1
        write_search(a.screen_dir(root, t, s, 1), t, s, "sampled", {k: int(i < h) for i, k in enumerate(ids)})
    for t, s in m.second_states(root, order):
        ids = a.screen_ids(order, t, s, 2)
        h = hits_second.get((t, s), 0)
        write_search(a.screen_dir(root, t, s, 2), t, s, "sampled", {k: int(i < h) for i, k in enumerate(ids)})


@pytest.fixture
def p1(tmp_path):
    d = tmp_path / "p1run"
    write_p1(d)
    return d


def analyse(root, p1_root, **kw):
    return m.analyse(root, p1_root=p1_root, sha=None, **kw)


ZERO = [(0, 4), (1, 4), (2, 4), (5, 4), (8, 4), (0, 5)]          # at 0 of 8; (2, 4) is hit in part 2
SEL = [(0, 4), (1, 4), (5, 4), (8, 4), (0, 5)]                   # rounds: task 0's lowest, 1, 5, 8, then task 0 again


@pytest.fixture
def run(tmp_path, p1):
    root = tmp_path / "run"
    write_harness(root)
    order = fake_order(p1)
    write_rest(root, order, ZERO, {(2, 4): 1})
    for t, s in SEL:
        write_scene(root, t, s)
    return root


def test_second_part_eligible_and_selection(run, p1):
    order = fake_order(p1)
    assert len(order) == 170 and m.rest(order)[0] == (0, 4)
    assert m.second_states(run, order) == ZERO
    assert m.eligible(run, order) == [(0, 4), (1, 4), (5, 4), (8, 4), (0, 5)]
    assert m.selection(run, order) == (SEL, None)


def test_second_part_is_capped_at_40(tmp_path, p1):
    order = fake_order(p1)
    zero = m.rest(order)[:41]
    root = tmp_path / "cap"
    write_rest(root, order, zero)
    assert m.second_states(root, order) == zero[:40]
    assert m.zero_of_8(root, order) == zero and m.MAX_SECOND == 40
    for t, s in zero[:40]:
        ids = a.screen_ids(order, t, s, 2)                              # one success each: none eligible
        write_search(a.screen_dir(root, t, s, 2), t, s, "sampled", {k: int(k == ids[0]) for k in ids})
    write_harness(root)
    r, _ = analyse(root, p1)
    assert r["at_0_of_8"]["this_run"] == [41, 130] and r["at_0_of_32"]["this_run"] == [0, 130]   # the cap is not a count
    text = m.format_report(r)
    assert "(the last 1 not given the second part: cap 40)" in text and r["at_0_of_32"]["not_asked"] == 1
    assert ("eligible counts are lower bounds: 1 states at 0 of 8 were past the cap of 40 and not asked; eligible 0-1 "
            "of 130 in this run, 0-1 of 170 with run 1") in text


def test_unfinished_screen_is_refused(tmp_path, p1):
    order = fake_order(p1)
    root = tmp_path / "r"
    write_rest(root, order, ZERO)
    shutil.rmtree(a.screen_dir(root, 9, 16, 1))                           # the last rest state
    with pytest.raises(ValueError, match=r"screen1 9/16 has not run"):
        m.second_states(root, order)
    write_rest(root, order, ZERO)
    shutil.rmtree(a.screen_dir(root, 5, 4, 2))
    with pytest.raises(ValueError, match=r"screen2 5/4 has not run"):
        m.eligible(root, order)


def test_run_1_positions_are_not_screened_again(tmp_path, p1):
    """A state at 0 of 8 among positions 0-39 (run 1's) does not enter this run's second part."""
    order = fake_order(p1)
    root = tmp_path / "r"
    write_rest(root, order)
    t, s = order[0]
    write_search(a.screen_dir(root, t, s, 1), t, s, "sampled", {k: 0 for k in a.screen_ids(order, t, s, 1)})
    assert m.second_states(root, order) == []


def test_selection_waits_for_a_scene_check_and_passes_over_a_moving_body(tmp_path, p1):
    order = fake_order(p1)
    root = tmp_path / "r"
    write_rest(root, order, ZERO, {(2, 4): 1})
    write_scene(root, 0, 4)
    assert m.selection(root, order) == ([(0, 4)], (1, 4))
    write_scene(root, 1, 4, {"basket_1_main": 0.01})                    # task 1: nothing may move
    write_scene(root, 5, 4)
    assert m.selection(root, order) == ([(0, 4), (5, 4)], (8, 4))


def test_selection_stops_at_8(tmp_path, p1):
    order = fake_order(p1)
    zero = [(t, 4) for t in a.TASKS]                                     # 10 eligible, one per task
    root = tmp_path / "r"
    write_rest(root, order, zero)
    for t, s in zero[:8]:
        write_scene(root, t, s)
    chosen, pending = m.selection(root, order)
    assert chosen == zero[:8] and pending is None


def test_full_run_with_p3_and_the_exact_test(run, p1):
    write_arms(run, SEL, {"repeat": [3, 0, 2, 1, 4], "sampled": [0, 0, 0, 1, 0]})
    r, eps = analyse(run, p1)
    strata = [(x, 40, y, 40) for x, y in zip([3, 0, 2, 1, 4], [0, 0, 0, 1, 0])]
    assert r["rule"]["p"] == st.exact_stratified_greater(strata) and r["rule"]["passes"]
    assert r["selected"] == [list(k) for k in SEL] and len(eps) == 5 * 2 * 40
    assert r["at_0_of_8"]["this_run"] == [6, 130] and r["at_0_of_8"]["with_run1"] == [10, 170]
    assert r["at_0_of_32"]["this_run"] == [5, 130] and r["at_0_of_32"]["with_run1"] == [5, 170]
    assert r["at_0_of_32"]["interval"] == list(a.clopper_pearson(5, 130))
    text = m.format_report(r)
    assert "screen: 130 states (positions 40-169); at 0 of 8: 6/130" in text
    assert "with run 1's 40: at 0 of 8 10/170" in text and "eligible 5/170" in text
    assert "selected after the scene check: 0/4, 1/4, 5/4, 8/4, 0/5" in text
    assert "pooled: repeat 10/200, sampled 1/200" in text and "lower bounds" not in text
    assert text.splitlines()[-1] == "READING: passes: constant noise found by search also solves resistant states of pi0"


def test_three_selected_is_not_read(tmp_path, p1):
    order = fake_order(p1)
    root = tmp_path / "r"
    write_harness(root)
    write_rest(root, order, [(0, 4), (1, 4), (3, 4)])
    for k in [(0, 4), (1, 4), (3, 4)]:
        write_scene(root, *k)
    r, eps = analyse(root, p1)
    assert r["reading"] == "not read: 3 selected states (< 4)" and eps == {} and r["per_state"] == {}
    assert m.format_report(r).splitlines()[-1] == "READING: not read: 3 selected states (< 4)"


def test_no_state_at_zero_is_not_read(tmp_path, p1):
    root = tmp_path / "r"
    write_harness(root)
    write_rest(root, fake_order(p1))
    r, _ = analyse(root, p1)
    assert r["second"] == [] and r["reading"] == "not read: 0 selected states (< 4)"
    assert "at 0 of 8: none; eligible: none; selected after the scene check: none" in m.format_report(r)


def test_a_missing_scene_check_or_p3_block_is_refused(run, p1):
    (run / "p2" / "task_8" / "scene" / "scene_state4.json").unlink()
    with pytest.raises(ValueError, match=r"scene check of \(8, 4\) is missing"):
        analyse(run, p1)
    write_scene(run, 8, 4)
    write_arms(run, SEL, {"repeat": [0] * 5, "sampled": [0] * 5})
    shutil.rmtree(a.arm_file(run, 0, 5, "sampled", 3).parent)
    with pytest.raises(ValueError, match="sampled on 0/5: not every block"):
        analyse(run, p1)


def test_harness_failure_stops_before_the_screen(run, p1):
    write_harness(run, 1, flip=("repeat", 0))
    r, eps = analyse(run, p1)
    assert r["reading"].startswith("not read: the harness reproduced") and "selected" not in r and eps == {}


def test_provenance_refuses_a_p1_folder_and_keeps_pi0s_checks(run, p1):
    write_p1(run)
    with pytest.raises(ValueError, match="a P1 folder"):
        m.check_provenance(run)
    shutil.rmtree(run / "p1")
    m.check_provenance(run)
    write_prov(a.screen_dir(run, 0, 4, 1), {"task_id": 0, "init_state": 4, "family": "sampled"}, gpus=["Tesla T4"])
    with pytest.raises(ValueError, match="GPUs"):
        m.check_provenance(run)


def test_pi0_main_default_check_is_unchanged(tmp_path):
    root = tmp_path / "r"
    write_harness(root)
    write_p1(root)
    assert a.check_provenance(root)["records"] == 13                     # pi0's own runs still accept p1/


# ---- main ---------------------------------------------------------------------------------------------------------

def test_gate_screen_on_the_committed_p1(tmp_path, capsys):
    root = tmp_path / "r"
    write_harness(root)
    assert m.main(["--root", str(root), "--gate", "screen", "--out", str(tmp_path / "s.json")]) == 0
    g = json.loads((tmp_path / "s.json").read_text())
    assert len(g["screen"]) == 113 and g["screen"][0] == [0, 6]
    assert g["screen1"]["0/6"] == "81600-81607" and g["screen2"]["0/6"] == "81608-81631"
    assert m.main(["--root", str(root), "--gate", "harness", "--out", str(tmp_path / "h.json")]) == 0
    assert json.loads((tmp_path / "h.json").read_text())["passes"] is True
    write_harness(root, 1, flip=("base", 1))
    assert m.main(["--root", str(root), "--gate", "harness"]) == 1


def test_main_report_and_table(run, p1, tmp_path, monkeypatch, capsys):
    write_arms(run, SEL, {"repeat": [3, 0, 2, 1, 4], "sampled": [0, 0, 0, 1, 0]})
    monkeypatch.setattr(m, "full_order", lambda *x, **k: fake_order(p1))
    out, table = tmp_path / "rep.txt", tmp_path / "t.csv"
    assert m.main(["--root", str(run), "--out", str(out), "--table", str(table)]) == 0
    assert out.read_text().splitlines()[-1].startswith("READING: passes")
    assert json.loads(Path(str(out) + ".json").read_text())["selected"][0] == [0, 4]
    assert len(table.read_text().splitlines()) == 1 + 400
    assert m.main(["--root", str(run), "--gate", "second"]) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == {"second": [list(k) for k in ZERO]}
    assert m.main(["--root", str(run), "--gate", "select"]) == 0
    sel = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert sel["selected"] == [list(k) for k in SEL] and sel["pending_scene"] is None
    assert sel["blocks"]["0/4"][0] == "90000-90009" and sel["blocks"]["0/5"][3] == "90430-90439"


def test_run_1_counts_need_its_cap_unreached(tmp_path):
    r = json.loads((m.RUN1 / "pi0_report.txt.json").read_text())
    r["second"] = [[0, i] for i in range(20)]
    f = tmp_path / "r.json"
    f.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="reached its cap of 20"):
        m.run1_screen(f, sha=None)
    r["second"] = r["second"][:19]
    f.write_text(json.dumps(r))
    assert m.run1_screen(f, sha=None)["second"] == 19


def test_combined_counts_and_their_intervals(run, p1, tmp_path):
    """With a run-1 report that had 2 eligible: the combined counts add run 1's, and the intervals are of the sums."""
    r1 = json.loads((m.RUN1 / "pi0_report.txt.json").read_text())
    r1["eligible"] = [[9, 4], [7, 2]]
    f = tmp_path / "r1.json"
    f.write_text(json.dumps(r1))
    write_arms(run, SEL, {"repeat": [3, 0, 2, 1, 4], "sampled": [0, 0, 0, 1, 0]})
    r, _ = analyse(run, p1, run1_report=f, run1_sha=None)
    assert r["at_0_of_32"]["with_run1"] == [7, 170] and r["at_0_of_32"]["with_run1_interval"] == list(a.clopper_pearson(7, 170))
    assert r["at_0_of_8"]["with_run1_interval"] == list(a.clopper_pearson(10, 170))
    assert r["at_0_of_8"]["interval"] == list(a.clopper_pearson(6, 130))
    text = m.format_report(r)
    lo, hi = a.clopper_pearson(6, 130)
    assert f"at 0 of 8: 6/130 ({100 * lo:.1f}-{100 * hi:.1f}%); eligible (0 of 32): 5/130 (" in text
    assert m._pct((0.25, 0.5)) == "25.0-50.0%"
    assert "  0/4: repeat 3/40, sampled 0/40" in text and "  8/4: repeat 1/40, sampled 1/40" in text


def test_four_selected_runs_p3(tmp_path, p1):
    order = fake_order(p1)
    four = [(0, 4), (1, 4), (3, 4), (4, 4)]
    root = tmp_path / "r"
    write_harness(root)
    write_rest(root, order, four)
    for k in four:
        write_scene(root, *k)
    write_arms(root, four, {"repeat": [1, 1, 1, 1], "sampled": [1, 1, 1, 1]})
    r, eps = analyse(root, p1)
    assert r["rule"]["read"] is True and len(eps) == 4 * 2 * 40 and r["reading"].startswith("fails")
