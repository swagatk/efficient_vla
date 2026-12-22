"""noise_reachability/analyze_smolvla_census.py: README "Diagnostic: SmolVLA's census on pi0's rule". Gate edges, the
uncapped screen and the capped second part, the census and its bounds, selection, P3 and the rule, the within-run
harness, provenance (SmolVLA's revision and rename map), the committed pi0/pi0.5 census and P1, gates and report."""
import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "noise_reachability"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_pi0_main as a  # noqa: E402
import analyze_smolvla_census as m  # noqa: E402
import stratified_tests as st  # noqa: E402
import test_analyze_pi0_main as tpm  # noqa: E402
from test_analyze_pi0_main import eval_settings, search_settings, write_csv, write_prov, write_scene, write_search  # noqa: E402

POLICY = f"/root/.cache/huggingface/hub/{m.POLICY_REPO_DIR}/snapshots/{m.POLICY_REVISION}"


def smol_record(settings, **over):
    r = {"git_commit": "c" * 40, "git_dirty": False, "git_dirty_noise_reachability": False, "gpus": ["NVIDIA L4"],
         "packages": {"lerobot": "x"}, "settings": {"policy_path": POLICY, "n_action_steps": 10, "max_steps": 520,
                                                    "rename_map": dict(m.RENAME_MAP), **settings}}
    r.update(over)
    return r


@pytest.fixture(autouse=True)
def smolvla_records(monkeypatch):
    monkeypatch.setattr(tpm, "record", smol_record)       # every helper's provenance line is SmolVLA's


def p1_success(t, s):
    return int(s >= 8)    # 22 of 30 per task: 220 of 300 (73%); states 0-7 fail (80)


def write_p1(root, success=p1_success, **over):
    for t in a.TASKS:
        seed = a.p1_seed(t)
        write_csv(a.p1_file(root, t), [(t, seed, s, success(t, s), 300) for s in a.P1_STATES])
        write_prov(a.p1_file(root, t).parent, eval_settings(t, "0-29", str(seed)), **over)


def write_harness(root, session=0, flip=None, name=None, b=None):
    """Both jobs' 3 episodes in a (and b in the first session, unless b is False); ``flip`` = (job_x, index) gets one
    more step."""
    d = Path(root, "harness", name or f"session{session}")
    b = session == 0 if b is None else b
    for job in m.JOBS:
        for x in (m.FIRST, m.SECOND) if b else (m.FIRST,):
            out = [(5, 1000 + k, 0, int(k != 1), (250 if k != 1 else 520) + (1 if flip == (f"{job}_{x}", k) else 0))
                   for k in m.HARNESS_IDS]
            if job == "base":
                write_csv(d / f"base_{x}" / "per_episode_base.csv", out)
                write_prov(d / f"base_{x}", eval_settings(5, "0", "1000-1002"))
            else:
                write_csv(d / f"repeat_{x}" / "per_episode_repeat_state0.csv", out)
                write_prov(d / f"repeat_{x}", search_settings(5, 0, "repeat", [0, 1, 2]))


def write_screen(root, zero_first=(), hits_second=None):
    """Part 1 on every failed state (1 hit unless in zero_first), part 2 on the second-part states (default 0 hits)."""
    hits_second = hits_second or {}
    order = m.screen_order(root)
    for t, s in order:
        ids = a.screen_ids(order, t, s, 1)
        h = 0 if (t, s) in zero_first else 1
        write_search(a.screen_dir(root, t, s, 1), t, s, "sampled", {k: int(i < h) for i, k in enumerate(ids)})
    for t, s in m.second_states(root, order):
        ids = a.screen_ids(order, t, s, 2)
        h = hits_second.get((t, s), 0)
        write_search(a.screen_dir(root, t, s, 2), t, s, "sampled", {k: int(i < h) for i, k in enumerate(ids)})
    return order


def write_arms(root, chosen, successes: dict):
    for e, (t, s) in enumerate(chosen):
        ids = a.arm_ids(e)
        for arm in a.ARMS:
            win = set(ids[:successes[arm][e]])
            for bl_no, bl in enumerate(a.blocks(ids)):
                write_search(a.arm_file(root, t, s, arm, bl_no).parent, t, s, arm, {k: int(k in win) for k in bl})


OTHERS_C = {"pi0": {"failed": 153, "at_0_of_8": 27, "at_0_of_32": 5},
            "pi05": {"failed": 15, "at_0_of_8": 1, "at_0_of_32": 0}}


def analyse(root):
    rows = a.p1_rows(root)
    return m.analyse(root, others={"pi0": rows, "pi05": rows}, others_c=OTHERS_C)


# screen order: state 0 of tasks 0-9, then state 1 of each, ... (80). At 0 of 8: these 6; (2, 0) is hit in part 2.
ZERO = [(0, 0), (1, 0), (2, 0), (5, 0), (8, 0), (0, 1)]
SEL = [(0, 0), (1, 0), (5, 0), (8, 0), (0, 1)]           # rounds: task 0's lowest, 1, 5, 8, then task 0 again


@pytest.fixture
def run(tmp_path):
    root = tmp_path / "run"
    write_harness(root)
    write_p1(root)
    write_screen(root, ZERO, {(2, 0): 1})
    for t, s in SEL:
        write_scene(root, t, s)
    return root


# ---- constants and edges ------------------------------------------------------------------------------------------

def test_gate_band_and_ids_below_p3():
    assert (m.P1_MIN, m.P1_MAX) == (186, 246) and m.MAX_SECOND == 40
    worst = 300 - m.P1_MIN                                                  # most failed states the gate lets through
    assert worst == 114 and a.SCREEN_ID_BASE + a.SCREEN_STRIDE * (worst - 1) + 31 == 84551 < a.ARM_ID_BASE
    assert m.RENAME_MAP == {"observation.images.image": "observation.images.camera1",
                            "observation.images.image2": "observation.images.camera2"}


@pytest.mark.parametrize("k, passes", [(185, False), (186, True), (246, True), (247, False)])
def test_p1_gate_edges(tmp_path, k, passes):
    keys = [(t, s) for t in a.TASKS for s in a.P1_STATES]
    win = set(keys[:k])
    write_p1(tmp_path, success=lambda t, s: int((t, s) in win))
    g = m.p1_gate(tmp_path)
    assert g["successes"] == k and g["passes"] is passes and g["episodes"] == 300


def test_screen_order_is_every_failure_in_rounds(run):
    order = m.screen_order(run)
    assert len(order) == 80 and len(set(order)) == 80
    assert order[:11] == [(t, 0) for t in a.TASKS] + [(0, 1)]
    assert order[-1] == (9, 7)
    assert a.screen_ids(m.screen_order(run), 9, 7, 2) == list(range(80000 + 40 * 79 + 8, 80000 + 40 * 79 + 32))


def test_second_part_eligible_and_selection(run):
    order = m.screen_order(run)
    assert m.zero_of_8(run, order) == ZERO == m.second_states(run, order)
    assert m.eligible(run, order) == SEL
    assert m.selection(run, order) == (SEL, None)


def test_second_part_is_capped_at_40_and_the_census_gives_bounds(tmp_path):
    root = tmp_path / "cap"
    write_p1(root)
    order = m.screen_order(root)
    zero = order[:41]
    write_screen(root, zero)
    assert m.second_states(root, order) == zero[:40] and m.zero_of_8(root, order) == zero
    c = m.census(root, order)
    assert (c["failed"], c["at_0_of_8"], c["at_0_of_32"], c["not_asked"]) == (80, 41, 40, 1)
    write_harness(root)
    for t, s in m.eligible(root, order)[:8]:
        write_scene(root, t, s)
    write_arms(root, m.eligible(root, order)[:8], {"repeat": [0] * 8, "sampled": [0] * 8})
    r, _ = m.analyse(root, others={"pi0": a.p1_rows(root), "pi05": a.p1_rows(root)}, others_c=OTHERS_C)
    text = m.format_report(r)
    assert "the second part's cap (40) left 1 states at 0 of 8 not asked: at 0 of 32 is 40 to 41" in text
    assert "at 0 of 32: 40/80" in text and "(a lower bound: the second part's cap was hit)" in text


def test_census_counts_and_exact_intervals(run):
    order = m.screen_order(run)
    c = m.census(run, order)
    assert (c["failed"], c["at_0_of_8"], c["at_0_of_32"], c["not_asked"]) == (80, 6, 5, 0)
    assert c["interval_0_of_8"] == list(m.clopper_pearson(6, 80))
    assert c["interval_0_of_32"] == list(m.clopper_pearson(5, 80))
    sel = m.selection(run, order)[0]
    write_arms(run, sel, {"repeat": [0] * len(sel), "sampled": [0] * len(sel)})
    r, _ = m.analyse(run, others={"pi0": a.p1_rows(run), "pi05": a.p1_rows(run)}, others_c=OTHERS_C)
    text = m.format_report(r)
    assert "at 0 of 32: 5/80" in text and "lower bound" not in text       # cap not hit: the count is exact


def test_unfinished_screen_is_refused(run):
    order = m.screen_order(run)
    shutil.rmtree(a.screen_dir(run, 9, 7, 1))
    with pytest.raises(ValueError, match=r"screen1 9/7 has not run"):
        m.zero_of_8(run, order)


def test_a_missing_second_part_is_refused(run):
    shutil.rmtree(a.screen_dir(run, 5, 0, 2))
    with pytest.raises(ValueError, match=r"screen2 5/0 has not run"):
        m.eligible(run, m.screen_order(run))


def test_selection_waits_for_a_scene_check_and_passes_over_a_moving_body(run):
    shutil.rmtree(Path(run, "p2", "task_5", "scene"))
    assert m.selection(run, m.screen_order(run)) == ([(0, 0), (1, 0)], (5, 0))
    write_scene(run, 5, 0, moved={"desk_caddy_1_main": 1.0, "plate_1_main": 2.0})
    assert m.selection(run, m.screen_order(run)) == ([(0, 0), (1, 0), (8, 0), (0, 1)], None)


def test_selection_stops_at_8(tmp_path):
    root = tmp_path / "r"
    write_p1(root)
    order = m.screen_order(root)
    write_screen(root, order[:12])
    elig = m.eligible(root, order)
    assert len(elig) == 12
    for t, s in elig:
        write_scene(root, t, s)
    chosen, pending = m.selection(root, order)
    assert chosen == elig[:8] and pending is None


# ---- full runs and the rule ---------------------------------------------------------------------------------------

def test_full_run_with_p3_and_the_exact_test(run):
    write_arms(run, SEL, {"repeat": [3, 2, 0, 4, 1], "sampled": [0, 0, 0, 1, 0]})
    r, eps = analyse(run)
    res = r["rule"]
    strata = [(3, 40, 0, 40), (2, 40, 0, 40), (0, 40, 0, 40), (4, 40, 1, 40), (1, 40, 0, 40)]
    assert res["p"] == st.exact_stratified_greater(strata) and res["passes"] == (res["p"] < 0.05)
    assert res["pooled"] == {"repeat": [10, 200], "sampled": [1, 200]}
    assert r["reading"].startswith("passes: constant noise found by search solves states where SmolVLA fails")
    assert len(eps) == 2 * 5 * 40 and eps[("repeat", 0, 0, 90000)] == (1, 200) and eps[("sampled", 0, 0, 90000)] == (0, 520)
    assert r["census"]["at_0_of_32"] == 5 and r["selected"] == [list(k) for k in SEL]
    text = m.format_report(r)
    assert "census: 80 failed states; at 0 of 8: 6/80" in text and "at 0 of 32: 5/80" in text
    assert "pi0: 153 failed states; at 0 of 8 27; at 0 of 32 5" in text
    assert "  0/0: repeat 3/40, sampled 0/40" in text


def test_a_fail_is_worded_not_shown(run):
    write_arms(run, SEL, {"repeat": [0, 0, 0, 0, 0], "sampled": [1, 0, 2, 0, 0]})
    r, _ = analyse(run)
    assert r["rule"]["p"] == 1 and r["reading"] == "fails: not shown for SmolVLA under pi0's protocol (not 'absent')"


def test_three_selected_is_not_read(tmp_path):
    root = tmp_path / "r"
    write_harness(root)
    write_p1(root)
    write_screen(root, [(0, 0), (1, 0), (2, 0)])
    for k in [(0, 0), (1, 0), (2, 0)]:
        write_scene(root, *k)
    r, eps = analyse(root)
    assert r["reading"] == "not read: 3 selected states (< 4)" and eps == {} and r["per_state"] == {}


def test_four_selected_runs_p3(tmp_path):
    root = tmp_path / "r"
    write_harness(root)
    write_p1(root)
    four = [(0, 0), (1, 0), (2, 0), (3, 0)]
    write_screen(root, four)
    for k in four:
        write_scene(root, *k)
    with pytest.raises(ValueError, match="not every block has run"):
        analyse(root)
    write_arms(root, four, {"repeat": [2, 2, 2, 2], "sampled": [0, 0, 0, 0]})
    r, _ = analyse(root)
    assert r["rule"]["read"] and r["rule"]["passes"]


def test_a_missing_scene_check_is_refused(run):
    shutil.rmtree(Path(run, "p2", "task_8", "scene"))
    with pytest.raises(ValueError, match=r"scene check of \(8, 0\) is missing"):
        analyse(run)


def test_p1_gate_failure_stops_before_the_screen(tmp_path):
    root = tmp_path / "r"
    write_harness(root)
    write_p1(root, success=lambda t, s: int(s >= 15))                       # 150 of 300
    r, _ = analyse(root)
    assert r["reading"] == "not read: P1 150 of 300 is outside 186-246" and "census" not in r


# ---- harness ------------------------------------------------------------------------------------------------------

def test_harness_counts_per_session(run):
    write_harness(run, session=1)
    h = m.harness(run)
    assert h["same"] == {"session0": 6, "session1": 6} and h["passes"] and h["episodes"] == 6
    assert h["reference"]["base"] == {"1000": [1, 250], "1001": [0, 520], "1002": [1, 250]}


@pytest.mark.parametrize("flip", [("base_b", 0), ("repeat_b", 2)])
def test_harness_b_differs_stops(tmp_path, flip):
    write_harness(tmp_path, flip=flip)
    h = m.harness(tmp_path)
    assert h["same"] == {"session0": 5} and not h["passes"]


def test_a_later_session_that_differs_stops_and_is_not_read(run):
    write_harness(run, session=1, flip=("repeat_a", 1))
    h = m.harness(run)
    assert h["same"] == {"session0": 6, "session1": 5} and not h["passes"]
    r, _ = analyse(run)
    assert r["reading"].startswith("not read: the harness repeated") and "p1" not in r


def test_a_later_session_may_not_run_b(run):
    write_harness(run, session=1, b=True)
    with pytest.raises(ValueError, match="only the first session runs b"):
        m.harness(run)


def test_an_aborted_session_counts_nowhere(run):
    write_harness(run, name="_aborted_session1", b=False, flip=("base_a", 0))
    write_harness(run, session=2)
    h = m.harness(run)
    assert h["same"] == {"session0": 6, "session2": 6} and h["aborted"] == ["_aborted_session1"]


def test_harness_refusals(tmp_path):
    with pytest.raises(ValueError, match="no session has run"):
        m.harness(tmp_path)
    write_harness(tmp_path)
    (tmp_path / "harness/session0/repeat_b/per_episode_repeat_state0.csv").unlink()
    with pytest.raises(ValueError, match=r"repeat_b: has 0 of 3 episodes"):
        m.harness(tmp_path)
    write_harness(tmp_path)
    f = tmp_path / "harness/session0/base_a/per_episode_base.csv"
    f.write_text(f.read_text().replace("5,1000", "6,1000"))
    with pytest.raises(ValueError, match="another task's rows"):
        m.harness(tmp_path)


# ---- provenance ---------------------------------------------------------------------------------------------------

def test_provenance_passes_on_a_good_run(run):
    write_arms(run, SEL, {"repeat": [1] * 5, "sampled": [0] * 5})
    p = m.check_provenance(run)
    assert p["commit"] == "c" * 40 and p["records"] > 100


@pytest.mark.parametrize("change, match", [
    ({"settings": {"policy_path": f"/x/models--lerobot--pi0_libero_finetuned_v044/snapshots/{a.POLICY_REVISION}",
                   "n_action_steps": 10, "max_steps": 520, "rename_map": dict(m.RENAME_MAP)}}, "policy"),
    ({"settings": {"policy_path": POLICY, "n_action_steps": 10, "max_steps": 520, "rename_map": {}}}, "rename_map"),
    ({"settings": {"policy_path": POLICY, "n_action_steps": 1, "max_steps": 520, "rename_map": dict(m.RENAME_MAP)}},
     "n_action_steps"),
    ({"gpus": ["Tesla T4"]}, "GPUs"),
    ({"git_dirty": True}, "dirty"),
    ({"git_dirty_noise_reachability": True}, "dirty"),
])
def test_provenance_refusals(tmp_path, change, match):
    write_harness(tmp_path)
    folder = tmp_path / "p1" / "task_0"
    rec = smol_record(eval_settings(0, "0-29", str(a.p1_seed(0))))
    for k, v in change.items():
        if k == "settings":
            rec["settings"].update(v)
        else:
            rec[k] = v
    folder.mkdir(parents=True)
    (folder / "provenance.jsonl").write_text(json.dumps(rec) + "\n")
    with pytest.raises(ValueError, match=match):
        m.check_provenance(tmp_path)


def test_harness_and_p1_settings_are_checked(tmp_path):
    write_harness(tmp_path)
    write_prov(tmp_path / "harness/session0/repeat_a", search_settings(5, 0, "repeat", [0, 1, 3]))
    with pytest.raises(ValueError, match="harness settings"):
        m.check_provenance(tmp_path)
    shutil.rmtree(tmp_path / "harness")
    write_harness(tmp_path)
    write_prov(tmp_path / "harness/session0/base_b", eval_settings(5, "0", "1000-1003"))
    with pytest.raises(ValueError, match="eval_noise_selection settings"):
        m.check_provenance(tmp_path)
    shutil.rmtree(tmp_path / "harness")
    write_harness(tmp_path)
    write_prov(tmp_path / "p1/task_2", eval_settings(2, "0-29", str(a.p1_seed(3))))
    with pytest.raises(ValueError, match="eval_noise_selection settings"):
        m.check_provenance(tmp_path)


def test_an_unexpected_folder_two_commits_or_no_records_are_refused(tmp_path):
    with pytest.raises(ValueError, match="no records"):
        m.check_provenance(tmp_path)
    write_harness(tmp_path)
    write_prov(tmp_path / "harness/session0/sampled", search_settings(5, 0, "sampled", [0, 1, 2]))
    with pytest.raises(ValueError, match="unexpected folder"):
        m.check_provenance(tmp_path)
    shutil.rmtree(tmp_path / "harness")
    write_harness(tmp_path)
    write_prov(tmp_path / "p1/task_0", eval_settings(0, "0-29", str(a.p1_seed(0))), git_commit="d" * 40)
    with pytest.raises(ValueError, match="commits"):
        m.check_provenance(tmp_path)


def test_packages_or_policy_paths_that_change_are_refused(tmp_path):
    write_harness(tmp_path)
    write_prov(tmp_path / "p1/task_0", eval_settings(0, "0-29", str(a.p1_seed(0))), packages={"lerobot": "y"})
    with pytest.raises(ValueError, match="packages changed"):
        m.check_provenance(tmp_path)
    shutil.rmtree(tmp_path / "p1")
    rec = smol_record(eval_settings(0, "0-29", str(a.p1_seed(0))))
    rec["settings"]["policy_path"] = "/other/cache/" + POLICY.split("/hub/")[1]
    (tmp_path / "p1/task_0").mkdir(parents=True)
    (tmp_path / "p1/task_0/provenance.jsonl").write_text(json.dumps(rec) + "\n")
    with pytest.raises(ValueError, match="more than one policy path"):
        m.check_provenance(tmp_path)


# ---- the committed pi0 and pi0.5 results --------------------------------------------------------------------------

def test_others_census_from_the_committed_reports():
    assert m.others_census() == OTHERS_C


def test_a_changed_or_incomplete_committed_report_is_refused(tmp_path):
    f = tmp_path / "r.json"
    f.write_text(m.PI0_REST_REPORT.read_text() + " ")
    with pytest.raises(ValueError, match="not the committed file"):
        m.others_census(pi0_path=f)
    r = json.loads(m.PI0_REST_REPORT.read_text())
    r["at_0_of_32"]["not_asked"] = 2
    f.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="lower bound"):
        m.others_census(pi0_path=f, pi0_sha=None)


def test_paired_counts_by_hand_and_on_the_committed_p1():
    smol = {(0, 0): 1, (0, 1): 1, (0, 2): 0, (0, 3): 0, (0, 4): 1}
    other = {(0, 0): 1, (0, 1): 0, (0, 2): 1, (0, 3): 0, (0, 4): 0}
    assert m.paired(smol, other) == {"both": 1, "smolvla_only": 2, "other_only": 1, "neither": 1}
    with pytest.raises(ValueError, match="different"):
        m.paired(smol, {(0, 0): 1})
    o = m.others_p1()
    assert sum(o["pi0"].values()) == 147 and sum(o["pi05"].values()) == 285 and len(o["pi0"]) == len(o["pi05"]) == 300
    c = m.paired(o["pi05"], o["pi0"])                                       # pi0.5's README paired table
    assert c == {"both": 143, "smolvla_only": 142, "other_only": 4, "neither": 11}


# ---- gates and the report -----------------------------------------------------------------------------------------

def test_main_gates_report_and_table(run, tmp_path, monkeypatch, capsys):
    out = tmp_path / "g.json"
    assert m.main(["--root", str(run), "--gate", "harness", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["passes"]
    assert m.main(["--root", str(run), "--gate", "p1", "--out", str(out)]) == 0
    g = json.loads(out.read_text())
    assert g["p1"]["successes"] == 220 and len(g["screen"]) == 80 and g["screen1"]["0/0"] == "80000-80007"
    assert g["screen2"]["9/7"] == f"{80000 + 40 * 79 + 8}-{80000 + 40 * 79 + 31}"
    assert m.main(["--root", str(run), "--gate", "second", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["second"] == [list(k) for k in ZERO]
    assert m.main(["--root", str(run), "--gate", "select", "--out", str(out)]) == 0
    sel = json.loads(out.read_text())
    assert sel["selected"] == [list(k) for k in SEL] and sel["pending_scene"] is None
    assert sel["blocks"]["0/1"] == ["90400-90409", "90410-90419", "90420-90429", "90430-90439"]
    write_arms(run, SEL, {"repeat": [3, 2, 0, 4, 1], "sampled": [0, 0, 0, 1, 0]})
    rows = a.p1_rows(run)
    monkeypatch.setattr(m, "others_p1", lambda: {"pi0": rows, "pi05": rows})
    rep, table = tmp_path / "rep.txt", tmp_path / "t.csv"
    assert m.main(["--root", str(run), "--out", str(rep), "--table", str(table)]) == 0
    assert rep.read_text().startswith("SmolVLA's census on pi0's rule")
    assert json.loads(Path(str(rep) + ".json").read_text())["census"]["failed"] == 80
    assert len(table.read_text().splitlines()) == 1 + 400
    assert "beside pi0's P1 on the same 300 pairs: both 220, SmolVLA only 0, pi0 only 0, neither 80" in rep.read_text()


def test_main_p1_gate_failure_exits_1(tmp_path):
    write_harness(tmp_path)
    write_p1(tmp_path, success=lambda t, s: int(s >= 15))
    assert m.main(["--root", str(tmp_path), "--gate", "p1"]) == 1


def test_main_harness_failure_exits_1(tmp_path):
    write_harness(tmp_path, flip=("base_b", 1))
    assert m.main(["--root", str(tmp_path), "--gate", "harness"]) == 1


# ---- added after the mutation check -------------------------------------------------------------------------------

def test_one_dirty_flag_among_several_or_one_other_gpu_is_refused(tmp_path):
    write_harness(tmp_path)
    write_prov(tmp_path / "p1/task_0", eval_settings(0, "0-29", str(a.p1_seed(0))), git_dirty_sfbc=True)
    with pytest.raises(ValueError, match="dirty"):
        m.check_provenance(tmp_path)
    shutil.rmtree(tmp_path / "p1")
    write_prov(tmp_path / "p1/task_0", eval_settings(0, "0-29", str(a.p1_seed(0))), gpus=["NVIDIA L4", "Tesla T4"])
    with pytest.raises(ValueError, match="GPUs"):
        m.check_provenance(tmp_path)
    shutil.rmtree(tmp_path / "p1")
    write_prov(tmp_path / "p1/task_0", eval_settings(0, "0-29", str(a.p1_seed(0))), git_dirty_sfbc=False,
               gpus=["NVIDIA L4", "NVIDIA L4"])
    assert m.check_provenance(tmp_path)["records"] == 5                   # 4 harness records and this one


def test_packages_in_another_key_order_are_the_same_set(tmp_path):
    write_harness(tmp_path)
    for t, pk in ((0, {"lerobot": "x", "torch": "2"}), (1, {"torch": "2", "lerobot": "x"})):
        write_prov(tmp_path / f"p1/task_{t}", eval_settings(t, "0-29", str(a.p1_seed(t))), packages=pk)
    shutil.rmtree(tmp_path / "harness")
    assert m.check_provenance(tmp_path)["records"] == 2


def test_a_later_session_with_one_b_job_is_refused(run):
    write_harness(run, session=1)
    write_harness(run, session=9, b=True)
    shutil.rmtree(run / "harness/session9/base_b")
    with pytest.raises(ValueError, match="only the first session runs b"):
        m.harness(run)


def _cp(k, n):
    """Exact 95% interval from scipy's beta distribution, independent of clopper_pearson, in the report's format."""
    from scipy.stats import beta
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return f"{100 * lo:.1f}-{100 * hi:.1f}%"


def test_report_lines_exactly(run):
    write_arms(run, SEL, {"repeat": [3, 2, 0, 4, 1], "sampled": [0, 0, 0, 1, 0]})
    r, _ = analyse(run)
    lines = m.format_report(r).splitlines()
    lo, hi = m.clopper_pearson(220, 300)
    assert lines[3] == (f"P1: 220 of 300 (73.3%, exact 95% {100 * lo:.1f}-{100 * hi:.1f}%), gate 186-246: passes; per task "
                        + ", ".join(f"{t}: 22" for t in a.TASKS))
    assert lines[3].startswith(f"P1: 220 of 300 (73.3%, exact 95% {_cp(220, 300)})")
    c8, c32 = m.clopper_pearson(6, 80), m.clopper_pearson(5, 80)
    assert (f"census: 80 failed states; at 0 of 8: 6/80 ({100 * c8[0]:.1f}-{100 * c8[1]:.1f}%); at 0 of 32: "
            f"5/80 ({100 * c32[0]:.1f}-{100 * c32[1]:.1f}%)") in lines
    assert f"census: 80 failed states; at 0 of 8: 6/80 ({_cp(6, 80)}); at 0 of 32: 5/80 ({_cp(5, 80)})" in lines
    pr, ps = m.clopper_pearson(10, 200), m.clopper_pearson(1, 200)
    assert (f"pooled: repeat 10/200, sampled 1/200; exact 95%: repeat {100 * pr[0]:.1f}-{100 * pr[1]:.1f}%, "
            f"sampled {100 * ps[0]:.1f}-{100 * ps[1]:.1f}%") in lines
    assert f"pooled: repeat 10/200, sampled 1/200; exact 95%: repeat {_cp(10, 200)}, sampled {_cp(1, 200)}" in lines
    assert lines[-1].startswith("READING: passes")


def test_report_of_a_run_stopped_at_the_harness(tmp_path):
    write_harness(tmp_path, flip=("base_b", 0))
    write_p1(tmp_path)
    r, _ = analyse(tmp_path)
    text = m.format_report(r)
    assert "P1:" not in text and "census:" not in text
    assert text.splitlines()[-1] == "READING: not read: the harness repeated {'session0': 5} of 6"


def test_census_with_no_failed_state(tmp_path):
    c = m.census(tmp_path, [])
    assert c == {"failed": 0, "at_0_of_8": 0, "at_0_of_32": 0, "not_asked": 0, "interval_0_of_8": None,
                 "interval_0_of_32": None}


def test_report_lines_at_large_rates(tmp_path):
    root = tmp_path / "big"
    write_harness(root)
    write_p1(root)
    order = m.screen_order(root)
    write_screen(root, order[:40])                                       # 40 of 80 at 0 of 8, all at 0 of 32
    chosen = m.eligible(root, order)[:8]
    for t, s in chosen:
        write_scene(root, t, s)
    write_arms(root, chosen, {"repeat": [30] * 8, "sampled": [20] * 8})
    r, _ = analyse(root)
    lines = m.format_report(r).splitlines()
    assert f"census: 80 failed states; at 0 of 8: 40/80 ({_cp(40, 80)}); at 0 of 32: 40/80 ({_cp(40, 80)})" in lines
    assert f"pooled: repeat 240/320, sampled 160/320; exact 95%: repeat {_cp(240, 320)}, sampled {_cp(160, 320)}" in lines
