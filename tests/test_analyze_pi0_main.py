"""noise_reachability/analyze_pi0_main.py: P1 gate, screen order and ids, scene rule, selection, harness, provenance,
the rule, and a full fake run."""
import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "noise_reachability"))
import analyze_pi0_main as a  # noqa: E402
import stratified_tests as st  # noqa: E402

POLICY = f"/root/.cache/huggingface/hub/models--lerobot--pi0_libero_finetuned_v044/snapshots/{a.POLICY_REVISION}"


# ---- a fake run folder ----------------------------------------------------------------------------------------------

def record(settings, **over):
    r = {"git_commit": "c" * 40, "git_dirty": False, "git_dirty_noise_reachability": False, "gpus": ["NVIDIA L4"],
         "packages": {"lerobot": "x"}, "settings": {"policy_path": POLICY, "n_action_steps": 10, "max_steps": 520,
                                                    "rename_map": {}, **settings}}
    r.update(over)
    return r


def search_settings(task, state, family, ids, **kw):
    return {"task_id": task, "init_state": state, "family": family, "noise_ids": a.ids_spec(ids), "jitter_seeds": None,
            "record_dir": None, "lora_dir": None, "feature_dir": None, "rho": None, "sigma": None,
            "action_offset_scale": None, "perturb_scale": None, "perturb_seeds": None, "offset_rho": None, **kw}


def eval_settings(task, states, seeds):
    return {"task_id": task, "policies": "base", "init_states": states, "seeds": seeds}


def write_csv(path: Path, rows):
    """rows: [(task, seed, state, success, steps)]."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "seed", "init_state", "success", "steps"])
        w.writerows(rows)


def write_prov(folder: Path, settings, **over):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "provenance.jsonl", "a") as f:
        f.write(json.dumps(record(settings, **over)) + "\n")


def write_search(folder, task, state, family, outcomes: dict, **over):
    """outcomes: {noise id: success}."""
    write_csv(folder / f"per_episode_{family}_state{state}.csv",
              [(task, a.EPISODE_SEED_BASE + k, state, y, 200 if y else 520) for k, y in outcomes.items()])
    write_prov(folder, search_settings(task, state, family, list(outcomes)), **over)


def write_harness(root, session=0, flip=None, name=None):
    """P0's 9 harness episodes; ``flip`` = (job, index) gets one more step."""
    p0 = a.p0_rows()
    d = Path(root, "harness", name or f"session{session}")
    for job in ("sampled", "repeat", "base"):
        rows = p0["sampled" if job == "base" else job]
        out = [(5, seed, st_, y, n + (1 if flip == (job, i) else 0)) for i, ((seed, st_), (y, n)) in enumerate(sorted(rows.items()))]
        if job == "base":
            write_csv(d / job / "per_episode_base.csv", out)
            write_prov(d / job, eval_settings(5, "0", "1000-1002"))
        else:
            write_csv(d / job / f"per_episode_{job}_state0.csv", out)
            write_prov(d / job, search_settings(5, 0, job, [0, 1, 2]))


def p1_success(t, s):
    return int(s >= 17)   # 13 of 30 per task: 130 of 300 (43%); states 0-16 fail


def write_p1(root, success=p1_success, **over):
    for t in a.TASKS:
        seed = a.p1_seed(t)
        write_csv(a.p1_file(root, t), [(t, seed, s, success(t, s), 300) for s in a.P1_STATES])
        write_prov(a.p1_file(root, t).parent, eval_settings(t, "0-29", str(seed)), **over)


def write_screen(root, hits_first: dict, hits_second: dict):
    """hits_*: {(t, s): successes among the part's ids}; part 1 default 1 hit, part 2 default 0."""
    order = a.screen_order(root)
    for t, s in order:
        ids = a.screen_ids(order, t, s, 1)
        h = hits_first.get((t, s), 1)
        write_search(a.screen_dir(root, t, s, 1), t, s, "sampled", {k: int(i < h) for i, k in enumerate(ids)})
    for t, s in a.second_states(root):
        ids = a.screen_ids(order, t, s, 2)
        h = hits_second.get((t, s), 0)
        write_search(a.screen_dir(root, t, s, 2), t, s, "sampled", {k: int(i < h) for i, k in enumerate(ids)})


def write_scene(root, task, state, moved=None):
    moved = moved or {}
    d = Path(root, "p2", f"task_{task}", "scene")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"scene_state{state}.json").write_text(json.dumps({"task_id": task, "init_state": state, "same": not moved,
                                                            "moved": moved}))
    write_prov(d, {"task_id": task, "init_state": state})


def write_arms(root, chosen, successes: dict):
    """successes: {arm: [successes among the arm's first ids, per selected state]}."""
    for e, (t, s) in enumerate(chosen):
        ids = a.arm_ids(e)
        for arm in a.ARMS:
            win = set(ids[:successes[arm][e]])
            for b, bl in enumerate(a.blocks(ids)):
                write_search(a.arm_file(root, t, s, arm, b).parent, t, s, arm, {k: int(k in win) for k in bl})


# screen order: states 0-3 of every task in rounds (40). These 7 are at 0 of 8; (2, 0) is hit in part 2.
ZERO_FIRST = [(0, 0), (1, 0), (2, 0), (5, 0), (8, 0), (0, 1), (1, 1)]
SELECTED = [(0, 0), (1, 0), (5, 0), (8, 0), (0, 1), (1, 1)]


@pytest.fixture
def run(tmp_path):
    root = tmp_path / "run"
    write_harness(root)
    write_p1(root)
    write_screen(root, {k: 0 for k in ZERO_FIRST}, {(2, 0): 1})
    write_scene(root, 0, 0)
    write_scene(root, 1, 0)
    write_scene(root, 5, 0, {"desk_caddy_1_main": 0.0018})      # task 5's caddy: allowed
    write_scene(root, 8, 0, {"flat_stove_1_main": 0.012})       # task 8's stove: allowed
    write_scene(root, 0, 1)
    write_scene(root, 1, 1)
    return root


# ---- P1 -------------------------------------------------------------------------------------------------------------

def test_p1_gate_counts_and_its_edges(tmp_path):
    write_p1(tmp_path)
    g = a.p1_gate(tmp_path)
    assert (g["successes"], g["episodes"], g["passes"]) == (130, 300, True)
    assert g["per_task"] == {t: 13 for t in a.TASKS}
    for k, ok in ((98, False), (99, True), (162, True), (163, False)):
        root = tmp_path / str(k)
        write_p1(root, lambda t, s, k=k: int(30 * t + s < k))
        assert a.p1_gate(root)["successes"] == k
        assert a.p1_gate(root)["passes"] is ok


def test_p1_refuses_missing_partial_and_foreign_rows(tmp_path):
    with pytest.raises(ValueError, match="has not run"):
        a.p1_rows(tmp_path)
    write_p1(tmp_path)
    path = a.p1_file(tmp_path, 3)
    rows = list(csv.reader(open(path)))
    write_csv(path, [r for r in rows[1:-1]])
    with pytest.raises(ValueError, match="29 of 30"):
        a.p1_rows(tmp_path)
    write_csv(path, rows[1:] + [["3", "70999", "0", "0", "520"]])
    with pytest.raises(ValueError, match="1 others"):
        a.p1_rows(tmp_path)
    write_csv(path, [["4"] + r[1:] for r in rows[1:]])
    with pytest.raises(ValueError, match="another task"):
        a.p1_rows(tmp_path)


def test_p1_seeds_are_one_per_task():
    assert [a.p1_seed(t) for t in a.TASKS] == list(range(71000, 71010))


# ---- P2 -------------------------------------------------------------------------------------------------------------

def test_screen_order_takes_p1_failures_in_rounds_at_most_40(tmp_path):
    write_p1(tmp_path, lambda t, s: int(t == 3 or s % 2 == 1))       # task 3 never fails; others fail on even states
    o = a.screen_order(tmp_path)
    assert len(o) == 40 and len(set(o)) == 40
    assert o[:10] == [(0, 0), (1, 0), (2, 0), (4, 0), (5, 0), (6, 0), (7, 0), (8, 0), (9, 0), (0, 2)]
    assert all(t != 3 and s % 2 == 0 for t, s in o)


def test_screen_and_arm_ids_are_disjoint_and_fresh(tmp_path):
    write_p1(tmp_path)
    o = a.screen_order(tmp_path)
    ids = [k for t, s in o for p in (1, 2) for k in a.screen_ids(o, t, s, p)]
    assert len(ids) == len(set(ids)) == 40 * 32
    assert a.screen_ids(o, *o[1], 1) == list(range(80040, 80048)) and a.screen_ids(o, *o[1], 2)[0] == 80048
    arms = [k for e in range(a.MAX_SELECTED) for k in a.arm_ids(e)]
    assert len(arms) == len(set(arms)) == 8 * 40 and a.arm_ids(1)[0] == 90100
    seeds = {a.EPISODE_SEED_BASE + k for k in ids + arms} | {a.p1_seed(t) for t in a.TASKS} | {1000, 1001, 1002}
    assert len(seeds) == len(ids) + len(arms) + 10 + 3


def test_second_part_and_eligible(run):
    assert a.second_states(run) == ZERO_FIRST
    assert a.eligible(run) == [(0, 0), (1, 0), (5, 0), (8, 0), (0, 1), (1, 1)]


def test_second_part_is_capped_at_20(tmp_path):
    write_p1(tmp_path)
    write_screen(tmp_path, {k: 0 for k in a.screen_order(tmp_path)}, {})
    sec = a.second_states(tmp_path)
    assert sec == a.screen_order(tmp_path)[:20]


def test_screen_refuses_unfinished_or_foreign(tmp_path):
    write_p1(tmp_path)
    with pytest.raises(ValueError, match="screen1 0/0 has not run"):
        a.second_states(tmp_path)
    o = a.screen_order(tmp_path)
    write_search(a.screen_dir(tmp_path, 0, 0, 1), 0, 0, "sampled", {k: 0 for k in a.screen_ids(o, 0, 0, 1)[:7]})
    with pytest.raises(ValueError, match="7 of 8"):
        a.screen_hits(tmp_path, o, 0, 0, 1)


@pytest.mark.parametrize("task,moved,ok", [
    (0, {}, True),
    (0, {"desk_caddy_1_main": 0.002}, False),
    (5, {"desk_caddy_1_main": 0.002}, True),
    (5, {"desk_caddy_1_main": 0.002, "wooden_tray_1_main": 0.01}, False),
    (5, {"flat_stove_1_main": 0.01}, False),
    (8, {"flat_stove_1_main": 0.018}, True),
    (8, {"akita_black_bowl_1_main": 0.01}, False),
    (2, {"flat_stove_1_main": 0.0018}, True),
    (3, {"white_cabinet_1_main": 0.0115, "wine_rack_1_main": 0.0072}, True),
    (3, {"wine_rack_1_main": 0.0072}, True),
    (3, {"white_cabinet_1_main": 0.01, "black_bowl_1_main": 0.01}, False),
    (9, {"microwave_1_main": 0.0115}, True),
    (9, {"flat_stove_1_main": 0.01}, False),
    (1, {"flat_stove_1_main": 0.01}, False),
])
def test_scene_rule(task, moved, ok):
    assert a.scene_passes({"init_state": 0, "same": not moved, "moved": moved}, task) is ok


def test_scene_rule_refuses_a_contradictory_record():
    with pytest.raises(ValueError, match="disagrees"):
        a.scene_passes({"init_state": 0, "same": True, "moved": {"x": 1.0}}, 0)


def test_selection_waits_for_scene_checks_and_passes_over_failures(tmp_path, run):
    assert a.selection(run) == (SELECTED, None)
    write_scene(run, 1, 0, {"wooden_cabinet_1_main": 0.01})          # replaced: now fails
    (run / "p2" / "task_1" / "scene" / "scene_state1.json").unlink()
    assert a.selection(run) == ([(0, 0), (5, 0), (8, 0), (0, 1)], (1, 1))


def test_selection_stops_at_8(tmp_path):
    write_p1(tmp_path)
    o = a.screen_order(tmp_path)
    write_screen(tmp_path, {k: 0 for k in o}, {})
    for t, s in a.eligible(tmp_path):
        write_scene(tmp_path, t, s)
    chosen, pending = a.selection(tmp_path)
    assert pending is None and chosen == a.eligible(tmp_path)[:8] and len(a.eligible(tmp_path)) == 20


# ---- the harness and provenance -------------------------------------------------------------------------------------

def test_p0_rows_are_the_committed_files():
    p0 = a.p0_rows()
    assert p0["sampled"] == {(1000, 0): (1, 311), (1001, 0): (1, 207), (1002, 0): (1, 195)}
    assert p0["repeat"] == {(1000 + k, 0): (0, 520) for k in range(3)}


def test_p0_rows_refuse_a_changed_committed_file(tmp_path, monkeypatch):
    monkeypatch.setitem(a.P0_SHA256, "repeat", "0" * 64)
    with pytest.raises(ValueError, match="not P0's committed file"):
        a.p0_rows()


@pytest.mark.parametrize("flip", [("sampled", 0), ("repeat", 2), ("base", 1)])
def test_harness_needs_all_nine(tmp_path, flip):
    write_harness(tmp_path, 0)
    write_harness(tmp_path, 1, flip=flip)
    h = a.harness(tmp_path)
    assert h == {"same": {"session0": 9, "session1": 8}, "episodes": 9, "passes": False, "aborted": []}


def test_harness_ignores_an_aborted_session_but_refuses_an_unfinished_one(tmp_path):
    write_harness(tmp_path, 0)
    write_harness(tmp_path, name="_aborted_session1", flip=("base", 0))
    assert a.harness(tmp_path)["passes"] is True
    assert a.harness(tmp_path)["aborted"] == ["_aborted_session1"]
    a.check_provenance(tmp_path)                                       # its records are accepted
    d = tmp_path / "harness" / "session2" / "base"
    write_csv(d / "per_episode_base.csv", [(5, 1000, 0, 1, 311)])
    with pytest.raises(ValueError, match="session2/repeat: has 0 of 3"):
        a.harness(tmp_path)


@pytest.mark.parametrize("over,match", [
    ({"gpus": ["Tesla T4"]}, "GPUs"),
    ({"gpus": []}, "GPUs"),
    ({"git_dirty": True}, "dirty"),
    ({"git_dirty_noise_reachability": True}, "dirty"),
    ({"git_commit": "d" * 40}, "commits"),
    ({"packages": {"lerobot": "y"}}, "packages"),
])
def test_provenance_refusals(run, over, match):
    a.check_provenance(run)
    write_prov(a.p1_file(run, 0).parent, eval_settings(0, "0-29", "71000"), **over)
    with pytest.raises(ValueError, match=match):
        a.check_provenance(run)


@pytest.mark.parametrize("settings,match", [
    ({"rename_map": None}, "rename_map"),
    ({"policy_path": "/x/snapshots/a24f1f380461b665158d52acd140152c79e8b36d"}, "policy"),
    ({"n_action_steps": 1}, "n_action_steps"),
    ({"max_steps": 300}, "max_steps"),
    ({"seeds": "71001"}, "eval_noise_selection"),
    ({"init_states": "0-9"}, "eval_noise_selection"),
    ({"policies": "base,medoid_n8"}, "eval_noise_selection"),
])
def test_provenance_refuses_p1_settings(tmp_path, settings, match):
    write_p1(tmp_path)
    r = record(eval_settings(0, "0-29", "71000"))
    r["settings"].update(settings)
    with open(a.p1_file(tmp_path, 0).parent / "provenance.jsonl", "a") as f:
        f.write(json.dumps(r) + "\n")
    with pytest.raises(ValueError, match=match):
        a.check_provenance(tmp_path)


@pytest.mark.parametrize("kw,match", [
    ({"action_offset_scale": 1.0}, "plain"),
    ({"record_dir": "/x"}, "plain"),
    ({"family": "sampled"}, "arm settings"),
    ({"init_state": 4}, "arm settings"),
])
def test_provenance_refuses_arm_settings(run, kw, match):
    d = a.arm_file(run, 0, 0, "repeat", 0).parent
    s = search_settings(0, 0, "repeat", a.arm_ids(0)[:10])
    s.update(kw)
    write_prov(d, s)
    with pytest.raises(ValueError, match=match):
        a.check_provenance(run)


def test_provenance_refuses_an_unexpected_folder(run):
    write_prov(run / "p3" / "task_0" / "ticket" / "state0_block0", search_settings(0, 0, "repeat", [1]))
    with pytest.raises(ValueError, match="unexpected folder"):
        a.check_provenance(run)


def test_provenance_refuses_harness_settings(tmp_path):
    write_prov(tmp_path / "harness" / "session0" / "repeat", search_settings(5, 0, "repeat", [0, 1, 3]))
    with pytest.raises(ValueError, match="harness settings"):
        a.check_provenance(tmp_path)


# ---- the rule -------------------------------------------------------------------------------------------------------

def per(counts):
    return {f"{i}/0": {"repeat": (r, 40), "sampled": (s, 40)} for i, (r, s) in enumerate(counts)}


def test_rule_needs_four_states():
    assert a.rule(per([(5, 0)] * 3)) == {"read": False, "reading": "not read: 3 selected states (< 4)"}
    assert a.rule(per([(5, 0)] * 4))["read"] is True


def test_rule_known_answer():
    counts = [(3, 0), (2, 0), (0, 0), (4, 1)]
    r = a.rule(per(counts))
    strata = [(x, 40, y, 40) for x, y in counts]
    assert r["p"] == st.exact_stratified_greater(strata) and r["p"] < 0.01 and r["passes"]
    assert r["pooled"] == {"repeat": [9, 160], "sampled": [1, 160]}
    assert r["coverage"] == {"repeat": 3, "sampled": 1}
    assert r["leave_one_out"] == st.leave_one_out(strata, list(per(counts)))
    assert r["intervals"]["repeat"] == list(a.clopper_pearson(9, 160))
    assert r["reading"].startswith("passes")


def test_rule_fails_at_equal_rates_and_at_p_equal_alpha(monkeypatch):
    r = a.rule(per([(1, 1)] * 4))
    assert not r["passes"] and r["reading"].startswith("fails")
    monkeypatch.setattr(a.st, "exact_stratified_greater", lambda s: 0.05)
    assert a.rule(per([(1, 1)] * 4))["passes"] is False
    monkeypatch.setattr(a.st, "exact_stratified_greater", lambda s: 0.0499)
    assert a.rule(per([(1, 1)] * 4))["passes"] is True


def test_rule_refuses_unequal_counts():
    p = per([(1, 0)] * 4)
    p["0/0"]["sampled"] = (0, 39)
    with pytest.raises(ValueError, match="unequal"):
        a.rule(p)


# ---- a full run -----------------------------------------------------------------------------------------------------

def test_full_run(run):
    write_arms(run, SELECTED, {"repeat": [3, 0, 2, 1, 0, 4], "sampled": [0, 0, 0, 1, 0, 0]})
    r, eps = a.analyse(run)
    assert r["selected"] == [list(k) for k in SELECTED]
    assert r["per_state"]["0/0"] == {"repeat": [3, 40], "sampled": [0, 40]}
    assert r["rule"]["pooled"] == {"repeat": [10, 240], "sampled": [1, 240]}
    assert len(eps) == 6 * 2 * 40
    text = a.format_report(r)
    assert "P1: 130 of 300 (43.3%" in text and "gate 99-162: passes" in text
    assert "P2: 40 states screened, 7 at 0 of 8, 6 eligible (0 of 32); selected after the scene check: " \
           "0/0, 1/0, 5/0, 8/0, 0/1, 1/1" in text
    assert "pooled: repeat 10/240, sampled 1/240" in text
    assert text.splitlines()[-1] == "READING: passes: constant noise found by search also solves resistant states of pi0"


def test_full_run_stops_at_a_failed_harness_or_p1(run, tmp_path):
    write_arms(run, SELECTED, {"repeat": [0] * 6, "sampled": [0] * 6})
    write_harness(run, 1, flip=("base", 2))
    r, _ = a.analyse(run)
    assert r["reading"].startswith("not read: the harness") and "p1" not in r
    root = tmp_path / "low"
    write_harness(root)
    write_p1(root, lambda t, s: int(s >= 27))                         # 30 of 300
    r, _ = a.analyse(root)
    assert r["reading"] == "not read: P1 30 of 300 is outside 99-162" and "selected" not in r


def test_full_run_refuses_a_missing_block_or_scene(run):
    write_arms(run, SELECTED, {"repeat": [0] * 6, "sampled": [0] * 6})
    a.arm_file(run, 1, 1, "sampled", 3).unlink()
    with pytest.raises(ValueError, match="sampled on 1/1: not every block"):
        a.analyse(run)
    (run / "p2" / "task_0" / "scene" / "scene_state1.json").unlink()
    with pytest.raises(ValueError, match="scene check of \\(0, 1\\) is missing"):
        a.analyse(run)


def test_gates_from_the_command_line(run, tmp_path):
    out = tmp_path / "h.json"
    assert a.main(["--root", str(run), "--gate", "harness", "--out", str(out)]) == 0
    assert json.loads(out.read_text()) == {"same": {"session0": 9}, "episodes": 9, "passes": True, "aborted": []}
    out = tmp_path / "p1.json"
    assert a.main(["--root", str(run), "--gate", "p1", "--out", str(out)]) == 0
    g = json.loads(out.read_text())
    assert len(g["screen"]) == 40 and g["screen1"]["1/0"] == "80040-80047" and g["screen2"]["1/0"] == "80048-80071"
    a.main(["--root", str(run), "--gate", "select", "--out", str(out)])
    sel = json.loads(out.read_text())
    assert sel["selected"] == [list(k) for k in SELECTED] and sel["pending_scene"] is None
    assert sel["blocks"]["5/0"] == ["90200-90209", "90210-90219", "90220-90229", "90230-90239"]
    low = tmp_path / "low"
    write_harness(low)
    write_p1(low, lambda t, s: int(s >= 27))
    assert a.main(["--root", str(low), "--gate", "p1"]) == 1


def test_p1_refuses_a_success_that_is_not_0_or_1(tmp_path):
    write_p1(tmp_path, lambda t, s: 2 if (t, s) == (4, 7) else p1_success(t, s))
    with pytest.raises(ValueError, match="not 0 or 1"):
        a.p1_rows(tmp_path)


@pytest.mark.parametrize("over,match", [
    ({"git_dirty_sfbc": True}, "dirty"),                              # one of two flags dirty
    ({"gpus": ["NVIDIA L4", "NVIDIA L40S"]}, "GPUs"),                    # one of two GPUs not an L4
])
def test_provenance_needs_every_flag_and_every_gpu(run, over, match):
    write_prov(a.p1_file(run, 0).parent, eval_settings(0, "0-29", "71000"), **over)
    with pytest.raises(ValueError, match=match):
        a.check_provenance(run)


def test_report_lines_and_episode_keys(run):
    write_arms(run, SELECTED, {"repeat": [3, 0, 2, 1, 0, 4], "sampled": [0, 0, 0, 1, 0, 0]})
    r, eps = a.analyse(run)
    assert set(eps) == {(arm, t, s, k) for e, (t, s) in enumerate(SELECTED) for arm in a.ARMS for k in a.arm_ids(e)}
    assert eps[("repeat", 0, 0, 90000)] == (1, 200) and eps[("sampled", 0, 0, 90000)] == (0, 520)
    lines = a.format_report(r).splitlines()
    lo, hi = a.clopper_pearson(130, 300)
    assert lines[3] == (f"P1: 130 of 300 (43.3%, exact 95% {100 * lo:.1f}-{100 * hi:.1f}%), gate 99-162: passes; per task "
                        + ", ".join(f"{t}: 13" for t in range(10)))
    (rl, rh), (sl, sh) = a.clopper_pearson(10, 240), a.clopper_pearson(1, 240)
    assert f"pooled: repeat 10/240, sampled 1/240; exact 95%: repeat {100 * rl:.1f}-{100 * rh:.1f}%, " \
           f"sampled {100 * sl:.1f}-{100 * sh:.1f}%" in lines
    assert "  0/0: repeat 3/40, sampled 0/40" in lines


def test_main_writes_report_json_and_table(run, tmp_path):
    write_arms(run, SELECTED, {"repeat": [3, 0, 2, 1, 0, 4], "sampled": [0, 0, 0, 1, 0, 0]})
    out, table = tmp_path / "rep.txt", tmp_path / "t.csv"
    assert a.main(["--root", str(run), "--out", str(out), "--table", str(table)]) == 0
    assert out.read_text().splitlines()[-1].startswith("READING: passes")
    assert json.loads(Path(str(out) + ".json").read_text())["rule"]["pooled"]["repeat"] == [10, 240]
    rows = list(csv.reader(open(table)))
    assert rows[0] == ["arm", "task_id", "init_state", "noise_id", "success", "steps"] and len(rows) == 1 + 480
    assert rows[1] == ["repeat", "0", "0", "90000", "1", "200"]


def test_fewer_than_four_selected_is_not_read_without_p3(tmp_path):
    write_harness(tmp_path)
    write_p1(tmp_path)
    write_screen(tmp_path, {(0, 0): 0, (1, 0): 0, (2, 0): 0}, {})
    for t in (0, 1, 2):
        write_scene(tmp_path, t, 0)
    r, eps = a.analyse(tmp_path)
    assert r["selected"] == [[0, 0], [1, 0], [2, 0]] and eps == {}
    assert r["reading"] == "not read: 3 selected states (< 4)"
    assert a.format_report(r).splitlines()[-1] == "READING: not read: 3 selected states (< 4)"


def test_exactly_four_selected_is_read(tmp_path):
    write_harness(tmp_path)
    write_p1(tmp_path)
    write_screen(tmp_path, {(0, 0): 0, (1, 0): 0, (2, 0): 0, (3, 0): 0}, {})
    for t in (0, 1, 2, 3):
        write_scene(tmp_path, t, 0)
    chosen = [(0, 0), (1, 0), (2, 0), (3, 0)]
    write_arms(tmp_path, chosen, {"repeat": [2, 2, 2, 2], "sampled": [0, 0, 0, 0]})
    r, eps = a.analyse(tmp_path)
    assert r["rule"]["read"] is True and r["rule"]["pooled"] == {"repeat": [8, 160], "sampled": [0, 160]}
    assert len(eps) == 4 * 2 * 40
