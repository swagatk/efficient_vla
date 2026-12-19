"""noise_reachability/analyze_pi05_main.py: P2 and P3 of README "Second VLA: pi0.5, P2 and P3". Known answers on the
committed P1 (screen order and ids) and pi0's committed P2 (4 of 40), the harness (check_step5a, base equal to P1,
repeat a = b), refusals, the selection rule at its edge (3 and 4 states) with exact p computed by hand, and main."""
import json
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "noise_reachability"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_pi05_main as m  # noqa: E402
import analyze_pi0_main as a  # noqa: E402
from test_analyze_pi0_main import eval_settings, search_settings, write_csv  # noqa: E402

POLICY = f"/root/.cache/huggingface/hub/models--lerobot--pi05_libero_finetuned_v044/snapshots/{m.p.POLICY_REVISION}"
ORDER = [(3, 23), (6, 14), (7, 3), (8, 2), (9, 10), (8, 5), (9, 24), (8, 6), (8, 7), (8, 8), (8, 9), (8, 10), (8, 12),
         (8, 13), (8, 21)]
P1_HARNESS = {1000: (1, 197), 1001: (1, 187), 1002: (1, 165)}     # committed P1 run 1, session 0 a


# ---- a fake run folder ----------------------------------------------------------------------------------------------

def record(settings, **over):
    r = {"git_commit": "c" * 40, "git_dirty": False, "git_dirty_noise_reachability": False, "gpus": ["NVIDIA L4"],
         "packages": {"lerobot": {"version": "0.6.2", "commit": "b6ec006"}},
         "settings": {"policy_path": POLICY, "n_action_steps": 10, "max_steps": 520, "rename_map": {}, **settings}}
    r.update(over)
    return r


def write_prov(folder: Path, settings, **over):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "provenance.jsonl", "a") as f:
        f.write(json.dumps(record(settings, **over)) + "\n")


def write_search(folder, task, state, family, outcomes: dict, **over):
    """outcomes: {noise id: success} or {noise id: (success, steps)}."""
    rows = []
    for k, v in outcomes.items():
        y, n = v if isinstance(v, tuple) else (v, 200 if v else 520)
        rows.append((task, a.EPISODE_SEED_BASE + k, state, y, n))
    write_csv(Path(folder) / f"per_episode_{family}_state{state}.csv", rows)
    write_prov(Path(folder), search_settings(task, state, family, list(outcomes)), **over)


def write_session(root, k, base=None, rep_a=None, rep_b=None, step5a="[check] all passed", prefix="session"):
    """One harness session; rep_b only if given. base / rep_*: {seed: (success, steps)}."""
    d = Path(root, "harness", f"{prefix}{k}")
    base = base or P1_HARNESS
    write_csv(d / "base" / "per_episode_base.csv", [(5, s, 0, y, n) for s, (y, n) in base.items()])
    write_prov(d / "base", eval_settings(5, "0", "1000-1002"))
    for job, rows in (("repeat_a", rep_a), ("repeat_b", rep_b)):
        if rows is not None:
            write_search(d / job, 5, 0, "repeat", {s - 1000: v for s, v in rows.items()})
    if step5a is not None:
        (d / "check_step5a.txt").write_text(f"[check] ok   something\n{step5a}\n")
    return d


REP = {1000: (0, 520), 1001: (1, 301), 1002: (1, 288)}


def write_screen(root, zero_first, hits_second: dict):
    """zero_first: states at 0 of 8 (others 1 hit); hits_second: {(t, s): hits among the next 24} (default 0)."""
    for t, s in ORDER:
        ids = a.screen_ids(ORDER, t, s, 1)
        h = 0 if (t, s) in zero_first else 1
        write_search(a.screen_dir(root, t, s, 1), t, s, "sampled", {k: int(i < h) for i, k in enumerate(ids)})
    for t, s in [k for k in ORDER if k in zero_first]:
        ids = a.screen_ids(ORDER, t, s, 2)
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
    for e, (t, s) in enumerate(chosen):
        ids = a.arm_ids(e)
        for arm in a.ARMS:
            win = set(ids[:successes[arm][e]])
            for b, bl in enumerate(a.blocks(ids)):
                write_search(a.arm_file(root, t, s, arm, b).parent, t, s, arm, {k: int(k in win) for k in bl})


def good_harness(root):
    write_session(root, 0, rep_a=REP, rep_b=REP)
    return root


# ---- committed inputs: known answers and refusals -----------------------------------------------------------------

def test_screen_order_and_ids_on_the_committed_p1():
    assert m.screen_order() == ORDER
    assert a.screen_ids(ORDER, 3, 23, 1) == list(range(80000, 80008))
    assert a.screen_ids(ORDER, 3, 23, 2) == list(range(80008, 80032))
    assert a.screen_ids(ORDER, 8, 21, 1)[0] == 80000 + 40 * 14
    assert m.p1_harness_rows() == {(s, 0): v for s, v in P1_HARNESS.items()}
    assert m.pi0_second() == (4, 40)


def test_a_changed_committed_file_is_refused(tmp_path):
    p1 = tmp_path / "p1_run1"
    shutil.copytree(m.P1_ROOT, p1)
    path = a.p1_file(p1, 0)
    path.write_text(path.read_text().replace(",1,270", ",0,270", 1))
    with pytest.raises(ValueError, match="not the committed file"):
        m.screen_order(p1)
    assert m.screen_order(p1, sha=None)[0] == (0, 0)             # the changed row is now a failure
    h = p1 / "harness" / "session0" / "a" / "per_episode_base.csv"
    h.write_text(h.read_text().replace("197", "198"))
    with pytest.raises(ValueError, match="not the committed file"):
        m.p1_harness_rows(p1)
    rep = tmp_path / "pi0_report.json"
    rep.write_text(m.PI0_REPORT.read_text().replace('"screened": 40', '"screened": 41'))
    with pytest.raises(ValueError, match="not the committed file"):
        m.pi0_second(rep)


# ---- harness ------------------------------------------------------------------------------------------------------

def test_harness_passes_over_two_sessions_and_records_set_aside_ones(tmp_path):
    good_harness(tmp_path)
    write_session(tmp_path, 1, rep_a=REP)
    write_session(tmp_path, 1, rep_a=REP, prefix="_aborted_session", step5a=None)
    h = m.harness(tmp_path)
    assert h["passes"] and h["aborted"] == ["_aborted_session1"]
    assert h["same"] == {f"session{k}": {"check_step5a": True, "base": 3, "repeat": 3} for k in (0, 1)}
    assert m.check_provenance(tmp_path)["records"] == 7


@pytest.mark.parametrize("change, field", [
    ({"base": {**P1_HARNESS, 1001: (1, 188)}}, "base"),             # one step off P1
    ({"base": {**P1_HARNESS, 1002: (0, 520)}}, "base"),
    ({"rep_b": {**REP, 1000: (0, 519)}}, "repeat"),                 # b differs from a
])
def test_harness_fails_on_one_differing_episode(tmp_path, change, field):
    kw = {"rep_a": REP, "rep_b": REP, **change}
    write_session(tmp_path, 0, **kw)
    h = m.harness(tmp_path)
    assert not h["passes"] and h["same"]["session0"][field] == 2


def test_harness_later_session_compares_with_the_first_a(tmp_path):
    good_harness(tmp_path)
    write_session(tmp_path, 1, rep_a={**REP, 1001: (0, 520)})
    h = m.harness(tmp_path)
    assert not h["passes"] and h["same"]["session1"]["repeat"] == 2 and h["same"]["session0"]["repeat"] == 3


def test_harness_needs_check_step5a_to_pass(tmp_path):
    write_session(tmp_path, 0, rep_a=REP, rep_b=REP, step5a="[check] FAILED: ['jitter changes the chunk']")
    h = m.harness(tmp_path)
    assert not h["passes"] and h["same"]["session0"]["check_step5a"] is False
    d = write_session(tmp_path / "x", 0, rep_a=REP, rep_b=REP)
    (d / "check_step5a.txt").write_text("[check] FAIL the base's own noise\n[check] all passed\n")
    assert not m.harness(tmp_path / "x")["passes"]


def test_harness_refusals(tmp_path):
    with pytest.raises(ValueError, match="no session"):
        m.harness(tmp_path)
    for name in ("session0", "_aborted_session0"):               # a failed harness, set aside or not
        root = tmp_path / f"marked_{name}"
        d = good_harness(root) / "harness" / "session0"
        if name != "session0":
            write_session(root, 1, rep_a=REP, rep_b=REP)
            d = d.rename(d.parent / name)
        (d / "FAILED").write_text("check_step5a failed on pi0.5\n")
        with pytest.raises(ValueError, match=f"failed in \\['{name}'\\]"):
            m.harness(root)
    write_session(tmp_path, 0, rep_a=REP, rep_b=REP, step5a=None)
    with pytest.raises(ValueError, match="check_step5a.txt is missing"):
        m.harness(tmp_path)
    write_session(tmp_path / "y", 0, rep_a=REP)                    # first session without b
    with pytest.raises(ValueError, match="repeat_b: has 0 of 3"):
        m.harness(tmp_path / "y")
    good_harness(tmp_path / "z")
    write_session(tmp_path / "z", 1, rep_a=REP, rep_b=REP)
    with pytest.raises(ValueError, match="only the first session runs repeat_b"):
        m.harness(tmp_path / "z")
    write_session(tmp_path / "w", 0, rep_a={1000: (1, 200), 1001: (1, 200)}, rep_b=REP)
    with pytest.raises(ValueError, match="repeat_a: has 2 of 3"):
        m.harness(tmp_path / "w")


# ---- provenance ---------------------------------------------------------------------------------------------------

def test_provenance_refusals(tmp_path):
    good_harness(tmp_path)
    m.check_provenance(tmp_path)
    cases = {
        "p1 folder": lambda r: write_prov(r / "p1" / "task_0", eval_settings(0, "0-29", "71000")),
        "harness job": lambda r: write_prov(r / "harness" / "session0" / "sampled", search_settings(5, 0, "sampled", [0, 1, 2])),
        "repeat ids": lambda r: write_prov(r / "harness" / "session0" / "repeat_a", search_settings(5, 0, "repeat", [0, 1, 3])),
        "repeat family": lambda r: write_prov(r / "harness" / "session0" / "repeat_b", search_settings(5, 0, "full", [0, 1, 2])),
        "base seeds": lambda r: write_prov(r / "harness" / "session0" / "base", eval_settings(5, "0", "1000-1003")),
        "dirty": lambda r: write_prov(r / "harness" / "session0" / "base", eval_settings(5, "0", "1000-1002"), git_dirty=True),
        "pi0": lambda r: write_prov(r / "harness" / "session0" / "base",
                                    {**eval_settings(5, "0", "1000-1002"), "policy_path": POLICY.replace("pi05", "pi0")}),
        "T4": lambda r: write_prov(r / "harness" / "session0" / "base", eval_settings(5, "0", "1000-1002"), gpus=["Tesla T4"]),
        "jitter": lambda r: write_prov(r / "p2" / "task_8" / "screen1" / "state2",
                                       search_settings(8, 2, "sampled", [80120], jitter_seeds="5000")),
        "commit": lambda r: write_prov(r / "harness" / "session0" / "base", eval_settings(5, "0", "1000-1002"),
                                       git_commit="d" * 40),
    }
    for name, add in cases.items():
        root = tmp_path / name.replace(" ", "_")
        good_harness(root)
        add(root)
        with pytest.raises(ValueError):
            m.check_provenance(root)


# ---- P2, P3 and the rule ------------------------------------------------------------------------------------------

def test_no_state_at_zero_of_eight_is_not_read(tmp_path):
    good_harness(tmp_path)
    write_screen(tmp_path, set(), {})
    r, eps = m.analyse(tmp_path)
    assert r["second"] == [] and r["selected"] == [] and eps == {}
    assert r["share_at_0_of_8"]["pi05"] == [0, 15] and r["share_at_0_of_8"]["pi0"] == [4, 40]
    assert r["reading"] == "not read: 0 selected states (< 4)"
    text = m.format_report(r)
    assert "share at 0 of 8: pi0.5 0/15 (exact 95% 0.0-21.8%), pi0 4/40 (2.8-23.7%); task 8: 10 of the screened, " \
           "0 of the selected" in text


def test_three_selected_is_not_read_and_a_moving_body_is_passed_over(tmp_path):
    good_harness(tmp_path)
    zero = {(3, 23), (6, 14), (8, 2), (9, 10)}
    write_screen(tmp_path, zero, {})
    write_scene(tmp_path, 3, 23, {"akita_black_bowl_1_main": 0.01})   # not a listed fixture: passed over
    write_scene(tmp_path, 6, 14)
    write_scene(tmp_path, 8, 2, {"flat_stove_1_main": 0.012})          # task 8's stove: allowed
    write_scene(tmp_path, 9, 10, {"microwave_1_main": 0.004})          # task 9's microwave: allowed
    r, _ = m.analyse(tmp_path)
    assert r["eligible"] == [[3, 23], [6, 14], [8, 2], [9, 10]]
    assert r["selected"] == [[6, 14], [8, 2], [9, 10]]
    assert r["reading"] == "not read: 3 selected states (< 4)"
    assert r["focus_task"] == {"task": 8, "screened": 10, "selected": 1}


def _five_selected(root):
    good_harness(root)
    zero = {(3, 23), (6, 14), (7, 3), (8, 2), (9, 10), (8, 5)}
    write_screen(root, zero, {(8, 5): 1})                             # (8, 5) hit in the next 24: not eligible
    for t, s in [(3, 23), (6, 14), (7, 3), (8, 2), (9, 10)]:
        write_scene(root, t, s)
    return [(3, 23), (6, 14), (7, 3), (8, 2), (9, 10)]


def test_selection_order_and_a_missing_scene_check(tmp_path):
    good_harness(tmp_path)
    write_screen(tmp_path, {(8, 2), (8, 5), (3, 23)}, {})
    write_scene(tmp_path, 3, 23)
    chosen, pending = a.selection(tmp_path, ORDER)
    assert chosen == [(3, 23)] and pending == (8, 2)                   # rounds over tasks: 3 first, then 8's lowest
    with pytest.raises(ValueError, match="scene check of \\(8, 2\\) is missing"):
        m.analyse(tmp_path)


@pytest.mark.parametrize("n_states, p_want, passes", [(4, 0.5 ** 4, False), (5, 0.5 ** 5, True)])
def test_p3_exact_p_by_hand(tmp_path, n_states, p_want, passes):
    """One repeat success and no sampled success on each state: under the null each state's one success is in either
    arm with probability 1/2 (40 of 80 episodes per arm), so the one-sided p is 0.5 ** states."""
    chosen = _five_selected(tmp_path)
    if n_states == 4:
        (Path(tmp_path, "p2", "task_9", "scene", "scene_state10.json")).write_text(json.dumps(
            {"task_id": 9, "init_state": 10, "same": False, "moved": {"plate_1_main": 0.02}}))
        chosen = chosen[:4]
    write_arms(tmp_path, chosen, {"repeat": [1] * len(chosen), "sampled": [0] * len(chosen)})
    r, eps = m.analyse(tmp_path)
    assert r["selected"] == [list(k) for k in chosen]
    res = r["rule"]
    assert res["read"] and abs(res["p"] - p_want) < 1e-12 and res["passes"] is passes
    assert res["pooled"] == {"repeat": [len(chosen), 40 * len(chosen)], "sampled": [0, 40 * len(chosen)]}
    assert len(eps) == 80 * len(chosen)
    want = ("passes: constant noise found by search also solves resistant states of pi0.5" if passes
            else "fails: not shown for pi0.5 (not 'absent')")
    assert r["reading"] == want and m.format_report(r).endswith(f"READING: {want}")
    lines = m.format_report(r).splitlines()
    n = len(chosen)
    assert f"  {chosen[0][0]}/{chosen[0][1]}: repeat 1/40, sampled 0/40" in lines
    assert any(x.startswith(f"pooled: repeat {n}/{40 * n}, sampled 0/{40 * n}; exact 95%: repeat ") for x in lines)
    assert any("eligible (0 of 32)" in x for x in lines)


def test_percent_interval_text():
    assert m._pct((0.5, 0.25)) == "50.0-25.0%" and m._pct((0.0279, 0.2366)) == "2.8-23.7%"


def test_a_p3_block_that_has_not_run_is_refused(tmp_path):
    chosen = _five_selected(tmp_path)
    write_arms(tmp_path, chosen, {"repeat": [0] * 5, "sampled": [0] * 5})
    shutil.rmtree(a.arm_file(tmp_path, 9, 10, "sampled", 3).parent)
    with pytest.raises(ValueError, match="sampled on 9/10: not every block has run"):
        m.analyse(tmp_path)


def test_harness_failure_stops_the_analysis(tmp_path):
    write_session(tmp_path, 0, rep_a=REP, rep_b={**REP, 1002: (1, 289)})
    r, eps = m.analyse(tmp_path)
    assert r["reading"].startswith("not read: the harness did not repeat") and "selected" not in r and eps == {}


# ---- main ---------------------------------------------------------------------------------------------------------

def test_main_gates_and_report(tmp_path, capsys):
    good_harness(tmp_path)
    assert m.main(["--root", str(tmp_path), "--gate", "harness", "--out", str(tmp_path / "h.json")]) == 0
    assert json.loads((tmp_path / "h.json").read_text())["passes"]
    assert m.main(["--root", str(tmp_path), "--gate", "screen", "--out", str(tmp_path / "s.json")]) == 0
    s = json.loads((tmp_path / "s.json").read_text())
    assert s["screen"] == [list(k) for k in ORDER] and s["screen1"]["3/23"] == "80000-80007"
    assert s["screen2"]["8/21"] == "80568-80591"
    chosen = _five_selected(tmp_path / "r")
    capsys.readouterr()
    assert m.main(["--root", str(tmp_path / "r"), "--gate", "second"]) == 0
    assert json.loads(capsys.readouterr().out)["second"] == [[3, 23], [6, 14], [7, 3], [8, 2], [9, 10], [8, 5]]
    assert m.main(["--root", str(tmp_path / "r"), "--gate", "select"]) == 0
    sel = json.loads(capsys.readouterr().out)
    assert sel["selected"] == [list(k) for k in chosen] and sel["pending_scene"] is None
    assert sel["blocks"]["3/23"] == ["90000-90009", "90010-90019", "90020-90029", "90030-90039"]
    write_arms(tmp_path / "r", chosen, {"repeat": [2, 0, 0, 1, 0], "sampled": [0, 0, 1, 0, 0]})
    out = tmp_path / "rep.txt"
    assert m.main(["--root", str(tmp_path / "r"), "--out", str(out), "--table", str(tmp_path / "t.csv")]) == 0
    assert out.read_text().splitlines()[-1].startswith("READING: ")
    assert len((tmp_path / "t.csv").read_text().splitlines()) == 1 + 400
    write_session(tmp_path / "bad", 0, rep_a=REP, rep_b={**REP, 1000: (1, 400)})
    assert m.main(["--root", str(tmp_path / "bad"), "--gate", "harness"]) == 1
