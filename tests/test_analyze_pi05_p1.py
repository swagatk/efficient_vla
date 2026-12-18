"""noise_reachability/analyze_pi05_p1.py: P1 of README "Second VLA: pi0.5, P1". Known answers against pi0's committed P1,
the gate and the continue rule at their edges, the harness, and refusals."""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_pi05_p1 as p  # noqa: E402
from analyze_pi0_lerobot_eval import p1_rows as pi0_rows  # noqa: E402

POLICY = f"/root/.cache/huggingface/hub/models--lerobot--pi05_libero_finetuned_v044/snapshots/{p.POLICY_REVISION}"
HARNESS_OK = {1000: (1, 311), 1001: (0, 520), 1002: (1, 195)}


def record(settings, commit="c" * 40, **kw):
    r = {"git_commit": commit, "git_dirty": False, "git_dirty_noise_reachability": False, "gpus": ["NVIDIA L4"],
         "packages": {"lerobot": {"version": "0.6.2", "commit": "b6ec006"}},
         "settings": {"policy_path": POLICY, "rename_map": {}, "n_action_steps": 10, "max_steps": 520,
                      "policies": "base", **settings}}
    r.update(kw)
    return r


def write(folder, task, rows, settings, **kw):
    """rows: [(seed, state, success, steps)]"""
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "per_episode_base.csv", "w") as f:
        f.write("task_id,seed,init_state,success,steps\n")
        for seed, s, y, n in rows:
            f.write(f"{task},{seed},{s},{y},{n}\n")
    with open(folder / "provenance.jsonl", "a") as f:
        f.write(json.dumps(record(settings, **kw)) + "\n")


def harness_job(root, session, job, rows=None, prefix="session"):
    rows = rows or HARNESS_OK
    write(root / "harness" / f"{prefix}{session}" / job, 5, [(seed, 0, y, n) for seed, (y, n) in rows.items()],
          {"task_id": 5, "init_states": "0", "seeds": "1000-1002"})


def p1_task(root, t, outcome, **kw):
    """outcome: {state: success}"""
    write(root / "p1" / f"task_{t}", t, [(71000 + t, s, outcome[s], 300 if outcome[s] else 520) for s in range(30)],
          {"task_id": t, "init_states": "0-29", "seeds": str(71000 + t)}, **kw)


def make_run(root, outcomes, sessions=1):
    """outcomes: {(task, state): success} for all 300 pairs."""
    harness_job(root, 0, "a")
    harness_job(root, 0, "b")
    for k in range(1, sessions):
        harness_job(root, k, "a")
    for t in range(10):
        p1_task(root, t, {s: outcomes[(t, s)] for s in range(30)})
    return root


def fail_first(n):
    """n failures: states 0, 1, ... of tasks in turn (round robin), all else successes."""
    out = {(t, s): 1 for t in range(10) for s in range(30)}
    for i in range(n):
        out[(i % 10, i // 10)] = 0
    return out


# ---- known answers --------------------------------------------------------------------------------------------------

def test_pi0_outcomes_as_pi05_give_pi0_numbers(tmp_path):
    pi0 = pi0_rows()
    r = p.analyse(make_run(tmp_path, pi0))
    g, b = r["p1"], r["beside_pi0"]
    assert g["successes"] == 147 and len(g["failed"]) == 153 and not g["passes"]
    assert g["per_task"] == {0: 9, 1: 19, 2: 22, 3: 19, 4: 9, 5: 20, 6: 9, 7: 9, 8: 9, 9: 22}
    assert b["counts"] == {"both": 147, "pi05_only": 0, "pi0_only": 0, "neither": 153}
    assert b["pi05_failed_also_failed_by_pi0"] == 153 and b["pi0_successes"] == 147
    assert r["reading"].startswith("gate fails: 147 of 300 is below 252")


def test_all_succeed_against_pi0(tmp_path):
    r = p.analyse(make_run(tmp_path, fail_first(0)))
    b = r["beside_pi0"]["counts"]
    assert b == {"both": 147, "pi05_only": 153, "pi0_only": 0, "neither": 0}
    assert r["p1"]["successes"] == 300 and r["p1"]["failed"] == []
    assert r["reading"] == "0 failed states (< 8): pi0.5 fails too rarely here for the question; nothing more is run on it"
    text = p.format_report(r)
    assert "P1: 300 of 300 (100.0%, exact 95% 98.8-100.0%), gate >= 252: passes" in text
    assert "failed states (0): none" in text


def test_overlap_with_pi0_counts_by_hand(tmp_path):
    pi0 = pi0_rows()
    out = fail_first(0)
    fails0 = sorted(k for k, y in pi0.items() if y == 0)[:6]       # six states pi0 failed
    wins0 = sorted(k for k, y in pi0.items() if y == 1)[:4]        # four states pi0 solved
    for k in fails0 + wins0:
        out[k] = 0
    r = p.analyse(make_run(tmp_path, out))
    b = r["beside_pi0"]
    assert b["counts"] == {"both": 143, "pi05_only": 147, "pi0_only": 4, "neither": 6}
    assert b["pi05_failed_also_failed_by_pi0"] == 6 and b["pi05_failed"] == 10
    assert "of pi0.5's 10 failed states pi0 also failed 6" in p.format_report(r)


# ---- edges of the gate and the continue rule --------------------------------------------------------------------------

@pytest.mark.parametrize("n_failed, passes, may_run", [(48, True, True), (49, False, True), (8, True, True),
                                                        (7, True, False)])
def test_gate_and_continue_edges(tmp_path, n_failed, passes, may_run):
    r = p.analyse(make_run(tmp_path, fail_first(n_failed)))
    assert r["p1"]["successes"] == 300 - n_failed
    assert r["p1"]["passes"] is passes and r["p1"]["p2_may_run"] is may_run
    if not passes:
        assert r["reading"].startswith("gate fails: 251 of 300 is below 252")
    elif may_run:
        assert r["reading"].startswith(f"{n_failed} failed states (>= 8): P2 may run")
    else:
        assert r["reading"].startswith("7 failed states (< 8): pi0.5 fails too rarely")


def test_failed_list_is_every_failure(tmp_path):
    r = p.analyse(make_run(tmp_path, fail_first(12)))
    assert r["p1"]["failed"] == sorted([i % 10, i // 10] for i in range(12))


# ---- harness ----------------------------------------------------------------------------------------------------------

def test_harness_counts_per_session(tmp_path):
    make_run(tmp_path, fail_first(10), sessions=3)
    h = p.harness(tmp_path)
    assert h == {"same": {"session0": 3, "session1": 3, "session2": 3}, "episodes": 3, "passes": True, "aborted": [],
                 "reference": {"1000": [1, 311], "1001": [0, 520], "1002": [1, 195]}}


def test_harness_b_differs_stops(tmp_path):
    harness_job(tmp_path, 0, "a")
    harness_job(tmp_path, 0, "b", {1000: (1, 311), 1001: (0, 520), 1002: (1, 196)})   # one step differs
    h = p.harness(tmp_path)
    assert h["same"] == {"session0": 2} and not h["passes"]


def test_a_later_session_that_differs_stops_and_is_not_read(tmp_path):
    make_run(tmp_path, fail_first(10))
    harness_job(tmp_path, 1, "a", {1000: (0, 520), 1001: (0, 520), 1002: (1, 195)})
    r = p.analyse(tmp_path)
    assert r["harness"]["same"] == {"session0": 3, "session1": 2} and "p1" not in r
    assert r["reading"].startswith("not read: the harness repeated")


def test_the_first_remaining_session_is_the_reference(tmp_path):
    harness_job(tmp_path, 0, "a", prefix="_aborted_session")
    harness_job(tmp_path, 1, "a")
    harness_job(tmp_path, 1, "b")
    harness_job(tmp_path, 2, "a")
    h = p.harness(tmp_path)
    assert h["same"] == {"session1": 3, "session2": 3} and h["aborted"] == ["_aborted_session0"] and h["passes"]


def test_harness_refusals(tmp_path):
    with pytest.raises(ValueError, match="no session has run"):
        p.harness(tmp_path)
    harness_job(tmp_path, 0, "a")
    with pytest.raises(ValueError, match="session0/b: has 0 of 3"):
        p.harness(tmp_path)
    harness_job(tmp_path, 0, "b", {1000: (1, 311), 1001: (0, 520)})
    with pytest.raises(ValueError, match="session0/b: has 2 of 3"):
        p.harness(tmp_path)


def test_a_later_session_may_not_run_b(tmp_path):
    make_run(tmp_path, fail_first(10), sessions=2)
    harness_job(tmp_path, 1, "b")
    with pytest.raises(ValueError, match="only the first session runs b"):
        p.harness(tmp_path)


# ---- P1 refusals ------------------------------------------------------------------------------------------------------

def test_a_missing_or_partial_task_is_refused(tmp_path):
    make_run(tmp_path, fail_first(10))
    csvf = tmp_path / "p1" / "task_3" / "per_episode_base.csv"
    lines = csvf.read_text().splitlines()
    csvf.write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(ValueError, match="P1 task 3: 29 of 30"):
        p.analyse(tmp_path)
    csvf.unlink()
    with pytest.raises(ValueError, match="P1 task 3 has not run"):
        p.analyse(tmp_path)


def test_pi0_and_pi05_pairs_must_match():
    with pytest.raises(ValueError, match="different"):
        p.beside_pi0({(0, 0): 1}, {(0, 1): 1})


# ---- provenance refusals ------------------------------------------------------------------------------------------------

def _rewrite(root, f, **change):
    path = Path(root, f, "provenance.jsonl")
    r = json.loads(path.read_text().splitlines()[0])
    for k, v in change.items():
        if k in r["settings"]:
            r["settings"][k] = v
        else:
            r[k] = v
    path.write_text(json.dumps(r) + "\n")


@pytest.mark.parametrize("change, match", [
    ({"git_dirty": True}, "a dirty tree"),
    ({"git_dirty_noise_reachability": True}, "a dirty tree"),
    ({"n_action_steps": 50}, "n_action_steps"),
    ({"max_steps": 300}, "n_action_steps or max_steps"),
    ({"rename_map": None}, "rename_map"),
    ({"gpus": ["Tesla T4"]}, "GPUs"),
    ({"gpus": []}, "GPUs"),
    ({"policy_path": POLICY.replace("pi05_libero", "pi0_libero")}, "policy"),
    ({"policy_path": POLICY.replace(p.POLICY_REVISION, "0" * 40)}, "policy"),
    ({"seeds": "71004"}, "eval_noise_selection settings"),
    ({"init_states": "0-28"}, "eval_noise_selection settings"),
    ({"task_id": 4}, "eval_noise_selection settings"),
    ({"policies": "medoid_n8"}, "eval_noise_selection settings"),
])
def test_provenance_refusals(tmp_path, change, match):
    make_run(tmp_path, fail_first(10))
    _rewrite(tmp_path, "p1/task_3", **change)
    with pytest.raises(ValueError, match=match):
        p.check_provenance(tmp_path)


def test_a_missing_dirty_flag_is_refused(tmp_path):
    make_run(tmp_path, fail_first(10))
    path = tmp_path / "harness/session0/a/provenance.jsonl"
    r = json.loads(path.read_text())
    del r["git_dirty_noise_reachability"]
    path.write_text(json.dumps(r) + "\n")
    with pytest.raises(ValueError, match="a dirty tree"):
        p.check_provenance(tmp_path)


def test_harness_settings_are_checked(tmp_path):
    make_run(tmp_path, fail_first(10))
    _rewrite(tmp_path, "harness/session0/b", seeds="1000-1003")
    with pytest.raises(ValueError, match="eval_noise_selection settings"):
        p.check_provenance(tmp_path)


def test_two_commits_packages_or_paths_are_refused(tmp_path):
    make_run(tmp_path, fail_first(10))
    _rewrite(tmp_path, "p1/task_0", git_commit="d" * 40)
    with pytest.raises(ValueError, match="commits"):
        p.check_provenance(tmp_path)
    _rewrite(tmp_path, "p1/task_0", git_commit="c" * 40, packages={"lerobot": "other"})
    with pytest.raises(ValueError, match="packages"):
        p.check_provenance(tmp_path)
    _rewrite(tmp_path, "p1/task_0", packages={"lerobot": {"version": "0.6.2", "commit": "b6ec006"}},
             policy_path="/elsewhere" + POLICY)
    with pytest.raises(ValueError, match="more than one policy path"):
        p.check_provenance(tmp_path)


def test_an_unexpected_folder_or_no_records_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no records"):
        p.check_provenance(tmp_path)
    make_run(tmp_path, fail_first(10))
    write(tmp_path / "p2" / "task_0", 0, [(1, 0, 1, 1)], {"task_id": 0, "init_states": "0", "seeds": "1"})
    with pytest.raises(ValueError, match="unexpected folder"):
        p.check_provenance(tmp_path)


# ---- main --------------------------------------------------------------------------------------------------------------

def test_main_gate_and_report(tmp_path, capsys):
    make_run(tmp_path, fail_first(10))
    assert p.main(["--root", str(tmp_path), "--gate", "harness", "--out", str(tmp_path / "g.json")]) == 0
    assert json.loads((tmp_path / "g.json").read_text())["passes"] is True
    out = tmp_path / "rep.txt"
    assert p.main(["--root", str(tmp_path), "--out", str(out)]) == 0
    text = out.read_text().splitlines()
    assert text[0].startswith("pi0.5 P1") and text[1] == "provenance: 12 records, commit " + "c" * 40
    assert text[-1] == ("READING: 10 failed states (>= 8): P2 may run, after the fixed-noise wrappers accept pi0.5's call "
                        "and check_step5a passes on pi0.5")
    assert json.loads(Path(str(out) + ".json").read_text())["p1"]["successes"] == 290
    harness_job(tmp_path, 1, "a", {1000: (0, 520), 1001: (0, 520), 1002: (1, 195)})
    assert p.main(["--root", str(tmp_path), "--gate", "harness"]) == 1
    with pytest.raises(SystemExit):
        p.main([])


def test_one_dirty_flag_among_several_or_one_other_gpu_is_refused(tmp_path):
    make_run(tmp_path, fail_first(10))
    _rewrite(tmp_path, "p1/task_2", git_dirty_sfbc=True)          # git_dirty_noise_reachability stays False
    with pytest.raises(ValueError, match="a dirty tree"):
        p.check_provenance(tmp_path)
    _rewrite(tmp_path, "p1/task_2", git_dirty_sfbc=False, gpus=["NVIDIA L4", "Tesla T4"])
    with pytest.raises(ValueError, match="GPUs"):
        p.check_provenance(tmp_path)


def test_report_p1_line_with_an_interval_inside_zero_one(tmp_path):
    r = p.analyse(make_run(tmp_path, fail_first(10)))
    assert ("P1: 290 of 300 (96.7%, exact 95% 94.0-98.4%), gate >= 252: passes; per task 0: 29, 1: 29, 2: 29, 3: 29, "
            "4: 29, 5: 29, 6: 29, 7: 29, 8: 29, 9: 29") in p.format_report(r)
