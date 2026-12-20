"""noise_reachability/analyze_xvla_p1.py: P1 of README "Third VLA: X-VLA, P1". Known answers against pi0's and pi0.5's
committed P1, the gate and the continue rule at their edges, and refusals (X-VLA's revision, absolute control)."""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_xvla_p1 as x  # noqa: E402
from analyze_pi05_main import p1_rows as pi05_rows  # noqa: E402
from analyze_pi0_lerobot_eval import p1_rows as pi0_rows  # noqa: E402

POLICY = f"/root/.cache/huggingface/hub/{x.POLICY_SNAPSHOT}"
HARNESS_OK = {1000: (1, 311), 1001: (0, 520), 1002: (1, 195)}


def record(settings, commit="c" * 40, **kw):
    r = {"git_commit": commit, "git_dirty": False, "git_dirty_noise_reachability": False, "gpus": ["NVIDIA L4"],
         "packages": {"lerobot": {"version": "0.6.2", "commit": "b6ec006"}}, "control_mode": "absolute",
         "settings": {"policy_path": POLICY, "rename_map": {}, "n_action_steps": 10, "max_steps": 520,
                      "policies": "base", **settings}}
    r.update(kw)
    return r


def write(folder, task, rows, settings, **kw):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "per_episode_base.csv", "w") as f:
        f.write("task_id,seed,init_state,success,steps\n")
        for seed, s, y, n in rows:
            f.write(f"{task},{seed},{s},{y},{n}\n")
    with open(folder / "provenance.jsonl", "a") as f:
        f.write(json.dumps(record(settings, **kw)) + "\n")


def harness_job(root, session, job, rows=None, **kw):
    rows = rows or HARNESS_OK
    write(root / "harness" / f"session{session}" / job, 5, [(seed, 0, y, n) for seed, (y, n) in rows.items()],
          {"task_id": 5, "init_states": "0", "seeds": "1000-1002"}, **kw)


def p1_task(root, t, outcome, **kw):
    write(root / "p1" / f"task_{t}", t, [(71000 + t, s, outcome[s], 300 if outcome[s] else 520) for s in range(30)],
          {"task_id": t, "init_states": "0-29", "seeds": str(71000 + t)}, **kw)


def make_run(root, outcomes, task0_kw=None):
    harness_job(root, 0, "a")
    harness_job(root, 0, "b")
    for t in range(10):
        p1_task(root, t, {s: outcomes[(t, s)] for s in range(30)}, **((task0_kw or {}) if t == 0 else {}))
    return root


def fail_first(n):
    out = {(t, s): 1 for t in range(10) for s in range(30)}
    for i in range(n):
        out[(i % 10, i // 10)] = 0
    return out


# ---- known answers --------------------------------------------------------------------------------------------------

def test_pi05_outcomes_as_xvla_give_pi05_numbers(tmp_path):
    pi05 = pi05_rows()
    r = x.analyse(make_run(tmp_path, pi05))
    g = r["p1"]
    assert g["successes"] == 285 and len(g["failed"]) == 15 and g["passes"] and g["p2_may_run"]
    assert g["per_task"] == {0: 30, 1: 30, 2: 30, 3: 29, 4: 30, 5: 30, 6: 29, 7: 29, 8: 20, 9: 28}
    b5, b0 = r["beside"]["pi05"], r["beside"]["pi0"]
    assert b5["counts"] == {"both": 285, "xvla_only": 0, "other_only": 0, "neither": 15}
    assert b5["xvla_failed_also_failed_by_other"] == 15 and b5["other_successes"] == 285
    # pi0.5's committed P1 beside pi0's (README "Result, P1 run 1"): both 143, pi0.5 only 142, pi0 only 4, neither 11
    assert b0["counts"] == {"both": 143, "xvla_only": 142, "other_only": 4, "neither": 11}
    assert b0["xvla_failed_also_failed_by_other"] == 11 and b0["other_successes"] == 147
    assert r["reading"] == "15 failed states (>= 8): P2 may run, after check_step5a passes on X-VLA"
    text = x.format_report(r)
    assert "P1: 285 of 300 (95.0%, exact 95% 91.9-97.2%), gate >= 243: passes" in text
    assert ("beside pi0's P1 (147 of 300) on the same pairs: both 143, X-VLA only 142, pi0 only 4, neither 11; "
            "of X-VLA's 15 failed states pi0 also failed 11") in text
    assert ("beside pi0.5's P1 (285 of 300) on the same pairs: both 285, X-VLA only 0, pi0.5 only 0, neither 15; "
            "of X-VLA's 15 failed states pi0.5 also failed 15") in text


def test_pi0_outcomes_fail_the_gate(tmp_path):
    r = x.analyse(make_run(tmp_path, pi0_rows()))
    assert r["p1"]["successes"] == 147 and not r["p1"]["passes"]
    assert r["reading"].startswith("gate fails: 147 of 300 is below 243")


def test_all_succeed(tmp_path):
    r = x.analyse(make_run(tmp_path, fail_first(0)))
    assert r["p1"]["successes"] == 300 and r["p1"]["failed"] == []
    assert r["beside"]["pi05"]["counts"] == {"both": 285, "xvla_only": 15, "other_only": 0, "neither": 0}
    assert r["reading"] == "0 failed states (< 8): X-VLA fails too rarely here for the question; nothing more is run on it"
    assert "failed states (0): none" in x.format_report(r)
    assert "failed at the 520-step limit: 0; ended earlier: 0" in x.format_report(r)


def test_failures_at_and_before_the_step_limit(tmp_path):
    make_run(tmp_path, fail_first(10))                     # make_run writes 520 steps for every failure
    f = tmp_path / "p1" / "task_2" / "per_episode_base.csv"
    lines = f.read_text().splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith("2,71002,0,0,"))
    lines[i] = "2,71002,0,0,519"                            # one failure ended one step early
    f.write_text("\n".join(lines) + "\n")
    r = x.analyse(tmp_path)
    assert (r["p1"]["failed_at_step_limit"], r["p1"]["failed_before_step_limit"]) == (9, 1)
    assert "failed at the 520-step limit: 9; ended earlier: 1" in x.format_report(r)


# ---- edges of the gate and the continue rule --------------------------------------------------------------------------

@pytest.mark.parametrize("n_failed, passes, may_run", [(57, True, True), (58, False, True), (8, True, True),
                                                        (7, True, False)])
def test_gate_and_continue_edges(tmp_path, n_failed, passes, may_run):
    r = x.analyse(make_run(tmp_path, fail_first(n_failed)))
    assert r["p1"]["successes"] == 300 - n_failed
    assert r["p1"]["passes"] is passes and r["p1"]["p2_may_run"] is may_run
    if not passes:
        assert r["reading"].startswith("gate fails: 242 of 300 is below 243")
    elif may_run:
        assert r["reading"].startswith(f"{n_failed} failed states (>= 8): P2 may run")
    else:
        assert r["reading"].startswith("7 failed states (< 8): X-VLA fails too rarely")


def test_a_harness_that_does_not_repeat_stops_before_p1(tmp_path):
    harness_job(tmp_path, 0, "a")
    harness_job(tmp_path, 0, "b", rows={1000: (1, 311), 1001: (1, 400), 1002: (1, 195)})
    r = x.analyse(tmp_path)
    assert "p1" not in r and r["reading"].startswith("not read: the harness repeated")
    assert x.main(["--root", str(tmp_path), "--gate", "harness"]) == 1


def test_the_harness_gate_passes_on_a_repeating_harness(tmp_path, capsys):
    harness_job(tmp_path, 0, "a")
    harness_job(tmp_path, 0, "b")
    assert x.main(["--root", str(tmp_path), "--gate", "harness", "--out", str(tmp_path / "g.json")]) == 0
    assert json.loads((tmp_path / "g.json").read_text())["passes"] is True


# ---- refusals ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kw, match", [
    ({"control_mode": "relative"}, "control_mode"),
    ({"control_mode": None}, "control_mode"),
    ({"gpus": ["Tesla T4"]}, "GPUs"),
    ({"git_dirty": True}, "dirty"),
    ({"git_dirty_noise_reachability": True}, "dirty"),
    ({"git_dirty_sfbc": True}, "dirty"),            # one of two flags dirty: every flag must be clean
    ({"gpus": ["NVIDIA L4", "Tesla T4"]}, "GPUs"),
    ({"commit": "d" * 40}, "commits"),
    ({"packages": {"lerobot": {"version": "0.6.2", "commit": "0123abc"}}}, "lerobot"),
    ({"packages": {"lerobot": "0.6.2"}}, "lerobot"),
    ({"packages": {}}, "lerobot"),
])
def test_refusals_in_one_record(tmp_path, kw, match):
    make_run(tmp_path, fail_first(10), task0_kw=kw)
    with pytest.raises(ValueError, match=match):
        x.analyse(tmp_path)


def test_a_record_without_control_mode_is_refused(tmp_path):
    make_run(tmp_path, fail_first(10))
    f = tmp_path / "p1" / "task_3" / "provenance.jsonl"
    r = json.loads(f.read_text())
    del r["control_mode"]
    f.write_text(json.dumps(r) + "\n")
    with pytest.raises(ValueError, match="control_mode"):
        x.analyse(tmp_path)


@pytest.mark.parametrize("field, value, match", [
    ("policy_path", "/root/.cache/huggingface/hub/models--lerobot--pi05_libero_finetuned_v044/snapshots/"
                    "7152f13e34c6c115d808aea0e5d08aca74eac14b", "policy"),
    ("policy_path", "/root/.cache/huggingface/hub/models--lerobot--xvla-libero/snapshots/" + "0" * 40, "policy"),
    ("n_action_steps", 30, "n_action_steps"),
    ("max_steps", 800, "max_steps"),
    ("rename_map", {"a": "b"}, "rename_map"),
])
def test_wrong_settings_are_refused(tmp_path, field, value, match):
    make_run(tmp_path, fail_first(10))
    f = tmp_path / "p1" / "task_4" / "provenance.jsonl"
    r = json.loads(f.read_text())
    r["settings"][field] = value
    f.write_text(json.dumps(r) + "\n")
    with pytest.raises(ValueError, match=match):
        x.analyse(tmp_path)


def test_no_records_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no records"):
        x.check_provenance(tmp_path)


def test_two_policy_paths_are_refused(tmp_path):
    make_run(tmp_path, fail_first(10))
    f = tmp_path / "p1" / "task_5" / "provenance.jsonl"
    r = json.loads(f.read_text())
    r["settings"]["policy_path"] = "/elsewhere/" + x.POLICY_SNAPSHOT
    f.write_text(json.dumps(r) + "\n")
    with pytest.raises(ValueError, match="more than one policy path"):
        x.analyse(tmp_path)


def test_changed_packages_are_refused(tmp_path):
    make_run(tmp_path, fail_first(10))
    f = tmp_path / "p1" / "task_6" / "provenance.jsonl"
    r = json.loads(f.read_text())
    r["packages"] = {"lerobot": {"version": "0.6.3"}}
    f.write_text(json.dumps(r) + "\n")
    with pytest.raises(ValueError, match="packages"):
        x.analyse(tmp_path)


def test_beside_refuses_other_pairs():
    with pytest.raises(ValueError, match="different"):
        x.beside({(0, 0): 1}, {(0, 1): 1})


def test_report_and_json_written(tmp_path, capsys):
    make_run(tmp_path, fail_first(10))
    out = tmp_path / "rep.txt"
    assert x.main(["--root", str(tmp_path), "--out", str(out)]) == 0
    assert out.read_text().startswith('X-VLA P1 (README "Third VLA: X-VLA, P1")')
    assert json.loads(Path(str(out) + ".json").read_text())["p1"]["successes"] == 290
