"""Tests for noise_reachability/analyze_step19.py: step 19's (action-offset control) rule and run checks."""
import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "noise_reachability"))
import analyze_step19 as a  # noqa: E402
import analyze_step18 as s18  # noqa: E402
from analyze_step7 import fisher_greater  # noqa: E402

N = 800
STD = [0.01, 0.02, 0.03, 0.004, 0.005, 0.006, 0.1]
POLICY = "/root/.cache/huggingface/hub/models--lerobot--smolvla_libero/snapshots/a24f1f380461b665158d52acd140152c79e8b36d"


def pooled(c1, c2, n=N):
    return {"sampled_offset1": (c1, n), "sampled_offset2": (c2, n)}


# ---- rule -----------------------------------------------------------------------------------------------------------

def test_gate_needs_enough_reference_successes():
    assert not a.rule(a.MIN_REFERENCE - 1, N, pooled(0, 0))["read"]
    assert a.rule(a.MIN_REFERENCE, N, pooled(0, 0))["read"]


def test_fisher_with_holm_over_the_two_scales():
    r = a.rule(50, N, pooled(10, 30))
    assert r["p"]["sampled_offset1"] == fisher_greater(50, 10, N)
    assert r["p"]["sampled_offset2"] == fisher_greater(50, 30, N)
    p1, p2 = r["p"]["sampled_offset1"], r["p"]["sampled_offset2"]
    assert r["conditions"]["sampled_offset1"]["below"] == (p1 < 0.025)
    assert r["conditions"]["sampled_offset2"]["below"] == (p1 < 0.025 and p2 < 0.05)


def test_unequal_episodes_are_refused():
    with pytest.raises(ValueError, match="episodes"):
        a.rule(50, N, {"sampled_offset1": (5, N), "sampled_offset2": (5, N - 10)})


def test_readings():
    assert a.rule(50, N, pooled(2, 3))["reading"].startswith("noise-specific")
    assert a.rule(50, N, pooled(48, 3))["reading"].startswith("not noise-specific")       # scale 1 matches
    assert a.rule(50, N, pooled(3, 60))["reading"].startswith("not noise-specific")       # scale 2 matches
    assert a.rule(50, N, pooled(3, 36))["reading"].startswith("partly")             # p 0.075, ratio lower end 0.46
    assert a.rule(50, N, pooled(36, 36))["reading"].startswith("not resolved")
    assert a.rule(50, N, pooled(3, 40))["reading"].startswith("not noise-specific")       # 40: lower end 0.51 > 0.5
    assert a.rule(50, N, pooled(3, 38))["reading"].startswith("partly")                   # 38: lower end 0.49
    r = a.rule(200, N, pooled(150, 150))                       # below, but keeping more than half
    assert all(v["below"] and v["keeps_half"] for v in r["conditions"].values())
    assert r["reading"].startswith("noise helps more")


def test_keeps_half_uses_step_18s_ratio_interval():
    r = a.rule(50, N, pooled(48, 3))
    assert r["conditions"]["sampled_offset1"]["ratio_interval"] == s18.ratio_interval(48, 50)
    assert r["conditions"]["sampled_offset1"]["keeps_half"] == (s18.ratio_interval(48, 50)[0] > 0.5)


def test_reference_is_step_18s_committed_report():
    ref = a.step18_reference()
    assert ref["0/8"] == (8, 100) and ref["0/6"] == (12, 100) and a.reference_counts(ref, a.STATES) == (50, 800)
    assert a.reference_counts(ref, [(0, 8), (0, 6)]) == (20, 200)


def test_reference_refuses_another_file(tmp_path):
    f = tmp_path / "r.json"
    f.write_text(a.STEP18_REPORT.read_text() + " ")
    with pytest.raises(ValueError, match="not step 18"):
        a.step18_reference(f)


def test_protocol_constants():
    assert a.STATES == s18.STATES and a.CONDITIONS == ("sampled_offset1", "sampled_offset2")
    ids = [k for t, s in a.STATES for k in a.condition_ids(t, s)]
    assert len(ids) == len(set(ids)) == 800 and min(ids) == 30000 and max(ids) < 90000
    assert all(len(b) == 10 for t, s in a.STATES for b in a.blocks(t, s))
    old = {k for t, s in s18.STATES for c in s18.CONDITIONS for k in s18.condition_ids(t, s, c)}
    assert not old & set(ids)


# ---- a synthetic run ----------------------------------------------------------------------------------------------

def write_csv(path, task, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["task_id", "seed", "init_state", "success", "steps"])
        for (seed, state), (succ, steps) in sorted(rows.items()):
            w.writerow([task, seed, state, succ, steps])


def add_prov(folder, settings, std=STD, **extra):
    folder.mkdir(parents=True, exist_ok=True)
    st = dict({"n_action_steps": 10, "max_steps": 520, "policy_path": POLICY, "jitter_seeds": None, "record_dir": None,
               "lora_dir": None, "feature_dir": None, "rho": None, "sigma": None}, **settings)
    rec = dict({"git_commit": "abc", "git_dirty": False, "git_dirty_noise_reachability": False,
                "packages": {"torch": "2.11.0"}, "gpus": ["Tesla T4", "Tesla T4"], "settings": st,
                "action_offset_std": std}, **extra)
    with open(folder / "provenance.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


def make_run(root, success=None, harness_change=None, skip=None, settings_change=None, std=STD):
    success = success or (lambda c, t, s, k: False)
    for (t, s), rows in s18.committed_harness().items():
        rows = {**rows, **(harness_change or {}).get((t, s), {})}
        write_csv(a.harness_file(root, 0, t, s), t, {(1000 + k, s): v for k, v in rows.items()})
        add_prov(a.harness_dir(root, 0, t, s), {"task_id": t, "init_state": s, "family": "repeat",
                                                 "action_offset_scale": 0.0,
                                                 "noise_ids": a.ids_spec(s18.harness_ids(t, s))}, std=std)
    for t, s in a.STATES:
        for label, scale in a.SCALES.items():
            for b, ids in enumerate(a.blocks(t, s)):
                if (label, t, s, b) == skip:
                    continue
                rows = {(1000 + k, s): (int(success(label, t, s, k)), 300 if success(label, t, s, k) else 520)
                        for k in ids}
                write_csv(a.block_file(root, t, s, label, b), t, rows)
                st = {"task_id": t, "init_state": s, "family": "sampled", "action_offset_scale": scale,
                      "noise_ids": a.ids_spec(ids)}
                st.update((settings_change or {}).get((label, t, s, b), {}))
                add_prov(a.block_dir(root, t, s, label, b), st, std=std)
    return root


@pytest.fixture(autouse=True)
def _std(monkeypatch):
    import action_offset
    monkeypatch.setattr(action_offset, "ACTION_STD", STD)


def test_known_answer_on_a_synthetic_run(tmp_path):
    # scale 1: j == 0 on every state (8); scale 2: j in (0, 1, 2) (24, 16 of them not at scale 1)
    def success(c, t, s, k):
        j = (k - 30000) % 200
        return j == 0 if c == "sampled_offset1" else j in (0, 1, 2)
    r, eps = a.analyse(make_run(tmp_path / "k", success=success))
    assert r["reference"] == [50, 800] and r["pooled"] == {"sampled_offset1": [8, 800], "sampled_offset2": [24, 800]}
    assert len(eps) == 1600
    assert r["rule"]["p"]["sampled_offset1"] == fisher_greater(50, 8, 800)
    assert r["reported"]["scale2_vs_scale1"]["scale2_only"] == 16 and r["reported"]["scale2_vs_scale1"]["scale1_only"] == 0
    assert r["per_state"]["0/6"] == {"repeat_step18": [12, 100], "sampled_offset1": [1, 100], "sampled_offset2": [3, 100]}
    text = a.format_report(r)
    assert "reference, step 18 repeat on the kept states: 50/800" in text and r["reading"] in text


def test_harness_drops_a_state_that_does_not_reproduce_and_the_reference_follows(tmp_path):
    root = make_run(tmp_path / "one", harness_change={(0, 6): {10009: (1, 450)}})
    r, _ = a.analyse(root)
    assert [0, 6] not in r["kept"] and r["reference"] == [38, 700]
    two = make_run(tmp_path / "two", harness_change={(0, 6): {10009: (1, 450)}, (7, 47): {6000: (1, 300)}})
    r, eps = a.analyse(two)
    assert eps is None and r["reading"].startswith("not read")


def test_refusals(tmp_path):
    with pytest.raises(ValueError, match="finish the run"):
        a.analyse(make_run(tmp_path / "skip", skip=("sampled_offset2", 6, 8, 9)))
    with pytest.raises(ValueError, match="scale"):
        a.analyse(make_run(tmp_path / "sc", settings_change={("sampled_offset1", 0, 6, 3): {"action_offset_scale": 2.0}}))
    with pytest.raises(ValueError, match="family"):
        a.analyse(make_run(tmp_path / "fam", settings_change={("sampled_offset2", 0, 6, 3): {"family": "repeat"}}))
    with pytest.raises(ValueError, match="block 2 ids"):
        a.analyse(make_run(tmp_path / "ids", settings_change={("sampled_offset1", 4, 11, 2): {"noise_ids": "1-10"}}))
    with pytest.raises(ValueError, match="action_offset_std"):
        a.analyse(make_run(tmp_path / "std", std=[x * 2 for x in STD]))
    with pytest.raises(ValueError, match="plain search"):
        a.analyse(make_run(tmp_path / "rho", settings_change={("sampled_offset1", 0, 8, 0): {"rho": 0.5}}))


def test_settings_from_the_real_parser_pass_their_own_folder_and_fail_others(tmp_path):
    import deep_noise_search as d

    def rec(argv):
        st = vars(d.parse_args(argv + ["--output_dir", "x"]))
        st.update(policy_path=POLICY)
        return {"settings": st, "action_offset_std": STD}
    for label, scale in a.SCALES.items():
        ids = a.ids_spec(a.blocks(0, 8)[0])
        r = rec(["--family", "sampled", "--action_offset_scale", f"{scale:g}", "--task_id", "0", "--init_state", "8",
                 "--noise_ids", ids])
        a.check_settings(tmp_path, a.block_dir(tmp_path, 0, 8, label, 0) / "provenance.jsonl", r)
        other = "sampled_offset2" if label == "sampled_offset1" else "sampled_offset1"
        with pytest.raises(ValueError):
            a.check_settings(tmp_path, a.block_dir(tmp_path, 0, 8, other, 0) / "provenance.jsonl", r)
    h = rec(["--family", "repeat", "--action_offset_scale", "0", "--task_id", "0", "--init_state", "8",
             "--noise_ids", "10000-10001"])
    a.check_settings(tmp_path, a.harness_dir(tmp_path, 0, 0, 8) / "provenance.jsonl", h)
    with pytest.raises(ValueError):
        a.check_settings(tmp_path, a.block_dir(tmp_path, 0, 8, "sampled_offset1", 0) / "provenance.jsonl", h)


def test_main_writes_report_and_table(tmp_path):
    root = make_run(tmp_path / "m")
    assert a.main(["--root", str(root), "--gate", "harness", "--out", str(tmp_path / "h.json")]) == 0
    assert a.main(["--root", str(root), "--out", str(tmp_path / "r.txt"), "--table", str(tmp_path / "t.csv")]) == 0
    assert (tmp_path / "r.txt.json").exists() and len((tmp_path / "t.csv").read_text().splitlines()) == 1601


def test_the_analysis_runs_with_the_standard_library_only(tmp_path):
    """The notebook runs analyze_step19.py under `python -S` (no numpy): the gate must not import numpy."""
    import subprocess
    root = make_run(tmp_path / "s")
    code = ("import sys; sys.path.insert(0, 'noise_reachability'); import action_offset; "
            f"action_offset.ACTION_STD = {STD!r}; import analyze_step19 as a; "
            f"h = a.gate({str(root)!r}); print(h['passes'], 'numpy' in sys.modules)")
    r = subprocess.run([sys.executable, "-S", "-c", code], cwd=Path(a.__file__).parent.parent, capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.split() == ["True", "False"]


def test_noise_helps_more_needs_only_one_scale_keeping_half():
    r = a.rule(200, N, pooled(150, 40))
    c = r["conditions"]
    assert c["sampled_offset1"]["below"] and c["sampled_offset1"]["keeps_half"]
    assert c["sampled_offset2"]["below"] and not c["sampled_offset2"]["keeps_half"]
    assert r["reading"].startswith("noise helps more")
    assert c["sampled_offset1"]["successes"] == 150 and c["sampled_offset2"]["successes"] == 40


def _add_session(root, session, change=None):
    for (t, s), rows in s18.committed_harness().items():
        rows = {**rows, **(change or {}).get((t, s), {})}
        write_csv(a.harness_file(root, session, t, s), t, {(1000 + k, s): v for k, v in rows.items()})
        add_prov(a.harness_dir(root, session, t, s), {"task_id": t, "init_state": s, "family": "repeat",
                                                       "action_offset_scale": 0.0,
                                                       "noise_ids": a.ids_spec(s18.harness_ids(t, s))})


def test_every_later_session_must_reproduce_the_kept_states(tmp_path):
    ok = make_run(tmp_path / "ok")
    _add_session(ok, 1)
    _add_session(ok, 2)
    h = a.gate(ok)
    assert h["passes"] and len(h["sessions"]) == 3 and not h["later_differ"]
    bad = make_run(tmp_path / "bad")
    _add_session(bad, 1, {(4, 26): {10033: (0, 520)}})
    h = a.gate(bad)
    assert not h["passes"] and h["later_differ"] == ["session 1: 4/26"]
    r, eps = a.analyse(bad)
    assert eps is None and r["reading"].startswith("not read: a later session")
    late = make_run(tmp_path / "late")                 # a later session differing on a state already dropped is fine
    _add_session(late, 1, {(0, 6): {10009: (1, 450)}})
    late_dropped = make_run(tmp_path / "late2", harness_change={(0, 6): {10009: (1, 450)}})
    _add_session(late_dropped, 1, {(0, 6): {10009: (1, 450)}})
    assert not a.gate(late)["passes"] and a.gate(late_dropped)["passes"]
