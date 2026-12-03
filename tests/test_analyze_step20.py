"""Tests for noise_reachability/analyze_step20.py: step 20's (must the arm offset persist?) rule and run checks."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "noise_reachability"))
import analyze_step20 as a  # noqa: E402
import analyze_step18 as s18  # noqa: E402
import analyze_step19 as s19  # noqa: E402
import stratified_tests as st  # noqa: E402

STD = [0.01, 0.02, 0.03, 0.004, 0.005, 0.006, 0.1]
POLICY = "/root/.cache/huggingface/hub/models--lerobot--smolvla_libero/snapshots/a24f1f380461b665158d52acd140152c79e8b36d"
LABELS = [f"{t}/{s}" for t, s in a.STATES]


def strata(const, redrawn, n=50):
    """Per-state counts from two lists of eight successes."""
    return {lab: {a.CONSTANT: (c, n), a.REDRAWN: (r, n)} for lab, c, r in zip(LABELS, const, redrawn)}


# ---- rule -----------------------------------------------------------------------------------------------------------

def test_gate_needs_enough_constant_successes():
    assert not a.rule(strata([1] * 8 + [], [0] * 8))["read"]                 # 8 < 10
    assert a.rule(strata([2, 2, 1, 1, 1, 1, 1, 1], [0] * 8))["read"]          # 10


def test_the_test_is_the_exact_stratified_one():
    c, r = [5, 4, 0, 3, 2, 6, 1, 3], [1, 0, 0, 2, 0, 1, 0, 0]
    res = a.rule(strata(c, r))
    want = st.exact_stratified_greater([(x, 50, y, 50) for x, y in zip(c, r)])
    assert res["p"] == want and res["passes"] == (want < a.ALPHA)
    assert res["constant"] == sum(c) and res["redrawn"] == sum(r)
    assert res["ratio_interval"] == list(s18.ratio_interval(sum(r), sum(c)))


def test_readings():
    persist = a.rule(strata([4] * 8, [0] * 8))
    assert persist["passes"] and persist["reading"].startswith("the offset must persist")
    same = a.rule(strata([4] * 8, [4] * 8))
    assert not same["passes"] and same["ratio_interval"][0] > a.KEEP
    assert same["reading"].startswith("not shown") and "added action variation" in same["reading"]
    unclear = a.rule(strata([2] * 8, [1] * 8))                 # 16 vs 8: p ~0.07, lower end of the ratio < 0.5
    assert not unclear["passes"] and unclear["ratio_interval"][0] <= a.KEEP
    assert unclear["reading"].startswith("not shown") and "added action variation" not in unclear["reading"]


def test_unequal_episodes_are_refused():
    s = strata([4] * 8, [0] * 8)
    s["0/8"][a.REDRAWN] = (0, 40)
    with pytest.raises(ValueError, match="unequal"):
        a.rule(s)


def test_protocol_constants():
    assert a.STATES == s18.STATES
    assert a.CONDITIONS == ("sampled_offset1", "sampled_offset1_rho0", "sampled_offset1_rho0.5")
    assert a.TESTED == ("sampled_offset1", "sampled_offset1_rho0") and a.ALPHA == 0.05 and a.MIN_CONSTANT == 10
    ids = [k for t, s in a.STATES for k in a.condition_ids(t, s)]
    assert len(ids) == len(set(ids)) == 400 and min(ids) == 34000 and max(ids) == 35449
    assert all(len(b) == 10 for t, s in a.STATES for b in a.blocks(t, s))
    old = {k for t, s in s19.STATES for k in s19.condition_ids(t, s)}
    old |= {k for t, s in s18.STATES for c in s18.CONDITIONS for k in s18.condition_ids(t, s, c)}
    assert not old & set(ids)
    assert a.flags(a.CONSTANT) == "--family sampled --action_offset_scale 1"
    assert a.flags(a.REDRAWN) == "--family sampled --action_offset_scale 1 --offset_rho 0"
    assert a.flags(a.DRIFTING) == "--family sampled --action_offset_scale 1 --offset_rho 0.5"


def test_flags_parse_to_the_settings_the_check_expects(tmp_path):
    """Each condition's flags, through the real parser, pass check_settings in its own folder only."""
    import deep_noise_search as d

    ids = a.ids_spec(a.blocks(4, 26)[1])
    for label in a.CONDITIONS:
        argv = a.flags(label).split() + ["--task_id", "4", "--init_state", "26", "--noise_ids", ids, "--output_dir", "x"]
        stg = vars(d.parse_args(argv))
        stg.update(policy_path=POLICY)
        r = {"settings": stg, "action_offset_std": STD}
        a.check_settings(tmp_path, a.block_dir(tmp_path, 4, 26, label, 1) / "provenance.jsonl", r, STD)
        for other in a.CONDITIONS:
            if other != label:
                with pytest.raises(ValueError):
                    a.check_settings(tmp_path, a.block_dir(tmp_path, 4, 26, other, 1) / "provenance.jsonl", r, STD)
        with pytest.raises(ValueError, match="block"):
            a.check_settings(tmp_path, a.block_dir(tmp_path, 4, 26, label, 2) / "provenance.jsonl", r, STD)


def test_step19_reference_is_its_committed_report(tmp_path):
    c = a.step19_constant()
    assert sum(v[0] for v in c.values()) == 55 and sum(v[1] for v in c.values()) == 800
    f = tmp_path / "r.json"
    f.write_text(a.STEP19_REPORT.read_text() + " ")
    with pytest.raises(ValueError, match="not step 19"):
        a.step19_constant(f)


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


def add_prov(folder, settings, std=STD):
    folder.mkdir(parents=True, exist_ok=True)
    stg = dict({"n_action_steps": 10, "max_steps": 520, "policy_path": POLICY, "jitter_seeds": None, "record_dir": None,
                "lora_dir": None, "feature_dir": None, "rho": None, "sigma": None, "offset_rho": None}, **settings)
    rec = {"git_commit": "abc", "git_dirty": False, "git_dirty_noise_reachability": False,
           "packages": {"torch": "2.11.0"}, "gpus": ["Tesla T4", "Tesla T4"], "settings": stg,
           "action_offset_std": std}
    with open(folder / "provenance.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


def add_session(root, session, change=None):
    for (t, s), rows in s18.committed_harness().items():
        rows = {**rows, **(change or {}).get((t, s), {})}
        write_csv(s19.harness_file(root, session, t, s), t, {(1000 + k, s): v for k, v in rows.items()})
        add_prov(s19.harness_dir(root, session, t, s), {"task_id": t, "init_state": s, "family": "repeat",
                                                         "action_offset_scale": 0.0,
                                                         "noise_ids": a.ids_spec(s18.harness_ids(t, s))})


def make_run(root, success=None, harness_change=None, skip=(), settings_change=None, conditions=a.CONDITIONS):
    success = success or (lambda c, t, s, k: False)
    add_session(root, 0, harness_change)
    for t, s in a.STATES:
        for label in conditions:
            for b, ids in enumerate(a.blocks(t, s)):
                if (label, t, s, b) in skip:
                    continue
                rows = {(1000 + k, s): (int(success(label, t, s, k)), 300 if success(label, t, s, k) else 520)
                        for k in ids}
                write_csv(a.block_file(root, t, s, label, b), t, rows)
                stg = {"task_id": t, "init_state": s, "family": "sampled", "action_offset_scale": 1.0,
                       "offset_rho": a.RHO[label], "noise_ids": a.ids_spec(ids)}
                stg.update((settings_change or {}).get((label, t, s, b), {}))
                add_prov(a.block_dir(root, t, s, label, b), stg)
    return root


@pytest.fixture(autouse=True)
def _std(monkeypatch):
    import action_offset
    monkeypatch.setattr(action_offset, "ACTION_STD", STD)


def _j(k):
    return (k - a.ID_BASE) % a.ID_STRIDE


def test_known_answer_on_a_synthetic_run(tmp_path):
    # constant: j < 3 on every state (24 of 400); redrawn: j == 0 on 0/8 only (1); drifting: j < 2 (16)
    def success(c, t, s, k):
        return {a.CONSTANT: _j(k) < 3, a.REDRAWN: _j(k) == 0 and (t, s) == (0, 8), a.DRIFTING: _j(k) < 2}[c]
    r, eps = a.analyse(make_run(tmp_path / "k", success=success))
    assert r["pooled"] == {a.CONSTANT: [24, 400], a.REDRAWN: [1, 400], a.DRIFTING: [16, 400]}
    assert r["episodes"] == 1200 and r["per_state"]["0/8"] == {a.CONSTANT: [3, 50], a.REDRAWN: [1, 50],
                                                              a.DRIFTING: [2, 50]}
    want = st.exact_stratified_greater([(3, 50, 1 if lab == "0/8" else 0, 50) for lab in LABELS])
    assert r["rule"]["p"] == want and r["rule"]["passes"]
    rep = r["reported"]
    assert rep["pooled_fisher_p"] == st.fisher_greater(24, 400, 1, 400)
    assert rep["drifting"]["ratio_interval"] == list(s18.ratio_interval(16, 24))
    assert rep["step19_constant"]["pooled"] == [55, 800]
    text = a.format_report(r)
    assert r["reading"] in text and "step 19's sampled_offset1 on the kept states (other ids) 55/800" in text
    assert "0/8: sampled_offset1 3/50, sampled_offset1_rho0 1/50, sampled_offset1_rho0.5 2/50" in text


def test_the_drifting_condition_may_be_missing_but_not_the_tested_ones(tmp_path):
    r, eps = a.analyse(make_run(tmp_path / "d", conditions=a.TESTED))
    assert r["rule"]["read"] is False                                  # no successes: gate fails
    assert r["reported"]["drifting"].startswith("not complete") and eps[a.DRIFTING] is None
    part = make_run(tmp_path / "p", skip={(a.DRIFTING, 7, 47, 4)})
    r, _ = a.analyse(part)
    assert isinstance(r["reported"]["drifting"], str)
    with pytest.raises(ValueError, match="finish the run"):
        a.analyse(make_run(tmp_path / "s", skip={(a.REDRAWN, 6, 8, 2)}))


def test_harness_drops_a_state_and_the_strata_follow(tmp_path):
    r, _ = a.analyse(make_run(tmp_path / "one", harness_change={(0, 6): {10009: (1, 450)}}))
    assert [0, 6] not in r["kept"] and r["pooled"][a.CONSTANT] == [0, 350] and "0/6" not in r["per_state"]
    assert r["reported"]["step19_constant"]["pooled"] == [45, 700]       # step 19's 0/6 had 10 of 100
    r, eps = a.analyse(make_run(tmp_path / "two", harness_change={(0, 6): {10009: (1, 450)},
                                                                    (7, 47): {6000: (1, 300)}}))
    assert eps is None and r["reading"].startswith("not read")


def test_refusals(tmp_path):
    with pytest.raises(ValueError, match="rho"):
        a.analyse(make_run(tmp_path / "rho", settings_change={(a.REDRAWN, 0, 6, 3): {"offset_rho": 0.5}}))
    with pytest.raises(ValueError, match="rho"):
        a.analyse(make_run(tmp_path / "c1", settings_change={(a.CONSTANT, 0, 6, 3): {"offset_rho": 1.0}}))
    with pytest.raises(ValueError, match="scale"):
        a.analyse(make_run(tmp_path / "sc", settings_change={(a.CONSTANT, 0, 6, 3): {"action_offset_scale": 2.0}}))
    with pytest.raises(ValueError, match="block 2 ids"):
        a.analyse(make_run(tmp_path / "ids", settings_change={(a.DRIFTING, 4, 11, 2): {"noise_ids": "1-10"}}))
    with pytest.raises(ValueError, match="plain search"):
        a.analyse(make_run(tmp_path / "nr", settings_change={(a.CONSTANT, 0, 8, 0): {"rho": 0.5}}))
    root = make_run(tmp_path / "h")
    add_prov(s19.harness_dir(root, 0, 0, 8), {"task_id": 0, "init_state": 8, "family": "repeat",
                                               "action_offset_scale": 0.0, "offset_rho": 0.0,
                                               "noise_ids": a.ids_spec(s18.harness_ids(0, 8))})
    with pytest.raises(ValueError, match="harness with --offset_rho"):
        a.analyse(root)


def test_every_later_session_must_reproduce(tmp_path):
    bad = make_run(tmp_path / "bad")
    add_session(bad, 1, {(4, 26): {10033: (0, 520)}})
    h = a.gate(bad)
    assert not h["passes"] and h["later_differ"] == ["session 1: 4/26"]


def test_main_writes_report_and_table(tmp_path):
    root = make_run(tmp_path / "m")
    assert a.main(["--root", str(root), "--gate", "harness", "--out", str(tmp_path / "h.json")]) == 0
    assert a.main(["--root", str(root), "--out", str(tmp_path / "r.txt"), "--table", str(tmp_path / "t.csv")]) == 0
    assert (tmp_path / "r.txt.json").exists() and len((tmp_path / "t.csv").read_text().splitlines()) == 1201


def test_the_analysis_runs_with_the_standard_library_only(tmp_path):
    root = make_run(tmp_path / "s")
    code = ("import sys; sys.path.insert(0, 'noise_reachability'); import action_offset; "
            f"action_offset.ACTION_STD = {STD!r}; import analyze_step20 as a; "
            f"h = a.gate({str(root)!r}); r, e = a.analyse({str(root)!r}); print(h['passes'], 'numpy' in sys.modules)")
    p = subprocess.run([sys.executable, "-S", "-c", code], cwd=Path(a.__file__).parent.parent, capture_output=True,
                       text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    assert p.stdout.split() == ["True", "False"]


def test_reported_values_and_text(tmp_path):
    def success(c, t, s, k):
        return c == a.CONSTANT and _j(k) < 3
    r, _ = a.analyse(make_run(tmp_path / "v", success=success, harness_change={(0, 6): {10009: (1, 450)}}))
    s = r["reported"]["step19_constant"]                    # 21/350 here against step 19's 45/700
    assert s["pooled"] == [45, 700]
    assert s["p_two_sided"] == pytest.approx(min(1.0, 2 * min(st.fisher_greater(21, 350, 45, 700),
                                                                st.fisher_greater(45, 700, 21, 350))))
    assert s["p_two_sided"] < 1.0
    text = a.format_report(r)
    assert "sampled_offset1 21/350 (6.0%)" in text and "dropped (did not reproduce): ['0/6']" in text


def test_rows_of_another_state_are_refused(tmp_path):
    root = make_run(tmp_path / "o")
    f = a.block_file(root, 0, 8, a.CONSTANT, 0)
    write_csv(f, 0, {(1000 + 99999, 6): (0, 520)})   # a seed not in the block, on state 6
    with pytest.raises(ValueError, match="another state"):
        a.analyse(root)


def test_a_drifting_block_cut_short_still_lets_the_rule_be_read(tmp_path):
    """A session stopped mid-block in the reported condition leaves a partial CSV: the rule is read, drifting is
    reported as not complete; a partial block of a tested condition stays an error."""
    def success(c, t, s, k):
        return c == a.CONSTANT and _j(k) < 3
    root = make_run(tmp_path / "p", success=success, skip={(a.DRIFTING, 7, 47, 4)})
    ids = a.blocks(7, 47)[4][:3]
    write_csv(a.block_file(root, 7, 47, a.DRIFTING, 4), 7, {(1000 + k, 47): (0, 520) for k in ids})
    add_prov(a.block_dir(root, 7, 47, a.DRIFTING, 4), {"task_id": 7, "init_state": 47, "family": "sampled",
                                                         "action_offset_scale": 1.0, "offset_rho": 0.5,
                                                         "noise_ids": a.ids_spec(a.blocks(7, 47)[4])})
    r, eps = a.analyse(root)
    assert r["rule"]["read"] and eps[a.DRIFTING] is None
    assert r["reported"]["drifting"].startswith("not complete")
    bad = make_run(tmp_path / "t", skip={(a.REDRAWN, 7, 47, 4)})
    write_csv(a.block_file(bad, 7, 47, a.REDRAWN, 4), 7, {(1000 + k, 47): (0, 520) for k in ids})
    add_prov(a.block_dir(bad, 7, 47, a.REDRAWN, 4), {"task_id": 7, "init_state": 47, "family": "sampled",
                                                       "action_offset_scale": 1.0, "offset_rho": 0.0,
                                                       "noise_ids": a.ids_spec(a.blocks(7, 47)[4])})
    with pytest.raises(ValueError, match="finish the run"):
        a.analyse(bad)
