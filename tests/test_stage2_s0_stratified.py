"""Tests for noise_reachability/stage2_s0_stratified.py: it must read the registered tests' strata, not others."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "noise_reachability"))
import stage2_s0_stratified as s0  # noqa: E402
import stratified_tests as st  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def _reports():
    return {exp: json.loads((REPO / rel).read_text()) for exp, rel in s0.REPORTS.items()}


def test_every_registered_pooled_p_reproduces():
    cs = s0.comparisons(_reports())
    assert [(c["experiment"], c["test"]) for c in cs] == [
        ("E8", "test 1"), ("E8", "test 2"), ("E11", "test A"), ("E11", "test B"),
        ("E18", "repeat above scaled_sigma0.5"), ("E18", "repeat above ar_repeat_rho0.9"),
        ("E19", "repeat (step 18) above sampled_offset1"), ("E19", "repeat (step 18) above sampled_offset2")]
    for c in cs:
        r = s0.analyse(c)             # raises if the pooled p does not reproduce the committed one
        assert r["pooled_p"] == pytest.approx(c["registered_p"], rel=1e-9)


def test_known_counts():
    """Pooled counts the READMEs state: E8 test 2 38/600 vs 1/600 (7/33 25 of them), E19 offset1 55/800 vs 50/800."""
    by = {(c["experiment"], c["test"]): s0.analyse(c) for c in s0.comparisons(_reports())}
    e8 = by[("E8", "test 2")]
    assert e8["pooled"] == [38, 600, 1, 600]
    assert e8["largest_share"]["state"] == "7/33" and e8["per_state"]["7/33"] == [25, 150, 0, 150]
    # the README's exploratory "without 7/33" figure (13/450 against 1/450, p 0.00085) is the pooled form of this
    assert st.fisher_greater(13, 450, 1, 450) == pytest.approx(0.00085, abs=5e-6)
    assert by[("E19", "repeat (step 18) above sampled_offset1")]["pooled"] == [50, 800, 55, 800]
    assert by[("E11", "test B")]["per_state"].keys() == {"0/14", "0/27", "4/18", "4/26", "6/14", "6/20"}


def test_wrong_strata_are_refused():
    c = s0.comparisons(_reports())[1]
    swapped = {**c, "strata": [(a2, n2, a1, n1) for a1, n1, a2, n2 in c["strata"]]}
    with pytest.raises(ValueError, match="does not reproduce"):
        s0.analyse(swapped)
    dropped = {**c, "strata": c["strata"][:-1], "labels": c["labels"][:-1]}
    with pytest.raises(ValueError, match="does not reproduce"):
        s0.analyse(dropped)


def test_main_writes_both_files(tmp_path):
    assert s0.main(["--out", str(tmp_path / "s")]) == 0
    data = json.loads((tmp_path / "s.json").read_text())
    assert len(data["results"]) == 8 and set(data["sources"]) == {"E8", "E11", "E18", "E19"}
    assert len(data["provenance"]["git_commit"]) == 40 and isinstance(data["provenance"]["git_dirty_noise_reachability"], bool)
    assert "exact stratified p" in (tmp_path / "s.txt").read_text()


def test_leave_one_out_reports_the_largest_p():
    e8 = {(c["experiment"], c["test"]): c for c in s0.comparisons(_reports())}[("E8", "test 2")]
    r = s0.analyse(e8)
    lab, p = r["leave_one_out_max"]
    assert lab == "7/33" and p == max(r["leave_one_out"].values())
    two = {"experiment": "X", "test": "t", "group1": "g1", "group2": "g2", "labels": ["a", "b"],
           "strata": [(5, 50, 0, 50), (3, 50, 1, 50)], "registered_p": st.fisher_greater(8, 100, 1, 100)}
    assert set(s0.analyse(two)["leave_one_out"]) == {"a", "b"}


def test_report_lists_every_state(tmp_path):
    s0.main(["--out", str(tmp_path / "s")])
    text = (tmp_path / "s.txt").read_text()
    assert "7/33 25/150 0/150" in text and "4/26 8/100 1/100" in text
