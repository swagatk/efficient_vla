"""noise_reachability/stage2_s0_register.py: time zones, section cutting, provenance aggregation, the check."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "noise_reachability"))
import stage2_s0_register as reg  # noqa: E402


def test_utc_converts_offsets():
    assert reg.utc("2026-10-24T23:12:42+01:00") == "2026-10-24T22:12:42Z"
    assert reg.utc("2026-10-24T22:28:00+00:00") == "2026-10-24T22:28:00Z"
    assert reg.utc(None) is None


def test_step_order_is_numeric():
    steps = ["10", "2", "3b", "3", "1", "5a", "20"]
    assert sorted(steps, key=reg.step_key) == ["1", "2", "3", "3b", "5a", "10", "20"]


def test_section_of_maps_5a_and_5b_to_step_5():
    assert reg.section_of("5a") == reg.section_of("5b") == "5"
    assert reg.section_of("3b") == "3b" and reg.section_of("12") == "12"


def test_cut_section_stops_at_next_heading_and_does_not_confuse_prefixes():
    text = "## Step 1: a\nbody 1\n## Step 10: b\nbody 10\n## Step 1b: c\n## Compute\nx"
    assert reg.cut_section(text, "1") == "## Step 1: a\nbody 1\n"
    assert reg.cut_section(text, "10") == "## Step 10: b\nbody 10\n"
    assert reg.cut_section(text, "1b") == "## Step 1b: c\n"
    assert reg.cut_section(text, "2") is None


def test_provenance_aggregates_commits_dates_and_dirty(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "provenance.jsonl").write_text(
        json.dumps({"date": "2026-11-02T12:00:00+01:00", "git_commit": "c1", "git_dirty": False}) + "\n\n"
        + json.dumps({"date": "2026-11-02T10:30:00+00:00", "git_commit": "c2", "git_dirty": False}) + "\n")
    (tmp_path / "provenance_x.jsonl").write_text(
        json.dumps({"date": "2026-11-03T00:00:00+00:00", "git_commit": "c1", "git_dirty_lerobot": True}) + "\n")
    p = reg.provenance(tmp_path)
    assert p["records"] == 3 and p["commits"] == ["c1", "c2"]
    assert p["first_date"] == "2026-11-02T10:30:00Z" and p["last_date"] == "2026-11-03T00:00:00Z"
    assert p["any_dirty"] is True


def _has_history():
    """The repo's history, not just a .git: the pre-commit hook tests a one-commit copy of the staged tree."""
    import subprocess
    r = subprocess.run(["git", "rev-list", "--count", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                       capture_output=True, text=True)
    return r.returncode == 0 and int(r.stdout.strip() or 0) > 100


@pytest.mark.skipif(not _has_history(),
                    reason="needs the repo's git history (absent in a copied tree: the mutation check's, the hook's)")
def test_register_on_this_repo_finds_every_run_clean_and_registered_first():
    rows = reg.register(reg.REPO)
    steps = [r["step"] for r in rows]
    assert {"0", "1", "8", "16", "19", "20"} <= set(steps)
    assert steps == sorted(steps, key=reg.step_key)
    for r in rows:
        assert r["section_in_run_commit"] and r["commit_before_first_episode"] and not r["any_dirty"], r["step"]


def test_provenance_clean_records_are_not_dirty(tmp_path):
    (tmp_path / "provenance.jsonl").write_text(
        json.dumps({"date": "2026-11-02T10:00:00+00:00", "git_commit": "c", "git_dirty": False,
                    "git_dirty_lerobot": False}) + "\n")
    assert reg.provenance(tmp_path)["any_dirty"] is False


def test_provenance_one_dirty_subrepo_among_clean_ones_is_dirty(tmp_path):
    (tmp_path / "provenance.jsonl").write_text(
        json.dumps({"date": "2026-11-02T10:00:00+00:00", "git_commit": "c", "git_dirty": False,
                    "git_dirty_lerobot": False, "git_dirty_libero": True}) + "\n")
    assert reg.provenance(tmp_path)["any_dirty"] is True
