"""noise_reachability/analyze_noise_sensitivity_pi0.py: README "Diagnostic: how much does the noise move pi0's hand?".
Known answers from run 1's committed measurements (relabelled as pi0, they give that policy's committed numbers and
reading), the step-0 state check, provenance through analyze_noise_sensitivity, the reading's edges, the report."""
import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "noise_reachability"))
import analyze_noise_sensitivity as ns  # noqa: E402
import analyze_noise_sensitivity_pi0 as m  # noqa: E402

PI0_PATH = "/root/.cache/huggingface/hub/" + m.PI0["pi0"][0]


def as_pi0(tmp_path, source="pi05", **over):
    """Run 1's committed measurement of ``source`` as a pi0 run folder, with a pi0 provenance record."""
    d = tmp_path / "run" / "pi0"
    d.mkdir(parents=True)
    shutil.copy(m.RUN1 / source / "actions.jsonl", d / "actions.jsonl")
    r = json.loads((m.RUN1 / "pi05" / "provenance.jsonl").read_text().splitlines()[0])
    r["settings"]["policy_path"] = PI0_PATH
    r["settings"]["output_dir"] = str(d)
    r.update(over)
    (d / "provenance.jsonl").write_text(json.dumps(r) + "\n")
    return tmp_path / "run"


def test_run1_from_the_committed_files():
    ref = m.run1()
    assert set(ref) == {"xvla", "pi05", "smolvla"}
    committed = json.loads((m.RUN1 / "noise_sensitivity_report.txt.json").read_text())["summary"]
    for name, (obs, _) in ref.items():
        assert ns.summary(obs) == committed[name]                           # run 1's own report, every field
    assert round(committed["pi05"]["median_mm"], 3) == 0.974 and round(committed["xvla"]["max_mm"], 2) == 1.13
    hashes = {k: h for k, (_, h) in ref.items()}
    assert hashes["xvla"] == hashes["pi05"] == hashes["smolvla"] and len(hashes["pi05"]) == 10


def test_pi05s_measurement_as_pi0_gives_pi05s_numbers_and_reads_sensitive(tmp_path):
    root = as_pi0(tmp_path, "pi05")
    r = m.analyse(root)
    assert r["summary"]["pi0"] == r["summary"]["pi05"] and r["step0_same"] == 10
    assert r["reading"] == "pi0 noise-sensitive (median >= 0.5 x pi0.5's)"
    assert r["provenance"]["records"] == 1 and r["provenance"]["commit"] == "2458ae5c030a23216d9e7dcb298035a824626619"
    text = m.format_report(r)
    assert "pi0: 30 observations; spread s median 0.974 mm (min 0.364, max 1.88)" in text
    assert "pi0.5 (run 1): 30 observations; spread s median 0.974 mm" in text
    assert "X-VLA (run 1): 30 observations; spread s median 0.0332 mm (min 0.0185, max 1.13)" in text
    assert "step-0 states equal to run 1's on 10 of 10 tasks" in text and text.endswith("READING: pi0 noise-sensitive "
                                                                                       "(median >= 0.5 x pi0.5's)")


def test_lines_in_another_control_mode_are_refused(tmp_path):
    root = as_pi0(tmp_path, "xvla")                         # X-VLA's lines say absolute: refused as pi0's
    with pytest.raises(ValueError, match="control mode absolute, expected relative"):
        m.analyse(root)


def _sm(p0_median, p0_max, p5=0.974, sv=1.13):
    return {"pi0": {"median_mm": p0_median, "max_mm": p0_max}, "pi05": {"median_mm": p5}, "smolvla": {"median_mm": sv}}


@pytest.mark.parametrize("median, mx, want", [
    (0.487, 2.0, "pi0 noise-sensitive (median >= 0.5 x pi0.5's)"),             # exactly 0.5 x 0.974
    (0.486, 2.0, "in between"),
    (0.0973, 0.999, "pi0 nearly noise-insensitive (maximum < 1 mm, median < 0.1 x the smaller reference)"),
    (0.0974, 0.999, "in between"),                                             # 0.1 x min(0.974, 1.13), not strictly below
    (0.05, 1.0, "in between"),                                                 # maximum not below 1 mm
])
def test_reading_edges(median, mx, want):
    assert m.reading(_sm(median, mx)) == want


def test_reading_uses_the_smaller_reference_and_refuses_small_references():
    assert m.reading(_sm(0.09, 0.5, p5=2.0, sv=0.95)) == ("pi0 nearly noise-insensitive (maximum < 1 mm, median < 0.1 x "
                                                          "the smaller reference)")
    assert m.reading(_sm(0.099, 0.5, p5=2.0, sv=0.95)) == "in between"         # 0.1 x 0.95 = 0.095
    assert m.reading(_sm(1.0, 2.0, p5=0.09)).startswith("not read")
    assert m.reading(_sm(1.0, 2.0, sv=0.09)).startswith("not read")


def test_a_different_step0_state_is_refused(tmp_path):
    root = as_pi0(tmp_path, "pi05")
    d = root / "pi0"
    lines = [json.loads(x) for x in open(d / "actions.jsonl")]
    for x in lines:
        if x["task_id"] == 3 and x["step"] == 0:
            x["obs_hash"] = "0" * 16
    (d / "actions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    with pytest.raises(ValueError, match=r"differ from run 1's on tasks \[3\]"):
        m.analyse(root)


def test_step0_hashes_refuse_two_hashes_in_one_observation(tmp_path):
    root = as_pi0(tmp_path, "pi05")
    d = root / "pi0"
    lines = [json.loads(x) for x in open(d / "actions.jsonl")]
    first = next(x for x in lines if x["task_id"] == 2 and x["step"] == 0)
    first["obs_hash"] = "1" * 16
    (d / "actions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    with pytest.raises(ValueError, match="task 2 step 0 has more than one state hash"):
        m.step0_hashes(d)


@pytest.mark.parametrize("over, match", [
    ({"gpus": ["Tesla T4"]}, "GPUs"),
    ({"git_dirty": True}, "dirty"),
    ({"control_mode": "absolute"}, "control_mode"),
])
def test_provenance_refusals(tmp_path, over, match):
    root = as_pi0(tmp_path, "pi05", **over)
    with pytest.raises(ValueError, match=match):
        m.analyse(root)


def test_provenance_refuses_another_policy_or_a_rename(tmp_path):
    root = as_pi0(tmp_path, "pi05")
    f = root / "pi0" / "provenance.jsonl"
    r = json.loads(f.read_text())
    r["settings"]["policy_path"] = r["settings"]["policy_path"].replace("pi0_libero", "pi05_libero")
    f.write_text(json.dumps(r) + "\n")
    with pytest.raises(ValueError, match="policy"):
        m.analyse(root)
    r["settings"]["policy_path"] = PI0_PATH
    r["settings"]["rename_map"] = {"a": "b"}
    f.write_text(json.dumps(r) + "\n")
    with pytest.raises(ValueError, match="rename_map"):
        m.analyse(root)


def test_a_changed_committed_file_is_refused(tmp_path):
    for name in ("xvla", "pi05", "smolvla"):
        (tmp_path / name).mkdir()
        shutil.copy(m.RUN1 / name / "actions.jsonl", tmp_path / name / "actions.jsonl")
    m.run1(tmp_path)
    with open(tmp_path / "smolvla" / "actions.jsonl", "a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="not the committed file"):
        m.run1(tmp_path)


def test_default_provenance_check_is_unchanged():
    assert ns.check_provenance(m.RUN1)["records"] == 3


def test_main_writes_the_report(tmp_path, capsys):
    root = as_pi0(tmp_path, "pi05")
    out = tmp_path / "rep.txt"
    assert m.main(["--root", str(root), "--out", str(out)]) == 0
    assert out.read_text().splitlines()[-1] == "READING: pi0 noise-sensitive (median >= 0.5 x pi0.5's)"
    assert json.loads(Path(str(out) + ".json").read_text())["step0_same"] == 10


def test_references_exactly_at_the_minimum_are_read():
    assert not m.reading(_sm(1.0, 2.0, p5=0.1, sv=1.13)).startswith("not read")
    assert not m.reading(_sm(1.0, 2.0, p5=0.974, sv=0.1)).startswith("not read")


def test_run1_policies_that_disagree_on_step0_are_refused(tmp_path):
    root = as_pi0(tmp_path, "pi05")
    r1 = tmp_path / "r1"
    for name in ("xvla", "pi05", "smolvla"):
        (r1 / name).mkdir(parents=True)
        shutil.copy(m.RUN1 / name / "actions.jsonl", r1 / name / "actions.jsonl")
    m.analyse(root, run1_root=r1, sha=None)                                  # an exact copy passes
    lines = [json.loads(x) for x in open(r1 / "xvla" / "actions.jsonl")]
    for x in lines:
        if x["task_id"] == 4 and x["step"] == 0:
            x["obs_hash"] = "2" * 16
    (r1 / "xvla" / "actions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    with pytest.raises(ValueError, match="run 1's policies disagree on the step-0 states"):
        m.analyse(root, run1_root=r1, sha=None)
