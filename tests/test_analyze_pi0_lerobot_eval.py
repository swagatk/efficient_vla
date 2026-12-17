"""Tests of noise_reachability/analyze_pi0_lerobot_eval.py on fake lerobot-eval folders and the committed P1 run."""
import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "noise_reachability"))
import analyze_pi0_lerobot_eval as m  # noqa: E402

REV = "45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f"
POLICY = f"/root/.cache/huggingface/hub/models--lerobot--pi0_libero_finetuned_v044/snapshots/{REV}"
P1 = m.p1_rows()


def record(**over):
    settings = {"resume_dir": "/content/x", "tasks": list(range(10)), "seeds": [0], "n_episodes": 30,
                "policy_path": POLICY, "episode_length": 520, "observation_size": 256,
                "lerobot_eval": "/tmp/venv/bin/lerobot-eval", "n_action_steps": 10, "rename_map": None,
                "compile_model": "false",
                "order": "task", "jobs": 2, "gpus": "", "launch_deadline_min": 1300.0, "hard_stop_min": None}
    settings.update(over.pop("settings", {}))
    r = {"git_commit": "c" * 40, "git_dirty": False, "packages": m.p1_packages(), "gpus": ["NVIDIA L4"],
         "settings": settings}
    r.update(over)
    return r


def write_run(root, rows=None, records=None, env_gpus=(("NVIDIA L4", "23034 MiB"),), skip_task=None, n=30):
    rows = P1 if rows is None else rows
    d = Path(root, "lerobot_eval")
    for t in range(10):
        if t == skip_task:
            continue
        run = d / f"task_{t}_seed_0"
        run.mkdir(parents=True)
        succ = [bool(rows[(t, s)]) for s in range(30)][:n]
        (run / "eval_info.json").write_text(json.dumps({"per_task": [{"task_group": "libero_10", "task_id": t,
                                                                      "metrics": {"successes": succ}}]}))
    with open(d / "provenance.jsonl", "w") as f:
        for r in (records or [record()]):
            f.write(json.dumps(r) + "\n")
    if env_gpus is not None:
        Path(root, "environment_1.json").write_text(json.dumps({"gpus": [list(g) for g in env_gpus]}))
    return root


def flipped(k, to=1):
    """P1 with the first k pairs whose success is not `to` set to `to`."""
    out, done = dict(P1), 0
    for key in sorted(P1):
        if done < k and P1[key] != to:
            out[key], done = to, done + 1
    assert done == k
    return out


def test_committed_p1_is_read():
    assert len(P1) == 300 and sum(P1.values()) == 147


def test_identical_runs_agree(tmp_path):
    r = m.analyse(write_run(tmp_path))
    assert (r["p1"], r["lerobot_eval"], r["p1_only"], r["lerobot_eval_only"]) == (147, 147, 0, 0)
    assert r["both"] == 147 and r["neither"] == 153
    assert r["mcnemar_p"] == 1.0 and r["reading"] == "agrees" and r["difference"] == 0 and r["difference_interval"] == [0.0, 0.0]


def test_known_answer_twenty_more_successes(tmp_path):
    r = m.analyse(write_run(tmp_path, rows=flipped(20)))
    assert r["lerobot_eval"] == 167 and r["lerobot_eval_only"] == 20 and r["p1_only"] == 0
    assert r["mcnemar_p"] == pytest.approx(2 * 0.5 ** 20)
    assert r["reading"] == "differs" and r["difference"] == pytest.approx(20 / 300)
    lo, hi = r["difference_interval"]
    assert 0 < lo < 20 / 300 <= hi + 1e-12


def test_fewer_successes_counted_as_p1_only(tmp_path):
    r = m.analyse(write_run(tmp_path, rows=flipped(5, to=0)))
    assert r["p1_only"] == 5 and r["lerobot_eval_only"] == 0 and r["lerobot_eval"] == 142
    lo, hi = r["difference_interval"]   # 0 of 5 discordant won: the exact interval still reaches just above 0
    assert r["difference"] == pytest.approx(-5 / 300) and lo == pytest.approx(-5 / 300) and 0 < hi < 0.002


@pytest.mark.parametrize("k,reading", [(5, "agrees"), (6, "differs")])
def test_rule_edge(tmp_path, k, reading):
    # 0 vs 5 discordant: p = 2/32 = 0.0625; 0 vs 6: p = 2/64 = 0.03125
    r = m.analyse(write_run(tmp_path, rows=flipped(k)))
    assert r["mcnemar_p"] == pytest.approx(2 / 2 ** k) and r["reading"] == reading


def test_per_task_counts(tmp_path):
    rows = dict(P1)
    for s in range(30):
        rows[(4, s)] = 1
    r = m.analyse(write_run(tmp_path, rows=rows))
    assert r["per_task"][4] == [9, 30] and r["per_task"][0] == [9, 9] and r["per_task"][2] == [22, 22]
    line = [x for x in m.format_report(r).splitlines() if x.startswith("per task")][0]
    assert "0: 9/9, 1: 19/19, 2: 22/22" in line and "4: 9/30, 5: 20/20" in line


def test_report_lines(tmp_path):
    text = m.format_report(m.analyse(write_run(tmp_path, rows=flipped(6))))
    lines = text.splitlines()
    assert lines[1] == "provenance: 1 records, commit " + "c" * 40
    assert lines[2] == "P1 (this harness): 147 of 300 (49.0%, exact 95% 43.2-54.8%)"
    assert lines[3].startswith("lerobot-eval: 153 of 300 (51.0%, exact 95% ")
    assert lines[4] == "paired by (task, state): both 147, P1 only 0, lerobot-eval only 6, neither 147"
    # 6 of 6 discordant won: Clopper-Pearson lower 0.025 ** (1/6) = 0.5407, so 6/300 * (2 * 0.5407 - 1) = +0.16 points
    assert lines[5] == "difference lerobot-eval - P1: +2.0 points (exact 95% +0.2 to +2.0); exact McNemar p = 0.0312"
    assert lines[6].startswith("per task (P1, lerobot-eval) of 30: 0: ")
    assert lines[7] == "READING: differs (p < 0.05): no pi0 rate is reported until the cause is found"
    agree = m.format_report(m.analyse(write_run(tmp_path / "b")))
    assert agree.splitlines()[-1].startswith("READING: agrees (p >= 0.05, paired 95% interval within +-10 points)")


def test_missing_task_refused(tmp_path):
    with pytest.raises(ValueError, match="task 3 has not finished"):
        m.analyse(write_run(tmp_path, skip_task=3))


def test_partial_task_refused(tmp_path):
    with pytest.raises(ValueError, match="29 episodes, not 30"):
        m.analyse(write_run(tmp_path, n=29))


@pytest.mark.parametrize("over,what", [
    ({"git_dirty": True}, "dirty"),
    ({"git_dirty_noise_reachability": True}, "dirty"),
    ({"settings": {"n_action_steps": 50}}, "n_action_steps"),
    ({"settings": {"n_episodes": 10}}, "n_episodes"),
    ({"settings": {"episode_length": 400}}, "episode_length"),
    ({"settings": {"observation_size": 360}}, "observation_size"),
    ({"settings": {"seeds": [0, 1]}}, "seeds"),
    ({"settings": {"tasks": [0, 1]}}, "tasks"),
    ({"settings": {"rename_map": {"a": "b"}}}, "rename_map"),
    ({"settings": {"compile_model": None}}, "compile_model"),
    ({"settings": {"compile_model": "true"}}, "compile_model"),
    ({"settings": {"policy_path": "lerobot/pi0_libero_finetuned_v044"}}, "policy_path"),
    ({"settings": {"policy_path": POLICY.replace(REV, "0" * 40)}}, "policy_path"),
    ({"gpus": ["NVIDIA L40S"]}, "GPUs"),
    ({"gpus": ["NVIDIA L4", "NVIDIA L4"]}, "GPUs"),
    ({"packages": {}}, "packages"),
])
def test_provenance_refusals(tmp_path, over, what):
    with pytest.raises(ValueError, match=what):
        m.analyse(write_run(tmp_path, records=[record(), record(**over)]))


def test_two_commits_refused(tmp_path):
    with pytest.raises(ValueError, match="commits"):
        m.analyse(write_run(tmp_path, records=[record(), record(git_commit="d" * 40)]))


def test_missing_dirty_flag_refused(tmp_path):
    r = record()
    del r["git_dirty"]
    with pytest.raises(ValueError, match="dirty"):
        m.analyse(write_run(tmp_path, records=[r]))


def test_environment_gpu_refused(tmp_path):
    with pytest.raises(ValueError, match="GPUs"):
        m.analyse(write_run(tmp_path, env_gpus=(("NVIDIA L40S", "46068 MiB"),)))
    with pytest.raises(ValueError, match="environment"):
        m.analyse(write_run(tmp_path / "b", env_gpus=None))


def test_missing_provenance_refused(tmp_path):
    write_run(tmp_path)
    (tmp_path / "lerobot_eval" / "provenance.jsonl").unlink()
    with pytest.raises(ValueError, match="missing"):
        m.analyse(tmp_path)


def test_changed_p1_refused(tmp_path):
    p1 = tmp_path / "p1root"
    shutil.copytree(m.P1_ROOT / "p1", p1 / "p1")
    f = p1 / "p1" / "task_2" / "per_episode_base.csv"
    f.write_text(f.read_text() + "\n")
    with pytest.raises(ValueError, match="not the committed P1 file"):
        m.analyse(write_run(tmp_path / "run"), p1_root=p1)


def test_mismatched_pairs_refused():
    le = dict(P1)
    del le[(0, 0)]
    with pytest.raises(ValueError, match="different"):
        m.compare(P1, le)


def test_main_writes_report_and_json(tmp_path, capsys):
    write_run(tmp_path)
    out = tmp_path / "report.txt"
    assert m.main(["--root", str(tmp_path), "--out", str(out)]) == 0
    assert out.read_text() == capsys.readouterr().out
    assert json.loads(Path(str(out) + ".json").read_text())["reading"] == "agrees"


def test_empty_provenance_refused(tmp_path):
    write_run(tmp_path)
    (tmp_path / "lerobot_eval" / "provenance.jsonl").write_text("\n")
    with pytest.raises(ValueError, match="no records"):
        m.analyse(tmp_path)


def test_main_needs_root():
    with pytest.raises(SystemExit):
        m.main([])


def test_difference_line_both_sides(tmp_path):
    rows = flipped(60)
    for key in [k for k in sorted(P1) if P1[k] == 1][:30]:
        rows[key] = 0
    r = m.analyse(write_run(tmp_path, rows=rows))
    assert (r["p1_only"], r["lerobot_eval_only"]) == (30, 60)
    # 60 of 90 discordant: Clopper-Pearson 0.559-0.763, times 90/300 as 2p - 1: +3.6 to +15.8 points
    assert m.format_report(r).splitlines()[5] == (
        "difference lerobot-eval - P1: +10.0 points (exact 95% +3.6 to +15.8); exact McNemar p = 0.0021")


def both_sides(p1_only, le_only):
    rows = flipped(le_only)
    for key in [k for k in sorted(P1) if P1[k] == 1][:p1_only]:
        rows[key] = 0
    return rows


def test_inconclusive_when_interval_leaves_margin(tmp_path):
    r = m.analyse(write_run(tmp_path, rows=both_sides(70, 90)))
    assert r["mcnemar_p"] >= 0.05 and r["difference_interval"][1] > 0.10 and r["reading"] == "inconclusive"
    assert m.format_report(r).splitlines()[-1].startswith("READING: inconclusive (p >= 0.05, but the paired")


@pytest.mark.parametrize("p1_only,le_only,reading", [(20, 20, "agrees"), (60, 60, "agrees"), (140, 140, "inconclusive")])
def test_margin_on_equal_counts(tmp_path, p1_only, le_only, reading):
    # equal counts: p = 1; 40 or 120 discordant keep the interval inside +-10 points (120: about +-7.4), 280 do not
    r = m.analyse(write_run(tmp_path, rows=both_sides(p1_only, le_only)))
    assert r["mcnemar_p"] == 1.0 and r["reading"] == reading
    lo, hi = r["difference_interval"]
    assert (max(-lo, hi) <= 0.10) is (reading == "agrees")


def test_wrong_task_in_eval_info_refused(tmp_path):
    write_run(tmp_path)
    f = tmp_path / "lerobot_eval" / "task_4_seed_0" / "eval_info.json"
    info = json.loads(f.read_text())
    info["per_task"][0]["task_id"] = 5
    f.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="holds tasks"):
        m.analyse(tmp_path)


def test_p1_packages_are_one_set():
    pk = m.p1_packages()
    assert pk["lerobot"]["commit"] == "b6ec0060779550c0a157ae34feb89e0cf86012a8" and pk["torch"]["version"] == "2.11.0"


@pytest.mark.parametrize("interval,reading", [((-0.10, 0.10), "agrees"), ((-0.1000001, 0.0), "inconclusive"),
                                              ((0.0, 0.1000001), "inconclusive")])
def test_margin_edges_are_inclusive(monkeypatch, interval, reading):
    monkeypatch.setattr(m, "paired_difference_ci", lambda *args: interval)
    assert m.compare(P1, P1)["reading"] == reading


def test_check_provenance_defaults_to_p1_packages(tmp_path):
    assert m.check_provenance(write_run(tmp_path))["records"] == 1
