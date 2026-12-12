"""noise_reachability/analyze_stage2_s4.py: the candidate lists from the committed runs, the per-state matching, the
replay gate, the settings checks, the two McNemar tests and a full fake run."""
import csv
import json
import sys
from math import comb
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "noise_reachability"))
import action_offset  # noqa: E402
import analyze_stage2_s4 as a  # noqa: E402
from test_analyze_stage2_s2 import record, search_settings, write_harness  # noqa: E402

CANDS = {"O": [(0, 6, 31000, 1.0, "s19"), (0, 6, 31001, 1.0, "s19"), (0, 6, 32000, 2.0, "s19"),
               (4, 11, 31100, 1.0, "s19"), (4, 11, 31101, 1.0, "s20")],
         "N": [(0, 6, 10009, None, "s18"), (0, 6, 10022, None, "s16"), (4, 11, 1239, None, "s8"),
               (7, 33, 1459, None, "s8")]}


# ---- the design on the committed runs ---------------------------------------------------------------------------------

def test_candidates_from_the_committed_runs():
    c = a.candidates()
    assert len(c["O"]) == 115 and len(c["N"]) == 138          # week6/stage2_s4/candidates.txt
    for arm in a.ARMS:
        assert all((t, s) in a.STATES for t, s, *_ in c[arm])
        assert len({e[:4] for e in c[arm]}) == len(c[arm])
    assert {e[3] for e in c["O"]} == {1.0, 2.0} and {e[3] for e in c["N"]} == {None}
    assert {e[4].split("/")[0] for e in c["O"]} == {"noise_reachability_step19_kaggle", "noise_reachability_step20_kaggle"}
    m = a.match(c)
    assert len(m["O"]) == len(m["N"]) == 108


def test_label_and_arm_of_settings():
    base = {"n_action_steps": 10, "policy_path": f"x/{a.CHECKPOINT_REVISION}"}
    assert a.arm_of(base | {"family": "sampled", "action_offset_scale": 1.0}) == ("O", 1.0)
    assert a.arm_of(base | {"family": "repeat"}) == ("N", None)
    for bad in ({"family": "sampled", "action_offset_scale": 1.0, "offset_rho": 0.0},     # a redrawn offset
                {"family": "sampled", "action_offset_scale": 0.0},                         # no offset
                {"family": "sampled"}, {"family": "full"}, {"family": "repeat", "jitter_seeds": "5000"},
                {"family": "repeat", "lora_dir": "x"}, {"family": "repeat", "perturb_scale": 0.3},
                {"family": "repeat", "n_action_steps": 1}):
        assert a.arm_of(base | bad) is None, bad
    assert a.label_of({"family": "sampled", "action_offset_scale": 1.0}) == "sampled_offset1"
    assert a.label_of({"family": "sampled", "action_offset_scale": 1.0, "offset_rho": 0.5}) == "sampled_offset1_rho0.5"
    assert a.label_of({"family": "repeat"}) == "repeat"


def test_match_takes_the_smaller_count_per_state_and_is_seeded():
    rep = {"O": CANDS["O"], "N": CANDS["N"]}
    m = a.match(rep)
    assert [e[:2] for e in m["O"]] == [(0, 6), (0, 6), (4, 11)] and [e[:2] for e in m["N"]] == [(0, 6), (0, 6), (4, 11)]
    assert set(m["O"]) <= set(CANDS["O"]) and m == a.match(rep)
    assert all(e[:2] != (7, 33) for e in m["N"])              # no O episode there
    picks = {tuple(a.match(rep, seed)["O"][:2]) for seed in range(20)}
    assert len(picks) > 1                                      # the shuffle decides, not the list order


def test_replay_jobs_group_by_arm_task_state_and_scale():
    j = a.replay_jobs(CANDS)
    assert j == [{"arm": "N", "task": 0, "state": 6, "scale": None, "ids": "10009,10022"},
                 {"arm": "N", "task": 4, "state": 11, "scale": None, "ids": "1239"},
                 {"arm": "N", "task": 7, "state": 33, "scale": None, "ids": "1459"},
                 {"arm": "O", "task": 0, "state": 6, "scale": 1.0, "ids": "31000-31001"},
                 {"arm": "O", "task": 0, "state": 6, "scale": 2.0, "ids": "32000"},
                 {"arm": "O", "task": 4, "state": 11, "scale": 1.0, "ids": "31100-31101"}]


# ---- a fake run folder ------------------------------------------------------------------------------------------------

def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "seed", "init_state", "success", "steps"])
        w.writerows(rows)


def prov(folder, settings, extra=None):
    r = record(settings) | (extra or {})
    Path(folder).mkdir(parents=True, exist_ok=True)
    with open(Path(folder) / "provenance.jsonl", "a") as f:
        f.write(json.dumps(r) + "\n")


def write_replays(root, cands=CANDS, fails=(), no_record=()):
    for j in a.replay_jobs(cands):
        arm, t, s, scale = j["arm"], j["task"], j["state"], j["scale"]
        d = a.replay_dir(root, arm, t, s, scale)
        rows = []
        for k in sorted(a.ids_of(j["ids"])):
            ok = int((arm, k) not in fails)
            rows.append([t, a.EPISODE_SEED_BASE + k, s, ok, 250 if ok else 520])
            if ok and (arm, k) not in no_record:
                f = a.record_file(root, arm, t, s, k, scale)
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(b"npz")
        write_csv(d / f"per_episode_{a.replay_label(arm, scale)}_state{s}.csv", rows)
        prov(d, {"task_id": t, "init_state": s, "family": "repeat" if arm == "N" else "sampled",
                 **search_settings(sorted(a.ids_of(j["ids"])), record_dir=f"/kaggle/working/x/{d.relative_to(root)}/record",
                                   action_offset_scale=scale),
                 "frame_stride": 2, "record_successes_only": 1, "perturb_scale": None},
             {"git_dirty_sfbc": False} | ({"action_offset_std": [float(x) for x in action_offset.ACTION_STD]}
                                          if arm == "O" else {}))


def sfbc_record(settings):
    return {"policy_path": record({})["settings"]["policy_path"], "n_action_steps": 10, "max_steps": 520, **settings}


def write_runs(root, gate, bad=None):
    for arm in a.ARMS:
        for i in a.TRAIN_SEEDS:
            names = sorted(x["name"] for x in gate["train"][arm])
            if bad == (arm, i):
                names = names[1:]
            st = {"stage": "train", "seed": i, "data_dir": f"/kaggle/working/x/train_data/{arm}", "task_id": 0,
                  "task_ids": "0,4,6,7", "val_init_states": "", "val_demo_every": 0, **a.TRAIN_SETTINGS,
                  "train_episodes": names}
            prov(Path(root, "runs", f"{arm}{i}"), st, {"git_dirty_sfbc": False})


def write_evals(root, outcome):
    """outcome(policy, task, seed, state) -> success."""
    for p in a.POLICIES:
        name = "base" if p == "base" else "lora"
        for t in a.TASKS:
            for j, part in enumerate(a.EVAL_SEED_PARTS):
                d = a.eval_dir(root, p, t, j)
                rows = [[t, seed, s, outcome(p, t, seed, s), 300] for seed in sorted(a.ids_of(part))
                        for s in a.task_states(t)]
                write_csv(d / f"per_episode_{name}.csv", rows)
                st = {"stage": "eval", "task_id": t, "eval_init_states": a.ids_spec(a.task_states(t)),
                      "eval_seeds": part, "eval_policies": name, "policy": name,
                      "lora_dir": f"/kaggle/working/x/runs/{p}/adapter"}
                prov(d, st, {"git_dirty_sfbc": False})


def learns(p, t, seed, s):
    """O_i and N_i succeed on every 3rd and 2nd episode; the base never."""
    if p == "base":
        return 0
    return int((seed + s) % (3 if p[0] == "O" else 2) == 0)


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(a, "MIN_MATCHED", 2)
    write_harness(tmp_path)
    write_replays(tmp_path)
    g = a.gate_replay(tmp_path, CANDS)
    (tmp_path / "gate_replay.json").write_text(json.dumps(g))
    write_runs(tmp_path, g)
    write_evals(tmp_path, learns)
    return tmp_path


# ---- replay gate ----------------------------------------------------------------------------------------------------

def test_replay_gate_counts_matches_and_lists_training_files(tmp_path, monkeypatch):
    monkeypatch.setattr(a, "MIN_MATCHED", 4)
    write_replays(tmp_path, fails={("O", 31001)})
    g = a.gate_replay(tmp_path, CANDS)
    assert g["replayed"] == {"O": 4, "N": 4} and g["matched"] == 3 and not g["passes"]   # 0/6: 2 and 2; 4/11: 2 and 1
    assert g["per_state"]["0/6"] == {"candidates": {"O": 3, "N": 2}, "replayed": {"O": 2, "N": 2}, "matched": 2}
    assert g["per_state"]["4/11"]["matched"] == 1 and g["per_state"]["7/33"]["matched"] == 0
    names = [x["name"] for x in g["train"]["O"]]
    assert "t0_sampled_offset1_n31000_init06_seed32000.npz" in names and all(n.startswith(("t0_", "t4_")) for n in names)
    assert g["train"]["N"][0]["src"].startswith("replay/N/task_0/state6/record/episodes/repeat_n")
    monkeypatch.setattr(a, "MIN_MATCHED", 3)
    assert a.gate_replay(tmp_path, CANDS)["passes"]           # exactly the gate


def test_replay_problems_are_refused(tmp_path):
    write_replays(tmp_path, no_record={("N", 10009)})
    with pytest.raises(ValueError, match="no recording"):
        a.replay_results(tmp_path, CANDS)
    assert len(a.replay_results(tmp_path, CANDS, need_records=False)["N"]) == 4
    path = a.replay_dir(tmp_path, "N", 4, 11, None) / "per_episode_repeat_state11.csv"
    path.write_text(path.read_text() + "4,9999,11,0,520\n")
    with pytest.raises(ValueError, match="1 others"):
        a.replay_results(tmp_path, CANDS, need_records=False)
    path.write_text("task_id,seed,init_state,success,steps\n")
    with pytest.raises(ValueError, match="0 of 1 episodes"):
        a.replay_results(tmp_path, CANDS, need_records=False)


# ---- the tests --------------------------------------------------------------------------------------------------------

def brute_two_sided(x, y):
    n = x + y
    up = sum(comb(n, j) for j in range(x, n + 1)) / 2 ** n
    down = sum(comb(n, j) for j in range(0, x + 1)) / 2 ** n
    return min(1.0, 2 * min(up, down))


def test_mcnemar():
    assert a.mcnemar_greater(0, 0) == 1.0 and a.mcnemar_greater(3, 0) == 1 / 8
    for x, y in ((0, 0), (5, 1), (1, 5), (10, 10), (0, 7)):
        assert a.mcnemar_two_sided(x, y) == pytest.approx(brute_two_sided(x, y))
    assert a.mcnemar_two_sided(5, 0) == 2 / 32 and a.mcnemar_two_sided(6, 0) == 2 / 64


def evals_from(outcome):
    return {p: {k: outcome(p, *k) for k in a.eval_keys()} for p in a.POLICIES}


def test_rule_needs_two_of_three_seeds_and_runs_test_2_only_after_test_1():
    # O0 and O1 learn, O2 not: test 1 passes; N equal to O -> test 2 does not
    def two(p, t, seed, s):
        if p in ("O2", "base"):
            return 0
        return int((seed + s) % 3 == 0)
    r = a.rule(evals_from(two), 40)
    assert [r["test1"]["per_seed"][i]["passes"] for i in "012"] == [True, True, False] and r["test1"]["passes"]
    assert r["test2"]["run"] and r["test2"]["O_only"] == 0 and r["test2"]["N_only"] > 0   # N2 learned, O2 not
    def one(p, t, seed, s):
        return int(p == "O0" and (seed + s) % 3 == 0) or int(p[0] == "N" and seed % 2 == 0)
    r = a.rule(evals_from(one), 40)
    assert not r["test1"]["passes"] and not r["test2"]["run"] and not r["test2"]["passes"]
    assert r["control"]["passes"] and r["reading"] == "not shown that offset successes distil, while noise successes do"
    assert a.rule(evals_from(two), 39)["reading"].startswith("not read: 39 matched")


def test_readings():
    same = lambda p, t, seed, s: 0 if p == "base" else int((seed + s) % 3 == 0)     # noqa: E731
    assert a.rule(evals_from(same), 40)["reading"] == "offset successes distil; not shown to differ from noise successes"
    assert a.rule(evals_from(learns), 40)["reading"] == "offset successes distil, worse than noise successes, for these six adapters"
    better = lambda p, t, seed, s: learns({"O": "N", "N": "O"}.get(p[0], "b") + p[1:] if p != "base" else p, t, seed, s)  # noqa: E731
    assert a.rule(evals_from(better), 40)["reading"] == "offset successes distil better than noise successes, for these six adapters"


def test_paired_interval():
    lo, hi = a.paired_diff_interval(10, 0, 100)
    assert lo > 0 and hi == pytest.approx(0.1 + 1.96 * (10 - 1) ** 0.5 / 100)
    lo, hi = a.paired_diff_interval(5, 5, 100)
    assert lo == pytest.approx(-hi)


# ---- a full fake run --------------------------------------------------------------------------------------------------

def test_full_run(run):
    r = a.analyse(run, CANDS)
    assert r["replay"] == {"candidates": {"O": 5, "N": 4}, "replayed": {"O": 5, "N": 4}, "matched": 3}
    n = len(a.eval_keys())
    assert r["totals"]["base"] == [0, n] and r["totals"]["O0"][1] == n == 256
    assert r["rule"]["test1"]["passes"] and r["rule"]["test2"]["passes"]
    assert r["reading"] == "offset successes distil, worse than noise successes, for these six adapters"
    text = a.format_report(r)
    assert "matched per arm 3 (gate >= 2)" in text and "READING: offset successes distil, worse" in text
    assert "0/6: {'O': 3, 'N': 2}, {'O': 3, 'N': 2}, 2" in text


def test_the_stored_gate_must_match_the_replays(run):
    g = json.loads((run / "gate_replay.json").read_text())
    g["train"]["O"] = g["train"]["O"][1:]
    (run / "gate_replay.json").write_text(json.dumps(g))
    with pytest.raises(ValueError, match="gate_replay.json"):
        a.analyse(run, CANDS)


def test_training_on_another_list_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(a, "MIN_MATCHED", 2)
    write_harness(tmp_path)
    write_replays(tmp_path)
    g = a.gate_replay(tmp_path, CANDS)
    (tmp_path / "gate_replay.json").write_text(json.dumps(g))
    write_runs(tmp_path, g, bad=("N", 1))
    write_evals(tmp_path, learns)
    with pytest.raises(ValueError, match="not the matched list"):
        a.analyse(tmp_path, CANDS)


def dirty_run(run, name):
    """Rewrite one training run's record as written on a dirty tree (else unchanged)."""
    f = run / "runs" / name / "provenance.jsonl"
    r = json.loads(f.read_text())
    r["git_dirty_sfbc"] = True
    f.write_text(json.dumps(r) + "\n")


@pytest.mark.parametrize("edit, match", [
    (lambda run: (run / "eval" / "O1" / "task_4" / "part2" / "per_episode_lora.csv").unlink(), "O1: 240 of 256"),
    (lambda run: open(run / "eval" / "base" / "task_0" / "part0" / "per_episode_base.csv", "a").write("0,16,6,0,520\n"),
     "twice"),
    (lambda run: open(run / "eval" / "base" / "task_0" / "part0" / "per_episode_base.csv", "a").write("0,40,6,0,520\n"),
     "not this part's"),
    (lambda run: prov(run / "eval" / "N0" / "task_6" / "part1", {"stage": "eval", "task_id": 6,
                                                                  "eval_init_states": "8,12", "eval_seeds": "16-23",
                                                                  "eval_policies": "lora", "policy": "lora",
                                                                  "lora_dir": "x/runs/N0/adapter"},
                      {"git_dirty_sfbc": False}), "evaluation episodes"),
    (lambda run: prov(run / "eval" / "O2" / "task_7" / "part3", {"stage": "eval", "task_id": 7,
                                                                  "eval_init_states": "33,47", "eval_seeds": "40-47",
                                                                  "eval_policies": "lora", "policy": "lora",
                                                                  "lora_dir": "x/runs/N2/adapter"},
                      {"git_dirty_sfbc": False}), "adapter"),
    (lambda run: dirty_run(run, "O0"), "dirty"),
    (lambda run: prov(run / "stray", {"task_id": 0}), "unexpected folder"),
])
def test_run_problems_are_refused(run, edit, match):
    edit(run)
    with pytest.raises(ValueError, match=match):
        a.analyse(run, CANDS)


def test_replay_settings_are_checked(run):
    d = a.replay_dir(run, "O", 0, 6, 2.0)
    rows = [json.loads(x) for x in (d / "provenance.jsonl").read_text().splitlines()]
    rows[0]["settings"]["noise_ids"] = "32001"
    (d / "provenance.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    with pytest.raises(ValueError, match="replay ids"):
        a.check_provenance(run, CANDS)
    rows[0]["settings"]["noise_ids"] = "32000"
    rows[0]["action_offset_std"] = [0.0] * 7
    (d / "provenance.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    with pytest.raises(ValueError, match="offset std"):
        a.check_provenance(run, CANDS)


def test_harness_must_pass(run):
    write_harness(run, flip=2)
    with pytest.raises(ValueError, match="harness"):
        a.analyse(run, CANDS)


def test_main_gates(run, tmp_path, monkeypatch):
    monkeypatch.setattr(a, "candidates", lambda week6=None: CANDS)
    assert a.main(["--root", str(run), "--gate", "harness"]) == 0
    out = tmp_path / "g.json"
    assert a.main(["--root", str(run), "--gate", "replay", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["matched"] == 3
    monkeypatch.setattr(a, "MIN_MATCHED", 4)
    assert a.main(["--root", str(run), "--gate", "replay"]) == 1


# ---- gaps found by tools/mutation_check.py ------------------------------------------------------------------------------

def test_base_rate_on_the_committed_runs():
    assert a.base_rate() == (3, 1220)                         # week6/stage2_s4/candidates.txt


def test_record_file_is_the_search_recorder_name(tmp_path):
    f = a.record_file(tmp_path, "O", 7, 33, 31201, 1.0)
    assert f == tmp_path / "replay/O/task_7/state33_offset1/record/episodes/sampled_offset1_n31201_init33_seed32201.npz"
    assert a.record_file(tmp_path, "N", 0, 6, 9, None).name == "repeat_n9_init06_seed1009.npz"


def test_the_replay_gate_needs_the_recordings_by_default(tmp_path):
    write_replays(tmp_path, no_record={("O", 31000)})
    with pytest.raises(ValueError, match="no recording"):
        a.gate_replay(tmp_path, CANDS)


def test_the_analysis_runs_without_the_recordings(run):
    for f in (run / "replay").rglob("*.npz"):
        f.unlink()                                             # the results zip leaves them out
    assert a.analyse(run, CANDS)["replay"]["matched"] == 3


def rewrite(path, change):
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    for r in rows:
        change(r)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.mark.parametrize("change, match", [
    (lambda r: r["settings"].update(lora_r=8), "training settings"),
    (lambda r: r.update(gpus=["Tesla T4", "Tesla P100"]), "GPUs"),
    (lambda r: r.update(packages={"lerobot": "y"}), "packages"),
])
def test_one_wrong_value_in_one_record_is_refused(run, change, match):
    rewrite(run / "runs" / "N2" / "provenance.jsonl", change)
    with pytest.raises(ValueError, match=match):
        a.check_provenance(run, CANDS)


def test_paired_interval_with_both_discordant_counts():
    lo, hi = a.paired_diff_interval(10, 5, 100)
    se = (15 - 25 / 100) ** 0.5 / 100
    assert (lo, hi) == pytest.approx((0.05 - 1.96 * se, 0.05 + 1.96 * se))
    assert a.paired_diff_interval(3, 3, 6) == pytest.approx((-1.96 * 6 ** 0.5 / 6, 1.96 * 6 ** 0.5 / 6))


def test_read_flag_and_pooled_counts(run):
    assert a.rule({}, a.MIN_MATCHED - 1)["read"] is False
    r = a.analyse(run, CANDS)
    assert r["rule"]["read"] is True
    t2 = r["rule"]["test2"]
    assert t2["n"] == 3 * 256 and t2["O"] == sum(r["totals"][f"O{i}"][0] for i in "012")
    assert t2["N"] == sum(r["totals"][f"N{i}"][0] for i in "012")
    assert t2["O_only"] + t2["N_only"] > 0 and t2["N"] - t2["O"] == t2["N_only"] - t2["O_only"]
    o0 = r["totals"]["O0"][0]
    assert f"O0: {o0}/256 ({100 * o0 / 256:.1f}%," in a.format_report(r)


def test_main_writes_the_report_and_fails_a_bad_harness(run, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(a, "candidates", lambda week6=None: CANDS)
    assert a.main(["--replay_jobs"]) == 0
    assert json.loads(capsys.readouterr().out) == a.replay_jobs(CANDS)
    out = tmp_path / "rep.txt"
    assert a.main(["--root", str(run), "--out", str(out)]) == 0
    assert out.read_text().startswith("Stage 2 S4") and out.read_text().endswith("\n")
    assert json.loads(Path(str(out) + ".json").read_text())["replay"]["matched"] == 3
    write_harness(run, flip=2)
    assert a.main(["--root", str(run), "--gate", "harness"]) == 1


def test_printed_intervals_are_percentages_of_the_computed_ones(run):
    r = a.analyse(run, CANDS)
    text = a.format_report(r)
    x, n = r["totals"]["O0"]
    lo, hi = a.clopper_pearson(x, n)
    assert f"O0: {x}/{n} ({x / n:.1%}, {lo * 100:.1f}-{hi:.1%})" in text
    lo, hi = r["rule"]["test2"]["diff_interval"]
    assert f"O - N {lo * 100:.1f} to {hi * 100:.1f} points" in text


# ---- gaps found by the independent review ---------------------------------------------------------------------------------

def test_a_failed_positive_control_says_nothing_about_offsets():
    r = a.rule(evals_from(lambda p, t, seed, s: int(p == "N0" and seed % 2 == 0)), 40)   # N learns in 1 of 3 seeds
    assert not r["test1"]["passes"] and not r["control"]["passes"]
    assert r["reading"].startswith("neither arm shown to distil") and "nothing is said about offsets" in r["reading"]


def test_o_against_n_is_reported_per_seed(run):
    r = a.analyse(run, CANDS)
    per = r["rule"]["test2"]["per_seed"]
    for i in "012":
        assert (per[i]["first"], per[i]["second"]) == (r["totals"][f"O{i}"][0], r["totals"][f"N{i}"][0])
        assert per[i]["p"] == a.mcnemar_two_sided(per[i]["first_only"], per[i]["second_only"])
    assert f"seed 1 {per['1']['first']} vs {per['1']['second']} p" in a.format_report(r)


@pytest.mark.parametrize("folder", ["runs/O0", "eval/N1/task_4/part2", "eval/base/task_0/part0", "harness/session1",
                                    "replay/O/task_0/state6_offset2"])
@pytest.mark.parametrize("empty", [True, False])
def test_a_run_without_its_provenance_record_is_refused(run, folder, empty):
    write_harness(run, session=1)
    a.analyse(run, CANDS)
    f = run / folder / "provenance.jsonl"
    f.write_text("") if empty else f.unlink()
    with pytest.raises(ValueError, match="no record in"):
        a.analyse(run, CANDS)


def test_the_positive_control_passes_with_exactly_two_seeds():
    r = a.rule(evals_from(lambda p, t, seed, s: int(p in ("N0", "N2") and seed % 2 == 0)), 40)
    assert r["control"]["passes"] and r["reading"] == "not shown that offset successes distil, while noise successes do"


def seed_pairs(d):
    """evals with test 1 passing and O_i - N_i = d[i] episodes: both arms share 100 successes, the rest is one arm's."""
    keys = a.eval_keys()
    ev = {"base": dict.fromkeys(keys, 0)}
    for i, x in enumerate(d):
        for arm, extra in (("O", max(x, 0)), ("N", max(-x, 0))):
            ev[f"{arm}{i}"] = {k: int(j < 100 + extra) for j, k in enumerate(keys)}
    return ev


@pytest.mark.parametrize("d, agree", [((20, 20, 1), True), ((-20, -20, -1), True), ((30, 30, -1), False),
                                      ((30, 30, 0), False), ((-30, -30, 0), False), ((-30, 1, -30), False)])
def test_test_2_needs_all_three_seed_pairs_in_one_direction(d, agree):
    r = a.rule(seed_pairs(d), 40)
    t2 = r["test2"]
    assert r["test1"]["passes"] and t2["p"] < a.ALPHA          # the pooled p alone would pass in every case
    assert t2["same_direction"] is agree and t2["passes"] is agree
    assert r["reading"] == (("offset successes distil better than noise successes, for these six adapters" if d[0] > 0 else
                             "offset successes distil, worse than noise successes, for these six adapters") if agree
                            else "offset successes distil; not shown to differ from noise successes")


def test_agreeing_seed_pairs_without_a_small_p_do_not_pass():
    t2 = a.rule(seed_pairs((1, 1, 1)), 40)["test2"]
    assert t2["same_direction"] and t2["p"] == 0.25 and not t2["passes"]


def test_the_report_states_the_direction_check(run):
    r = a.analyse(run, CANDS)
    assert "all 3 seed pairs in one direction: yes -> passes" in a.format_report(r)
