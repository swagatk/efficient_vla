"""full_paper_tables.py: the committed tables are what the script makes, and tampered result files are refused."""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "noise_reachability"))
import full_paper_tables as fp  # noqa: E402

PI05_P1 = "week6/pi05_second_vla/p1_run1/p1"
PI05_P2 = "week6/pi05_second_vla/main_run1/p2"
STATE_8_2 = "task_8/{}/state2/per_episode_sampled_state2.csv"      # pi0.5's only state at 0 of 8


@pytest.fixture
def copy(tmp_path):
    """A copy of every input file, free to be changed."""
    for f in fp.input_files(ROOT):
        to = tmp_path / f.relative_to(ROOT)
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, to)
    return tmp_path


def edit(path, change):
    lines = path.read_text().splitlines()
    path.write_text("\n".join(change(lines)) + "\n")


def flip(line):
    """The success value of a per-episode row, reversed."""
    cells = line.split(",")
    cells[3] = {"0": "1", "1": "0"}[cells[3]]
    return ",".join(cells)


def pi05(root):
    return fp.census(root, PI05_P1, (PI05_P2,))


def test_committed_tables_regenerate_exactly():
    tables = fp.build(ROOT)
    assert set(tables) == {"T1_policies.md", "T2_census.md", "T2b_census_by_task.md", "T3_smolvla_tests.md",
                           "T3b_what_varies.md", "T4_constant_noise.md", "T5_push.md", "T6_distilled.md", "T6b_teachers.md",
                           "T6c_unseen.md", "T6d_perturbed.md"}
    for name, text in tables.items():
        assert (ROOT / "noise_reachability" / "full_paper_tables" / name).read_text() == text, name


def test_known_values():
    t = fp.build(ROOT)
    assert ("| SmolVLA | `lerobot/smolvla_libero` (a24f1f3) | relative | 198/300 (60.3-71.3%) | 1.13 (0.53-2.75) | 0.73 |"
            in t["T1_policies.md"])
    assert "| X-VLA | `lerobot/xvla-libero` (8e6aeef) | absolute | 270/300 (86.0-93.2%) | 0.033 (0.018-1.13) | 0.61 |" in t["T1_policies.md"]
    assert "; 0.033 expected by chance." in t["T1_policies.md"]
    assert "| SmolVLA | 198/300 | 102 | 36/102 (26.1-45.4%) | 23/102 (14.9-31.9%) |" in t["T2_census.md"]
    assert "| pi0 | 147/300 | 153 | 27/153 (12.0-24.6%) | 5/153 (1.1-7.5%) |" in t["T2_census.md"]
    assert "| pi0.5 | 285/300 | 15 | 1/15 (0.2-31.9%) | 0/15 (0.0-21.8%) |" in t["T2_census.md"]
    assert "| X-VLA | 270/300 | 30 | 4/30 (3.8-30.7%) | 4/30 (3.8-30.7%) |" in t["T2_census.md"]
    assert "| SmolVLA | 0 of 32 | 9 | 2 | 0 | 0 | 3 | 3 | 4 | 1 | 1 | 0 | 23 |" in t["T2b_census_by_task.md"]
    assert "| X-VLA | failed | 3 | 3 | 2 | 6 | 0 | 7 | 4 | 1 | 2 | 2 | 30 |" in t["T2b_census_by_task.md"]
    assert "| X-VLA | 0 of 32 | 0 | 1 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 1 | 4 |" in t["T2b_census_by_task.md"]


def test_sensitivity_and_persistence_agree_with_the_raw_actions():
    """The two columns read from reports, recomputed here from the recorded hand positions."""
    import numpy as np
    data = fp.load_all(ROOT)
    for key, _, folder, _, _ in fp.POLICIES:
        obs = {}
        for line in (ROOT / folder / "actions.jsonl").read_text().splitlines():
            r = json.loads(line)
            obs.setdefault((r["task_id"], r["step"]), {})[r["noise_id"]] = r["hand"][-1]
        assert len(obs) == 30 and all(len(v) == 32 for v in obs.values())
        d = np.array([[1000 * np.array(v[k]) for k in sorted(v)] for v in obs.values()])
        d -= d.mean(1, keepdims=True)
        rms = np.sqrt((d ** 2).sum(2).mean(1))
        per_axis = np.sqrt((d ** 2).sum(1).mean(1) / 31)                # sample variance, averaged over x, y, z
        s = data[key]["sensitivity"]
        assert np.allclose([np.median(per_axis), per_axis.min(), per_axis.max()], [s["median_mm"], s["min_mm"], s["max_mm"]], rtol=1e-6)
        e = d / rms[:, None, None]
        assert np.isclose((e.mean(0) ** 2).sum(1).mean(), data[key]["persistence"]["P"], rtol=1e-6)


def test_the_copy_builds_the_same_tables(copy):
    assert fp.build(copy) == fp.build(ROOT)


def test_a_changed_outcome_disagrees_with_the_report(copy):
    # one success in the second screen: 5 -> 4 states of pi0 at 0 of 32; the files stay consistent with the rule
    f = copy / "week6/pi0_second_vla/rest_run1/p2/task_0/screen2/state28/per_episode_sampled_state28.csv"
    edit(f, lambda x: [*x[:-1], flip(x[-1])])
    with pytest.raises(ValueError, match="pi0: recounted .*'at_0_of_32': 4"):
        fp.load_all(copy)


@pytest.mark.parametrize("path, change, message", [
    (f"{PI05_P1}/task_0/per_episode_base.csv", lambda x: x[:-1], "not the 300"),
    (f"{PI05_P1}/task_0/per_episode_base.csv", lambda x: [*x, x[-1]], "twice"),
    (f"{PI05_P1}/task_0/per_episode_base.csv", lambda x: [*x[:-1], flip(x[-1])], "not on exactly the failed states"),
    (f"{PI05_P1}/task_0/per_episode_base.csv", lambda x: [*x[:-1], x[-1].replace(",1,", ",,")], "not 0 or 1"),
    (f"{PI05_P2}/{STATE_8_2.format('screen1')}", lambda x: x[:-1], "screen1: not 8 draws"),
    (f"{PI05_P2}/{STATE_8_2.format('screen1')}", lambda x: [*x, x[-1]], "an episode twice"),
    (f"{PI05_P2}/{STATE_8_2.format('screen1')}", lambda x: [*x[:-1], flip(x[-1])], "not on exactly the states at 0 of 8"),
    (f"{PI05_P2}/{STATE_8_2.format('screen2')}", lambda x: x[:-1], "screen2: not 24 draws"),
])
def test_a_census_that_breaks_the_rule_is_refused(copy, path, change, message):
    pi05(copy)
    edit(copy / path, change)
    with pytest.raises(ValueError, match=message):
        pi05(copy)


def test_a_seed_used_twice_on_a_state_is_refused(copy):
    first, second = (copy / PI05_P2 / STATE_8_2.format(s) for s in ("screen1", "screen2"))
    seed = first.read_text().splitlines()[1].split(",")[1]
    keep = second.read_text()

    def with_seed(s):
        def change(x):
            cells = x[-1].split(",")
            return [*x[:-1], ",".join([cells[0], s, *cells[2:]])]
        return change
    edit(second, with_seed(seed))
    with pytest.raises(ValueError, match="a seed was used twice"):
        pi05(copy)
    second.write_text(keep)
    pi05(copy)
    edit(second, with_seed("71008"))                                 # the seed of the P1 episodes of task 8
    with pytest.raises(ValueError, match="a seed was used twice"):
        pi05(copy)


def test_a_seed_used_twice_on_one_of_many_states_is_refused(copy):
    folder = copy / "week6/smolvla_census/run1"
    f = sorted(folder.glob("p2/task_0/screen2/state*/per_episode_*.csv"))[0]
    edit(f, lambda x: [*x[:-1], x[-1].replace(x[-1].split(",")[1], "71000", 1)])      # the seed of task 0's P1 episodes
    with pytest.raises(ValueError, match="a seed was used twice"):
        fp.census(copy, "week6/smolvla_census/run1/p1", ("week6/smolvla_census/run1/p2",))


def test_a_state_screened_in_two_runs_is_refused(copy):
    a, b = (copy / f"week6/pi0_second_vla/{r}/p2" for r in ("main_run1", "rest_run1"))
    src = sorted(a.glob("task_*/screen1/state*"))[0]
    shutil.copytree(src, b / src.relative_to(a))
    with pytest.raises(ValueError, match="screened in two runs"):
        fp.load_all(copy)


def test_missing_files_are_refused(copy):
    shutil.rmtree(copy / PI05_P1)
    with pytest.raises(ValueError, match="no per-episode files"):
        pi05(copy)


def test_p1_on_other_seeds_is_refused(copy):
    edit(copy / PI05_P1 / "task_0/per_episode_base.csv", lambda x: [x[0], *(r.replace(",71", ",72", 1) for r in x[1:])])
    pi05(copy)                                                       # fine alone, not comparable with the others
    with pytest.raises(ValueError, match="same .task, state, seed."):
        fp.load_all(copy)


@pytest.mark.parametrize("change, message", [
    (lambda r: r.update(git_dirty=True), "uncommitted"),
    (lambda r: r["settings"].update(n_action_steps=1), "n_action_steps"),
    (lambda r: r["settings"].update(policy_path=r["settings"]["policy_path"][:-1] + "0"), "differs between runs"),
    (lambda r: r.update(control_mode="absolute"), "differs between runs"),
])
def test_provenance_that_differs_is_refused(copy, change, message):
    f = sorted((copy / PI05_P2).glob("task_*/screen1/state*/provenance.jsonl"))[-1]

    def last(x):
        r = json.loads(x[-1])
        change(r)
        return [*x[:-1], json.dumps(r)]
    edit(f, last)
    with pytest.raises(ValueError, match=message):
        fp.load_all(copy)


def test_missing_provenance_is_refused(copy):
    for f in (copy / PI05_P1).glob("**/provenance.jsonl"):
        f.unlink()
    with pytest.raises(ValueError, match="no provenance"):
        fp.load_all(copy)


@pytest.mark.parametrize("report, section", [(fp.SENSITIVITY, "summary"), (fp.PERSISTENCE, "per_policy")])
def test_a_report_with_fewer_observations_is_refused(copy, report, section):
    d = json.loads((copy / report).read_text())
    d[section]["xvla"]["observations"] = 29
    (copy / report).write_text(json.dumps(d))
    with pytest.raises(ValueError, match="xvla: not 30 observations"):
        fp.load_all(copy)


P3 = "week6/pi0_second_vla/rest_run1/p3"
P3_FILE = P3 + "/task_6/{}/state27_block0/per_episode_{}_state27.csv"


def test_constant_noise_table():
    t = fp.build(ROOT)["T4_constant_noise.md"]
    assert "| SmolVLA | 8/2 | 3/40 | 5/40 |  |" in t and "| pi0 | 6/11 | 5/40 | 0/40 |  |" in t
    assert "| SmolVLA | all 8 | 3/320 (0.2-2.7%) | 36/320 (8.0-15.2%) | 4.9e-09 |" in t
    assert "| pi0 | all 5 | 10/200 (2.4-9.0%) | 0/200 (0.0-1.8%) | 1 |" in t
    assert "but 1/16, 5/20, 8/2; on these three (post hoc): `sampled` 3/120, `repeat` 17/120." in t
    assert "| X-VLA | 1/18 | 3/40 | 7/40 |  |" in t and "| X-VLA | 1/49 | 1/40 | 1/40 |  |" in t
    assert "| X-VLA | all 5 | 4/200 (0.5-5.0%) | 8/200 (1.7-7.7%) | 0.18 |" in t
    assert "pi0.5 |" not in t


X3 = "week6/xvla_p3/run1"


@pytest.mark.parametrize("path, change, message", [
    # 1/49, the state from 30-49: a success in its second screen, in the report's count and in the test's selection
    (f"{X3}/p2/task_1/screen2/state49/per_episode_sampled_state49.csv", lambda x: [*x[:-1], flip(x[-1])], "xvla: recounted .*'at_0_of_32': 0"),
    (f"{X3}/p1/task_1/per_episode_base.csv", lambda x: x[:-1], "not the 200"),
    (f"{X3}/p3/task_1/repeat/state49_block0/per_episode_repeat_state49.csv", lambda x: x[:-1], "not 40 episodes"),
    ("week6/xvla_census/run1/p2/task_1/screen2/state18/per_episode_sampled_state18.csv", lambda x: [*x[:-1], flip(x[-1])],
     "xvla: recounted .*'at_0_of_32': 3"),
])
def test_changed_xvla_files_are_refused(copy, path, change, message):
    edit(copy / path, change)
    with pytest.raises(ValueError, match=message):
        fp.load_all(copy)


def test_a_seed_of_the_extra_screen_in_the_test_is_refused(copy):
    used = (copy / X3 / "p2/task_1/screen1/state49/per_episode_sampled_state49.csv").read_text().splitlines()[1].split(",")[1]
    for f in ("repeat", "sampled"):
        edit(copy / X3 / f"p3/task_1/{f}/state49_block0/per_episode_{f}_state49.csv",
             lambda x: [*x[:-1], x[-1].replace(x[-1].split(",")[1], used, 1)])
    with pytest.raises(ValueError, match="a selection seed was used again"):
        fp.load_all(copy)


@pytest.mark.parametrize("family, change, message", [
    ("repeat", lambda x: x[:-1], "not 40 episodes"),
    ("sampled", lambda x: [*x, x[-1]], "an episode twice"),
    ("sampled", lambda x: [*x[:-1], flip(x[-1])], "recounted"),
    ("repeat", lambda x: [*x[:-1], x[-1].replace(x[-1].split(",")[1], "99", 1)], "the families' seeds on .* differ"),
    ("repeat", lambda x: [x[0], *(",".join([*r.split(",")[:2], "26", *r.split(",")[3:]]) for r in x[1:])],
     "a tested state is not at 0 of 32"),
])
def test_a_changed_constant_noise_test_is_refused(copy, family, change, message):
    edit(copy / P3_FILE.format(family, family), change)
    with pytest.raises(ValueError, match=message):
        fp.load_all(copy)


def test_a_selection_seed_in_the_constant_noise_test_is_refused(copy):
    folder = "week6/pi0_second_vla/rest_run1/p2/task_6/screen1/state27/per_episode_sampled_state27.csv"
    main = "week6/pi0_second_vla/main_run1/p2/task_6/screen1/state27/per_episode_sampled_state27.csv"
    screen = next(copy / f for f in (folder, main) if (copy / f).exists())
    used = screen.read_text().splitlines()[1].split(",")[1]
    for family in ("repeat", "sampled"):                           # the same seed in both arms, so only its reuse is wrong
        edit(copy / P3_FILE.format(family, family), lambda x: [*x[:-1], x[-1].replace(x[-1].split(",")[1], used, 1)])
    with pytest.raises(ValueError, match="a selection seed was used again"):
        fp.load_all(copy)


def test_a_missing_family_is_refused(copy):
    for f in (copy / P3 / "task_6/sampled").glob("state27_block*/*.csv"):
        f.unlink()
    with pytest.raises(ValueError, match="both families"):
        fp.load_all(copy)


def test_a_reported_p_that_differs_is_refused(copy):
    d = json.loads((copy / fp.CENSUS).read_text())
    d["rule"]["p"] *= 1.01
    (copy / fp.CENSUS).write_text(json.dumps(d))
    with pytest.raises(ValueError, match="p 4.9.*reported"):
        fp.load_all(copy)


@pytest.mark.parametrize("change", [lambda o: o.popitem(), lambda o: [v.update(s_mm=9.0) for v in o.values()]])
def test_observations_that_do_not_give_the_median_are_refused(copy, change):
    d = json.loads((copy / fp.SENSITIVITY_1).read_text())
    change(d["observations"]["pi05"])
    (copy / fp.SENSITIVITY_1).write_text(json.dumps(d))
    with pytest.raises(ValueError, match="pi05: the observations"):
        fp.load_all(copy)


def test_mm():
    assert [fp.mm(x) for x in (0.0331612, 0.974, 0.9999, 1.0, 14.3537)] == ["0.033", "0.97", "1", "1.00", "14.35"]


def test_tex():
    s = fp.tex(fp.table(["VLA", "Checkpoint"], [["pi0", "`lerobot/pi0_libero` (a)"], ["pi0.5", "5%"]]) + "\nfor pi0, pi0's.\n")
    assert "$\\pi_0$ & \\texttt{lerobot/pi0\\_libero} (a) \\\\" in s
    assert "$\\pi_{0.5}$ & 5\\% \\\\" in s and "for $\\pi_0$, $\\pi_0$'s.}" in s


@pytest.mark.parametrize("status, dirty", [("", False), (" M noise_reachability/full_paper_tables.py", True)])
def test_main_writes_tables_and_provenance(tmp_path, monkeypatch, status, dirty):
    asked = []

    def git(cmd, **kw):
        assert kw["check"] and kw["cwd"] == fp.ROOT              # a failing git must stop the script, not be recorded
        asked.append(cmd)
        return SimpleNamespace(stdout={"rev-parse": "c" * 40, "status": status}[cmd[1]] + "\n")
    monkeypatch.setattr(fp.subprocess, "run", git)
    fp.main(["--out_dir", str(tmp_path / "a/md"), "--tex_dir", str(tmp_path / "a/tex")])
    fp.main(["--out_dir", str(tmp_path / "a/md")])               # again, over the first
    tables = fp.build(ROOT)
    for name, text in tables.items():
        assert (tmp_path / "a/md" / name).read_text() == text
        assert (tmp_path / "a/tex" / name.replace(".md", ".tex")).read_text() == fp.tex(text)
    p = json.loads((tmp_path / "a/md/tables.json").read_text())
    assert p["git_commit"] == "c" * 40 and p["inputs_dirty"] is dirty and p["tables"] == sorted(tables)
    assert p["command"].endswith(f"--out_dir {tmp_path / 'a/md'}")
    status_cmd = next(c for c in asked if c[1] == "status")
    assert "noise_reachability/full_paper_tables.py" in status_cmd and PI05_P1 + "/task_0" in status_cmd
    files = fp.input_files(ROOT)
    sha = {f: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    assert p["reports"] == {r: sha[ROOT / r] for r in fp.REPORTS} and p["input_files"] == len(files)
    listing = "".join(f"{h}  {f.relative_to(ROOT)}\n" for f, h in sha.items())
    assert p["input_files_sha256"] == hashlib.sha256(listing.encode()).hexdigest()
    # every raw episode the tables count: P1 and the two screens of four policies, T4's two arms on 8, 5 and 5 states, and
    # X-VLA's screen of states 30-49 (200 episodes, 12 failed, 1 at 0 of 8)
    rows = sum(len(f.read_text().splitlines()) - 1 for f in files if f.suffix == ".csv")
    tables_1_2_4 = 4 * 300 + 8 * (102 + 153 + 15 + 30) + 24 * (36 + 27 + 1 + 4) + 2 * 40 * (8 + 5 + 5) + 200 + 8 * 12 + 24 * 1
    # T3: 3 families x (5 + 3 states) x 70, 2 x (300 + 4 x 150), 2 x 8 x 50; T3b, on 8 states: steps 18, 19 and 20
    t3 = 3 * 8 * 70 + 2 * (300 + 4 * 150) + 2 * 8 * 50
    t3b = 8 * (3 * 100 + 3 * 20 + 2 * 100 + 3 * 50)
    push_map = 4 * 30 * 50                                       # T5: tasks x states x noises
    # T6-T6c, policies x episodes: step 10 (base and N on tasks 0, 6, 7; A on task 0), 12, 13 (R not on task 7), S4
    distilled = 4 * (208 + 160 + 128) + 3 * 208 + 6 * 304 + 4 * 472 + 3 * 320 + 7 * 256
    # S2: four arms, and the screen of 77 states of which 9 went on; S3: harness, replays, 3 sizes; residual SAC: 3 runs
    s2, s3, sac = 4 * 200 + 77 * 8 + 9 * 24, 12 + 2 * 52 + 2 * (186 + 186 + 185), 3 * 2 * 90
    before = sum(len((ROOT / f).read_text().splitlines()) - 1 for f in (*fp.SELECTED_BY, fp.CHECKED_BY))
    assert rows == tables_1_2_4 + t3 + t3b + push_map + distilled + s2 + s3 + sac + before


S = "week6/noise_reachability_step"


def test_smolvla_tests_table():
    t = fp.build(ROOT)["T3_smolvla_tests.md"]
    for row in ("| Search, task 0 | 0/2, 0/5, 0/6, 0/7, 0/8 | 0/350 (0.0-1.0%) | 5/350 (0.5-3.3%) | 20/350 (3.5-8.7%) | no test |",
                "| First test | 4/2, 6/8, 8/4 | 10/210 (2.3-8.6%) | 17/210 (4.8-12.6%) | 16/210 (4.4-12.1%) | 0.16 |",
                "| Second test, 1 | 6/8 | 2/300 (0.1-2.4%) | not run | 10/300 (1.6-6.0%) | 0.018 |",
                "| Second test, 2 | 0/11, 4/11, 6/12, 7/33 | 1/600 (0.0-0.9%) | not run | 38/600 (4.5-8.6%) | 4.1e-11 |"):
        assert row in t
    assert "| 3/400 (0.2-2.2%) | not run | 23/400 (3.7-8.5%) | 3.4e-05 |" in t
    assert "| 0/14, 0/27, 4/18, 4/26, 6/14, 6/20 | 2/300 (0.1-2.4%) | not run | 10/300 (1.6-6.0%) | 0.018 |" in t


def test_held_out_states():
    t = fp.build(ROOT)["T3_smolvla_tests.md"]
    assert "| Unsearched states | 0/33, 0/35, 0/39, 0/42, 0/49 | 0/200 (0.0-1.8%) | not run | 13/200 (3.5-10.9%) | 9.2e-05 |" in t
    v = fp.held_out_test(ROOT)
    assert v["counts"] == {"sampled": (0, 200), "repeat": (13, 200), "ticket": (22, 200), "offset": (5, 200)}
    text = (ROOT / fp.HELD_OUT / "../checks/check_s2_v1.txt").read_text()          # written without the analysis module
    assert "9.246" in text and v["p"] == pytest.approx(9.246e-05, rel=1e-3)


def test_the_t3_note_on_the_draws_before_the_first_test():
    before = fp.before_first_test(ROOT)
    assert before == {(4, 2): (0, 16, 0, 16), (6, 8): (0, 16, 0, 16), (8, 4): (0, 16, 1, 16)}
    assert ("States of the search and of the first test were selected for failing 16 sampled draws, the others for failing 32; "
            "48 further draws on the first test's states gave 1 success, on 8/4.") in fp.build(ROOT)["T3_smolvla_tests.md"]
    with pytest.raises(ValueError, match="does not fit"):
        fp.smolvla_tests_table({}, {**before, (4, 2): (0, 16, 1, 16)})


def test_perturbed_scenes():
    t = fp.build(ROOT)["T6d_perturbed.md"]
    for row in ("| 0.1 | 15 | 60/186 (25.6-39.5%) | 20/186 (6.7-16.1%) | 4.9e-04 |",
                "| 0.3 (test) | 14 | 53/186 (22.1-35.6%) | 26/186 (9.3-19.8%) | 0.072 |",
                "| 1 | 14 | 53/185 (22.3-35.7%) | 39/185 (15.4-27.7%) | 0.11 |"):
        assert row in t
    assert "it did not pass" in t and fp.perturbed_scenes(ROOT)["rule"]["t1_passes"] is False


def test_residual_sac():
    v = fp.residual_sac(ROOT)
    assert {i: (r["first"], r["second"], r["n"]) for i, r in v.items()} == {1: (51, 47, 90), 2: (55, 28, 90), 3: (52, 19, 90)}
    assert [round(v[i]["p"], k) for i, k in ((1, 4), (2, 7), (3, 8))] == [0.5966, 2.53e-05, 3.39e-06]


@pytest.mark.parametrize("path, change, call, message", [
    (f"{fp.HELD_OUT}/task_0/offset/state33_block0/per_episode_sampled_offset1_state33.csv",
     lambda x: [*x[:-1], flip(x[-1])], "held_out_test", "S2: recounted"),
    (f"{fp.HELD_OUT}/task_0/screen2/state33/per_episode_sampled_state33.csv",
     lambda x: [*x[:-1], flip(x[-1])], "held_out_test", "not at 0 of 32"),
    (f"{fp.HELD_OUT}/task_0/screen1/state33/per_episode_sampled_state33.csv",
     lambda x: [*x[:-1], x[-1].replace(x[-1].split(",")[1], "57000", 1)], "held_out_test", "a selection seed was used again"),
    (f"{fp.PERTURBED}/task_0/perturb/state33/perturb_repeat_f0.3_n10003_state33.csv",
     lambda x: [*x[:-1], flip(x[-1])], "perturbed_scenes", "S3 levels: recounted"),
    (f"{fp.SAC[2]}/eval/seed_1/per_episode_residual.csv", lambda x: [*x[:-1], flip(x[-1])], "residual_sac", "SAC run 2: recounted"),
    (f"{fp.SAC[3]}/eval/seed_1/per_episode_base.csv", lambda x: x[:-1], "residual_sac", "SAC run 3: base and residual"),
    (fp.SELECTED_BY[0], lambda x: [flip(r) if r.split(",")[0] == "4" and r.split(",")[2] == "2" else r for r in x],
     "before_first_test", "did not fail the draws"),
])
def test_a_changed_stage_2_or_sac_episode_is_refused(copy, path, change, call, message):
    edit(copy / path, change)
    with pytest.raises(ValueError, match=message):
        getattr(fp, call)(copy)


@pytest.mark.parametrize("change, message", [
    (lambda d: d["rule"].update(t1_p=9e-05), "S2: p 9.24.*reported 9e-05"),
    (lambda d: d["rule"].update(intervals_read=False), "S2: not read"),
])
def test_a_changed_held_out_report_is_refused(copy, change, message):
    path = copy / fp.HELD_OUT / "s2_report.txt.json"
    d = json.loads(path.read_text())
    change(d)
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError, match=message):
        fp.held_out_test(copy)


def test_the_reported_tests_did_what_the_t3_note_says():
    """The note says all four tests pass under Holm: read from the reports, and redone here from the p-values."""
    r8, r11 = (json.loads((ROOT / fp.STEP[k]).read_text()) for k in ("8", "11"))
    for tests in ((r8["tests"]["test 1"], r8["tests"]["test 2"]), (r11["test A"], r11["test B"])):
        low, high = sorted(t["p"] for t in tests)
        assert low < 0.025 and high < 0.05 and all(t["passes"] for t in tests)


def test_what_varies_table():
    t = fp.build(ROOT)["T3b_what_varies.md"]
    for row in ("| 1 | noise: constant (`repeat`) | 100 | 50/800 (4.7-8.2%) |",
                "| 1 | noise: redrawn, half temperature | 100 | 1/800 (0.0-0.7%) |",
                "| 1, subset | noise: drifting, correlation 0.5 | 20 | 9/160 (2.6-10.4%) |",
                "| 1, subset | noise: drifting, correlation 0.9 | 20 | 7/160 (1.8-8.8%) |",
                "| 1, subset | noise: redrawn (`sampled`) | 20 | 1/160 (0.0-3.4%) |",
                "| 2 | arm offset: constant | 100 | 55/800 (5.2-8.9%) |",
                "| 3 | arm offset: drifting, correlation 0.5 | 50 | 33/400 (5.7-11.4%) |",
                "| 3 | arm offset: redrawn | 50 | 19/400 (2.9-7.3%) |"):
        assert row in t
    trend = json.loads((ROOT / fp.STEP["18"]).read_text())["reported"]["rho_trend"]      # the subset, as step 18 read it
    v = fp.what_varies(ROOT)
    assert {k: v["18/subset", k] for k in trend} == {k: tuple(n) for k, n in trend.items()} and len(trend) >= 4


@pytest.mark.parametrize("path, change, message", [
    ("5a_colab/run/per_episode_full_state6.csv", lambda x: [*x[:-1], flip(x[-1])], "step 5a full: recounted"),
    ("7_kaggle/run/task_6/per_episode_repeat_state8.csv", lambda x: x[:-1], "step 7 repeat: recounted"),
    ("8_kaggle/run/task_7/test/per_episode_sampled_state33.csv", lambda x: [*x, x[-1]], "an episode twice"),
    ("9_kaggle/run/task_0/test/random/per_episode_repeat_state14.csv", lambda x: [*x[:-1], flip(x[-1])], "step 11 repeat: recounted"),
    ("11_kaggle/run/task_0/test/sampled/per_episode_sampled_state14.csv",
     lambda x: [*x[:-1], x[-1].replace(x[-1].split(",")[1], "99", 1)], "step 11: the arms did not run the same seeds"),
])
def test_a_changed_smolvla_test_is_refused(copy, path, change, message):
    edit(copy / f"{S}{path}", change)
    with pytest.raises(ValueError, match=message):
        fp.smolvla_tests(copy)


@pytest.mark.parametrize("path, change, message", [
    ("18_kaggle/run/task_0/repeat/state6_block0/per_episode_repeat_state6.csv", lambda x: [*x[:-1], flip(x[-1])], "step 18 repeat: recounted"),
    ("19_kaggle/run/task_0/sampled_offset2/state6_block0/per_episode_sampled_offset2_state6.csv", lambda x: x[:-1], "not the same number"),
    ("20_kaggle/run/task_0/sampled_offset1_rho0/state6_block0/per_episode_sampled_offset1_rho0_state6.csv",
     lambda x: [*x, x[-1]], "an episode twice"),
])
def test_a_changed_perturbation_run_is_refused(copy, path, change, message):
    edit(copy / f"{S}{path}", change)
    with pytest.raises(ValueError, match=message):
        fp.what_varies(copy)


@pytest.mark.parametrize("step, change, call, message", [
    ("7", lambda d: d["rate"].update(p=0.15), "smolvla_tests", "first: p 0.15.*reported 0.15"),
    ("11", lambda d: d["test B"].update(p=0.01), "smolvla_tests", "replication_no7: p"),
    ("8", lambda d: d["tests"]["test 2"].update(p=4.14e-11), "smolvla_tests", "second_new: p 4.09.*reported 4.14e-11"),
    ("19", lambda d: d["rule"].update(read=False), "what_varies", "step 19: not read"),
    ("20", lambda d: d["kept"].pop(), "what_varies", "not on eight states"),
    ("20", lambda d: d["kept"].__setitem__(0, [0, 7]), "what_varies", "did not run on the same states"),
])
def test_a_changed_smolvla_report_is_refused(copy, step, change, call, message):
    d = json.loads((copy / fp.STEP[step]).read_text())
    change(d)
    (copy / fp.STEP[step]).write_text(json.dumps(d))
    with pytest.raises(ValueError, match=message):
        getattr(fp, call)(copy)


def test_a_table_row_with_another_episode_count_is_refused():
    v = fp.what_varies(ROOT)
    v["20", "sampled_offset1"] = (25, 399)
    with pytest.raises(ValueError, match="399 episodes, not 50"):
        fp.what_varies_table(v)


def test_push_table():
    t = fp.push_table(fp.push_test(ROOT))
    for row in ("| 0 | 0.58 | 16 (330/800) | 0.28 (0.12) | 5 of 9 (29/450) | 0.57 |",
                "| 7 | 0.71 | 24 (535/1200) | 0.36 (0.21) | 1 of 1 (13/50) | 0.64 |",
                "| all |  | 83 (1632/4150) | 0.37 | 12 of 17 (51/850) | 0.52 |",
                "by chance 0.06, p 1.0e-04", "by chance 0.51, p 0.42"):
        assert row in t
    assert "$R^2$ (left out)" in fp.tex(t) and "R2" not in fp.tex(t)


def test_push_test_agrees_with_the_independent_recount():
    """week6/shift_success/run1/independent_recount.txt was computed without any repo code."""
    text = (ROOT / "week6/shift_success/run1/independent_recount.txt").read_text()
    v = fp.push_test(ROOT)
    assert str({int(t): round(d["R2"], 3) for t, d in v["tasks"].items()}) in text
    assert str({k: round(a, 3) for d in v["tasks"].values() for k, a in d["auroc"].items()}) in text


@pytest.mark.parametrize("change, message", [
    (lambda d: d["gate"].update(passes=False), "the gate did not pass"),
    (lambda d: d["describe"]["4"].update(R2=0.36), "R.2 do not give the reported mean"),
    (lambda d: d["describe"]["4"]["resistant_auroc"].update({"4/11": 0.4}), "AUROC do not give the reported mean"),
    (lambda d: d["tests"]["T2"].update(states=11), "AUROC do not give the reported mean"),
    (lambda d: d["describe"]["6"]["resistant_auroc"].update({"6/14": 0.5}), "not those with both outcomes"),
    (lambda d: d["describe"]["7"]["resistant_auroc"].update({"7/13": None}), "are not the census's"),
    (lambda d: d["describe"].pop("7"), "not 50 noises on each of 30 states"),
])
def test_a_changed_push_report_is_refused(copy, change, message):
    d = json.loads((copy / fp.PUSH).read_text())
    change(d)
    (copy / fp.PUSH).write_text(json.dumps(d))
    with pytest.raises(ValueError, match=message):
        fp.push_test(copy)


@pytest.mark.parametrize("change, message", [
    (lambda x: x[:-1], "not 50 noises on each of 30 states"),
    (lambda x: [*x, x[-1]], "an episode twice"),
    # 4/26's only success removed: the state no longer has both outcomes
    (lambda x: [re.sub(r"^(4,26,\d+),1,", r"\1,0,", r) for r in x], "not those with both outcomes"),
])
def test_a_changed_push_map_is_refused(copy, change, message):
    edit(copy / fp.PUSH_MAP, change)
    with pytest.raises(ValueError, match=message):
        fp.push_test(copy)


def test_distillation_tables():
    t = fp.distillation_tables(fp.distillation(ROOT))
    for name, rows in {
            "T6_distilled.md": ("| Trained | 0/2, 0/5, 0/6, 0/7, 0/8 | 30 | 80 | 0 | 31, 31, 37 | 1, 2, 3 |",
                                "| Held out | 0/14, 0/27 | 0 | 32 | 1 | 17, 14, 14 | -- |", "1.3e-23, 1.5e-20, 4.4e-24"),
            "T6b_teachers.md": ("| 6/8 | 16 | 0 | 17, 19, 14 | 50 | 2, 1, 4 | 7 |",
                                "| all | 108 | 1 | 119, 113, 120 | 352 | 106, 97, 103 | 306 |", "p 0.0053"),
            "T6c_unseen.md": ("| 0 | 20 | 160 | 58 | 99, 99, 87 | 89, 94, 87 |", "| 7 | 19 | 152 | 106 | 90, 102, 89 | 90, 102, 89 |",
                              "| all | 59 | 472 | 253 | 260, 286, 253 | 268, 292, 260 |",
                              "round 1 0.65, 0.017, 1; round 2 0.29, 0.0058, 0.65")}.items():
        for row in rows:
            assert row in t[name], row


def test_distillation_agrees_with_the_independent_recount():
    """checks/check_s4.txt was computed without analyze_stage2_s4.py or this module."""
    text = (ROOT / "week6/noise_reachability_stage2_s4_kaggle/checks/check_s4.txt").read_text()
    without = fp.distillation(ROOT)["S4"]["tests"]["without"]
    assert len(without) == 8
    for (t, s), v in without.items():
        line = next(x for x in text.splitlines() if x.strip().startswith(f"without {t}/{s}:"))
        assert f"= {v['first']}, N" in line and f"= {v['second']} of {v['n']}; discordant {v['first_only']}/{v['second_only']}" in line
        assert float(line.rsplit(" ", 1)[1]) == pytest.approx(v["p"], rel=5e-3)


def test_mcnemar_by_hand():
    assert fp.mcnemar(3, 1) == 5 / 16 and fp.mcnemar(1, 3) == 15 / 16
    assert fp.mcnemar(3, 1, True) == fp.mcnemar(1, 3, True) == 10 / 16
    assert fp.mcnemar(2, 2, True) == 1 and fp.mcnemar(0, 0) == 1


def test_paired_by_hand():
    x, y = {1: True, 2: True, 3: False, 4: True}, {1: False, 2: True, 3: True, 4: False}
    assert fp.paired([x], [y], [1, 2, 3, 4]) == {"n": 4, "first": 3, "second": 2, "first_only": 2, "second_only": 1, "p": 0.5}
    assert fp.paired([x, y], [y, x], [1, 2])["n"] == 4
    with pytest.raises(ValueError):
        fp.paired([x, x], [y], [1])


@pytest.mark.parametrize("run, path, change, message", [
    ("10", "task_0/eval/N0/part0/per_episode_lora.csv", lambda x: [*x[:-1], flip(x[-1])], "10: the recounted successes per state"),
    ("10", "task_0/eval/A1/part0/per_episode_lora.csv", lambda x: x[:-1], "10 A1: not the episodes"),
    ("12", "task_6/eval/R2/part0/per_episode_lora.csv", lambda x: [*x, x[-1]], "12 R2: an episode twice"),
    ("13", "eval/base/task_7/part0/per_episode_base.csv", lambda x: x[:-1], "13 N0|13 base: not the episodes"),
    ("13", "eval/R1/task_0/part0/per_episode_lora.csv", lambda x: [*x, "7,200,30,1,300"], "13 R1: task 7 was run"),
    ("S4", "eval/O0/task_4/part0/per_episode_lora.csv", lambda x: [*x[:-1], flip(x[-1])], "S4: the recounted successes per state"),
])
def test_a_changed_distillation_episode_is_refused(copy, run, path, change, message):
    edit(copy / fp.DISTILLED[run][0] / path, change)
    with pytest.raises(ValueError, match=message):
        fp.distillation(copy)


@pytest.mark.parametrize("run, change, message", [
    ("10", lambda d: d["tests"]["test 1"]["per_seed"]["1"].update(p=1.6e-20), "10 N1: recounted"),
    ("10", lambda d: d["tests"]["test 2"].update(second=7), "10 N against A: recounted"),
    ("10", lambda d: next(s for s in d["states"] if (s["task"], s["state"]) == (7, 33)).update(role="easy"), "10 N0: recounted"),
    ("12", lambda d: d["tests"]["test 1"]["per_seed"]["2"].update(first_only=27), "12 R2: recounted"),
    ("13", lambda d: d["tests"]["R against base"]["per_seed"]["1"].update(p_two_sided=0.0029), "13 R1: recounted"),
    ("S4", lambda d: d["rule"]["test2"].update(p=0.0027), "S4 O against N: recounted"),
    ("S4", lambda d: d["rule"]["control"]["per_seed"]["0"].update(first=107), "S4 N0: recounted"),
])
def test_a_changed_distillation_report_is_refused(copy, run, change, message):
    path = copy / "/".join(fp.DISTILLED[run][:2])
    d = json.loads(path.read_text())
    change(d)
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError, match=message):
        fp.distillation(copy)


@pytest.mark.parametrize("adapters, message", [((0,), "did not train on the same episodes"), ((0, 1, 2), "not a trained one")])
def test_changed_training_episodes_are_refused(copy, adapters, message):
    for i in adapters:
        path = copy / fp.DISTILLED["10"][0] / f"runs/N7_{i}/provenance.jsonl"
        path.write_text(path.read_text().replace("_init33_", "_init38_"))
    with pytest.raises(ValueError, match=message):
        fp.distillation(copy)


def test_distillation_rows_that_do_not_fit_the_states_are_refused():
    v = fp.distillation(ROOT)
    for state in ((7, 33), (0, 5)):                             # a row of one state, and one state of a row of five
        v["10"]["role"][state] = "held out"
        with pytest.raises(ValueError, match="are not trained"):
            fp.distilled_table(v)
        v["10"]["role"][state] = "trained"
    del v["10"]["states"][7, 33]
    with pytest.raises(ValueError, match="not the states of step 10"):
        fp.distilled_table(v)
    v["S4"]["episodes"]["N0"].popitem()
    with pytest.raises(ValueError, match="not 32 episodes"):
        fp.teachers_table(v)
