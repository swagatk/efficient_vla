"""noise_reachability/analyze_stage2_s3.py: hits, the tested pairs and their matched controls, the replay and scene
gates, the settings checks, the sign-flip test and a full fake run."""
import csv
import itertools
import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "noise_reachability"))
import analyze_stage2_s3 as a  # noqa: E402
import analyze_step16 as s16  # noqa: E402
from test_analyze_stage2_s2 import record, search_settings, write_harness  # noqa: E402

PAIRS = [(0, 2, 10003, 10005), (0, 2, 10009, 10001), (0, 33, 56001, 56000), (4, 11, 10017, 10002),
         (6, 8, 10020, 10004)]
POOLS = ";".join(f"{a.scale_label(f)}:{a.ids_spec(a.SEED_POOL[f])}" for f in a.SCALES)


# ---- a fake run folder ----------------------------------------------------------------------------------------------

def write_csv(path, task, state, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "seed", "init_state", "success", "steps"])
        for seed, y in rows:
            w.writerow([task, seed, state, y, 250 if y else 520])


def prov(folder, settings, commit="c" * 40, dirty=False, name="provenance.jsonl"):
    r = record(settings)
    r["git_commit"], r["git_dirty"] = commit, dirty
    with open(Path(folder) / name, "a") as f:
        f.write(json.dumps(r) + "\n")


def write_replay(root, pairs=PAIRS, hit_fails=(), control_wins=()):
    for t, s in a.states(pairs):
        rows = []
        for p in pairs:
            if p[:2] == (t, s):
                rows += [(a.EPISODE_SEED_BASE + p[2], int(p not in hit_fails)),
                         (a.EPISODE_SEED_BASE + p[3], int(p in control_wins))]
        write_csv(a.replay_file(root, t, s), t, s, sorted(rows))
        prov(a.replay_file(root, t, s).parent, {"task_id": t, "init_state": s, "family": "repeat",
                                                **search_settings(a.state_ids(pairs, t, s)),
                                                "perturb_scale": None, "perturb_seeds": None})


def write_scenes(root, pairs=PAIRS, invalid=None, commit="c" * 40, dirty=False, skip=(), partly=()):
    """invalid: {(t, s, f): set of pool seeds whose scene fails}; skip: states not checked; partly: (t, s, f, seed)
    whose perturbation arrived but moved less than half the injected offset."""
    invalid = invalid or {}
    for t, s in a.states(pairs):
        if (t, s) in skip:
            continue
        path = a.scene_file(root, t, s)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = [{"task_id": t, "init_state": s, "scale": 0.0, "seed": 0, "shift": [[0, 0, 0]]}]
        for f in a.SCALES:
            for p in a.SEED_POOL[f]:
                bad = p in invalid.get((t, s, f), set())
                rows.append({"task_id": t, "init_state": s, "scale": f, "seed": p, "shift": [[0, 0, 0]],
                             "excess": 0.05 if bad else 1e-12, "valid": not bad,
                             "applied": {"injected": 0.005, "moved": 0.005, "error": 1e-13,
                                         "arrived": (t, s, f, p) not in partly}})
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        prov(path.parent, {"task_id": t, "init_state": s, "scales": "0.1,0.3,1", "seeds": POOLS,
                           "output_dir": "x", "max_resets_per_process": 10}, commit, dirty, "provenance_scene.jsonl")


def write_perturbed(root, outcome, pairs=PAIRS):
    """outcome(arm, pair, scale, seed) -> success, for every valid pair's hit and control."""
    ok = a.valid_pairs(root, pairs)
    for t, s in a.read_states(pairs, ok):
        seeds = a.scene_seeds(root, t, s)
        for f in a.SCALES:
            if not seeds[f]:
                continue                             # as the notebook: no valid scene, no job, no file
            for p in [p for p in pairs if p[:2] == (t, s) and ok[p]]:
                for arm, k in (("hit", p[2]), ("control", p[3])):
                    write_csv(a.perturb_file(root, t, s, f, k), t, s, [(q, outcome(arm, p, f, q)) for q in seeds[f]])
            prov(a.perturb_dir(root, t, s), {"task_id": t, "init_state": s, "family": "repeat",
                                             **search_settings(a.run_ids(pairs, ok, t, s)), "perturb_scale": f,
                                             "perturb_seeds": a.ids_spec(seeds[f])})


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(a, "MIN_PAIRS", 3)
    write_harness(tmp_path)
    write_replay(tmp_path)
    write_scenes(tmp_path)
    return tmp_path


def hit_wins(arm, p, f, q):
    return int(arm == "hit" and q % 2 == 0)         # hits win on even seeds, controls never


# ---- hits, tested pairs, matched controls ------------------------------------------------------------------------

def test_real_hits_and_design():
    h = a.hits()
    assert len(h) == 79 and len(a.states(h)) == 17 and h == sorted(h)
    pairs = a.design()
    assert len(pairs) == 52 and len(a.states(pairs)) == 16 and pairs == sorted(pairs)
    assert len({(t, k) for t, _, k, _ in pairs}) == 52                    # each (task, id) once
    hs = set(h)
    assert not any((t, s, c) in hs for t, s, _, c in pairs)              # a control failed on its own state
    for st in a.states(pairs):
        cs = [p[3] for p in pairs if p[:2] == st]
        assert len(cs) == len(set(cs)) and not set(cs) & {p[2] for p in pairs if p[:2] == st}


def test_step16_controls_match_the_hit_s_rate_on_other_states():
    m16, _ = a._tables(a.STEP16_TABLE, a.S2_TABLE)
    for t, s, k, c in a.design():
        if k in a.STEP16_IDS:
            assert c in a.STEP16_IDS
            assert a.other_rate(m16, t, s, c) == pytest.approx(a.other_rate(m16, t, s, k))
        else:
            assert 56000 <= c < 57000                                     # S2's fresh repeat pool


def test_hit_tables_are_sha_checked(monkeypatch):
    monkeypatch.setattr(a, "S2_TABLE_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="sha256"):
        a.hits()


def fake_tables(tmp_path):
    """Resistant map states 0/2, 0/5, 0/6 (and 0/3, not resistant) with ids 10000-10003; S2 rows on 0/33."""
    t16, ts2 = tmp_path / "16.csv", tmp_path / "s2.csv"
    rows = ["task_id,init_state,noise_id,success",
            "0,2,10000,1", "0,2,10001,0", "0,2,10002,0", "0,2,10003,0",
            "0,5,10000,1", "0,5,10001,0", "0,5,10002,1", "0,5,10003,0",
            "0,6,10000,1", "0,6,10001,1", "0,6,10002,0", "0,6,10003,0",
            "0,3,10003,1"]
    t16.write_text("\n".join(rows) + "\n")
    ts2.write_text("arm,task_id,init_state,noise_id,success,steps\n"
                   "repeat,0,33,55990,0,520\nrepeat,0,33,56000,0,520\nrepeat,0,33,56001,1,200\nrepeat,0,33,56002,0,520\nrepeat,0,33,56005,0,520\n"
                   "ticket,0,33,10000,0,520\nticket,0,33,10002,1,300\nticket,0,33,10003,0,520\n"
                   "sampled,0,33,56004,1,9\noffset,0,33,56003,1,9\n")
    return t16, ts2


def test_hits_tested_and_design_from_given_tables(tmp_path):
    t16, ts2 = fake_tables(tmp_path)
    h = a.hits(t16, ts2)
    assert h == [(0, 2, 10000), (0, 5, 10000), (0, 5, 10002), (0, 6, 10000), (0, 6, 10001), (0, 33, 10002),
                 (0, 33, 56001)]                                          # 0/3 not resistant; sampled/offset not hits
    assert a.tested(h) == [(0, 2, 10000), (0, 5, 10002), (0, 6, 10001), (0, 33, 56001)]   # 10000, 10002 once
    assert a.design(t16, ts2) == [
        (0, 2, 10000, 10001),    # target 1.0 (2/2 on 0/5, 0/6); failed here: 10001 0.5, 10002 0.5, 10003 0 -> tie, lower
        (0, 5, 10002, 10003),    # target 0 (0/2, 0/6); failed here: 10001 0.5, 10003 0
        (0, 6, 10001, 10003),    # target 0 (0/2, 0/5); failed here: 10002 0.5, 10003 0
        (0, 33, 56001, 56000)]   # nearest failed repeat id (not the lowest, 55990): 56000 and 56002 tie, lower


def test_other_rate_by_hand(tmp_path):
    m16, _ = a._tables(*fake_tables(tmp_path))
    assert a.other_rate(m16, 0, 5, 10002) == 0.0 and a.other_rate(m16, 0, 5, 10001) == 0.5
    assert a.other_rate(m16, 0, 2, 10000) == 1.0
    assert a.other_rate(m16, 0, 33, 10002) == pytest.approx(1 / 3)       # a held-out state: every map state


def test_controls_prefer_unused_in_the_task_then_never_a_hit(tmp_path):
    """Review 2026-12-11 (second round): a control shared by several states makes them dependent."""
    t16, ts2 = tmp_path / "16.csv", tmp_path / "s2.csv"
    rows = ["task_id,init_state,noise_id,success",
            # 0/2 and 0/5: hits 10000 (0/2) and 10001 (0/5); 10002 fails on both but is a hit on 0/6
            "0,2,10000,1", "0,2,10001,0", "0,2,10002,0", "0,2,10003,0", "0,2,10004,0",
            "0,5,10000,0", "0,5,10001,1", "0,5,10002,0", "0,5,10003,0", "0,5,10004,0",
            "0,6,10000,0", "0,6,10001,0", "0,6,10002,1", "0,6,10003,0", "0,6,10004,0"]
    t16.write_text("\n".join(rows) + "\n")
    ts2.write_text("arm,task_id,init_state,noise_id,success,steps\n"
                   "ticket,0,33,10003,1,300\nticket,0,33,10000,0,520\nticket,0,33,10001,0,520\n")
    # 10003 is a hit on held-out 0/33 (rate 0 on the map states); 10004 is never a hit.
    # 0/2, 10000: target 0; rate-0 failed ids 10003 (a hit), 10004 -> 10004 (never a hit beats lower)
    # 0/5, 10001: target 0; 10003 (unused, a hit), 10004 (used) -> 10003 (unused beats never a hit)
    # 0/6, 10002: target 0; both used -> 10004 (never a hit)
    # 0/33, 10003: target 0 over all three map states; failed there: 10000 and 10001, both 1/3 and hits -> 10000
    assert a.design(t16, ts2) == [(0, 2, 10000, 10004), (0, 5, 10001, 10003), (0, 6, 10002, 10004),
                                  (0, 33, 10003, 10000)]


def test_no_control_twice_on_one_state(tmp_path):
    t16, ts2 = tmp_path / "16.csv", tmp_path / "s2.csv"
    t16.write_text("task_id,init_state,noise_id,success\n0,2,10000,1\n0,2,10001,1\n0,2,10002,0\n0,2,10003,0\n"
                   "0,5,10000,0\n0,5,10001,0\n0,5,10002,0\n0,5,10003,0\n")
    ts2.write_text("arm,task_id,init_state,noise_id,success,steps\n")
    assert a.design(t16, ts2) == [(0, 2, 10000, 10002), (0, 2, 10001, 10003)]



def test_a_rate_nearer_control_already_on_the_state_is_not_reused(tmp_path):
    """The task preference ranks after the rate, so only the per-state exclusion stops a reuse on one state."""
    t16, ts2 = tmp_path / "16.csv", tmp_path / "s2.csv"
    # 0/2: hits 10000 and 10001 (both 1/1 on 0/5); failed 10002 (1/1 on 0/5, exact match) and 10003 (0/1)
    t16.write_text("task_id,init_state,noise_id,success\n0,2,10000,1\n0,2,10001,1\n0,2,10002,0\n0,2,10003,0\n"
                   "0,5,10000,1\n0,5,10001,1\n0,5,10002,1\n0,5,10003,0\n")
    ts2.write_text("arm,task_id,init_state,noise_id,success,steps\n")
    assert a.design(t16, ts2) == [(0, 2, 10000, 10002), (0, 2, 10001, 10003), (0, 5, 10002, 10003)]


def test_repeat_controls_prefer_an_id_unused_in_the_task(tmp_path):
    t16, ts2 = tmp_path / "16.csv", tmp_path / "s2.csv"
    t16.write_text("task_id,init_state,noise_id,success\n0,2,10000,0\n")
    # 0/33: hit 56001, nearest failed 56000; 0/34: hit 56002, failed 56000 (distance 2, used) and 56005 (3, unused)
    ts2.write_text("arm,task_id,init_state,noise_id,success,steps\n"
                   "repeat,0,33,56001,1,300\nrepeat,0,33,56000,0,520\nrepeat,0,33,56003,0,520\n"
                   "repeat,0,34,56002,1,300\nrepeat,0,34,56000,0,520\nrepeat,0,34,56005,0,520\n")
    assert a.design(t16, ts2) == [(0, 33, 56001, 56000), (0, 34, 56002, 56005)]

# ---- the test ---------------------------------------------------------------------------------------------------------

def brute(d):
    obs = sum(d)
    return sum(sum(s * x for s, x in zip(signs, d)) >= obs
               for signs in itertools.product((1, -1), repeat=len(d))) / 2 ** len(d)


def test_sign_flip_exact():
    assert a.sign_flip_greater([]) == 1.0
    assert a.sign_flip_greater([1, -1]) == 0.75
    assert a.sign_flip_greater([3, 0, 2, 1, 5]) == 1 / 16
    rng = random.Random(0)
    for _ in range(30):
        d = [rng.randint(-4, 6) for _ in range(rng.randint(1, 9))]
        assert a.sign_flip_greater(d) == pytest.approx(brute(d))


# ---- gates ------------------------------------------------------------------------------------------------------------

def test_scene_seeds_take_the_first_valid_of_each_pool(run):
    write_scenes(run, invalid={(0, 2, 0.3): {300, 302}, (0, 2, 1.0): set(range(1000, 1010))})
    got = a.scene_seeds(run, 0, 2)
    assert got[0.1] == [100, 101, 102, 103] and got[0.3] == [301, 303, 304, 305] and got[1.0] == [1010, 1011]


def test_a_scene_that_moved_too_little_is_invalid_not_an_error(run):
    """Review 2026-12-11 (second round): a scene that moved less than half the injected offset (e.g. an object pushed
    back while settling) stopped the whole run; it is now an invalid scene."""
    write_scenes(run, partly={(0, 2, 0.3, 300), (0, 2, 0.3, 301)})
    assert a.scene_seeds(run, 0, 2)[0.3] == [302, 303, 304, 305]


def test_a_scene_exactly_at_the_threshold_is_valid(run):
    path = a.scene_file(run, 0, 2)
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    for r in rows:
        if r["scale"] == 0.3 and r["seed"] == 300:
            r["excess"] = a.MAX_EXCESS
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert a.scene_seeds(run, 0, 2)[0.3][0] == 300


@pytest.mark.parametrize("edit, match", [
    (lambda rows: rows[:-1], "not checked"),
    (lambda rows: rows + [rows[3]], "twice"),
    (lambda rows: rows[1:], "no benchmark"),
    (lambda rows: rows + [dict(rows[3], seed=999)], "unexpected"),
    (lambda rows: rows + [dict(rows[3], init_state=3)], "a row of"),
    (lambda rows: [rows[0], dict(rows[1], applied={"moved": 0.0, "arrived": False})] + rows[2:], "reached the simulator"),
    (lambda rows: [rows[0], dict(rows[1], applied={"moved": 1e-9, "arrived": False})] + rows[2:], "reached the simulator"),
    (lambda rows: [rows[0], {k: v for k, v in rows[1].items() if k != "applied"}] + rows[2:], "reached the simulator"),
    (lambda rows: [rows[0], dict(rows[1], applied={"arrived": True})] + rows[2:], "reached the simulator"),
])
def test_scene_file_problems_are_refused(run, edit, match):
    path = a.scene_file(run, 0, 2)
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    path.write_text("".join(json.dumps(r) + "\n" for r in edit(rows)))
    with pytest.raises(ValueError, match=match):
        a.scene_seeds(run, 0, 2)


def test_valid_pairs_need_hit_success_and_control_failure(run):
    write_replay(run, hit_fails={PAIRS[1]}, control_wins={PAIRS[4]})
    ok = a.valid_pairs(run, PAIRS)
    assert [p for p, v in ok.items() if not v] == [PAIRS[1], PAIRS[4]]
    assert a.run_ids(PAIRS, ok, 0, 2) == [10003, 10005]
    assert a.run_ids(PAIRS, ok, 6, 8) == [] and a.read_states(PAIRS, ok) == [(0, 2), (0, 33), (4, 11)]
    assert a.state_ids(PAIRS, 0, 2) == [10001, 10003, 10005, 10009]


def test_replay_with_missing_or_foreign_rows_is_refused(run):
    path = a.replay_file(run, 0, 2)
    path.write_text(path.read_text() + "0,99999,2,0,520\n")
    with pytest.raises(ValueError, match="4 of 4 episodes and 1 others"):
        a.valid_pairs(run, PAIRS)
    path.unlink()
    with pytest.raises(ValueError, match="not run"):
        a.valid_pairs(run, PAIRS)


# ---- settings ---------------------------------------------------------------------------------------------------------

def check_all(root):
    return s16.check_provenance(root, lambda r_, f, r: a.check_settings(r_, f, r, PAIRS))


def test_settings_of_a_right_run_pass(run):
    write_perturbed(run, hit_wins)
    assert check_all(run)["records"] == 1 + 4 + 4 * 3                  # harness, replay and 3 scales on 4 states
    assert a.check_scene_provenance(run, "c" * 40, PAIRS, a.states(PAIRS)) == 4


@pytest.mark.parametrize("key, value, match", [
    ("perturb_scale", 0.5, "perturb_scale"),
    ("perturb_seeds", "300-302", "perturbation seeds"),
    ("noise_ids", "10003", "perturbed ids"),
    ("family", "full", "family"),
    ("task_id", 4, "state"),
])
def test_wrong_perturbed_settings_are_refused(run, key, value, match):
    write_perturbed(run, hit_wins)
    p = a.perturb_dir(run, 0, 2) / "provenance.jsonl"
    lines = p.read_text().splitlines()
    r = json.loads(lines[1])
    r["settings"][key] = value
    p.write_text("\n".join([lines[0], json.dumps(r)] + lines[2:]) + "\n")
    with pytest.raises(ValueError, match=match):
        check_all(run)


def test_wrong_replay_settings_and_strange_folders_are_refused(run):
    p = a.replay_file(run, 0, 2).parent / "provenance.jsonl"
    r = json.loads(p.read_text())
    r["settings"]["noise_ids"] = "10003,10009"                         # hits only, no controls
    p.write_text(json.dumps(r) + "\n")
    with pytest.raises(ValueError, match="replay settings"):
        check_all(run)
    p.write_text("")
    d = Path(run, "task_0", "extra", "state2")
    d.mkdir(parents=True)
    prov(d, {"task_id": 0, "init_state": 2, "family": "repeat", **search_settings([1])})
    with pytest.raises(ValueError, match="unexpected folder"):
        check_all(run)


def test_scene_provenance_problems(run):
    with pytest.raises(ValueError, match="commits"):
        a.check_scene_provenance(run, "d" * 40, PAIRS)
    write_scenes(run, dirty=True)
    with pytest.raises(ValueError, match="dirty"):
        a.check_scene_provenance(run, "c" * 40, PAIRS)


def test_scene_record_with_one_dirty_subrepo_is_refused(run):
    p = Path(run, "task_0", "scene", "provenance_scene.jsonl")
    r = json.loads(p.read_text().splitlines()[0])
    r["git_dirty_noise_reachability"], r["git_dirty_sfbc"] = True, False   # one dirty among clean ones
    p.write_text(json.dumps(r) + "\n")
    with pytest.raises(ValueError, match="dirty"):
        a.check_scene_provenance(run, "c" * 40, PAIRS)


def test_scene_provenance_with_other_pools_is_refused(run):
    p = Path(run, "task_0", "scene", "provenance_scene.jsonl")
    r = json.loads(p.read_text().splitlines()[0])
    r["settings"]["seeds"] = "0-7"
    p.write_text(json.dumps(r) + "\n")
    with pytest.raises(ValueError, match="scene pools"):
        a.check_scene_provenance(run, "c" * 40, PAIRS)


def test_scenes_without_a_record_are_refused(run):
    """Review 2026-12-11: scene files with no provenance record at all were accepted."""
    write_perturbed(run, hit_wins)
    for f in Path(run).rglob("provenance_scene.jsonl"):
        f.unlink()
    with pytest.raises(ValueError, match="no record"):
        a.check_scene_provenance(run, "c" * 40, PAIRS, [(0, 2)])
    with pytest.raises(ValueError, match="no record"):
        a.analyse(run, PAIRS)


# ---- the full run -----------------------------------------------------------------------------------------------------

def test_full_run_counts_test_and_report(run):
    write_perturbed(run, hit_wins)
    r, table = a.analyse(run, PAIRS)
    lv = r["levels"]["0.3"]
    # 5 pairs x 4 scenes, hits win on seeds 300, 302 (2 of 4); controls never
    assert lv["pooled"] == {"hit": [10, 20], "control": [0, 20]}
    assert lv["d"] == [4, 2, 2, 2] and lv["p"] == 1 / 16             # states 0/2 (2 pairs), 0/33, 4/11, 6/8
    assert r["rule"]["read"] and not r["rule"]["t1_passes"]          # 4 states cannot reach 0.05
    assert r["valid_pairs"] == 5 and r["invalid_pairs"] == []
    assert len(table) == 5 * 3 * 2 * 4
    text = a.format_report(r)
    assert "hit 10/20 (50.0%" in text and "control 0/20 (0.0%" in text and "T1 (scale 0.3): p = 0.0625" in text
    assert "episode-level" in text
    lo, hi = a.clopper_pearson(10, 20)
    assert f"scale 0.3: hit 10/20 (50.0%, {100 * lo:.1f}-{100 * hi:.1f}%), control 0/20 (0.0%, 0.0-" in text


def test_control_successes_count_against_the_hit(run):
    write_perturbed(run, lambda arm, p, f, q: int(q % 2 == 0) if arm == "hit" else int(q in (300, 100, 1000)))
    r = a.analyse(run, PAIRS)[0]
    lv = r["levels"]["0.3"]
    assert lv["pooled"] == {"hit": [10, 20], "control": [5, 20]} and lv["d"] == [2, 1, 1, 1]
    lo, hi = a.clopper_pearson(5, 20)
    assert f"control 5/20 (25.0%, {100 * lo:.1f}-{100 * hi:.1f}%), sign-flip p" in a.format_report(r)


def test_t1_passes_with_enough_states(tmp_path, monkeypatch):
    pairs = [(0, s, 10000 + s, 10040 + s) for s in (2, 5, 6, 7, 8)] + [(4, s, 10000 + s, 10040 + s) for s in (2, 11)]
    monkeypatch.setattr(a, "MIN_PAIRS", 3)
    write_harness(tmp_path)
    write_replay(tmp_path, pairs)
    write_scenes(tmp_path, pairs)
    write_perturbed(tmp_path, hit_wins, pairs)
    r, _ = a.analyse(tmp_path, pairs)
    assert r["levels"]["0.3"]["p"] == 1 / 2 ** 7 and r["rule"]["t1_passes"]


def test_too_few_valid_pairs_are_not_read_and_the_boundary_is_read(run, monkeypatch):
    write_perturbed(run, hit_wins)
    monkeypatch.setattr(a, "MIN_PAIRS", 6)
    r, _ = a.analyse(run, PAIRS)
    assert not r["rule"]["read"] and "5 valid pairs" in r["reading"]
    monkeypatch.setattr(a, "MIN_PAIRS", 5)
    assert a.analyse(run, PAIRS)[0]["rule"]["read"]


def test_a_state_with_no_valid_pair_needs_no_scenes(tmp_path, monkeypatch):
    """Review 2026-12-11: the analysis read scenes of every state, but the notebook checks only states with a valid
    pair, so one failed single-hit state ended a finished run in an error."""
    monkeypatch.setattr(a, "MIN_PAIRS", 3)
    write_harness(tmp_path)
    write_replay(tmp_path, hit_fails={PAIRS[4]})
    write_scenes(tmp_path, skip={(6, 8)})
    write_perturbed(tmp_path, hit_wins)
    r, table = a.analyse(tmp_path, PAIRS)
    assert r["valid_pairs"] == 4 and "6/8" not in r["scenes"] and len(r["levels"]["0.3"]["d"]) == 3
    assert not any(row["init_state"] == 8 for row in table)


def test_unfinished_other_scale_is_reported_and_t1_still_read(run):
    """Review 2026-12-11 (second round): T1 needs only scale 0.3, which runs first."""
    write_perturbed(run, hit_wins)
    a.perturb_file(run, 6, 8, 1.0, 10004).unlink()
    r, table = a.analyse(run, PAIRS)
    assert r["levels"]["1"] is None and r["levels"]["0.1"] is not None and r["rule"]["read"]
    assert not any(row["scale"] == "1" for row in table) and len(table) == 5 * 2 * 2 * 4
    assert "scale 1: unfinished (not read)" in a.format_report(r)


def test_unfinished_primary_scale_or_foreign_rows_are_refused(run):
    write_perturbed(run, hit_wins)
    path = a.perturb_file(run, 6, 8, 0.3, 10004)
    path.unlink()
    with pytest.raises(a.Unfinished, match="0 of 4 scenes"):
        a.analyse(run, PAIRS)
    write_perturbed(run, hit_wins)
    other = a.perturb_file(run, 6, 8, 1.0, 10004)
    other.write_text(other.read_text() + "6,999,8,0,520\n")
    with pytest.raises(ValueError, match="1 others") as e:
        a.analyse(run, PAIRS)
    assert not isinstance(e.value, a.Unfinished)


def test_matched_reading_uses_step16_id_pairs_only(run):
    write_perturbed(run, lambda arm, p, f, q: int(arm == "hit" and (p[2] < 50000 or q % 2 == 0)))
    m = a.analyse(run, PAIRS)[0]["rule"]["matched_reading"]
    # 4 step-16-id pairs (all but 56001 on 0/33), each hit wins all 4 scenes at 0.3
    assert m["pooled"] == {"hit": [16, 16], "control": [0, 16]} and m["d"] == [8, 4, 4]
    assert ("reading, not a test: the same statistic on the step-16-id pairs alone (rate-matched controls): "
            "hit 16/16, control 0/16, sign-flip p 0.125 over 3 states") in a.format_report(a.analyse(run, PAIRS)[0])



def test_fewer_valid_scenes_are_used_and_reported(run):
    write_scenes(run, invalid={(6, 8, 1.0): set(range(1000, 1010))})
    write_perturbed(run, hit_wins)
    r, _ = a.analyse(run, PAIRS)
    assert r["levels"]["1"]["pooled"]["hit"][1] == 4 * 4 + 2
    assert "{'6/8': {'1': 2}}" in a.format_report(r)


def test_a_state_with_no_valid_scene_at_a_scale_has_no_file_and_counts_nothing(run):
    """Kaggle v1 (2026-12-12): 0/2 had no valid scene at any scale, so the notebook ran no perturbed episode there and
    the table loop failed on the missing file."""
    write_scenes(run, invalid={(0, 2, 0.3): set(a.SEED_POOL[0.3]), (0, 2, 1.0): set(a.SEED_POOL[1.0])})
    write_perturbed(run, hit_wins)
    assert not a.perturb_file(run, 0, 2, 0.3, PAIRS[0][2]).exists()
    r, table = a.analyse(run, PAIRS)
    assert r["levels"]["0.3"]["pooled"]["hit"][1] == r["levels"]["0.1"]["pooled"]["hit"][1] - 2 * 4
    assert not any(row["init_state"] == 2 and row["scale"] in ("0.3", "1") for row in table)
    assert any(row["init_state"] == 2 and row["scale"] == "0.1" for row in table)
    assert "'0/2': {'0.3': 0, '1': 0}" in a.format_report(r)


def test_harness_must_pass(run):
    write_harness(run, flip=2)
    write_perturbed(run, hit_wins)
    with pytest.raises(ValueError, match="not read"):
        a.analyse(run, PAIRS)


def test_gates_write_what_the_notebook_runs(run, tmp_path, monkeypatch):
    monkeypatch.setattr(a, "design", lambda: PAIRS)
    out = tmp_path / "rep.json"
    assert a.main(["--root", str(run), "--gate", "replay", "--out", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert rep["valid_pairs"] == 5 and rep["states"] == [[0, 2], [0, 33], [4, 11], [6, 8]]
    monkeypatch.setattr(a, "MIN_PAIRS", 6)
    assert a.main(["--root", str(run), "--gate", "replay"]) == 1
    out = tmp_path / "sc.json"
    assert a.main(["--root", str(run), "--gate", "scenes", "--out", str(out)]) == 0
    sc = json.loads(out.read_text())["runs"]
    assert sc["0/2"] == {"noise_ids": "10001,10003,10005,10009",
                         "seeds": {"0.1": "100-103", "0.3": "300-303", "1": "1000-1003"}}
    assert a.main(["--root", str(run), "--gate", "harness"]) == 0


def test_report_mode_writes_report_json_and_table(run, tmp_path, monkeypatch):
    write_perturbed(run, hit_wins)
    monkeypatch.setattr(a, "design", lambda: PAIRS)
    out, table = tmp_path / "rep.txt", tmp_path / "t.csv"
    assert a.main(["--root", str(run), "--out", str(out), "--table", str(table)]) == 0
    r, rows = a.analyse(run, PAIRS)
    assert out.read_text() == a.format_report(r) + "\n"
    assert json.loads(Path(str(out) + ".json").read_text())["valid_pairs"] == 5
    got = list(csv.DictReader(open(table)))
    assert len(got) == len(rows) == 120 and got[0] == {k: str(v) for k, v in rows[0].items()}


def test_replay_gate_boundary_and_invalid_list(run, tmp_path, monkeypatch):
    write_replay(run, hit_fails={PAIRS[1]})
    monkeypatch.setattr(a, "design", lambda: PAIRS)
    monkeypatch.setattr(a, "MIN_PAIRS", 4)
    out = tmp_path / "rep.json"
    assert a.main(["--root", str(run), "--gate", "replay", "--out", str(out)]) == 0       # 4 valid of 4 needed
    rep = json.loads(out.read_text())
    assert rep["passes"] and rep["valid_pairs"] == 4 and rep["invalid_pairs"] == [list(PAIRS[1])]


def test_harness_gate_fails_with_exit_1(run, monkeypatch):
    write_harness(run, flip=2)
    monkeypatch.setattr(a, "design", lambda: PAIRS)
    assert a.main(["--root", str(run), "--gate", "harness"]) == 1
