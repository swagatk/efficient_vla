"""noise_reachability/analyze_stage2_s2.py: screen order and ids, selection, ticket order, harness, rule, a full fake run."""
import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "noise_reachability"))
import analyze_stage2_s2 as a  # noqa: E402
import analyze_step16 as s16  # noqa: E402
import stratified_tests as st  # noqa: E402
import action_offset  # noqa: E402

POLICY = "/root/.cache/x/snapshots/a24f1f380461b665158d52acd140152c79e8b36d"


# ---- a fake run folder ----------------------------------------------------------------------------------------------

def record(settings, offset=False):
    r = {"git_commit": "c" * 40, "git_dirty": False, "git_dirty_noise_reachability": False, "gpus": ["Tesla T4"],
         "packages": {"lerobot": "x"}, "settings": {"policy_path": POLICY, "n_action_steps": 10, "max_steps": 520,
                                                    **settings}}
    if offset:
        r["action_offset_std"] = [float(x) for x in action_offset.ACTION_STD]
    return r


def write_run(folder: Path, file_label, task, state, outcomes: dict, settings, offset=False):
    """outcomes: {noise id: success}; writes the csv and one provenance record."""
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"per_episode_{file_label}_state{state}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "seed", "init_state", "success", "steps"])
        for k, y in outcomes.items():
            w.writerow([task, a.EPISODE_SEED_BASE + k, state, y, 200 if y else 520])
    base = {"task_id": task, "init_state": state, "family": file_label.split("_")[0]}
    with open(folder / "provenance.jsonl", "a") as f:
        f.write(json.dumps(record({**base, **settings}, offset)) + "\n")


def search_settings(ids, **kw):
    return {"noise_ids": a.ids_spec(ids), "jitter_seeds": None, "record_dir": None, "lora_dir": None,
            "feature_dir": None, "rho": None, "sigma": None, "action_offset_scale": None, "offset_rho": None, **kw}


def write_harness(root, session=0, flip=0):
    old = s16.committed_harness()
    out = {seed - a.EPISODE_SEED_BASE: v for (seed, _), v in old.items()}
    d = Path(root, "harness", f"session{session}")
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"per_episode_repeat_state{s16.HARNESS_STATE}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "seed", "init_state", "success", "steps"])
        for i, (k, (y, n)) in enumerate(sorted(out.items())):
            w.writerow([s16.HARNESS_TASK, a.EPISODE_SEED_BASE + k, s16.HARNESS_STATE, y, n + (1 if i < flip else 0)])
    with open(d / "provenance.jsonl", "w") as f:
        f.write(json.dumps(record({"task_id": s16.HARNESS_TASK, "init_state": s16.HARNESS_STATE, "family": "repeat",
                                   **search_settings(s16.HARNESS_IDS)})) + "\n")


def write_scene(root, task, state, same):
    d = Path(root, f"task_{task}", "scene")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"scene_state{state}.json").write_text(json.dumps({"task_id": task, "init_state": state, "same": same}))
    with open(d / "provenance.jsonl", "a") as f:
        f.write(json.dumps(record({"task_id": task, "init_state": state})) + "\n")


def write_screen(root, hits_first: dict, hits_second: dict):
    """hits_*: {(t, s): successes among the part's ids} (default 0 in part 2 only for states that reach it)."""
    for t, s in a.screen_order():
        ids = a.screen_ids(t, s, 1)
        h = hits_first.get((t, s), 1)
        write_run(a.screen_dir(root, t, s, 1), "sampled", t, s, {k: int(i < h) for i, k in enumerate(ids)},
                  search_settings(ids))
    for t, s in a.second_states(root):
        ids = a.screen_ids(t, s, 2)
        h = hits_second.get((t, s), 0)
        write_run(a.screen_dir(root, t, s, 2), "sampled", t, s, {k: int(i < h) for i, k in enumerate(ids)},
                  search_settings(ids))


def write_arms(root, chosen, successes: dict, ticket):
    """successes: {arm: per-state count of successes among the arm's first ids}."""
    for e, (t, s) in enumerate(chosen):
        for arm in a.ARMS:
            ids = a.arm_ids(arm, t, e, ticket)
            win = set(ids[:successes[arm][e]])
            for b, bl in enumerate(a.blocks(ids)):
                kw = {"action_offset_scale": 1.0} if arm == a.OFFSET else {}
                write_run(a.arm_dir(root, t, s, arm, b), a.FILE_LABEL[arm], t, s, {k: int(k in win) for k in bl},
                          search_settings(bl, **kw), offset=arm == a.OFFSET)


ZERO_FIRST = [(0, 30), (4, 30), (6, 30), (7, 30), (0, 31), (4, 31), (6, 31)]   # the first 7 in screen order


@pytest.fixture
def run(tmp_path):
    root = tmp_path / "run"
    write_harness(root)
    write_screen(root, {k: 0 for k in ZERO_FIRST}, {(7, 30): 1})       # 7/30 is hit in part 2: not eligible
    write_scene(root, 0, 30, True)
    write_scene(root, 4, 30, False)                                     # passed over
    for t, s in [(6, 30), (0, 31), (4, 31), (6, 31)]:
        write_scene(root, t, s, True)
    return root


# ---- screen and selection -------------------------------------------------------------------------------------------

def test_screen_order_covers_the_held_out_states_in_rounds():
    o = a.screen_order()
    assert len(o) == 77 and len(set(o)) == 77
    assert (7, 33) not in o and (7, 38) not in o and (7, 47) not in o
    assert o[:5] == [(0, 30), (4, 30), (6, 30), (7, 30), (0, 31)]
    assert all(30 <= s <= 49 for _, s in o)


def test_ids_are_fresh_and_disjoint():
    screen = [k for t, s in a.screen_order() for p in (1, 2) for k in a.screen_ids(t, s, p)]
    arms = [k for e in range(a.MAX_SELECTED) for k in a.arm_ids(a.REPEAT, 0, e)]
    assert len(set(screen)) == len(screen) == 77 * 32
    assert len(set(arms)) == len(arms) == a.MAX_SELECTED * a.B
    assert not set(screen) & set(arms)
    assert min(screen) > 35449 and max(screen) < min(arms)              # step 20 used up to 35449
    assert a.arm_ids(a.SAMPLED, 4, 3) == a.arm_ids(a.OFFSET, 6, 3) == a.arm_ids(a.REPEAT, 0, 3)


def test_screen_ids_parts():
    assert a.screen_ids(0, 30, 1) == list(range(50000, 50008))
    assert a.screen_ids(0, 30, 2) == list(range(50008, 50032))
    assert a.screen_ids(4, 30, 1)[0] == 50040


def test_selection_passes_over_a_failed_scene_and_skips_hit_states(run):
    assert a.second_states(run) == ZERO_FIRST
    assert a.eligible(run) == [(0, 30), (4, 30), (6, 30), (0, 31), (4, 31), (6, 31)]
    chosen, pending = a.selection(run)
    assert chosen == [(0, 30), (6, 30), (0, 31), (4, 31), (6, 31)] and pending is None


def test_selection_reports_the_next_missing_scene(tmp_path):
    root = tmp_path / "r"
    write_screen(root, {k: 0 for k in ZERO_FIRST}, {})
    write_scene(root, 0, 30, True)
    assert a.selection(root) == ([(0, 30)], (4, 30))


def test_second_states_are_capped_in_screen_order(tmp_path):
    root = tmp_path / "r"
    write_screen(root, {k: 0 for k in a.screen_order()}, {})
    assert a.second_states(root) == a.screen_order()[:a.MAX_SECOND]


def test_unfinished_or_foreign_screen_is_refused(run):
    with pytest.raises(ValueError, match="finish the run"):
        a.second_states(run.parent / "empty")
    path = a.screen_dir(run, 0, 30, 2) / "per_episode_sampled_state30.csv"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(ValueError, match="23 of 24"):
        a.eligible(run)


# ---- the ticket -----------------------------------------------------------------------------------------------------

def test_ticket_order_matches_step16s_best_tickets():
    t = a.ticket_order()
    assert {k: v[0] for k, v in t.items()} == {0: 10009, 4: 10004, 6: 10036, 7: 10017}   # step 16's README
    assert all(sorted(v) == list(range(10000, 10050)) for v in t.values())


def test_ticket_order_breaks_ties_by_id_and_refuses_an_incomplete_table(tmp_path):
    rows = ["task_id,init_state,noise_id,success,steps"]
    for t in a.TASKS:
        for s in range(30):
            for k in range(10000, 10050):
                rows.append(f"{t},{s},{k},{int(k in (10003, 10002) and s < 5 or k == 10040 and s < 9)},300")
    p = tmp_path / "table.csv"
    p.write_text("\n".join(rows) + "\n")
    assert a.ticket_order(p)[0][:4] == [10040, 10002, 10003, 10000]
    p.write_text("\n".join(rows[:-1]) + "\n")
    with pytest.raises(ValueError, match="episodes per id"):
        a.ticket_order(p)


def test_blocks_keep_the_search_order_between_blocks():
    ids = [9, 3, 7, 1, 5] + list(range(20, 40))
    bl = a.blocks(ids)
    assert bl[0] == sorted(ids[:10]) and bl[1] == sorted(ids[10:20]) and len(bl) == 3


# ---- the rule -------------------------------------------------------------------------------------------------------

def per(counts):
    return {f"0/{30 + i}": {arm: (c[j], a.B) for j, arm in enumerate(a.ARMS)} for i, c in enumerate(counts)}


def test_rule_gate_on_states_and_repeat():
    assert not a.rule(per([(0, 3, 3, 3)] * 3))["read"]
    # review 2026-12-10: few `repeat` successes no longer withhold T1 (they are evidence against H-a); they only
    # withhold the interval readings
    r = a.rule(per([(0, 1, 3, 3)] * 4))
    assert r["read"] and not r["t1_passes"] and r["intervals_read"] is False and "ratio_to_repeat" not in r
    assert "has 4 successes" in r["ticket_reading"] and "has 4 successes" in r["offset_reading"]


def test_rule_t1_is_the_exact_stratified_test():
    counts = [(0, 3, 4, 2), (1, 2, 2, 3), (0, 0, 1, 0), (0, 4, 3, 2)]
    r = a.rule(per(counts))
    want = st.exact_stratified_greater([(c[1], a.B, c[0], a.B) for c in counts])
    assert r["read"] and r["t1_p"] == pytest.approx(want) and r["t1_passes"] == (want < a.ALPHA)
    assert r["pooled"]["repeat"] == [9, 160] and r["pooled"]["sampled"] == [1, 160]


def test_rule_refuses_unequal_counts():
    p = per([(0, 3, 3, 3)] * 4)
    p["0/30"]["ticket"] = (3, a.B - 1)
    with pytest.raises(ValueError, match="unequal"):
        a.rule(p)


@pytest.mark.parametrize("lo, hi, want", [
    (0.6, 1.8, "at least twice `repeat` is excluded; x keeps at least half"),
    (0.3, 2.5, "x: not resolved"),
    (1.2, 3.0, "keeps at least half of `repeat`'s rate; x above `repeat`"),
    (0.1, 0.9, "excluded; x below `repeat`"),
])
def test_interval_reading(lo, hi, want):
    assert want in a.interval_reading(lo, hi, "x")


# ---- harness, provenance and a full run -----------------------------------------------------------------------------

def test_harness_needs_every_session_to_reproduce(run):
    assert a.harness(run)["passes"]
    write_harness(run, session=1, flip=2)
    h = a.harness(run)
    assert h["same"] == {"session0": 12, "session1": 10} and not h["passes"]


def test_full_fake_run(run):
    ticket = a.ticket_order()
    chosen, _ = a.selection(run)
    write_arms(run, chosen, {"sampled": [0, 0, 1, 0, 0], "repeat": [3, 0, 2, 4, 1],
                             "ticket": [2, 1, 2, 3, 0], "offset": [3, 1, 0, 2, 2]}, ticket)
    r, eps = a.analyse(run, ticket=ticket)
    assert r["selected"] == [list(k) for k in chosen]
    assert r["per_state"]["0/30"] == {"sampled": [0, 40], "repeat": [3, 40], "ticket": [2, 40], "offset": [3, 40]}
    assert r["rule"]["pooled"]["repeat"] == [10, 200] and r["rule"]["pooled"]["sampled"] == [1, 200]
    assert r["reported"]["coverage"] == {"sampled": 1, "repeat": 4, "ticket": 4, "offset": 4}
    assert r["first_success"]["0/30"] == {"sampled": None, "repeat": 1, "ticket": 1, "offset": 1}
    assert len(eps) == 5 * 4 * a.B
    assert "READING" in a.format_report(r)


def test_full_run_refuses_a_missing_block(run):
    chosen, _ = a.selection(run)
    write_arms(run, chosen, {arm: [1] * 5 for arm in a.ARMS}, a.ticket_order())
    f = a.arm_file(run, *chosen[2], a.TICKET, 3)
    f.unlink()
    with pytest.raises(ValueError, match="not every block"):
        a.analyse(run)


def test_provenance_refuses_wrong_flags_and_unknown_folders(run):
    chosen, _ = a.selection(run)
    write_arms(run, chosen, {arm: [1] * 5 for arm in a.ARMS}, a.ticket_order())
    t, s = chosen[0]
    p = a.arm_dir(run, t, s, a.OFFSET, 0) / "provenance.jsonl"
    r = json.loads(p.read_text())
    r["settings"]["action_offset_scale"] = 2.0
    p.write_text(json.dumps(r) + "\n")
    with pytest.raises(ValueError, match="offset flags"):
        a.analyse(run)
    p.write_text(json.dumps({**r, "settings": {**r["settings"], "action_offset_scale": 1.0}}) + "\n")
    stray = Path(run, "task_0", "other")
    stray.mkdir()
    (stray / "provenance.jsonl").write_text(json.dumps(record({"task_id": 0, "init_state": 30})) + "\n")
    with pytest.raises(ValueError, match="unexpected folder"):
        a.analyse(run)


# ---- boundaries and values the mutation check asked for -------------------------------------------------------------

def test_arm_id_values_and_default_ticket():
    assert a.arm_ids(a.REPEAT, 0, 2) == list(range(56200, 56240))
    assert a.arm_ids(a.TICKET, 6, 0) == a.ticket_order()[6][:a.B]
    fake = {t: list(range(t * 100, t * 100 + 50)) for t in a.TASKS}
    assert a.arm_ids(a.TICKET, 4, 0, fake) == list(range(400, 440))


def test_harness_passes_at_exactly_the_minimum(run):
    write_harness(run, session=1, flip=12 - s16.HARNESS_MIN_SAME)
    h = a.harness(run)
    assert h["same"]["session1"] == s16.HARNESS_MIN_SAME and h["passes"]


@pytest.mark.parametrize("lo, hi, absent", [
    (0.4, 2.0, "excluded"), (0.5, 3.0, "keeps"), (1.0, 3.0, "above"), (0.2, 1.0, "below"), (0.6, 1.8, "below"),
])
def test_interval_reading_boundaries_are_strict(lo, hi, absent):
    assert absent not in a.interval_reading(lo, hi, "x")


def test_rule_reads_at_exactly_min_repeat_and_reports_ratios():
    r = a.rule(per([(0, 2, 1, 3), (0, 1, 1, 0), (0, 1, 0, 1), (0, 1, 2, 1)]))
    assert r["read"] and r["intervals_read"] and r["pooled"]["repeat"] == [a.MIN_REPEAT, 160]
    assert "descriptive" in r["ticket_reading"]
    assert r["ratio_to_repeat"]["ticket"] == list(a.s18.ratio_interval(4, 5))
    assert r["ratio_to_repeat"]["offset"] == list(a.s18.ratio_interval(5, 5))
    assert r["ratio_to_repeat"]["sampled"] == list(a.s18.ratio_interval(0, 5))


def test_full_run_reports_yield_per_1000(run):
    chosen, _ = a.selection(run)
    write_arms(run, chosen, {"sampled": [0, 0, 1, 0, 0], "repeat": [3, 0, 2, 4, 1],
                             "ticket": [2, 1, 2, 3, 0], "offset": [3, 1, 0, 2, 2]}, a.ticket_order())
    r, _ = a.analyse(run)
    assert r["reported"]["per_1000"] == {"sampled": 5.0, "repeat": 50.0, "ticket": 40.0, "offset": 40.0}


def test_error_messages_count_foreign_rows(run):
    path = a.screen_dir(run, 0, 30, 1) / "per_episode_sampled_state30.csv"
    path.write_text(path.read_text() + "0,999999,30,0,520\n")
    with pytest.raises(ValueError, match="8 of 8 episodes and 1 others"):
        a.second_states(run)


def test_arm_block_with_a_foreign_row_is_refused(run):
    chosen, _ = a.selection(run)
    write_arms(run, chosen, {arm: [1] * 5 for arm in a.ARMS}, a.ticket_order())
    f = a.arm_file(run, *chosen[0], a.REPEAT, 0)
    f.write_text(f.read_text() + f"{chosen[0][0]},999999,{chosen[0][1]},0,520\n")
    with pytest.raises(ValueError, match="10 of 10 episodes and 1 others"):
        a.analyse(run)


def test_select_gate_writes_the_blocks_the_notebook_runs(run, tmp_path):
    out = tmp_path / "sel.json"
    assert a.main(["--root", str(run), "--gate", "select", "--out", str(out)]) == 0
    sel = json.loads(out.read_text())
    assert sel["selected"] == [[0, 30], [6, 30], [0, 31], [4, 31], [6, 31]] and sel["pending_scene"] is None
    e2 = sel["blocks"]["0/31"]
    assert e2["repeat"] == e2["sampled"] == e2["offset"] == ["56200-56209", "56210-56219", "56220-56229", "56230-56239"]
    assert e2["ticket"] == [a.ids_spec(b) for b in a.blocks(a.ticket_order()[0][:a.B])]


def test_select_gate_checks_provenance(run, tmp_path):
    p = a.screen_dir(run, 0, 30, 1) / "provenance.jsonl"
    r = json.loads(p.read_text())
    r["git_dirty"] = True
    p.write_text(json.dumps(r) + "\n")
    with pytest.raises(ValueError, match="dirty"):
        a.main(["--root", str(run), "--gate", "select", "--out", str(tmp_path / "s.json")])


def test_report_prints_rate_intervals_and_mh(run):
    chosen, _ = a.selection(run)
    write_arms(run, chosen, {"sampled": [0, 0, 1, 0, 0], "repeat": [3, 0, 2, 4, 1],
                             "ticket": [2, 1, 2, 3, 0], "offset": [3, 1, 0, 2, 2]}, a.ticket_order())
    text = a.format_report(a.analyse(run)[0])
    assert "exact 95% intervals of the rates" in text and "Mantel-Haenszel odds ratio" in text
