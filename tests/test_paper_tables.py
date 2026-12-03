"""paper_tables.py: the committed tables are what the script makes from the committed result files, with known values."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "noise_reachability"))
import paper_tables as pt  # noqa: E402


def test_committed_tables_regenerate_exactly():
    for name, text in pt.build(ROOT).items():
        assert (ROOT / "noise_reachability" / "paper_tables" / name).read_text() == text, name


def test_known_values_from_the_result_files():
    t = pt.build(ROOT)
    h = t["4.1_headroom.md"]
    assert "| 0, 4, 6, 7, 8 | 0.471 | 0.523 | 0.840 | 8 |" in h and "| 0, 4, 6, 7 | 0.480 | 0.467 | 0.825 | 7 |" in h
    assert "| 8 | 0.438 | 0.750 | 0.900 | 1 |" in h and "| 7 | 0.562 | 0.418 | 1.000 | 0 |" in h
    assert "tasks 0, 4, 6, 7, 8 0.697 in hindsight, 0.098 held out (p 0.22); tasks 0, 4, 6, 7 0.664 and -0.025 (p 0.55)." in h
    assert "| `repeat` | 20/350 (3.5-8.7%) |" in t["4.2_step5a_families.md"]
    assert "| `sampled` | 0/350 (0.0-1.0%) |" in t["4.2_step5a_families.md"]
    assert "| 2: four states pooled | 1/600 (0.0-0.9%) | 38/600 (4.5-8.6%) | 4.1e-11 | passes |" in t["4.3_step8_tests.md"]
    assert "| 7 | 7/38, 7/47 | 0/50 | 13/100 |" in t["4.4_step9_carry_over.md"]
    assert "Permutation p 0.408." in t["4.4_step9_carry_over.md"]


def test_table_shape():
    assert pt.table(["a", "b"], [[1, 2]]) == "| a | b |\n| --- | --- |\n| 1 | 2 |\n"


def test_tex_table():
    md = pt.table(["Family", "Rate"], [["`repeat`", "20/350 (3.5-8.7%)"]]) + "\nPermutation p 0.408.\n"
    tex = pt.to_tex(md)
    assert tex.splitlines() == ["\\begin{tabular}{ll}", "\\toprule", "Family & Rate \\\\", "\\midrule",
                                "\\texttt{repeat} & 20/350 (3.5-8.7\\%) \\\\", "\\bottomrule", "\\end{tabular}",
                                "\\par\\smallskip{\\footnotesize Permutation p 0.408.}"]


def test_tex_escapes_comparisons_and_sets_the_note_size():
    md = pt.table(["a"], [["p < 0.05"]]) + "\npasses (p < 0.05, n > 3).\n"
    tex = pt.to_tex(md, note_size="scriptsize")
    assert "p $<$ 0.05 \\\\" in tex and "<" not in tex.replace("$<$", "") and ">" not in tex.replace("$>$", "")
    assert tex.splitlines()[-1] == "\\par\\smallskip{\\scriptsize passes (p $<$ 0.05, n $>$ 3).}"
    assert "{\\footnotesize passes" in pt.to_tex(md)


def test_tex_writes_e_notation_as_the_text_does():
    assert pt.tex_cell("4.1e-11") == "$4.1\\times10^{-11}$"
    assert pt.tex_cell("p 1e-23, 2e-20") == "p $1\\times10^{-23}$, $2\\times10^{-20}$"
    assert pt.tex_cell("0.0038, 7.6e-06, 0.017") == "0.0038, $7.6\\times10^{-6}$, 0.017"
    assert pt.tex_cell("3e+05") == "$3\\times10^{5}$"
    assert pt.tex_cell("p 4e-24. Test 2") == "p $4\\times10^{-24}$. Test 2"     # sentence end
    # not numbers: state names, words with an e, identifiers in \texttt
    assert pt.tex_cell("0/2, see 6e") == "0/2, see 6e"
    assert pt.tex_cell("`a1e-3`") == "\\texttt{a1e-3}"


def test_every_table_converts(tmp_path):
    for name, text in pt.build(ROOT).items():
        tex = pt.to_tex(text)
        md_rows = [l for l in text.splitlines() if l.startswith("|") and not l.startswith("| ---")]
        assert tex.count(" \\\\") == len(md_rows)                 # header and every body row, nothing dropped
        assert tex.startswith("\\begin{tabular}") and "\\bottomrule" in tex and "|" not in tex


def test_search_states_table_matches_steps_5a_and_7():
    t = pt.build(ROOT)["4.2b_search_states.md"]
    assert "| 0/8 | 5a | 0/70 | 2/70 | 8/70 | robust |" in t and "| 0/2 | 5a | 0/70 | 0/70 | 1/70 | fragile |" in t
    assert "| 6/8 | 7 | 0/70 | 0/70 | 3/70 | robust |" in t and "| 8/4 | 7 | 4/70 | 7/70 | 10/70 | robust |" in t
    assert t.count("\n| ") == 9                       # header and eight states


def test_harness_and_control_tables():
    t = pt.build(ROOT)
    h, c = t["3_harness.md"], t["3_controls.md"]
    assert "| 0 | 7 | 5 |  | 6 | 6 |" in h and "| 8 | 15 |  | 13 |  |  |" in h and "| 6 | 20 |  | 16 | 16 | 16 |" in h
    assert "| 5a | 0/9 | 8 | 12 | 11 |" in c and "| 7 | 6/0 | 14 | 13 | 5 |" in c and "| 8 | 7/4 | 15 |  | 12 |" in c
    assert c.count("\n| 8 |") == 4 and c.count("\n| 7 |") == 3


def test_step10_table_matches_the_report():
    t = pt.build(ROOT)["4.6_step10_learned.md"]
    assert "| Trained | 0/2, 0/5, 0/6, 0/7, 0/8 | 30 | 80 | 0 | 31, 31, 37 | 1, 2, 3 |" in t
    assert "| Trained | 7/33 | 33 | 32 | 0 | 29, 30, 26 | -- |" in t
    assert "| Easy | 0/0 | 0 | 16 | 0 | 16, 16, 16 | 0, 0, 0 |" in t
    assert "| Held out | 6/14, 6/20 | 0 | 64 | 0 | 0, 0, 0 | -- |" in t
    assert "N0, N1, N2 77, 71, 83 against base 1" in t and "N 99 against A 6" in t
    trained = [l for l in t.splitlines() if l.startswith("| Trained")]
    n = [sum(int(l.split("|")[6].split(",")[i]) for l in trained) for i in range(3)]
    assert n == [77, 71, 83]                       # the trained rows add up to test 1's counts


def test_train_counts_reads_both_name_forms():
    line = {"settings": {"train_episodes": ["full_n25_j5002_init08_seed5002.npz", "seed0_init10.npz", "x_init08_y.npz"]}}
    assert pt.train_counts(line) == {8: 2, 10: 1}


def test_step11_table_matches_the_report():
    t = pt.build(ROOT)["4.5_step11_replication.md"]
    assert "| A: all eight | 23/400 (3.7-8.5%) | 3/400 (0.2-2.2%) | 3.4e-05 | passes |" in t
    assert "| B: tasks 0, 4, 6 | 10/300 (1.6-6.0%) | 2/300 (0.1-2.4%) | 0.018 | passes |" in t
    assert "0/14 4-2" in t and "7/47 6-0" in t and "6/20 0-0" in t


# ---- step 12 (no result yet: a synthetic run through the real analysis gives the report's exact shape) -------------

def _step12_report(tmp_path):
    import json
    sys.path.insert(0, str(ROOT / "tests"))
    from test_analyze_step12 import make_run
    import analyze_step12 as s12

    def success(t, p, seed, s):          # R wins on searched states, N on held-out ones; distinct counts per seed
        i = int(p[1])
        if s in s12.SEARCHED[t]:
            return int(p[0] == "R" and seed % 4 != i or p[0] == "N" and seed % 8 == i)
        if s in s12.HELD_OUT[t]:
            return int(p[0] == "N" and seed % 2 == 0)
        return int(seed % 4 == 0)
    make_run(tmp_path / "run", tmp_path / "s10", success=success)
    return json.loads(json.dumps(s12.analyse(tmp_path / "run", tmp_path / "s10"))), s12


def test_step12_table_counts_match_the_analysis(tmp_path):
    r, s12 = _step12_report(tmp_path)
    t = pt.step12_table(r)
    rows = [l for l in t.splitlines() if l.startswith("| ") and "---" not in l][1:]
    assert len(rows) == 7                                   # 3 searched, 2 held-out and 2 check groups
    assert rows[0] == "| Searched | 0/2, 0/5, 0/6, 0/11 | 20/200 | 64 | 8, 8, 8 | 48, 48, 48 |"
    assert rows[2] == "| Searched | 7/38 | 5/50 | 32 | 4, 4, 4 | 24, 24, 24 |"
    assert rows[3] == "| Held out | 6/20 | -- | 32 | 16, 16, 16 | 0, 0, 0 |"
    assert rows[5] == "| Check | 0/8 | -- | 16 | 4, 4, 4 | 4, 4, 4 |"
    seeds = r["tests"]["test 1"]["per_seed"]
    for i in range(3):                                      # searched rows add up to test 1's counts, per seed
        cells = [r_.split(" | ") for r_ in rows[:3]]
        assert sum(int(c[5].strip(" |").split(", ")[i]) for c in cells) == seeds[str(i)]["first"]
        assert sum(int(c[4].split(", ")[i]) for c in cells) == seeds[str(i)]["second"]
    assert ("Test 1 (searched states, 192 paired episodes per seed): R0, R1, R2 144, 144, 144 against N0, N1, N2 "
            "24, 24, 24") in t and "; passes (p < 0.05 in at least 2 of 3 seeds)." in t
    v = r["reported"]["held out, R against N, seeds pooled"]
    assert f"Held out, seeds pooled: R 0 against N {v['second']} of {v['n']}." in t and v["second"] == 96
    assert "Check, seeds pooled: R 36 against N 36 of 144." in t   # 0/8 4 x 3, 7/33 8 x 3
    # N0-N2 and R0-R2 share their evaluation episodes, so a McNemar over the seeds-pooled pairs treats correlated
    # pairs as independent: the table gives pooled counts only (per-seed counts are in the rows), never a pooled p.
    assert "two-sided p" not in t and "seeds share their evaluation episodes" in t


def test_step12_table_refuses_a_state_with_another_role(tmp_path):
    import pytest
    r, _ = _step12_report(tmp_path)
    next(s for s in r["states"] if (s["task"], s["state"]) == (6, 20))["role"] = "check"
    with pytest.raises(AssertionError):
        pt.step12_table(r)
    for s in r["states"]:
        s["role"] = {(6, 20): "held out", (0, 5): "check"}.get((s["task"], s["state"]), s["role"])
    with pytest.raises(AssertionError):                     # one of a group's four states mislabelled
        pt.step12_table(r)
    r, _ = _step12_report(tmp_path / "b")
    r["states"].pop()
    with pytest.raises(AssertionError, match="states in the report"):
        pt.step12_table(r)


def test_step12_table_is_built_only_when_the_report_exists(tmp_path, monkeypatch):
    import pytest
    missing = tmp_path / "none.json"
    monkeypatch.setattr(pt, "OPTIONAL_INPUTS", {"step12": str(missing)})
    assert "4.7_step12_second_round.md" not in pt.build(ROOT) and "step12" not in pt.read_inputs(ROOT)
    import json
    r, _ = _step12_report(tmp_path)
    missing.write_text(json.dumps(r))
    # A step-12 report but no E12 episode files must be refused. E12's run is committed since 2026-11-15, so its
    # patterns are pointed at a path that does not exist instead of relying on the repo having no files there.
    no_files = tuple((e, q, ("week6/no_such_step12_run/*.csv",)) if e == "E12" else (e, q, p) for e, q, p in pt.OVERVIEW)
    monkeypatch.setattr(pt, "OVERVIEW", no_files)
    with pytest.raises(AssertionError, match="E12"):
        pt.build(ROOT)
    monkeypatch.setattr(pt, "OVERVIEW", tuple(x for x in pt.OVERVIEW if x[0] != "E12"))
    t = pt.build(ROOT)
    assert t["4.7_step12_second_round.md"] == pt.step12_table(r) and pt.read_inputs(ROOT)["step12"] == str(missing)
    tex = pt.to_tex(t["4.7_step12_second_round.md"])
    assert tex.count(" \\\\") == 8 and "|" not in tex


# ---- Table I (overview) ---------------------------------------------------------------------------------------

def test_overview_counts_every_experiment_from_its_files():
    t = pt.build(ROOT)["1_overview.md"]
    want = {"E1": ("700", "8 of 50 states at 0"), "E2": ("900", "negative"), "E3": ("4,120", "not a test; not read"),
            "E4": ("1,430", "negative"), "E5a": ("1,249", "all 5 reached"), "E5b": ("5,280", "did not learn"),
            "E6": ("1,280", "yes, 1 of 48"), "E7": ("1,095", "failed; labels too coarse"),
            "E8": ("3,172", "both tests pass"), "E9": ("662", "not shown"), "E10": ("2,940", "both tests pass"),
            "E11": ("520", "both tests pass"), "E12": ("2,236", "test 1 passes"),   # 12 harness + 400 search + 1,824 eval
            "E13": ("2,944", "no 10-point change shown"),        # 8 sessions x 12 harness + 2,848 evaluation
            "E14": ("1,256", "neither test passes"),    # 8 harness + 864 check + 384 searched
            "E15": ("1,618", "both tests pass"),        # 14 harness + 800 test A + 800 test B + 4 replays
            "E16": ("6,012", "both tests pass"),        # 12 harness + 6,000 map (4 tasks x 30 states x 50 ids)
            "E17": ("124", "beats the null, not the ticket"),  # 120 states x id 10000 + 4 duplicates (id 10001)
            "E18": ("2,928", "correlation, not diversity"),            # 2 sessions x 16 harness + 2,896 (8 states x 362)
            "E19": ("1,616", "not noise-specific")}     # 1 session x 16 harness + 1,600 (8 states x 2 scales x 100)
    rows = {c[0]: (c[2], c[3]) for c in ([x.strip() for x in l.strip("|").split("|")] for l in t.splitlines()[2:])}
    assert rows == want


def test_overview_leaves_out_merged_copies_pilots_and_summaries():
    files = {e: {str(f.relative_to(ROOT)) for f in pt.episode_files(ROOT, pats)} for e, _, pats in pt.OVERVIEW}
    s = "week6/noise_reachability_step"
    assert f"{s}4_kaggle/run/eval/per_episode_A0.csv" not in files["E4"]               # merged copy of A0's parts
    assert f"{s}4_kaggle/run/eval/A0/part0/per_episode_lora.csv" in files["E4"]
    assert not any("pilot" in f for f in files["E5a"] | files["E5b"])
    assert not any("wrong_setting" in f or "_timing" in f or "consolidated" in f for f in files["E1"])
    assert f"{s}10_kaggle/run/task_0/collect_data/collection.csv" not in files["E10"]
    assert f"{s}8_kaggle/run/task_0/harness/seed0/per_episode_base.csv" in files["E8"]
    assert len(files["E13"]) == 8 * 3 + 36 and f"{s}13_colab/run/harness/session8/task_7/per_episode_lora.csv" in files["E13"]
    assert len(files["E14"]) == 2 + 54 + 24 and len(files["E15"]) == 2 + 8 + 2
    assert f"{s}15_kaggle/run/task_6/replay/per_episode_repeat_state20.csv" in files["E15"]
    assert len(files["E16"]) == 1 + 4 * 5 * 30                                          # harness + every map part file
    assert not any("table_parts" in f for f in files["E16"])                           # session summaries, not episodes
    assert len(files["E17"]) == 4 * 30                                                 # one file per state, 4 hold 2 rows
    assert len(files["E18"]) == 2 * 8 + 296                                            # harness per session + one per job
    assert not any("step18_table" in f for f in files["E18"])                          # the summary table, not episodes
    assert len(files["E19"]) == 8 + 160                                                # harness folders + one per job
    assert not any("step19_table" in f for f in files["E19"])


def _all_data():
    return {k: (json.loads((ROOT / v).read_text()) if v.endswith(".json") else
                json.loads((ROOT / v).read_text().splitlines()[0])) for k, v in pt.read_inputs(ROOT).items()}


def test_e18_paper_words_relabel_only_the_persistence_reading():
    data = _all_data()
    assert pt.outcomes(data)["E18"] == "correlation, not diversity"
    data["step18"]["rule"]["reading"] = "lower diversity: sigma 0.5 keeps half"
    assert pt.outcomes(data)["E18"] == "lower diversity"                   # another reading passes through unchanged
    data["step18"]["rule"]["read"] = False
    assert pt.outcomes(data)["E18"] == "not read"


def test_step18_outcome_is_the_reading_word():
    read = {"rule": {"read": True, "reading": "persistence: lower-temperature sampling succeeds less, but ..."}}
    assert pt.step18_outcome(read) == "persistence"
    assert pt.step18_outcome({"rule": {"read": False, "reading": "not read: constant noise succeeded 3 times"}}) == "not read"


def test_count_rows_and_readings(tmp_path):
    f = tmp_path / "a.csv"
    f.write_text("h\n1\n2\n\n")
    assert pt.count_rows([f, f]) == 4
    yes, no = {"passes": True}, {"passes": False}
    assert pt.passes(yes, yes) == "both tests pass" and pt.passes(yes, no) == "one of two tests passes"
    assert pt.passes(no, yes) == "one of two tests passes" and pt.passes(no, no) == "neither test passes"


def test_overview_outcomes_follow_the_reports():
    import copy
    data = {k: json.loads((ROOT / v).read_text()) for k, v in pt.INPUTS.items() if v.endswith(".json")}
    d = copy.deepcopy(data)
    d["step6"]["labels_hold"] = False
    d["step10"]["tests"]["test 2"]["passes"] = False
    first = next(s for s in d["step5a"]["states"] if int(s) != pt.CONTROL_5A)
    d["step5a"]["states"][first]["hits"] = 0
    d["step12"] = {"tests": {"test 1": {"passes": False}}}
    o = pt.outcomes(d)
    assert o["E6"] == "no, 1 of 48" and o["E10"] == "one of two tests passes" and o["E5a"] == "4 of 5 reached"
    assert o["E12"] == "test 1 does not pass" and pt.outcomes(data)["E12"] == "running"
    d["step12"]["tests"]["test 1"]["passes"] = True
    assert pt.outcomes(d)["E12"] == "test 1 passes"
    d["step13"]["tests"]["R against base"].update(changes=True, direction="hurts")
    d["step14"]["tests"]["test B"]["passes"] = True
    d["step15"]["test A"]["20"]["passes"] = False
    o = pt.outcomes(d)
    assert o["E13"] == "N no change; R hurts" and o["E14"] == "one of two tests passes"
    assert o["E15"] == "A on 1 of 2 states, B passes"
    d["step15"]["test A"]["14"]["passes"] = False
    d["step15"]["test B"]["passes"] = False
    assert pt.outcomes(d)["E15"] == "neither test passes"
    d["step16"]["T2"]["passes"] = False
    assert pt.outcomes(d)["E16"] == "one of two tests passes"
    d["step16"]["T1"]["passes"] = False
    assert pt.outcomes(d)["E16"] == "neither test passes"


def test_step17_outcome_needs_the_whole_rule():
    assert pt.step17_outcome({"passes": True, "p": 0.001}) == "test passes"
    assert pt.step17_outcome({"passes": False, "p": 0.001}) == "beats the null, not the ticket"
    assert pt.step17_outcome({"passes": False, "p": 0.05}) == "beats the null, not the ticket"
    assert pt.step17_outcome({"passes": False, "p": 0.051}) == "test does not pass"


def test_step13_outcome_needs_a_change_in_either_family():
    no, helps = {"changes": False, "direction": None}, {"changes": True, "direction": "helps"}
    assert pt.step13_outcome({"N against base": no, "R against base": no}) == "no 10-point change shown"
    assert pt.step13_outcome({"N against base": helps, "R against base": helps}) == "N helps; R helps"
    assert pt.step13_outcome({"N against base": helps, "R against base": no}) == "N helps; R no change"


def test_overview_tex_keeps_the_papers_column_layout():
    tex = pt.to_tex(pt.build(ROOT)["1_overview.md"], pt.COLSPECS["1_overview.md"])
    assert tex.startswith("\\begin{tabular}{@{}l>{\\raggedright\\arraybackslash}p{122pt}r>{\\raggedright\\arraybackslash}"
                          "p{76.5pt}@{}}\n\\toprule\nExp. & Question & Episodes & Outcome")
    assert "E4 & LoRA on the policy's own successes & 1,430 & negative \\\\" in tex


def test_overview_inputs_hash_paths_and_contents(tmp_path, monkeypatch):
    monkeypatch.setattr(pt, "OVERVIEW", (("E1", "q", ("d/*.csv",)),))
    (tmp_path / "d").mkdir()
    (tmp_path / "d/a.csv").write_text("h\n1\n")
    (tmp_path / "d/b.csv").write_text("h\n2\n")
    first = pt.overview_inputs(tmp_path)["E1"]
    import hashlib
    h = hashlib.sha256()
    for name in ("a.csv", "b.csv"):
        h.update(f"d/{name}".encode() + b"\0" + hashlib.sha256((tmp_path / "d" / name).read_bytes()).digest())
    assert first == {"files": 2, "sha256": h.hexdigest()}
    (tmp_path / "d/b.csv").write_text("h\n3\n")
    assert pt.overview_inputs(tmp_path)["E1"]["sha256"] != first["sha256"]
    monkeypatch.undo()
    assert pt.overview_inputs(ROOT)["E8"]["files"] == 108


def test_step10_test2_per_seed_adds_up_to_the_pooled_test():
    seeds = pt.step10_test2_per_seed(ROOT)
    assert [(v["n"], v["first"], v["second"]) for v in seeds] == [(80, 31, 1), (80, 31, 2), (80, 37, 3)]
    assert [(v["first_only"], v["second_only"]) for v in seeds] == [(30, 0), (30, 1), (36, 2)]
    assert all(v["p"] < 1e-7 for v in seeds)
    t = pt.build(ROOT)["4.6_step10_learned.md"]
    assert "Per seed (80 each; the seeds share these episodes): N 31, 31, 37 against A 1, 2, 3, p 9e-10, 1e-08, 3e-09." in t


def test_step10_table_refuses_per_seed_counts_that_do_not_add_up():
    r = json.loads((ROOT / pt.INPUTS["step10"]).read_text())
    train = {t: {} for t in (0, 6, 7)}
    bad = [{"n": 80, "first": 1, "second": 0, "p": 0.5}] * 3
    import pytest
    with pytest.raises(AssertionError):
        pt.step10_table(r, train, bad)


def test_step18_table_matches_the_report():
    t = pt.build(ROOT)["4.8_step18_persistence.md"]
    assert "| constant (`repeat`) | 100 per state | 50/800 (4.7-8.2%) |" in t
    assert "| drifting, correlation 0.9 | 100 per state | 42/800 (3.8-7.0%) |" in t
    assert "| fresh, half temperature | 100 per state | 1/800 (0.0-0.7%) |" in t
    assert "| drifting, correlation 0.5 | 20 per state | 9/160 (2.6-10.4%) |" in t
    assert "| redrawn, correlation 0 | 20 per state | 1/160 (0.0-3.4%) |" in t
    assert "| fresh (sampling) | 20 per state | 1/160 (0.0-3.4%) |" in t
    assert "| drifting, correlation 0.9 | 20 per state | 7/160 (1.8-8.8%) |" in t
    assert ("Half temperature against constant: p 1e-14. Correlation 0.9 / constant, rate ratio 0.54-1.29. "
            "Arm offset / constant, rate ratio 0.74-1.65.") in t


def test_step18_table_places_step19_offsets_after_the_100_id_rows():
    t = pt.build(ROOT)["4.8_step18_persistence.md"]
    rows = [l for l in t.splitlines() if l.startswith("| ") and "---" not in l][1:]
    assert rows[3] == "| fresh + constant arm offset | 100 per state | 55/800 (5.2-8.9%) |"
    assert rows[4] == "| fresh + offset, twice the size | 100 per state | 35/800 (3.1-6.0%) |"
    assert rows[5].endswith("| 20 per state | 9/160 (2.6-10.4%) |") and len(rows) == 10
    # without step 19 the table is step 18's alone, as tables_v4 printed it
    r18 = json.loads((ROOT / pt.INPUTS["step18"]).read_text())
    alone = pt.step18_table(r18)
    assert "offset" not in alone and alone.rstrip().endswith("rate ratio 0.54-1.29.")


def test_step18_table_refuses_an_unread_or_mismatched_step19():
    import pytest
    r18 = json.loads((ROOT / pt.INPUTS["step18"]).read_text())
    r19 = json.loads((ROOT / pt.INPUTS["step19"]).read_text())
    bad = json.loads(json.dumps(r19)); bad["rule"]["read"] = False
    with pytest.raises(AssertionError):
        pt.step18_table(r18, bad)
    bad = json.loads(json.dumps(r19)); bad["reference"] = [44, 700]              # a dropped state shrinks the reference
    with pytest.raises(AssertionError):
        pt.step18_table(r18, bad)
    bad = json.loads(json.dumps(r19)); bad["kept"] = bad["kept"][:7]
    with pytest.raises(AssertionError):
        pt.step18_table(r18, bad)


def test_step18_table_refuses_an_unread_run():
    r = json.loads((ROOT / pt.INPUTS["step18"]).read_text())
    r["rule"]["read"] = False
    import pytest
    with pytest.raises(AssertionError):
        pt.step18_table(r)


def _step10_inputs():
    r = json.loads((ROOT / pt.INPUTS["step10"]).read_text())
    return r, {t: {} for t in (0, 6, 7)}


def test_step10_table_refuses_a_state_listed_under_the_wrong_role():
    import pytest
    r, train = _step10_inputs()
    next(s for s in r["states"] if (s["task"], s["state"]) == (0, 5))["role"] = "easy"   # one of a trained group
    with pytest.raises(AssertionError):
        pt.step10_table(r, train)


def test_step10_table_shows_arm_a_only_when_every_state_of_the_row_has_it():
    r, train = _step10_inputs()
    for k in ("A0", "A1", "A2"):
        next(s for s in r["states"] if (s["task"], s["state"]) == (0, 5)).pop(k)
    row = next(l for l in pt.step10_table(r, train).splitlines() if "0/2, 0/5, 0/6" in l)
    assert row.endswith("| -- |")


def test_step18_table_refuses_subset_rows_on_other_ids():
    import pytest
    r = json.loads((ROOT / pt.INPUTS["step18"]).read_text())
    r["reported"]["scaled_sigma1"]["repeat_same_ids"] = [10, 160]
    with pytest.raises(AssertionError):
        pt.step18_table(r)
    r = json.loads((ROOT / pt.INPUTS["step18"]).read_text())
    r["reported"]["rho_trend"]["ar_repeat_rho0.5"] = [9, 180]
    with pytest.raises(AssertionError):
        pt.step18_table(r)
