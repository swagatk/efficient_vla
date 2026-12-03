"""The paper's result tables, generated from committed result files (results-to-paper rule: no number typed by hand).

Writes one Markdown table per results section into --out_dir, plus tables.json with every input file's sha256, the
command and the git commit. Standard library only.

    python -S noise_reachability/paper_tables.py --out_dir noise_reachability/paper_tables
"""
import argparse
import functools
import glob
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_step5a import CONTROL_STATE as CONTROL_5A, HARNESS_REFERENCE as REFERENCE_5A  # noqa: E402
from analyze_step7 import CONTROL as CONTROL_7, clopper_pearson  # noqa: E402
from analyze_step8 import CONTROL as CONTROL_8  # noqa: E402
import analyze_step10 as s10  # noqa: E402
import analyze_step12 as s12  # noqa: E402
import analyze_step18 as s18  # noqa: E402

W6 = "week6"
INPUTS = {
    "step1": f"{W6}/noise_reachability_step1_kaggle/step1_reachability.txt.json",
    "heldout_all": f"{W6}/noise_reachability_step1_kaggle/heldout_headroom.txt.json",
    "heldout": f"{W6}/noise_reachability_step1_kaggle/heldout_headroom_no_task8.txt.json",
    "step5a": f"{W6}/noise_reachability_step5a_colab/run/step5a_report.txt.json",
    "step7": f"{W6}/noise_reachability_step7_kaggle/run/step7_report.txt.json",
    "step8": f"{W6}/noise_reachability_step8_kaggle/run/step8_report.txt.json",
    "step9": f"{W6}/noise_reachability_step9_kaggle/run/step9_report.txt.json",
    "step10": f"{W6}/noise_reachability_step10_kaggle/run/step10_report.txt.json",
    "step11": f"{W6}/noise_reachability_step11_kaggle/run/step11_report.txt.json",
    "step10_train_0": f"{W6}/noise_reachability_step10_kaggle/run/runs/N0_0/provenance.jsonl",
    "step10_train_6": f"{W6}/noise_reachability_step10_kaggle/run/runs/N6_0/provenance.jsonl",
    "step10_train_7": f"{W6}/noise_reachability_step10_kaggle/run/runs/N7_0/provenance.jsonl",
    "step6": f"{W6}/noise_reachability_step6_kaggle/run/step6_report.txt.json",
    "step13": f"{W6}/noise_reachability_step13_colab/run/step13_report.txt.json",
    "step14": f"{W6}/noise_reachability_step14_kaggle/run/step14_report.txt.json",
    "step15": f"{W6}/noise_reachability_step15_kaggle/run/step15_report.txt.json",
    "step16": f"{W6}/noise_reachability_step16_kaggle/run/step16_g1_report.txt.json",
    "step17": f"{W6}/noise_reachability_step17_kaggle/u1/step17_u1.txt.json",
    "step18": f"{W6}/noise_reachability_step18_kaggle/run/step18_report.txt.json",
    "step19": f"{W6}/noise_reachability_step19_kaggle/run/step19_report.txt.json",
}
# Results not yet produced: a table is made only when its file exists, and tables.json records which were used.
OPTIONAL_INPUTS = {
    "step12": f"{W6}/noise_reachability_step12_kaggle/run/step12_report.txt.json",
}
# Step 10's table rows: label, role every state must have in the report, and (task, state) pairs.
STEP10_ROWS = (
    ("Trained", "trained", ((0, 2), (0, 5), (0, 6), (0, 7), (0, 8))),
    ("Trained", "trained", ((0, 11),)),
    ("Trained", "trained", ((6, 8), (6, 12))),
    ("Trained", "trained", ((7, 33),)),
    ("Held out", "held out", ((0, 14), (0, 27))),
    ("Held out", "held out", ((6, 14), (6, 20))),
    ("Held out", "held out", ((7, 38), (7, 47))),
    ("Easy", "easy", ((0, 0),)),
    ("Easy", "easy", ((0, 1), (0, 3), (0, 4), (0, 9))),
    ("Easy", "easy", ((6, 0), (7, 4))),
)
FAMILIES = ("sampled", "full", "repeat")

# Table I. Episodes: every simulator episode an experiment ran (training, harness, confirmation and evaluation), counted
# as data rows of these committed per-episode files (part files only where a merged copy exists too); pilots and the
# step-1 run at the wrong setting are left out. Step 0 (the n_action_steps check) has no row.
S = W6 + "/noise_reachability_step"
OVERVIEW = (
    ("E1", "Per-state success over 16 seeds", (f"{S}1_kaggle/nas10_step1/per_episode.csv",
                                               f"{S}1_kaggle/nas10_step1_repeat/per_episode.csv")),
    ("E2", "Training-free chunk selection", (f"{S}2_colab/*/task_*/per_episode_*.csv",)),
    ("E3", "Learned noise policy (SAC) and critic", (f"{S}3_colab/run/task_*/train_log.csv", f"{S}3_colab/run/task_*/eval/per_episode_*.csv",
                                     f"{S}3b_kaggle/run/seed_*/task_*/train_log.csv")),
    ("E4", "LoRA on the policy's own successes", (f"{S}4_kaggle/run/data/part*/collection.csv",
                                                 f"{S}4_kaggle/run/eval/*/part*/per_episode_*.csv",
                                                 f"{S}4_kaggle/run/harness_check/part*/per_episode_base.csv")),
    ("E5a", "Fixed noise on task 0's systematic states", (f"{S}5a_colab/run/per_episode_*_state*.csv",
                                                          f"{S}5a_colab/run/confirm_*.csv",
                                                          f"{S}5a_colab/run/harness/seed*/per_episode_base.csv")),
    ("E5b", "Learned per-episode noise", (f"{S}5b_colab/run/eval/*/part*/per_episode_*.csv",
                                         f"{S}5b_colab/run/train/seed*/train_log.csv")),
    ("E6", "Do the labels hold on fresh seeds?", (f"{S}6_kaggle/run/eval/*/task_*/part*/per_episode_*.csv",)),
    ("E7", "Fixed noise beyond task 0", (f"{S}7_kaggle/run/task_*/per_episode_*.csv", f"{S}7_kaggle/run/task_*/confirm_*.csv",
                                         f"{S}7_kaggle/run/task_*/harness/seed*/per_episode_base.csv")),
    ("E8", "Fixed noise on resistant states", (f"{S}8_kaggle/run/task_*/harness/seed*/*.csv",
                                               f"{S}8_kaggle/run/task_*/screen/*.csv", f"{S}8_kaggle/run/task_*/control/*.csv",
                                               f"{S}8_kaggle/run/task_*/test/*.csv")),
    ("E9", "Do found noises transfer between states?", (f"{S}9_kaggle/run/task_*/harness/seed*/*.csv",
                                                        f"{S}9_kaggle/run/task_*/test/*/*.csv")),
    ("E10", "Distil noise successes into weights", (f"{S}10_kaggle/run/task_*/collect/part*/collection.csv",
                                                    f"{S}10_kaggle/run/task_*/eval/*/part*/*.csv",
                                                    f"{S}10_kaggle/run/task_*/harness/seed*/*.csv",
                                                    f"{S}10_kaggle/run/task_*/replay/*.csv")),
    ("E11", "Replicate E8 on eight new states", (f"{S}11_kaggle/run/task_*/harness/seed*/*.csv",
                                                 f"{S}11_kaggle/run/task_*/test/*/*.csv")),
    ("E12", "Second round of search and training", (f"{S}12_kaggle/run/task_*/harness/*.csv",
                                                    f"{S}12_kaggle/run/task_*/search/*.csv",
                                                    f"{S}12_kaggle/run/task_*/eval/*/part*/*.csv")),
    ("E13", "Do the adapters change success on unseen states?", (f"{S}13_colab/run/harness/session*/task_*/*.csv",
                                                                f"{S}13_colab/run/eval/*/task_*/part*/*.csv")),
    ("E14", "Is round 2's loss on 0/8 real?", (f"{S}14_kaggle/run/harness/*/*.csv",
                                               f"{S}14_kaggle/run/eval_check/*/part*/*.csv",
                                               f"{S}14_kaggle/run/eval_searched/*/part*/*.csv")),
    ("E15", "Zero-hit states: unreachable, or solutions lost?", (f"{S}15_kaggle/run/harness/*/*.csv",
                                                                 f"{S}15_kaggle/run/task_*/search/*/*.csv",
                                                                 f"{S}15_kaggle/run/task_*/replay/*.csv")),
    ("E16", "Is a good noise shared, or set by the scene?", (f"{S}16_kaggle/run/harness/*/*.csv",
                                                             f"{S}16_kaggle/run/task_*/map/part*/*.csv")),
    ("E17", "Do the policy's features beat the per-task noise?", (f"{S}17_kaggle/run/task_*/features/*.csv",)),
    ("E18", "Constant noise, or only less diverse noise?", (f"{S}18_kaggle/run/harness/*/*/*.csv",
                                                           f"{S}18_kaggle/run/task_*/*/*/*.csv")),
    ("E19", "Does a constant action offset do as well?", (f"{S}19_kaggle/run/harness/*/*/*.csv",
                                                         f"{S}19_kaggle/run/task_*/*/*/*.csv")),
)
# Readings that are words in the experiment's README, not numbers; the others are read from the reports below.
READINGS = {"E2": "negative", "E3": "not a test; not read", "E4": "negative", "E5b": "did not learn",
            "E7": "failed; labels too coarse", "E9": "not shown"}


def pct(lo_hi):
    return f"{100 * lo_hi[0]:.1f}-{100 * lo_hi[1]:.1f}%"


@functools.lru_cache(maxsize=None)
def exact_interval(k: int, n: int) -> tuple[float, float]:
    """clopper_pearson, cached: its stdlib binomial sums take about 0.2 s at n = 800, and build() is called often."""
    return tuple(clopper_pearson(k, n))


def rate(k, n, interval=None):
    return f"{k}/{n} ({pct(interval or exact_interval(k, n))})"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


# A number in Python's e-notation (4.1e-11, 7.6e-06), as the Markdown tables print p-values.
E_NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)e([-+]?)0*(\d+)(?!\w|\.\d)")


def tex_number(m: re.Match) -> str:
    """4.1e-11 -> $4.1\\times10^{-11}$, the form the paper's text uses."""
    sign = "-" if m.group(2) == "-" else ""
    return f"${m.group(1)}\\times10^{{{sign}{m.group(3)}}}$"


def tex_cell(c) -> str:
    s = str(c)
    parts = s.split("`")
    s = "".join(f"\\texttt{{{p}}}" if i % 2 else E_NUMBER.sub(tex_number, p) for i, p in enumerate(parts))
    # Text-mode < and > print as inverted punctuation in the paper's OT1 font encoding, so they go into math mode.
    return s.replace("%", "\\%").replace("<", "$<$").replace(">", "$>$")


# Column layout of the paper's tabular, where not all "l". Table I spans the 252pt column of IEEEtran conference at
# \scriptsize with \tabcolsep 2.5pt: Exp. 13pt + Episodes 25.3pt + 15pt of gaps leave 198.7pt; Outcome 76.5pt holds the
# longest outcome (76.0pt) on one line, Question 122pt. Ragged-right p columns need \usepackage{array}.
COLSPECS = {"1_overview.md": "@{}l>{\\raggedright\\arraybackslash}p{122pt}r>{\\raggedright\\arraybackslash}p{76.5pt}@{}"}


def to_tex(md: str, colspec: str | None = None, note_size: str = "footnotesize") -> str:
    """A Markdown table (and any trailing note line, set in ``note_size``) from ``table`` as a booktabs tabular."""
    lines = md.strip("\n").split("\n")
    rows = [l for l in lines if l.startswith("|")]
    note = [l for l in lines if l and not l.startswith("|")]
    cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows if not r.startswith("| ---") and "--- |" not in r]
    header, body = cells[0], cells[1:]
    out = ["\\begin{tabular}{" + (colspec or "l" * len(header)) + "}", "\\toprule",
           " & ".join(tex_cell(c) for c in header) + " \\\\", "\\midrule"]
    out += [" & ".join(tex_cell(c) for c in r) + " \\\\" for r in body]
    out += ["\\bottomrule", "\\end{tabular}"]
    out += [f"\\par\\smallskip{{\\{note_size} {tex_cell(n)}}}" for n in note]
    return "\n".join(out) + "\n"


def headroom_table(step1, held_all, held):
    """Per task and pooled: pass@1, the seed chosen on the task's other states, pass@n, states at 0 of n."""
    n = step1["n_seeds"]
    rows = [[t, f"{v['pass@1']:.3f}", f"{held_all['per_task'][t]['held_out_choice']:.3f}", f"{v[f'pass@{n}']:.3f}",
             len(v["systematic"])] for t, v in step1["per_task"].items()]
    rows.append(["0, 4, 6, 7, 8", f"{step1['pass_at_k'][0]:.3f}", f"{held_all['held_out_choice']:.3f}",
                 f"{step1['pass_at_k'][-1]:.3f}", len(step1["systematic_states"])])
    rows.append(["0, 4, 6, 7", f"{held['pass@1']:.3f}", f"{held['held_out_choice']:.3f}", f"{held[f'pass@{n}']:.3f}",
                 sum(len(step1["per_task"][t]["systematic"]) for t in held["per_task"])])
    note = (f"Headroom (pass@{n} - pass@1) / (1 - pass@1): tasks 0, 4, 6, 7, 8 {step1['headroom']:.3f} in hindsight, "
            f"{held_all['held_out_headroom']:.3f} held out (p {held_all['null_p']:.2f}); tasks 0, 4, 6, 7 "
            f"{held['hindsight_headroom']:.3f} and {held['held_out_headroom']:.3f} (p {held['null_p']:.2f}).")
    return table(["Task", "pass@1", "Held out", f"pass@{n}", f"At 0 of {n}"], rows) + "\n" + note + "\n"


def step5a_table(r):
    per = {f: sum(s["per_family"][f] for s in r["states"].values()) for f in FAMILIES}
    n = sum(s["episodes"] for s in r["states"].values()) // len(FAMILIES)
    rows = [[f"`{f}`", rate(per[f], n)] for f in FAMILIES]
    return table(["Family", f"Successes of {n}, states {', '.join(r['states'])}"], rows)


def search_states_table(r5a, r7):
    """Per labelled state of the deep searches (steps 5a and 7): successes of each family's ids, and the jitter class."""
    rows = []
    for step, r, task_of in (("5a", r5a, lambda k, s: 0), ("7", r7, lambda k, s: int(k))):
        for k, s in r["states"].items():
            state = s.get("state", k)
            n = s["episodes"] // len(FAMILIES)
            rows.append([f"{task_of(k, s)}/{state}", step] + [f"{s['per_family'][f]}/{n}" for f in FAMILIES] + [s["class"]])
    return table(["State", "Exp.", "`sampled`", "`full`", "`repeat`", "Jitter"], rows)


def harness_table(r5a, r7, r8, r9):
    """The base's successes of 30 (states 0-9 x seeds 0-2) at the start of each run, against step 0's reference."""
    runs = {"5a": {"0": {"base": r5a["harness"]["base"], "reference": REFERENCE_5A}}, "7": r7["harness"],
            "8": r8["harness"], "9": r9["harness"]}
    tasks = sorted({t for h in runs.values() for t in h}, key=int)
    rows = []
    for t in tasks:
        ref = {h[t]["reference"] for h in runs.values() if t in h}
        assert len(ref) == 1, t
        rows.append([t, ref.pop()] + [runs[s][t]["base"] if t in runs[s] else "" for s in runs])
    return table(["Task", "E0"] + [f"E{s}" for s in runs], rows)


def control_table(r5a, r7, r8):
    """Easy control states, successes of 35 noise ids per family, as each run's gate read them."""
    rows = [["5a", f"0/{CONTROL_5A}"] + [r5a["control"][f] for f in FAMILIES]]
    for step, r, states in (("7", r7, CONTROL_7), ("8", r8, CONTROL_8)):
        for t, s in states.items():
            c = r["control"][str(t)]
            rows.append([step, f"{t}/{s}"] + [c.get(f, "") for f in FAMILIES])
    return table(["Exp.", "State", "`sampled`", "`full`", "`repeat`"], rows)


def step8_table(r):
    t1 = next(s for s in r["states"] if (s["task"], s["state"]) == (6, 8))
    p = r["pooled"]
    rows = [["1: 6/8", rate(t1["sampled"], t1["episodes"], t1["sampled_interval"]),
             rate(t1["repeat"], t1["episodes"], t1["repeat_interval"]), f"{r['tests']['test 1']['p']:.2g}",
             "passes" if r["tests"]["test 1"]["passes"] else "does not pass"],
            ["2: four states pooled", rate(p["sampled"], p["episodes"], p["sampled_interval"]),
             rate(p["repeat"], p["episodes"], p["repeat_interval"]), f"{r['tests']['test 2']['p']:.2g}",
             "passes" if r["tests"]["test 2"]["passes"] else "does not pass"]]
    return table(["Test", "`sampled`", "`repeat`", "p", "Holm"], rows)


def step9_table(r):
    rows = []
    for t, v in r["tasks"].items():
        rows.append([t, ", ".join(f"{t}/{s}" for s in v["states"]), f"{v['library']}/{v['library_episodes']}",
                     f"{v['random']}/{v['random_episodes']}"])
    q = r["pooled"]
    rows.append(["All", "", rate(q["library"], q["library_episodes"], q["library_interval"]),
                 rate(q["random"], q["random_episodes"], q["random_interval"])])
    return table(["Task", "Held-out states", "Earlier hits", "Fresh ids"], rows) + f"\nPermutation p {r['p']:.3g}.\n"


def step11_table(r):
    """Tests A and B of step 11: step 9's repeat arm against step 11's sampled arm, with exact intervals and Holm."""
    rows = []
    for name, label in (("test A", "A: all eight"), ("test B", "B: tasks 0, 4, 6")):
        v = r[name]
        rows.append([label, rate(v["repeat"], v["episodes"], v["repeat_interval"]),
                     rate(v["sampled"], v["episodes"], v["sampled_interval"]), f"{v['p']:.2g}",
                     "passes" if v["passes"] else "does not pass"])
    per = ", ".join(f"{s['task']}/{s['state']} {s['repeat']}-{s['sampled']}" for s in r["states"])
    return table(["Test", "`repeat` (step 9)", "`sampled`", "p", "Holm"], rows) + f"\nPer state, repeat-sampled of 50: {per}.\n"


def train_counts(provenance_line: dict) -> dict[int, int]:
    """{init state: training episodes} of one training run, from the recording names its provenance lists."""
    out = {}
    for name in provenance_line["settings"]["train_episodes"]:
        i = int(re.search(r"_init(\d+)[_.]", name).group(1))
        out[i] = out.get(i, 0) + 1
    return out


def step10_test2_per_seed(root=ROOT) -> list[dict]:
    return [dict(v) for v in _step10_test2_per_seed(Path(root).resolve())]


@functools.lru_cache(maxsize=4)
def _step10_test2_per_seed(root: Path) -> tuple[dict, ...]:
    """Test 2 of step 10 per training seed, from the committed evaluation files: N_i against A_i on task 0's systematic
    states (80 paired episodes each). The pre-registered test pools the three seeds (240 pairs), but the seeds share their
    evaluation episodes, so the pairs are not independent across seeds; this per-seed form is reported beside it as a
    check (analyze_step10's own pairing, one seed at a time)."""
    run = Path(root) / W6 / "noise_reachability_step10_kaggle" / "run"
    ev = {p: s10.load_eval(run, 0, p) for p in s10.policies(0)}
    keys = s10.keys_of(0, s10.SYSTEMATIC_0)
    return tuple(s10.paired(ev[f"N{i}"], ev[f"A{i}"], keys) for i in s10.TRAIN_SEEDS)


def step10_table(r, train, test2_seeds=None):
    """Per group of states: N's training episodes, then successes of base, N0-N2 and A0-A2 (A on task 0's states 0-9
    only); n per policy. ``train`` is {task: {state: episodes}} (the same for N's three seeds). ``test2_seeds``
    (step10_test2_per_seed) adds test 2 per seed to the note."""
    states = {(s["task"], s["state"]): s for s in r["states"]}
    rows = []
    for label, role, keys in STEP10_ROWS:
        assert all(states[k]["role"] == role for k in keys), (label, keys)
        n = sum(states[k]["episodes"] for k in keys)
        tot = lambda p: sum(states[k][p][0] for k in keys)
        has_a = all("A0" in states[k] for k in keys)
        rows.append([label, ", ".join(f"{t}/{s}" for t, s in keys), sum(train[t].get(s, 0) for t, s in keys), n,
                     tot("base"), ", ".join(str(tot(f"N{i}")) for i in range(3)),
                     ", ".join(str(tot(f"A{i}")) for i in range(3)) if has_a else "--"])
    t1, t2 = r["tests"]["test 1"], r["tests"]["test 2"]
    note = ("Test 1 (trained states, " + f"{t1['per_seed']['0']['n']} paired episodes): N0, N1, N2 "
            + ", ".join(str(v["first"]) for v in t1["per_seed"].values()) + f" against base {t1['per_seed']['0']['second']}, "
            + "p " + ", ".join(f"{v['p']:.1g}" for v in t1["per_seed"].values())
            + f". Test 2 (0/2, 0/5-0/8, seeds pooled, {t2['n']}): N {t2['first']} against A {t2['second']}, p {t2['p']:.1g}.")
    if test2_seeds is not None:
        assert sum(v["first"] for v in test2_seeds) == t2["first"] and sum(v["second"] for v in test2_seeds) == t2["second"]
        note += (f" Per seed ({test2_seeds[0]['n']} each; the seeds share these episodes): N "
                 + ", ".join(str(v["first"]) for v in test2_seeds) + " against A "
                 + ", ".join(str(v["second"]) for v in test2_seeds) + ", p "
                 + ", ".join(f"{v['p']:.1g}" for v in test2_seeds) + ".")
    header = ["Role", "States", "N train", "n", "Base", "N0, N1, N2", "A0, A1, A2"]
    return table(header, rows) + "\n" + note + "\n"


# Step 18's conditions as the paper names them: (report key, label). The first three ran on all 100 ids of each of the 8
# states (800 episodes), the last four on 20 of those ids per state (160; the report's "rho_trend", same ids for each).
STEP18_ALL = (("repeat", "constant (`repeat`)"), ("ar_repeat_rho0.9", "drifting, correlation 0.9"),
              ("scaled_sigma0.5", "fresh, half temperature"))
STEP18_SUBSET = (("repeat", "constant (`repeat`)"), ("ar_repeat_rho0.9", "drifting, correlation 0.9"),
                 ("ar_repeat_rho0.5", "drifting, correlation 0.5"), ("ar_repeat_rho0", "redrawn, correlation 0"),
                 ("scaled_sigma1", "fresh (sampling)"))


# Step 19's conditions (the base with sampled noise plus one constant action offset per id, at 1 and 2 x the matched
# size), on fresh ids, 100 per state of the same 8 states; compared in its rule with step 18's `repeat` row.
STEP19_ROWS = (("sampled_offset1", "fresh + constant arm offset"), ("sampled_offset2", "fresh + offset, twice the size"))


def step18_table(r, r19=None):
    """Step 18 (persistence or lower diversity): successes of each noise process on the 8 resistant states, pooled, with
    exact intervals; the tested comparisons (sigma 0.5 against constant, rho 0.9's rate-ratio interval) in the note.
    With step 19's report, its two action-offset conditions follow the 100-id rows, and their tests join the note."""
    assert r["rule"].get("read"), "step 18 not read"
    trend = r["reported"]["rho_trend"]
    sub = {k: (trend[k] if k in trend else r["pooled"][k]) for k, _ in STEP18_SUBSET}
    # the subset rows must share their ids: the same episode count, and sampling's "same ids" repeat count is the trend's
    n_sub = {v[1] for v in sub.values()}
    assert len(n_sub) == 1, sub
    assert r["reported"]["scaled_sigma1"]["repeat_same_ids"] == trend["repeat"], "sampling not on the trend's ids"
    rows = [[label, "100 per state", rate(*r["pooled"][k])] for k, label in STEP18_ALL]
    note19 = ""
    if r19 is not None:
        assert r19["rule"].get("read"), "step 19 not read"
        # step 19's reference is step 18's repeat on the states its harness kept: all 8, or the row would mislead
        assert list(r19["reference"]) == list(r["pooled"]["repeat"]), (r19["reference"], r["pooled"]["repeat"])
        assert len(r19["kept"]) == len(s18.STATES), r19["kept"]
        rows += [[label, "100 per state", rate(*r19["pooled"][k])] for k, label in STEP19_ROWS]
        c19 = r19["rule"]["conditions"]
        lo1, hi1 = c19["sampled_offset1"]["ratio_interval"]
        note19 = f" Arm offset / constant, rate ratio {lo1:.2f}-{hi1:.2f}."       # twice the size: in the text
    rows += [[label, "20 per state", rate(*sub[k])] for k, label in STEP18_SUBSET]
    c = r["rule"]["conditions"]
    lo, hi = c["ar_repeat_rho0.9"]["ratio_interval"]
    note = (f"Half temperature against constant: p {r['rule']['p']['scaled_sigma0.5']:.1g}. "
            f"Correlation 0.9 / constant, rate ratio {lo:.2f}-{hi:.2f}." + note19)
    return table(["Noise at each inference", "Ids", "Successes"], rows) + "\n" + note + "\n"


def episode_files(root, patterns) -> list[Path]:
    files = sorted({Path(f) for pat in patterns for f in glob.glob(str(Path(root) / pat))})
    assert len(files) == len({f.resolve() for f in files}), patterns
    return files


def count_rows(files) -> int:
    n = 0
    for f in files:
        lines = [l for l in Path(f).read_text().splitlines() if l.strip()]
        n += len(lines) - 1
    return n


def passes(*tests) -> str:
    return "both tests pass" if all(t["passes"] for t in tests) else (
        "one of two tests passes" if any(t["passes"] for t in tests) else "neither test passes")


def outcomes(data) -> dict[str, str]:
    """The Outcome column: a reading from each experiment's report where it has one, else READINGS."""
    s1, s5a, s6 = data["step1"], data["step5a"], data["step6"]
    systematic = [s for s, v in s5a["states"].items() if int(s) != CONTROL_5A]
    reached = sum(s5a["states"][s]["hits"] > 0 for s in systematic)
    out = dict(READINGS)
    out["E1"] = f"{len(s1['systematic_states'])} of {s1['n_states']} states at 0"
    out["E5a"] = f"all {len(systematic)} reached" if reached == len(systematic) else f"{reached} of {len(systematic)} reached"
    out["E6"] = f"{'yes' if s6['labels_hold'] else 'no'}, {s6['label_hits']} of {s6['label_episodes']}"
    out["E8"] = passes(data["step8"]["tests"]["test 1"], data["step8"]["tests"]["test 2"])
    out["E10"] = passes(data["step10"]["tests"]["test 1"], data["step10"]["tests"]["test 2"])
    out["E11"] = passes(data["step11"]["test A"], data["step11"]["test B"])
    if "step12" in data:
        out["E12"] = "test 1 passes" if data["step12"]["tests"]["test 1"]["passes"] else "test 1 does not pass"
    else:
        out["E12"] = "running"
    out["E13"] = step13_outcome(data["step13"]["tests"])
    out["E14"] = passes(data["step14"]["tests"]["test A"], data["step14"]["tests"]["test B"])
    out["E15"] = step15_outcome(data["step15"])
    out["E16"] = passes(data["step16"]["T1"], data["step16"]["T2"])
    out["E17"] = step17_outcome(data["step17"])
    out["E18"] = E18_PAPER_WORDS.get(step18_outcome(data["step18"]), step18_outcome(data["step18"]))
    out["E19"] = step18_outcome(data["step19"])         # same form: the reading word before its explanation
    return out


def step17_outcome(u1) -> str:
    """E17: rule U1 passes only if p <= 0.05, U1 > 0 and D > 0; a p below the level alone beats the shuffled-feature
    null, not the per-task ticket (noise_reachability/README.md, step 17, "Reading")."""
    if u1["passes"]:
        return "test passes"
    return "beats the null, not the ticket" if u1["p"] <= 0.05 else "test does not pass"


# Table I's words for E18's pre-registered reading. "persistence" was the README's word; the paper says the noise must
# "stay correlated", since rho 0.5 (correlation below 0.1 after four inferences) matched constant noise. Only the
# label changes; any other reading (or "not read") passes through unchanged.
E18_PAPER_WORDS = {"persistence": "correlation, not diversity"}


def step18_outcome(report) -> str:
    """E18: the reading fixed in advance (analyze_step18.overall_reading) is a word before its explanation, e.g.
    "persistence: ..."; an unread run (failed harness or gate) is "not read"."""
    if not report["rule"].get("read"):
        return "not read"
    return report["rule"]["reading"].split(":")[0]


def step13_outcome(tests) -> str:
    """E13: N (round 1) and R (round 2) against the base; unless one changes success (2 of 3 seeds), the rule's reading:
    no change of 10 points or more shown (smaller ones are not ruled out, so not 'no change')."""
    n, r = tests["N against base"], tests["R against base"]
    if not n["changes"] and not r["changes"]:
        return "no 10-point change shown"
    return "; ".join(f"{x} {v['direction'] if v['changes'] else 'no change'}" for x, v in (("N", n), ("R", r)))


def step15_outcome(r) -> str:
    """E15: test A is read per state (6/14, 6/20), test B once; 'both tests pass' only if A passes on every state."""
    a = [v["passes"] for v in r["test A"].values()]
    if all(a) or not any(a):
        return passes({"passes": all(a)}, r["test B"])
    return f"A on {sum(a)} of {len(a)} states, B {'passes' if r['test B']['passes'] else 'does not pass'}"


def overview_table(data, root=ROOT):
    """Table I: per experiment, its question, the episodes it ran (from the files in OVERVIEW) and its outcome."""
    out = outcomes(data)
    rows = []
    for exp, question, patterns in OVERVIEW:
        files = episode_files(root, patterns)
        if exp == "E12" and "step12" not in data:
            n = "--"
        else:
            assert files, (exp, patterns)
            n = f"{count_rows(files):,}"
        rows.append([exp, question, n, out[exp]])
    return table(["Exp.", "Question", "Episodes", "Outcome"], rows)


def overview_inputs(root=ROOT) -> dict[str, dict]:
    """Per experiment: how many episode files Table I counted and one sha256 over their paths and contents."""
    out = {}
    for exp, _, patterns in OVERVIEW:
        files = episode_files(root, patterns)
        h = hashlib.sha256()
        for f in files:
            h.update(str(Path(f).relative_to(root)).encode() + b"\0" + hashlib.sha256(Path(f).read_bytes()).digest())
        out[exp] = {"files": len(files), "sha256": h.hexdigest()}
    return out


def step12_rows():
    """Step 12's table rows from the analysis's own state lists: (role in the report, label, task, states)."""
    rows = []
    for role, label, sets in (("searched", "Searched", s12.SEARCHED), ("held out", "Held out", s12.HELD_OUT),
                              ("check", "Check", s12.CHECK)):
        rows += [(role, label, t, states) for t, states in sets.items() if states]
    return rows


def step12_table(r):
    """Per task and role: the explorer's search successes (round 2's new training episodes), then successes of round 1's
    N0-N2 and round 2's R0-R2 on fresh episodes; n per policy. Note: test 1 per seed and the seeds-pooled comparisons."""
    states = {(s["task"], s["state"]): s for s in r["states"]}
    assert len(states) == len(r["states"]) == sum(len(st) for *_, st in step12_rows()), "states in the report"
    rows = []
    for role, label, t, keys in step12_rows():
        assert all(states[(t, s)]["role"] == role for s in keys), (role, t, keys)
        tot = lambda p: sum(states[(t, s)][p][0] for s in keys)
        hits = (f'{sum(r["search"][f"{t}/{s}"]["hits"] for s in keys)}/'
                f'{sum(r["search"][f"{t}/{s}"]["episodes"] for s in keys)}' if role == "searched" else "--")
        rows.append([label, ", ".join(f"{t}/{s}" for s in keys), hits, sum(states[(t, s)]["episodes"] for s in keys),
                     ", ".join(str(tot(f"N{i}")) for i in s12.TRAIN_SEEDS),
                     ", ".join(str(tot(f"R{i}")) for i in s12.TRAIN_SEEDS)])
    t1 = r["tests"]["test 1"]
    seeds = t1["per_seed"]
    n = {v["n"] for v in seeds.values()}
    assert len(n) == 1, "test 1: one pair count per seed"
    note = (f"Test 1 (searched states, {n.pop()} paired episodes per seed): R0, R1, R2 "
            + ", ".join(str(v["first"]) for v in seeds.values()) + " against N0, N1, N2 "
            + ", ".join(str(v["second"]) for v in seeds.values()) + ", one-sided McNemar p "
            + ", ".join(f"{v['p']:.2g}" for v in seeds.values())
            + f"; {'passes' if t1['passes'] else 'does not pass'} (p < 0.05 in at least {s12.MIN_SEEDS} of "
            + f"{len(s12.TRAIN_SEEDS)} seeds).")
    # N0-N2 and R0-R2 are evaluated on the same episodes, so the report's McNemar over the seeds-pooled pairs treats
    # correlated pairs as independent and overstates the evidence: pooled counts only, per-seed counts in the rows.
    for key, label in (("held out, R against N, seeds pooled", "Held out"),
                       ("check states, R against N, seeds pooled", "Check")):
        v = r["reported"][key]
        note += f" {label}, seeds pooled: R {v['first']} against N {v['second']} of {v['n']}."
    note += " No pooled p-value: the seeds share their evaluation episodes."
    header = ["Role", "States", "Search", "n", "N0, N1, N2", "R0, R1, R2"]
    return table(header, rows) + "\n" + note + "\n"


def read_inputs(root=ROOT) -> dict:
    """{name: path} of every input used: INPUTS, and each OPTIONAL_INPUTS file that exists."""
    return dict(INPUTS, **{k: v for k, v in OPTIONAL_INPUTS.items() if (Path(root) / v).exists()})


def build(root=ROOT):
    used = read_inputs(root)
    data = {k: (json.loads((root / v).read_text()) if v.endswith(".json") else
                json.loads((root / v).read_text().splitlines()[0])) for k, v in used.items()}
    tables = {
        "4.1_headroom.md": headroom_table(data["step1"], data["heldout_all"], data["heldout"]),
        "4.2_step5a_families.md": step5a_table(data["step5a"]),
        "4.2b_search_states.md": search_states_table(data["step5a"], data["step7"]),
        "4.3_step8_tests.md": step8_table(data["step8"]),
        "3_harness.md": harness_table(data["step5a"], data["step7"], data["step8"], data["step9"]),
        "3_controls.md": control_table(data["step5a"], data["step7"], data["step8"]),
        "4.4_step9_carry_over.md": step9_table(data["step9"]),
        "4.5_step11_replication.md": step11_table(data["step11"]),
        "4.6_step10_learned.md": step10_table(data["step10"], {t: train_counts(data[f"step10_train_{t}"]) for t in (0, 6, 7)},
                                              step10_test2_per_seed(root)),
        "4.8_step18_persistence.md": step18_table(data["step18"], data["step19"]),
    }
    if "step12" in data:
        tables["4.7_step12_second_round.md"] = step12_table(data["step12"])
    tables["1_overview.md"] = overview_table(data, root)
    return tables


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tex_dir", help="also write each table as a booktabs tabular (<name>.tex) here")
    ap.add_argument("--note_size", default="footnotesize", choices=["footnotesize", "scriptsize"],
                    help="LaTeX size of the note line under a --tex_dir table")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables = build()
    for name, text in tables.items():
        (out / name).write_text(text)
        print(f"== {name}\n{text}")
        if a.tex_dir:
            Path(a.tex_dir).mkdir(parents=True, exist_ok=True)
            (Path(a.tex_dir) / name.replace(".md", ".tex")).write_text(to_tex(text, COLSPECS.get(name), a.note_size))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    used = read_inputs(ROOT)
    episode_dirs = sorted({str(Path(pat).parent).split("/run")[0] for _, _, pats in OVERVIEW for pat in pats})
    # the generator itself and the analysis modules it imports count too, so a record cannot look clean while the
    # code that wrote the tables is uncommitted
    code = ["noise_reachability/paper_tables.py", "noise_reachability/analyze_step*.py"]
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", *used.values(), *episode_dirs, *code], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip())
    prov = {"command": "python -S noise_reachability/paper_tables.py " + " ".join(argv or sys.argv[1:]),
            "git_commit": commit, "inputs_dirty": dirty, "tables": sorted(tables),
            "inputs": {v: hashlib.sha256((ROOT / v).read_bytes()).hexdigest() for v in used.values()},
            "optional_inputs_missing": sorted(v for k, v in OPTIONAL_INPUTS.items() if k not in used),
            "overview_episode_files": overview_inputs(ROOT)}
    (out / "tables.json").write_text(json.dumps(prov, indent=1) + "\n")


if __name__ == "__main__":
    main()
