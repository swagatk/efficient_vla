"""Builds noise_reachability/colab_xvla_census.ipynb (run from the repo root).

    python noise_reachability/build_colab_xvla_census_notebook.py <commit> [output path]

README "Diagnostic: X-VLA's base run and census" on a Colab L4. The cells up to the harness are X-VLA P1's own
(build_colab_xvla_p1_notebook.py is run and its cells are reused), with another Drive folder, this protocol's analysis and
check_step5a's --min_noise_change; then P1, the 800-step reruns, the uncapped screen and the replays. States, ids, seeds and
gates are analyze_xvla_census.py's. The notebook continues run 1 (amendment of 2026-12-28): it refuses to start without run 1's
folder. Edit this builder, not the notebook.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path.cwd()
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_pi0_main as a  # noqa: E402
import analyze_xvla_census as c  # noqa: E402
import analyze_xvla_p1 as x  # noqa: E402

REF = sys.argv[1] if len(sys.argv) > 1 else "SET_AFTER_COMMIT"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "noise_reachability" / "colab_xvla_census.ipynb"
RUN_NAME = "run1"
MIN_NOISE_CHANGE = "0.0001"                      # the README's value for X-VLA
# Python files that may differ from run 1's commit: none of them runs a census episode. Anything else, and any requirements
# file, stops the notebook.
MAY_DIFFER = ("noise_reachability/analyze_", "noise_reachability/build_", "noise_reachability/replay_trace.py", "tests/",
              "week6/xvla_third_vla/repeat_reference.py")
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run([sys.executable, "noise_reachability/build_colab_xvla_p1_notebook.py", REF, f"{tmp}/p1.ipynb"],
                   check=True, capture_output=True)
    p1 = json.load(open(f"{tmp}/p1.ipynb"))
P1 = [(cell["cell_type"], "".join(cell["source"])) for cell in p1["cells"]]
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")})


def p1_cell(marker, *swaps, kind="code"):
    """P1's one cell with ``marker`` in it, each (old, new) replaced exactly once."""
    found = [s for k, s in P1 if k == kind and marker in s]
    assert len(found) == 1, marker
    text = found[0]
    for old, new in swaps:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


md(f"""
# X-VLA's base run and census on LIBERO-10 (Colab L4)

`noise_reachability/README.md`, "Diagnostic: X-VLA's base run and census". P1: one sampled episode of `lerobot/xvla-libero`
(absolute control) on states 0-29 of every task (gate: at least {x.P1_MIN} of 300). Then, on every state that failed: one rerun with
the same seed and {c.SLOW_STEPS} steps, {a.FIRST_N} new sampled draws, and {a.SECOND_N} more if all {a.FIRST_N} failed (no cap). No constant-noise
test. Every state rescued on tasks 0, 1, 4, 6 or 7 is then replayed: its rescuing draw and its P1 seed, {c.REPLAYS} times each. Every
session first runs the adapter check and a harness of 3 episodes.

**This continues run 1** (P1 and the reruns are done and are kept): the Drive folder `efficient_vla_runs/xvla_census/{RUN_NAME}`
must be there, or step 6 stops.

**Before running:** Runtime > Change runtime type > **L4 GPU** (nothing else is accepted), High-RAM if offered; the
`HF_TOKEN` secret with notebook access. **Run all.**

**Several sessions may be needed** (about 8 h at most for the draws and replays left, an estimate from run 1's episode
times). Results are written to Google Drive (`MyDrive/efficient_vla_runs/xvla_census/{RUN_NAME}`) as they come. If the
session ends or disconnects, open the notebook again, set the L4 runtime and **Run all**: it resumes (step 6 prints
`RESUMING`). Do not start two sessions at once. Step 14 says whether work remains.

Download from step 15: `xvla_census_results.zip` (the folders `run1` and `run1_replays`).
""")
md("## 1. Settings")
SETTINGS = p1_cell("T_SESSION = time.time()",
                   ('# P1 of README.md "Third VLA: X-VLA, P1";', '# README.md "Diagnostic: X-VLA\'s base run and census";'),
                   ("efficient_vla_runs/xvla_p1", "efficient_vla_runs/xvla_census"),
                   ('print(f"X-VLA P1 at', 'print(f"X-VLA census at'),
                   ("520 steps, absolute control;", f"520 steps ({c.SLOW_STEPS} in the reruns), absolute control; census of every P1 failure;"),
                   ("N_ACTION_STEPS = 10\n", f"RUN1_COMMIT = \"{c.RUN1_COMMIT}\"   # run 1's P1 and reruns, continued here\nN_ACTION_STEPS = 10\nMIN_NOISE_CHANGE = {MIN_NOISE_CHANGE}          # check_step5a on X-VLA (README: the change is disclosed there)\nSLOW_STEPS = {c.SLOW_STEPS}                   # the reruns of P1's failed states\n"))
assert f'OUT_ROOT = f"{{DRIVE_DIR}}/{RUN_NAME}"' in SETTINGS
code(SETTINGS)
md("## 2. GPU (an L4 only), RAM, Drive and the Hugging Face token")
code(p1_cell("drive.mount"))
md("## 3. Code")
code(p1_cell("log -1 --format='%H %s'"))
md("## 4. Environment (the package versions of the Kaggle runs; several minutes)")
code(p1_cell("uv venv"))
md("## 5. Sanity checks, tests, X-VLA's checkpoint (3.5 GB) and its tokenizer")
code(p1_cell("RUN_ENV = dict(os.environ"))
md(p1_cell("## 6. Resume", kind="markdown"))
code(p1_cell("RESUMING",
             ('''assert all(c == REPO_REF for c in earlier), f"{OUT_ROOT} was run at {set(earlier)}: a new run needs a new folder"
''', f'''assert earlier, f"{{OUT_ROOT}} has no earlier session: this notebook continues run 1 and must not start a new one"
own = [c for c in earlier if c != RUN1_COMMIT]
assert earlier[0] == RUN1_COMMIT, f"{{OUT_ROOT}} does not start with run 1: {{earlier}}"
assert set(own) <= {{REPO_REF}} and earlier[len(earlier) - len(own):] == own, f"{{OUT_ROOT}} was run at {{earlier}}"
MAY_DIFFER = {MAY_DIFFER!r}      # none of these runs a census episode
changed = sh(f"git -C {{REPO}} diff --name-only {{RUN1_COMMIT}} HEAD -- '*.py' '*requirements*'").stdout.split()
changed = [q for q in changed if not q.startswith(MAY_DIFFER)]
assert not changed, f"code or requirements that episodes use changed since run 1: {{changed}}"
'''),
             # a third row cut off in the middle is not a finished harness
             ('''    return all(len(read_csv(Path(d, j, "per_episode_base.csv"))) >= 3 for j in jobs)
''', '''    files = [Path(d, j, "per_episode_base.csv") for j in jobs]
    return all(len(read_csv(f)) >= 3 and f.read_text().endswith("\\n") for f in files)
''')) + '''
for k in kept:                                 # a second try is 3 episodes in one process: an unfinished one starts again
    d = Path(OUT_ROOT, "harness", f"session{k}")
    if Path(d, "retry").exists() and not harness_complete(d, ["retry"]):
        print("removed an unfinished second harness try:", Path(d, "retry"), flush=True)
        shutil.rmtree(Path(d, "retry"))
''')
md("## 7. Helpers: parallel jobs with resume and a deadline")
code(p1_cell("def run_jobs(jobs",
             ("check_step5a.py --task_id 0 {COMMON}", "check_step5a.py --task_id 0 --min_noise_change {MIN_NOISE_CHANGE} {COMMON}"),
             ("noise_reachability/analyze_xvla_p1.py", "noise_reachability/analyze_xvla_census.py")) + '''


SEARCH = f"cd {REPO} && {PY} -u noise_reachability/deep_noise_search.py {COMMON}"


def gate(which):
    """Run an analysis gate; its JSON, or None after fail()."""
    path = f"{OUT_ROOT}/gate_{which}.json"
    r = sh(f"{ANALYZE} --gate {which} --out {path}", check=False, env=RUN_ENV)
    print(r.stdout[-3000:], r.stderr[-2000:])
    if r.returncode != 0:
        fail(f"the {which} gate failed: investigate before spending more")
        return None
    return json.loads(Path(path).read_text())
''')
md(f"""
## 8. The noise adapter on the real X-VLA (task 0), every session; stops the run if it fails

`check_step5a.py` with `--min_noise_change {MIN_NOISE_CHANGE}` (0.001 for the other VLAs; the README says why). It also checks that two
torch seeds give different `sampled` chunks, which is what P1 and the census rely on (about 2 minutes).
""")
code(p1_cell("CHECK_DONE = False\n"))
md(p1_cell("## 9. Harness", kind="markdown") + """

If a later session's episodes do not match, they run once more and the run goes on if this second try matches (amendment of
2026-12-28, point 6: the L4's rendering can change an episode's steps).""")
# P1's cell, with its log checks run on the second try too
HARNESS = p1_cell("HARNESS_DONE = False\n")
RUN = '    harness_ok = run_stage("harness", jobs, len(HARNESS_JOBS))\n'
GATE = "    if harness_ok:\n"
assert HARNESS.count(RUN) == HARNESS.count(GATE) == 1
i, j = HARNESS.index(RUN) + len(RUN), HARNESS.index(GATE)
LOGS = HARNESS[i:j]
code(HARNESS[:j] + """    if harness_ok:
        r = sh(f"{ANALYZE} --gate harness --out {OUT_ROOT}/gate_harness.json", check=False, env=RUN_ENV)
        again = json.loads(Path(OUT_ROOT, "gate_harness.json").read_text())["retry_needed"] if r.stdout.startswith("{") else []
        jobs = {f"harness{k.removeprefix('session')}_retry": (
                    f"{EVAL} --task_id {HARNESS_TASK} --init_states {HARNESS_STATE} --seeds {HARNESS_SEEDS} "
                    f"--output_dir {OUT_ROOT}/harness/{k}/retry", 0) for k in again}
        if jobs:
            print("the harness did not match in", again, "- its one second try:", flush=True)
            harness_ok = run_stage("harness, second try", jobs, len(jobs))
""" + "".join("    " + q + "\n" if q else "\n" for q in LOGS.rstrip("\n").split("\n")) + HARNESS[j:])
md(f"## 10. P1: one sampled episode on states 0-29 of every task (eval_noise_selection `base`); gate >= {x.P1_MIN} of 300")
code('''
P1 = None
if HARNESS_DONE and not FAILURE:
    jobs = {}
    for t, (states, seed) in P1_JOBS.items():
        out = f"{OUT_ROOT}/p1/task_{t}"
        if not done(f"{out}/per_episode_base.csv", n_ids(states)):
            jobs[f"p1_task{t}"] = (f"{EVAL} --task_id {t} --init_states {states} --seeds {seed} --output_dir {out}", 0)
    if run_stage("P1", jobs, len(P1_JOBS)):
        P1 = gate("p1")
        if P1 is not None:
            print("P1:", P1["p1"], flush=True)
''')
md(f"""
## 11. Every P1 failure again with its P1 seed and {c.SLOW_STEPS} steps: is it slow?

A state that succeeds only after step 520 is reported as slow. A success by step 520 is reported as "not repeated" (P1 failed
there with that seed) and does not stop the run (amendment of 2026-12-28).
""")
code('''
SLOW_DONE = False
if P1 is not None and not FAILURE:
    jobs = {}
    for t, s in P1["screen"]:
        out = f"{OUT_ROOT}/slow/task_{t}/state{s}"
        if not done(f"{out}/per_episode_base.csv", 1):
            jobs[f"slow_task{t}_state{s}"] = (f"{EVAL} --max_steps {SLOW_STEPS} --task_id {t} --init_states {s} "
                                              f"--seeds {P1['slow_seed'][f'{t}/{s}']} --output_dir {out}", 0)
    if run_stage("800-step reruns", jobs, len(P1["screen"])):
        SLOW_DONE = gate("slow") is not None
''')
md(f"## 12. Census: `sampled`, {a.FIRST_N} episodes on every P1 failure, then {a.SECOND_N} more on every state at 0")
code('''
DRAWS_DONE = False
if SLOW_DONE and not FAILURE:
    def screen_jobs(part, states, ids):
        jobs = {}
        for t, s in states:
            out = f"{OUT_ROOT}/p2/task_{t}/screen{part}/state{s}"
            spec = ids[f"{t}/{s}"]
            if not done(f"{out}/per_episode_sampled_state{s}.csv", n_ids(spec)):
                jobs[f"screen{part}_task{t}_state{s}"] = (f"{SEARCH} --family sampled --task_id {t} --init_state {s} "
                                                          f"--noise_ids {spec} --output_dir {out}", 0)
        return jobs
    if run_stage("census, first part", screen_jobs(1, P1["screen"], P1["screen1"]), len(P1["screen"])):
        second = gate("second")
        if second is not None:
            print("second part:", second["second"], flush=True)
            DRAWS_DONE = run_stage("census, second part", screen_jobs(2, second["second"], P1["screen2"]), len(second["second"]))
''')
md(f"""
## 13. Replays of the rescues on tasks 0, 1, 4, 6 and 7; the report

The rescuing draw with the lowest id and the P1 seed, {c.REPLAYS} times each, every replay in a new process, in a folder of their own
(`{RUN_NAME}_replays`). A rescue is confirmed if the draw succeeds in all {c.REPLAYS} and the P1 seed in none.
""")
code('''
CENSUS_DONE = False
REPLAY_ROOT = f"{OUT_ROOT}_replays"
os.makedirs(REPLAY_ROOT, exist_ok=True)
wanted = gate("replay") if DRAWS_DONE and not FAILURE else None
if wanted is not None:
    jobs, total = {}, 0
    for key, q in wanted["replay"].items():
        t, s = key.split("/")
        for i in range(1, wanted["replays"] + 1):
            out = f"{REPLAY_ROOT}/task_{t}/state{s}"
            total += 2
            if not done(f"{out}/draw/rep{i}/per_episode_sampled_state{s}.csv", 1):
                jobs[f"replay_task{t}_state{s}_draw{i}"] = (f"{SEARCH} --family sampled --task_id {t} --init_state {s} "
                                                            f"--noise_ids {q['id']} --output_dir {out}/draw/rep{i}", 0)
            if not done(f"{out}/p1seed/rep{i}/per_episode_base.csv", 1):
                jobs[f"replay_task{t}_state{s}_p1seed{i}"] = (f"{EVAL} --task_id {t} --init_states {s} --seeds {q['seed']} "
                                                              f"--output_dir {out}/p1seed/rep{i}", 0)
    if run_stage("replays", jobs, total):
        r = sh(f"{ANALYZE} --replays {REPLAY_ROOT} --out {OUT_ROOT}/xvla_census_report.txt "
               f"--table {OUT_ROOT}/xvla_census_table.csv", check=False, env=RUN_ENV)
        print(r.stdout[-8000:], r.stderr[-3000:])
        if r.returncode != 0:
            fail("the analysis failed: the episodes are in the zip")
        else:
            CENSUS_DONE = True
''')
md("## 14. Work left?")
code('''
if FAILURE:
    print("FAILED:", FAILURE)
elif CENSUS_DONE:
    reading = [q for q in Path(OUT_ROOT, "xvla_census_report.txt").read_text().splitlines() if q.startswith("READING")]
    print("CENSUS DONE: download xvla_census_results.zip;", reading[0])
else:
    print("WORK REMAINS: open the notebook again, L4 runtime, Run all (it resumes)")
''')
md("## 15. Download")
code(p1_cell("files.download", ("cd '{OUT_ROOT}' && zip -q -r /content/xvla_p1_results.zip . -x",
                                f"cd '{{DRIVE_DIR}}' && zip -q -r /content/xvla_p1_results.zip {RUN_NAME} {RUN_NAME}_replays -x")
             ).replace("xvla_p1_results.zip", "xvla_census_results.zip"))

nb = {"cells": cells, "metadata": p1["metadata"], "nbformat": 4, "nbformat_minor": 5}
for cell in nb["cells"]:
    lines = cell["source"].split("\n")
    cell["source"] = [q + "\n" for q in lines[:-1]] + [lines[-1]]
OUT.write_text(json.dumps(nb, indent=1) + "\n")
print("wrote", OUT, len(cells), "cells")
