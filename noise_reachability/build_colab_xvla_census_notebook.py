"""Builds noise_reachability/colab_xvla_census.ipynb (run from the repo root).

    python noise_reachability/build_colab_xvla_census_notebook.py <commit> [output path]

README "Diagnostic: X-VLA's base run and census" on a Colab L4. The cells up to the harness are X-VLA P1's own
(build_colab_xvla_p1_notebook.py is run and its cells are reused), with another Drive folder, this protocol's analysis and
check_step5a's --min_noise_change; then P1, the 800-step reruns and the uncapped screen. States, ids, seeds and gates are
analyze_xvla_census.py's. Edit this builder, not the notebook.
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
test. Every session first runs the adapter check and a harness of 3 episodes.

**Before running:** Runtime > Change runtime type > **L4 GPU** (nothing else is accepted), High-RAM if offered; the
`HF_TOKEN` secret with notebook access. **Run all.**

**Several sessions may be needed** (about 11 h at most at the published success rate, an estimate; up to about 20 h if P1 only
just passes its gate). Results are written to Google Drive (`MyDrive/efficient_vla_runs/xvla_census/{RUN_NAME}`) as they come. If the
session ends or disconnects, open the notebook again, set the L4 runtime and **Run all**: it resumes (step 6 prints
`RESUMING`). Do not start two sessions at once. Step 13 says whether work remains.

Download from step 14: `xvla_census_results.zip` (also in the Drive folder).
""")
md("## 1. Settings")
SETTINGS = p1_cell("T_SESSION = time.time()",
                   ('# P1 of README.md "Third VLA: X-VLA, P1";', '# README.md "Diagnostic: X-VLA\'s base run and census";'),
                   ("efficient_vla_runs/xvla_p1", "efficient_vla_runs/xvla_census"),
                   ('print(f"X-VLA P1 at', 'print(f"X-VLA census at'),
                   ("520 steps, absolute control;", f"520 steps ({c.SLOW_STEPS} in the reruns), absolute control; census of every P1 failure;"),
                   ("N_ACTION_STEPS = 10\n", f"N_ACTION_STEPS = 10\nMIN_NOISE_CHANGE = {MIN_NOISE_CHANGE}          # check_step5a on X-VLA (README: the change is disclosed there)\nSLOW_STEPS = {c.SLOW_STEPS}                   # the reruns of P1's failed states\n"))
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
code(p1_cell("RESUMING"))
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
md(p1_cell("## 9. Harness", kind="markdown"))
code(p1_cell("HARNESS_DONE = False\n"))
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

A state that succeeds only after step 520 is reported as slow. A success by step 520 stops the run on the tasks where nothing
but the noise can change (P1 failed there with the same seed).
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
md(f"## 12. Census: `sampled`, {a.FIRST_N} episodes on every P1 failure, then {a.SECOND_N} more on every state at 0; the report")
code('''
CENSUS_DONE = False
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
            if run_stage("census, second part", screen_jobs(2, second["second"], P1["screen2"]), len(second["second"])):
                r = sh(f"{ANALYZE} --out {OUT_ROOT}/xvla_census_report.txt --table {OUT_ROOT}/xvla_census_table.csv",
                       check=False, env=RUN_ENV)
                print(r.stdout[-8000:], r.stderr[-3000:])
                if r.returncode != 0:
                    fail("the analysis failed: the episodes are in the zip")
                else:
                    CENSUS_DONE = True
''')
md("## 13. Work left?")
code('''
if FAILURE:
    print("FAILED:", FAILURE)
elif CENSUS_DONE:
    reading = [q for q in Path(OUT_ROOT, "xvla_census_report.txt").read_text().splitlines() if q.startswith("READING")]
    print("CENSUS DONE: download xvla_census_results.zip;", reading[0])
else:
    print("WORK REMAINS: open the notebook again, L4 runtime, Run all (it resumes)")
''')
md("## 14. Download")
code(p1_cell("files.download").replace("xvla_p1_results.zip", "xvla_census_results.zip"))

nb = {"cells": cells, "metadata": p1["metadata"], "nbformat": 4, "nbformat_minor": 5}
for cell in nb["cells"]:
    lines = cell["source"].split("\n")
    cell["source"] = [q + "\n" for q in lines[:-1]] + [lines[-1]]
OUT.write_text(json.dumps(nb, indent=1) + "\n")
print("wrote", OUT, len(cells), "cells")
