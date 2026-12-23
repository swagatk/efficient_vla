"""Builds noise_reachability/kaggle_shift_success.ipynb (run from the repo root).

    python noise_reachability/build_shift_success_notebook.py <commit> [output path]

README "Diagnostic: does a noise's push on the hand predict its success?" on Kaggle's 2 x T4 (step 16's GPU type):
measure_noise_sensitivity.py --family repeat with step 16's 50 noises, one process per measured (task, state), then the
analysis against step 16's committed map. Built as step 20's builder, from step 8's cells. Tasks, states, ids and steps
are analyze_shift_success.py's constants. Edit this builder, not the notebook.
"""
import json
import sys
from pathlib import Path

REPO = Path.cwd()
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_shift_success as a  # noqa: E402
import analyze_noise_sensitivity as ns  # noqa: E402

REF = sys.argv[1] if len(sys.argv) > 1 else "SET_AFTER_COMMIT"
assert REF == "SET_AFTER_COMMIT" or len(REF) == 40, "the full commit is needed: the code cell pulls it by name"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "noise_reachability" / "kaggle_shift_success.ipynb"
step8 = json.load(open(REPO / "noise_reachability/kaggle_step8_resistant_states.ipynb"))


def step8_cell(marker):
    found = [c for c in step8["cells"] if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(found) == 1, marker
    return "".join(found[0]["source"])


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


JOBS_LIST = [[t, s] for s in a.MEASURED for t in a.TASKS]
N_OBS = len(JOBS_LIST) * len(a.CAPTURE_STEPS)
SETTINGS = step8_cell("T_SESSION = time.time()")
SETTINGS = swap(SETTINGS, SETTINGS.split('REPO_REF = "')[1].split('"')[0], REF)
SETTINGS = SETTINGS[:SETTINGS.index("# The protocol of README.md step 8")] + f'''# README.md "Diagnostic: does a noise's push on the hand predict its success?"; nothing here is meant to be edited.
CHECKPOINT_REPO, CHECKPOINT_REVISION = "lerobot/smolvla_libero", "{ns.POLICIES["smolvla"][0].rsplit("/", 1)[1]}"
TASKS = {list(a.TASKS)}                 # the wrapper checks run on each
N_ACTION_STEPS = {ns.N_ACTION_STEPS}
MEASURE_JOBS = {JOBS_LIST}   # [task, init state], one process each
FAMILY, NOISE_IDS, N_NOISES = "repeat", "{a.NOISE_IDS[0]}-{a.NOISE_IDS[-1]}", {len(a.NOISE_IDS)}   # step 16's noises
CAPTURE_STEPS = {list(a.CAPTURE_STEPS)}
SEED_BASE = {ns.SEED_BASE}
OUT_NAME = "shift_success"
OUT_ROOT = f"/kaggle/working/{{OUT_NAME}}"
STOP_AT_H = 11.0                   # no new work after this many hours of the session; running jobs are stopped
GB_PER_JOB = 6                     # base policy + simulator in RAM per process

''' + SETTINGS[SETTINGS.index("# Commits of the editable installs"):]
SETTINGS = SETTINGS[:SETTINGS.index('print(f"step 8 at')] + f'''print(f"shift and success at {{REPO_REF}}: {len(JOBS_LIST)} jobs, at most {N_OBS} observations x {{N_NOISES}} {{FAMILY}} noises "
      f"{{NOISE_IDS}}; stop after {{STOP_AT_H}} h, output {{OUT_ROOT}}")


''' + SETTINGS[SETTINGS.index("def sh(cmd"):]
HELPERS = step8_cell("def run_jobs(jobs")
HELPERS = HELPERS[:HELPERS.index("SEARCH = f")].rstrip() + "\n"
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")})


md(f"""
# Does a noise's push on the hand predict its success? (Kaggle, 2 x T4)

`noise_reachability/README.md`, the section of that name. Step 16's {len(a.NOISE_IDS)} constant noises on SmolVLA: how far
and which way each one moves the hand, at up to {N_OBS} restored observations ({len(JOBS_LIST)} jobs, one per task and
measured state). No full episode is run and nothing is trained. The analysis compares the pushes with step 16's
committed outcomes.

**Run with Save & Run All (Accelerator: GPU T4 x2, Internet on). Nothing needs editing and no input is needed.** Expected
to fit in one session (under 2 h, an estimate). If step 10 says work remains, add this version's output as input and
Save & Run All again; step 6 must then print `RESUMING`.

Download from the Output tab: `shift_success_results.zip`.
""")
md("## 1. Settings")
code(SETTINGS)
md("## 2. Hardware")
code(step8_cell("JOBS = max(1"))
md("## 3. Code")
code(step8_cell("log -1 --format='%H %s'"))
md("## 4. Environment (the package versions of the earlier Kaggle runs; several minutes)")
code(step8_cell("uv venv"))
md("## 5. Sanity checks, tests and the checkpoint")
code(step8_cell("RUN_ENV = dict(os.environ"))
md("## 6. Resume from an earlier version's output")
code(step8_cell("repo_commit.txt"))
md("## 7. Helpers: parallel jobs with a deadline")
code(HELPERS)
md("## 8. Fixed-noise wrapper checks on each task's real model; stop the run if they fail")
code(step8_cell("CHECK_DONE = True"))
md("## 9. The measurement: one process per task and state, four at a time; finished lines are skipped on resume")
code('''
MEASURE = (f"cd {REPO} && {PY} -u noise_reachability/measure_noise_sensitivity.py --policy_path {POLICY_PATH} "
           f"--n_action_steps {N_ACTION_STEPS} --family {FAMILY} --noise_ids {NOISE_IDS} --seed_base {SEED_BASE} "
           f"--capture_steps {','.join(map(str, CAPTURE_STEPS))}")


def n_lines(path):
    return sum(1 for _ in open(path)) if os.path.exists(path) else 0


def measured(out):
    """Every capture step has all its noises or was recorded as after the episode's end."""
    return n_lines(f"{out}/actions.jsonl") + N_NOISES * n_lines(f"{out}/ended.jsonl") >= N_NOISES * len(CAPTURE_STEPS)


MEASURE_DONE = False
if CHECK_DONE and not FAILURE:
    outs = {(t, s): f"{OUT_ROOT}/push/task_{t}/state_{s}" for t, s in MEASURE_JOBS}
    jobs = {f"push_task{t}_state{s}": (f"{MEASURE} --tasks {t} --init_state {s} --output_dir {out}", i % 2)
            for i, ((t, s), out) in enumerate(outs.items()) if not measured(out)}
    print(f"measurement: {len(jobs)} of {len(outs)} jobs to run; {hours_left():.1f} h left", flush=True)
    codes = run_jobs(jobs, max_parallel=4)
    if failed(codes):
        fail(f"the measurement failed: {failed(codes)}")
    else:
        MEASURE_DONE = all(measured(out) for out in outs.values())
        if not MEASURE_DONE and hours_left() > 0:
            fail("a job ended without all its lines: investigate")
''')
md("## 10. Report, or work left")
code('''
if MEASURE_DONE and not FAILURE:
    if sh(f"cd {REPO} && {PY} noise_reachability/analyze_shift_success.py --root {OUT_ROOT} --out {OUT_ROOT}/shift_success_report.txt",
          check=False, env=RUN_ENV).returncode != 0:
        fail("the analysis failed: the measurements are in the zip")
if FAILURE:
    print("FAILED:", FAILURE)
elif MEASURE_DONE:
    print("DONE: download shift_success_results.zip")
else:
    print("WORK REMAINS: add this version's output as input and Save & Run All again")
''')
md("## 11. Files for the repo")
code('''
sh(f"cd '{OUT_ROOT}' && zip -q -r /kaggle/working/shift_success_results.zip .")
sh(f"du -h /kaggle/working/shift_success_results.zip; du -sh {OUT_ROOT}")
print(f"session time used: {(time.time() - T_SESSION) / 3600:.1f} h")
if FAILURE:
    raise RuntimeError(FAILURE)
''')

nb = {"cells": cells, "metadata": step8["metadata"], "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    lines = c["source"].split("\n")
    c["source"] = [x + "\n" for x in lines[:-1]] + [lines[-1]]
OUT.write_text(json.dumps(nb, indent=1) + "\n")
print("wrote", OUT, len(cells), "cells")
