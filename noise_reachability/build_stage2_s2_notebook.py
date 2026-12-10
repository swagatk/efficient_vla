"""Builds noise_reachability/kaggle_stage2_s2_explorer_yield.ipynb (run from the repo root).

    python noise_reachability/build_stage2_s2_notebook.py <commit> [output path]

Stage 2 S2 of README.md (explorer yield at equal budget): screen the held-out states 30-49 of tasks 0, 4, 6, 7 with
sampled noise, check the scenes of the eligible ones, then run the four arms (sampling, blind constant noise, the
per-task ticket, the constant arm offset) on the selected states. Built as step 20's builder (settings, hardware, code,
environment, sanity, resume, job and wrapper-check cells from step 8's notebook), with step 16's harness every session.
States, ids and flags are analyze_stage2_s2.py's; the notebook reads the selection and the arms' blocks from its gates.
Edit this builder, not the notebook.
"""
import json
import sys
from pathlib import Path

REPO = Path.cwd()
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_stage2_s2 as a  # noqa: E402
import analyze_step16 as s16  # noqa: E402

REF = sys.argv[1] if len(sys.argv) > 1 else "SET_AFTER_COMMIT"
assert REF == "SET_AFTER_COMMIT" or len(REF) == 40, "the full commit is needed: the code cell pulls it by name"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "noise_reachability" / "kaggle_stage2_s2_explorer_yield.ipynb"
step8 = json.load(open(REPO / "noise_reachability/kaggle_step8_resistant_states.ipynb"))


def step8_cell(marker):
    found = [c for c in step8["cells"] if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(found) == 1, marker
    return "".join(found[0]["source"])


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


SCREEN = [list(k) for k in a.screen_order()]
SCREEN1 = {f"{t}/{s}": a.ids_spec(a.screen_ids(t, s, 1)) for t, s in a.screen_order()}
SCREEN2 = {f"{t}/{s}": a.ids_spec(a.screen_ids(t, s, 2)) for t, s in a.screen_order()}
N_ARM_EPISODES = a.MAX_SELECTED * a.B * len(a.ARMS)

SETTINGS = step8_cell("T_SESSION = time.time()")
SETTINGS = swap(SETTINGS, SETTINGS.split('REPO_REF = "')[1].split('"')[0], REF)
SETTINGS = SETTINGS[:SETTINGS.index("# The protocol of README.md step 8")] + f'''# The protocol of README.md "Stage 2 S2"; nothing here is meant to be edited. The analysis refuses anything else.
CHECKPOINT_REPO, CHECKPOINT_REVISION = "lerobot/smolvla_libero", "a24f1f380461b665158d52acd140152c79e8b36d"
TASKS = {list(a.TASKS)}                 # the wrapper checks run on each
N_ACTION_STEPS = 10
SCREEN = {SCREEN}   # every held-out state, in screen order
SCREEN1 = {SCREEN1!r}   # {{"task/state": the first {a.FIRST_N} screen ids}}
SCREEN2 = {SCREEN2!r}   # {{"task/state": the next {a.SECOND_N}}}, for states at 0 of {a.FIRST_N}
ARMS = {list(a.ARMS)!r}
FLAGS = {dict(a.FLAGS)!r}
FILE_LABEL = {dict(a.FILE_LABEL)!r}   # deep_noise_search's result file label of each arm
HARNESS_TASK, HARNESS_STATE, HARNESS_SPEC = {s16.HARNESS_TASK}, {s16.HARNESS_STATE}, "{a.ids_spec(s16.HARNESS_IDS)}"
OUT_NAME = "stage2_s2"
OUT_ROOT = f"/kaggle/working/{{OUT_NAME}}"
STOP_AT_H = 11.0                   # no new work after this many hours of the session; running jobs are stopped
GB_PER_JOB = 6                     # base policy + one episode in RAM per simulator process

''' + SETTINGS[SETTINGS.index("# Commits of the editable installs"):]
start = SETTINGS.index('print(f"step 8 at')
end = SETTINGS.index("def sh(cmd")
SETTINGS = SETTINGS[:start] + f'''print(f"Stage 2 S2 at {{REPO_REF}}: screen {len(SCREEN)} held-out states, then {len(a.ARMS)} arms x {a.B} episodes on up to "
      f"{a.MAX_SELECTED} selected states ({N_ARM_EPISODES} episodes at most); stop after {{STOP_AT_H}} h, output {{OUT_ROOT}}")


''' + SETTINGS[end:]
HARDWARE = step8_cell("JOBS = max(1")
CODE = step8_cell("log -1 --format='%H %s'")
ENVIRONMENT = step8_cell("uv venv")
SANITY = step8_cell("RUN_ENV = dict(os.environ")
RESUME = step8_cell("repo_commit.txt")
JOBS = step8_cell("def run_jobs(jobs")
JOBS = JOBS[:JOBS.index("SEARCH = f")]
CHECK = step8_cell("CHECK_DONE = True")
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")})


md(f"""
# noise_reachability Stage 2 S2: which explorer finds successes on unseen resistant states? (Kaggle, 2 x T4)

"Stage 2 S2" of `noise_reachability/README.md`. No training. Screens the {len(SCREEN)} held-out states (30-49 of tasks
0, 4, 6, 7) with sampled noise ({a.FIRST_N} episodes each, then {a.SECOND_N} more on those at 0), checks the scenes of
the states at 0 of {a.FIRST_N + a.SECOND_N}, and on up to {a.MAX_SELECTED} of them runs four arms of {a.B} episodes each:
{", ".join(a.ARMS)}. Step 16's 12-episode harness runs first in every session.

**Needs no input on the first session. Run with Save & Run All (Accelerator: GPU T4 x2, Internet on).** Nothing
needs editing. The wrapper checks and the harness run first; a failure stops the run.

**About 17 h of episodes (an estimate): two sessions.** If step 13 says work remains, add this version's output as
input (**Add Input > Your Work**, only the latest version of this notebook) and Save & Run All again. Step 6 must then
print `RESUMING`.

Download from the Output tab: `stage2_s2_results.zip`.
""")

md("## 1. Settings")
code(SETTINGS)
md("## 2. Hardware")
code(HARDWARE)
md("## 3. Code")
code(CODE)
md("""
## 4. Environment

The package versions of the local `lerobot_env` (as the earlier Kaggle notebooks). Takes several minutes.
""")
code(ENVIRONMENT)
md("## 5. Sanity checks, tests and the base checkpoint")
code(SANITY)
md("## 6. Resume from an earlier version's output")
code(RESUME)
md("## 7. Helpers: parallel jobs with resume and a deadline")
code(JOBS + '''
SEARCH = f"cd {REPO} && {PY} -u noise_reachability/deep_noise_search.py --policy_path {POLICY_PATH} --n_action_steps {N_ACTION_STEPS}"
SCENE = f"cd {REPO} && {PY} -u noise_reachability/check_scene.py --policy_path {POLICY_PATH} --n_action_steps {N_ACTION_STEPS}"
ANALYZE = f"cd {REPO} && {PY} -S noise_reachability/analyze_stage2_s2.py --root {OUT_ROOT}"


def n_ids(spec):
    return sum(int(p.split("-")[1]) - int(p.split("-")[0]) + 1 if "-" in p else 1 for p in spec.split(","))


# this session's index: step 6 appends one line to repo_commit.txt per session (0 = the first)
SESSION = len(Path(OUT_ROOT, "repo_commit.txt").read_text().split()) - 1
print("session", SESSION, flush=True)


def done(path, spec):
    return len(read_csv(path)) >= n_ids(spec)


def run_stage(name, jobs, total, max_parallel=4):
    """True when the stage has no work left: a job that failed stops the run, the deadline leaves work for a next version."""
    print(f"{name}: {len(jobs)} of {total} jobs to run; {hours_left():.1f} h left", flush=True)
    if not jobs:
        return True
    if hours_left() <= 0:
        return False
    codes = run_jobs(jobs, max_parallel=max_parallel)
    if failed(codes):
        fail(f"{name} failed: {failed(codes)}")
        return False
    return all(c == 0 for c in codes.values()) and len(codes) == len(jobs)


def gate(which):
    """Run an analysis gate; its JSON, or None after fail()."""
    path = f"{OUT_ROOT}/gate_{which}.json"
    r = sh(f"{ANALYZE} --gate {which} --out {path}", check=False, env=RUN_ENV)
    print(r.stdout[-3000:], r.stderr[-2000:])
    if r.returncode != 0:
        fail(f"the {which} gate failed")
        return None
    return json.loads(Path(path).read_text())
''')

md("## 8. Fixed-noise wrapper checks on each task's real model (a few minutes); stop the run if they fail")
code(CHECK)

md(f"""
## 9. Harness, every session: step 16's 12 committed 7/38 episodes; stops the run if it fails

At least {s16.HARNESS_MIN_SAME} of the 12 must reproduce the committed rows exactly (success and number of steps), in
every session, before any other episode of that session. The analysis reads every session's harness, so a session
whose harness fails must not be attached as input to the next one: stop and investigate (the stack changed).
""")
code('''
HARNESS_DONE = False
if CHECK_DONE and not FAILURE:
    out = f"{OUT_ROOT}/harness/session{SESSION}"
    jobs = {}
    if not done(f"{out}/per_episode_repeat_state{HARNESS_STATE}.csv", HARNESS_SPEC):
        jobs["harness"] = (f"{SEARCH} --family repeat --task_id {HARNESS_TASK} --init_state {HARNESS_STATE} "
                           f"--noise_ids {HARNESS_SPEC} --output_dir {out}", 0)
    if run_stage("harness", jobs, 1):
        r = sh(f"{ANALYZE} --gate harness", check=False, env=RUN_ENV)
        print(r.stdout, r.stderr[-2000:])
        if r.returncode != 0:
            fail("the harness gate failed: investigate before spending more")
        else:
            HARNESS_DONE = True
''')

md(f"""
## 10. Screen: `sampled`, {a.FIRST_N} episodes on every held-out state, then {a.SECOND_N} more on those at 0 (at most {a.MAX_SECOND})
""")
code('''
SCREEN_DONE = False
if HARNESS_DONE and not FAILURE:
    def screen_jobs(part, states, ids):
        jobs = {}
        for i, (t, s) in enumerate(states):
            out = f"{OUT_ROOT}/task_{t}/screen{part}/state{s}"
            spec = ids[f"{t}/{s}"]
            if not done(f"{out}/per_episode_sampled_state{s}.csv", spec):
                jobs[f"screen{part}_task{t}_state{s}"] = (f"{SEARCH} --family sampled --task_id {t} --init_state {s} "
                                                          f"--noise_ids {spec} --output_dir {out}", i % 2)
        return jobs
    if run_stage("screen, first part", screen_jobs(1, SCREEN, SCREEN1), len(SCREEN)):
        second = gate("second")
        if second is not None:
            states = [tuple(k) for k in second["second"]]
            print("second part:", states, flush=True)
            SCREEN_DONE = run_stage("screen, second part", screen_jobs(2, states, SCREEN2), len(states))
''')

md(f"""
## 11. Scene checks, in selection order, until {a.MAX_SELECTED} eligible states pass or none is left

`check_scene.py` (step 8's): a state whose scene moves between two resets is passed over, not replaced by a rerun.
""")
code('''
SELECTED = None
if SCREEN_DONE and not FAILURE:
    last_pending = None
    while not FAILURE and hours_left() > 0:
        sel = gate("select")
        if sel is None:
            break
        if sel["pending_scene"] is None:
            SELECTED = sel
            break
        if sel["pending_scene"] == last_pending:
            fail(f"the scene check of {sel['pending_scene']} wrote no result: investigate")
            break
        last_pending = sel["pending_scene"]
        todo = [tuple(k) for k in sel["eligible"]]
        start = todo.index(tuple(sel["pending_scene"]))
        jobs = {f"scene_task{t}_state{s}": (f"{SCENE} --task_id {t} --init_state {s} --output_dir {OUT_ROOT}/task_{t}/scene", i % 2)
                for i, (t, s) in enumerate(todo[start:start + 4])}
        if not run_stage("scene checks", jobs, len(jobs)):
            break
    if SELECTED is not None:
        print("eligible:", SELECTED["eligible"], "selected:", SELECTED["selected"], flush=True)
''')

md(f"""
## 12. The four arms on every selected state: blocks of {a.BLOCK} ids, the arms interleaved within each block
""")
code('''
ARMS_DONE = False
if SELECTED is not None and not FAILURE:
    jobs, total = {}, 0
    selected = [tuple(k) for k in SELECTED["selected"]]
    for b in range(''' + str(a.B // a.BLOCK) + '''):
        for e, (t, s) in enumerate(selected):
            for arm in ARMS:
                spec = SELECTED["blocks"][f"{t}/{s}"][arm][b]
                total += 1
                out = f"{OUT_ROOT}/task_{t}/{arm}/state{s}_block{b}"
                if not done(f"{out}/per_episode_{FILE_LABEL[arm]}_state{s}.csv", spec):
                    jobs[f"{arm}_task{t}_state{s}_block{b}"] = (
                        f"{SEARCH} {FLAGS[arm]} --task_id {t} --init_state {s} --noise_ids {spec} --output_dir {out}",
                        len(jobs) % 2)   # alternate the cards job by job: four arms of one block run at once
    ARMS_DONE = run_stage("arms", jobs, total)
    if ARMS_DONE and sh(f"{ANALYZE} --out {OUT_ROOT}/s2_report.txt --table {OUT_ROOT}/s2_table.csv",
                        check=False, env=RUN_ENV).returncode != 0:
        fail("the analysis failed: the episodes are in the zip")
''')

md("## 13. Work left?")
code('''
if FAILURE:
    print("FAILED:", FAILURE)
elif ARMS_DONE:
    print("S2 DONE: download stage2_s2_results.zip")
else:
    print("WORK REMAINS: add this version's output as input and Save & Run All again")
''')

md("## 14. Files for the repo")
code('''
sh(f"cd '{OUT_ROOT}' && zip -q -r /kaggle/working/stage2_s2_results.zip . -x '*.npz' '*.safetensors' '*.pt'")
sh(f"du -h /kaggle/working/stage2_s2_results.zip; du -sh {OUT_ROOT}")
print(f"session time used: {(time.time() - T_SESSION) / 3600:.1f} h")
if FAILURE:
    raise RuntimeError(FAILURE)
''')

nb = {"cells": cells, "metadata": step8["metadata"], "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    lines = c["source"].split("\n")
    c["source"] = [l + "\n" for l in lines[:-1]] + [lines[-1]]
OUT.write_text(json.dumps(nb, indent=1) + "\n")
print("wrote", OUT, len(cells), "cells")
