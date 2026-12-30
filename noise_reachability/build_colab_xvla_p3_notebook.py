"""Builds noise_reachability/colab_xvla_p3.ipynb (run from the repo root).

    python noise_reachability/build_colab_xvla_p3_notebook.py <commit> [output path]

README "Third VLA: X-VLA, does constant noise solve its resistant states?" on a Colab L4. The set-up, helper and adapter-check cells are the
X-VLA census's (its builder is run and its cells are reused); the resume and harness cells, P1 on states 30-49, the screen, the
scene checks, the reruns and the test are here. States, ids, seeds and gates are analyze_xvla_p3.py's. Edit this builder, not
the notebook.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path.cwd()
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_pi05_p1 as p5  # noqa: E402
import analyze_pi0_main as a  # noqa: E402
import analyze_xvla_census as c  # noqa: E402
import analyze_xvla_p3 as q  # noqa: E402

REF = sys.argv[1] if len(sys.argv) > 1 else "SET_AFTER_COMMIT"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "noise_reachability" / "colab_xvla_p3.ipynb"
RUN_NAME = "run1"
CENSUS_COMMIT = "113eed6d02241a398a35fa16c441a17d538e0628"       # the census's draws: the four states come from there
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run([sys.executable, "noise_reachability/build_colab_xvla_census_notebook.py", REF, f"{tmp}/census.ipynb"],
                   check=True, capture_output=True)
    census = json.load(open(f"{tmp}/census.ipynb"))
CENSUS = [(cell["cell_type"], "".join(cell["source"])) for cell in census["cells"]]
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")})


def census_cell(marker, *swaps, kind="code"):
    """The census's one cell with ``marker`` in it, each (old, new) replaced exactly once."""
    found = [s for k, s in CENSUS if k == kind and marker in s]
    assert len(found) == 1, marker
    text = found[0]
    for old, new in swaps:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


md(f"""
# X-VLA: does constant noise solve its resistant states? (Colab L4)

`noise_reachability/README.md`, "Third VLA: X-VLA, does constant noise solve its resistant states?". `lerobot/xvla-libero`, absolute control:
1. one sampled episode on states 30-49 of every task (gate: at least {q.P1_MIN} of 200); {a.FIRST_N} new sampled draws on every failed state,
   {a.SECOND_N} more if all {a.FIRST_N} fail; one {c.SLOW_STEPS}-step rerun of every state at 0 of 32;
2. up to {a.MAX_SELECTED} states of these and the census's four (1/18, 6/14, 6/20, 9/13) that pass the scene check;
3. {a.B} `repeat` (one noise held all episode) and {a.B} `sampled` episodes on each.

**Before running:** Runtime > Change runtime type > **L4 GPU** (nothing else is accepted), High-RAM if offered; the
`HF_TOKEN` secret with notebook access. **Run all.**

**About 6.5 h, at most about 10 h** (estimates from the census's times), plus set-up. Results are written to Google Drive
(`MyDrive/efficient_vla_runs/xvla_p3/{RUN_NAME}`) as they come. If the session ends or disconnects, open the notebook again, set the
L4 runtime and **Run all**: it resumes (step 6 prints `RESUMING`). Do not start two sessions at once. Step 15 says whether
work remains.

Download from step 16: `xvla_p3_results.zip`.
""")
md("## 1. Settings")
SETTINGS = census_cell("T_SESSION = time.time()",
                       ('# README.md "Diagnostic: X-VLA\'s base run and census";',
                        '# README.md "Third VLA: X-VLA, does constant noise solve its resistant states?";'),
                       ("efficient_vla_runs/xvla_census", "efficient_vla_runs/xvla_p3"),
                       (f'RUN1_COMMIT = "{c.RUN1_COMMIT}"   # run 1\'s P1 and reruns, continued here\n',
                        f'CENSUS_COMMIT = "{CENSUS_COMMIT}"   # the census\'s draws\nHARNESS_IDS = "{a.ids_spec(q.HARNESS_IDS)}"             # the harness\'s repeat episodes\n'),
                       ("# the reruns of P1's failed states", "# the reruns of the new states at 0 of 32"))
i, j = SETTINGS.index("P1_JOBS = "), SETTINGS.index("DRIVE_DIR = ")
P1_JOBS = {t: (a.ids_spec(q.STATES), str(a.p1_seed(t))) for t in a.TASKS}
SETTINGS = SETTINGS[:i] + f"P1_JOBS = {P1_JOBS!r}   # {{task: (init states, its one seed)}}\n" + SETTINGS[j:]
i, j = SETTINGS.index('print(f"X-VLA census'), SETTINGS.index("def sh(cmd")
SETTINGS = SETTINGS[:i] + f'''print(f"X-VLA constant noise at {{REPO_REF}}: {{CHECKPOINT_REPO}} on a Colab {{GPU_TYPE}}; P1 on states 30-49, gate >= {q.P1_MIN} of 200; "
      f"n_action_steps {{N_ACTION_STEPS}}, 520 steps ({{SLOW_STEPS}} in the reruns), absolute control; stop after {{STOP_AT_H}} h; output {{OUT_ROOT}}")


''' + SETTINGS[j:]
assert f'OUT_ROOT = f"{{DRIVE_DIR}}/{RUN_NAME}"' in SETTINGS
code(SETTINGS)
md("## 2. GPU (an L4 only), RAM, Drive and the Hugging Face token")
code(census_cell("drive.mount"))
md("## 3. Code")
code(census_cell("log -1 --format='%H %s'"))
md("## 4. Environment (the package versions of the census; several minutes)")
code(census_cell("uv venv"))
md("## 5. Sanity checks, tests, X-VLA's checkpoint (3.5 GB) and its tokenizer")
code(census_cell("RUN_ENV = dict(os.environ"))
md("""
## 6. Resume: one commit for every session; a harness a dead session left unfinished is set aside

`repo_commit.txt` gets one line per session; every line must be this notebook's commit. The code that runs episodes must be the
census's. The first session with a finished harness runs `repeat` twice; later ones once.
""")
RESUME = census_cell("RESUMING")
i, j = RESUME.index("assert earlier, "), RESUME.index("MAY_DIFFER = ")
RESUME = (RESUME[:i] + 'assert all(q == REPO_REF for q in earlier), f"{OUT_ROOT} was run at {set(earlier)}: a new run needs a new folder"\n'
          + RESUME[j:RESUME.index("def harness_complete")])
for old, new in (("{RUN1_COMMIT} HEAD", "{CENSUS_COMMIT} HEAD"), ("changed since run 1", "changed since the census"),
                 ('"week6/xvla_third_vla/repeat_reference.py")'.replace('"', "'"), "'week6/xvla_census/independent_recount.py')")):
    assert RESUME.count(old) == 1, old
    RESUME = RESUME.replace(old, new)
code(RESUME + f'''HARNESS_FILES = {{"base": "per_episode_base.csv", "repeat": "per_episode_repeat_state{p5.HARNESS_STATE}.csv"}}


def harness_complete(d, jobs):
    """Every job has its 3 episodes, the last row not cut off."""
    files = [Path(d, j, HARNESS_FILES[j.split("_")[0]]) for j in jobs]
    return all(len(read_csv(f)) >= 3 and f.read_text().endswith("\\n") for f in files)


kept = []
for d in sorted(Path(OUT_ROOT, "harness").glob("session*"), key=lambda p: int(p.name.removeprefix("session"))):
    k = int(d.name.removeprefix("session"))
    if k < SESSION and not harness_complete(d, ["base_a", "repeat_a"] + ([] if kept else ["repeat_b"])):
        print("set aside an unfinished harness:", d.name, flush=True)
        d.rename(d.parent / f"_aborted_session{{k}}")
    elif k < SESSION:
        kept.append(k)
        for job in HARNESS_FILES:              # a second try is 3 episodes in one process: an unfinished one starts again
            if Path(d, f"{{job}}_retry").exists() and not harness_complete(d, [f"{{job}}_retry"]):
                print("removed an unfinished second harness try:", Path(d, f"{{job}}_retry"), flush=True)
                shutil.rmtree(Path(d, f"{{job}}_retry"))
HARNESS_JOBS = ["base_a", "repeat_a"] + ([] if kept else ["repeat_b"])
print("harness jobs this session:", HARNESS_JOBS, flush=True)
''')
md("## 7. Helpers: parallel jobs with resume and a deadline")
code(census_cell("def run_jobs(jobs", ("noise_reachability/analyze_xvla_census.py", "noise_reachability/analyze_xvla_p3.py"),
                 ("deep_noise_search.py {COMMON}\"\n", "deep_noise_search.py {COMMON}\"\nSCENE = f\"cd {REPO} && {PY} -u noise_reachability/check_scene.py {COMMON}\"\n")))
md(census_cell("## 8. The noise adapter", kind="markdown"))
code(census_cell("CHECK_DONE = False\n"))
md(f"""
## 9. Harness, every session (task {p5.HARNESS_TASK} state {p5.HARNESS_STATE}); stops the run if it fails

3 `sampled` episodes must equal the census's in success and steps. Each of 3 `repeat` episodes must equal one of the first session's
two runs. A job with a mismatch runs once more (the L4's rendering can change an episode); of `repeat`, an episode passes if either
try matches. If the run still stops here, do not run the notebook again before the cause is known.
""")
code('''
HARNESS_DONE = False


def harness_job(session, name):
    out = f"{OUT_ROOT}/harness/session{session}/{name}"
    if name.startswith("base"):
        return f"{EVAL} --task_id {HARNESS_TASK} --init_states {HARNESS_STATE} --seeds {HARNESS_SEEDS} --output_dir {out}", 0
    return f"{SEARCH} --family repeat --task_id {HARNESS_TASK} --init_state {HARNESS_STATE} --noise_ids {HARNESS_IDS} --output_dir {out}", 0


def logs_ok(jobs):
    """X-VLA loads with strict=True, so a key mismatch exits non-zero; the logs are scanned anyway. run_episode prints
    control=absolute only after reading the simulator's arm controllers after the reset."""
    for name in jobs:
        text = Path(f"{OUT_ROOT}/logs/{name}.log").read_text()
        if re.search(r"Could not load|Missing key|Unexpected key|size mismatch", text, re.I):
            fail(f"X-VLA's weights did not load cleanly in {name}: see logs/{name}.log")
            return False
        episodes = re.findall(r"^\\[eval\\] base task .* control=(\\w+) ", text, re.M)
        if "_base_" in name and (len(episodes) < 3 or set(episodes) != {"absolute"}):
            fail(f"{name} did not run on absolute control: see logs/{name}.log")
            return False
    return True


if CHECK_DONE and not FAILURE:
    jobs = {f"harness{SESSION}_{j}": harness_job(SESSION, j) for j in HARNESS_JOBS}
    if run_stage("harness", jobs, len(jobs)) and logs_ok(jobs):
        r = sh(f"{ANALYZE} --gate harness --out {OUT_ROOT}/gate_harness.json", check=False, env=RUN_ENV)
        again = json.loads(Path(OUT_ROOT, "gate_harness.json").read_text())["retry_needed"] if r.stdout.startswith("{") else []
        jobs = {f"harness{s.removeprefix('session')}_{j}_retry": harness_job(s.removeprefix("session"), f"{j}_retry") for s, j in again}
        if jobs:
            print("the harness did not match in", again, "- its one second try:", flush=True)
        if not jobs or (run_stage("harness, second try", jobs, len(jobs)) and logs_ok(jobs)):
            r = sh(f"{ANALYZE} --gate harness --out {OUT_ROOT}/gate_harness.json", check=False, env=RUN_ENV)
            print(r.stdout[-3000:], r.stderr[-2000:])
            if r.returncode != 0:
                fail("the harness gate failed: the episodes did not repeat, or a file is damaged (then the last line above says what to delete)")
            else:
                HARNESS_DONE = True
''')
md("""
### Scene checks of the census's four states, before the long part

They are needed for the selection in step 12 anyway. Run here, they also show early that `check_scene.py` works on the real X-VLA
(`repeat` episodes ran in the harness).
""")
code(f'''
SCENES_DONE = False
if HARNESS_DONE and not FAILURE:
    jobs = {{}}
    for t, s in {[list(k) for k in q.CENSUS_RESISTANT]!r}:
        out = f"{{OUT_ROOT}}/p2/task_{{t}}/scene"
        if not Path(out, f"scene_state{{s}}.json").exists():
            jobs[f"scene_task{{t}}_state{{s}}"] = (f"{{SCENE}} --task_id {{t}} --init_state {{s}} --output_dir {{out}}", 0)
    if run_stage("scene checks of the census's states", jobs, {len(q.CENSUS_RESISTANT)}):
        missing = [k for k in {[list(k) for k in q.CENSUS_RESISTANT]!r} if not Path(OUT_ROOT, f"p2/task_{{k[0]}}/scene/scene_state{{k[1]}}.json").exists()]
        if missing:
            fail(f"the scene checks of {{missing}} wrote no result: investigate")
        else:
            SCENES_DONE = gate("scenes") is not None        # reads them: a cut-off file stops the run here
''')
md(f"## 10. P1: one sampled episode on states 30-49 of every task; gate >= {q.P1_MIN} of 200")
code(census_cell("P1 = None\n", ("if HARNESS_DONE and not FAILURE:", "if SCENES_DONE and not FAILURE:")))
md(f"## 11. Screen: `sampled`, {a.FIRST_N} episodes on every P1 failure, then {a.SECOND_N} more on every state at 0")
code(census_cell("DRAWS_DONE = False\n", ("if SLOW_DONE and not FAILURE:", "if P1 is not None and not FAILURE:"),
                 ('"census, first part"', '"screen, first part"'), ('"census, second part"', '"screen, second part"')))
md(f"""
## 12. Scene checks, in selection order, until {a.MAX_SELECTED} states pass or none is left

The census's four states and the new ones at 0 of 32, in rounds over the tasks. `check_scene.py`: a state whose scene moves between two
resets is passed over (on tasks 2, 3, 5, 8 and 9 the fixtures LIBERO places at random may move, nothing else).
""")
code('''
SELECTED = None
if DRAWS_DONE and not FAILURE:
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
        t, s = last_pending
        jobs = {f"scene_task{t}_state{s}": (f"{SCENE} --task_id {t} --init_state {s} --output_dir {OUT_ROOT}/p2/task_{t}/scene", 0)}
        if not run_stage(f"scene check {t}/{s}", jobs, 1):
            break
    if SELECTED is not None:
        print("eligible:", SELECTED["eligible"], "selected:", SELECTED["selected"], flush=True)
''')
md(f"## 13. The new resistant states again with their P1 seed and {c.SLOW_STEPS} steps (reported only)")
code('''
SLOW_DONE = False
if SELECTED is not None and not FAILURE:
    jobs = {}
    for key, seed in SELECTED["slow_seed"].items():
        t, s = key.split("/")
        out = f"{OUT_ROOT}/slow/task_{t}/state{s}"
        if not done(f"{out}/per_episode_base.csv", 1):
            jobs[f"slow_task{t}_state{s}"] = (f"{EVAL} --max_steps {SLOW_STEPS} --task_id {t} --init_states {s} "
                                              f"--seeds {seed} --output_dir {out}", 0)
    SLOW_DONE = run_stage("800-step reruns", jobs, len(SELECTED["slow_seed"]))
''')
md(f"## 14. The test: `repeat` and `sampled`, {a.B} episodes each on every selected state, in blocks of {a.BLOCK} (the arms interleaved)")
code(f'''
P3_DONE = False
if SLOW_DONE and not FAILURE:
    jobs, total = {{}}, 0
    selected = SELECTED["selected"] if len(SELECTED["selected"]) >= {a.MIN_SELECTED} else []
    if not selected:
        print(f"only {{len(SELECTED['selected'])}} selected states: the test is not run and nothing is read", flush=True)
    for b in range({a.B // a.BLOCK}):
        for t, s in selected:
            for arm in {list(a.ARMS)!r}:
                spec = SELECTED["blocks"][f"{{t}}/{{s}}"][b]
                total += 1
                out = f"{{OUT_ROOT}}/p3/task_{{t}}/{{arm}}/state{{s}}_block{{b}}"
                if not done(f"{{out}}/per_episode_{{arm}}_state{{s}}.csv", n_ids(spec)):
                    jobs[f"p3_{{arm}}_task{{t}}_state{{s}}_block{{b}}"] = (
                        f"{{SEARCH}} --family {{arm}} --task_id {{t}} --init_state {{s}} --noise_ids {{spec}} --output_dir {{out}}", 0)
    if run_stage("the test", jobs, total):
        r = sh(f"{{ANALYZE}} --out {{OUT_ROOT}}/xvla_p3_report.txt --table {{OUT_ROOT}}/xvla_p3_table.csv", check=False, env=RUN_ENV)
        print(r.stdout[-8000:], r.stderr[-3000:])
        if r.returncode != 0:
            fail("the analysis failed: the episodes are in the zip")
        else:
            P3_DONE = True
''')
md("## 15. Work left?")
code(census_cell("WORK REMAINS", ("elif CENSUS_DONE:", "elif P3_DONE:"), ("xvla_census_report.txt", "xvla_p3_report.txt"),
                 ('"CENSUS DONE: download xvla_census_results.zip;"', '"DONE: download xvla_p3_results.zip;"')))
md("## 16. Download")
code(census_cell("files.download", (f"{RUN_NAME} {RUN_NAME}_replays -x", f"{RUN_NAME} -x")
                 ).replace("xvla_census_results.zip", "xvla_p3_results.zip"))

nb = {"cells": cells, "metadata": census["metadata"], "nbformat": 4, "nbformat_minor": 5}
for cell in nb["cells"]:
    lines = cell["source"].split("\n")
    cell["source"] = [s + "\n" for s in lines[:-1]] + [lines[-1]]
OUT.write_text(json.dumps(nb, indent=1) + "\n")
print("wrote", OUT, len(cells), "cells")
