"""Builds noise_reachability/colab_pi05_main.ipynb (run from the repo root).

    python noise_reachability/build_colab_pi05_main_notebook.py <commit> [output path]

P2 and P3 of README "Second VLA: pi0.5, P2 and P3" on a Colab L4: every session first the harness (check_step5a on
task 0, P1's 3 harness episodes again, 3 `repeat` episodes, twice in the first session), then P2's screen and scene
checks, then P3's `repeat` and `sampled` episodes on the selected states. Output on Google Drive in one fixed folder, so
a session that ends is resumed by running the notebook again. The code, environment, sanity and job cells are the
Colab T4 check's, as in the pi0 and pi0.5 P1 notebooks. States, ids and gates are analyze_pi05_main.py's; the notebook
reads them from its gates. Edit this builder, not the notebook.
"""
import inspect
import json
import sys
from pathlib import Path

REPO = Path.cwd()
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_pi05_main as m  # noqa: E402
import analyze_pi0_main as a  # noqa: E402
import analyze_pi0_timing as timing  # noqa: E402

REF = sys.argv[1] if len(sys.argv) > 1 else "SET_AFTER_COMMIT"
assert REF == "SET_AFTER_COMMIT" or len(REF) == 40, "the full commit is needed: the code cell pulls it by name"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "noise_reachability" / "colab_pi05_main.ipynb"
t4 = json.load(open(REPO / "noise_reachability/colab_t4_check.ipynb"))
RUN_NAME = "run1"
N_SCREEN = len(m.screen_order())


def t4_cell(marker):
    found = ["".join(c["source"]) for c in t4["cells"] if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(found) == 1, marker
    return found[0]


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


SETTINGS = t4_cell("T_SESSION = time.time()")
SETTINGS = swap(SETTINGS, SETTINGS.split('REPO_REF = "')[1].split('"')[0], REF)
SETTINGS = SETTINGS[:SETTINGS.index("# The check of README.md")] + f'''# P2 and P3 of README.md "Second VLA: pi0.5, P2 and P3"; nothing here is meant to be edited. The analysis refuses anything else.
CHECKPOINT_REPO, CHECKPOINT_REVISION = "lerobot/pi05_libero_finetuned_v044", "{m.p.POLICY_REVISION}"
TOKENIZER_REPO, TOKENIZER_REVISION = "google/paligemma-3b-pt-224", "35e4f46485b4d07967e7e9935bc3786aad50687c"   # gated: the HF_TOKEN secret's account must have accepted its licence
N_ACTION_STEPS = 10
GPU_TYPE = "{m.p.GPU}"                    # P1 ran on it; fixed-noise episodes differ between GPU types
CHECK_TASK = 0                     # check_step5a on task 0 (task 5's caddy and task 8's stove move with the seed)
HARNESS_TASK, HARNESS_STATE, HARNESS_IDS, HARNESS_SEEDS = {m.HARNESS_TASK}, {m.HARNESS_STATE}, "{a.ids_spec(m.HARNESS_IDS)}", "{m.HARNESS_SEEDS}"
DRIVE_DIR = "/content/drive/MyDrive/efficient_vla_runs/pi05_main"
OUT_ROOT = f"{{DRIVE_DIR}}/{RUN_NAME}"      # one folder for every session of this run: a new session resumes it
STOP_AT_H = 22.0                   # no new work after this many hours of the session; running jobs are stopped

''' + SETTINGS[SETTINGS.index("# Commits of the editable installs"):]
SETTINGS = SETTINGS[:SETTINGS.index('print(f"Colab')] + f'''print(f"pi0.5 P2-P3 at {{REPO_REF}}: {{CHECKPOINT_REPO}} on a Colab {{GPU_TYPE}}; harness: check_step5a task {{CHECK_TASK}}, "
      f"3 base + 3 repeat episodes (task {m.HARNESS_TASK} state {m.HARNESS_STATE}; repeat twice in the first session); P2 screen of "
      f"{N_SCREEN} P1 failures ({a.FIRST_N} + {a.SECOND_N} sampled), up to {a.MAX_SELECTED} selected; P3 {len(a.ARMS)} arms x {a.B} "
      f"episodes if at least {a.MIN_SELECTED} selected; n_action_steps {{N_ACTION_STEPS}}, 520 steps; stop after {{STOP_AT_H}} h; output {{OUT_ROOT}}")


''' + SETTINGS[SETTINGS.index("def sh(cmd"):]
PARALLEL_RULE = (f"GB_PER_JOB, GPU_MIB_PER_JOB, MAX_PARALLEL = {timing.GB_PER_JOB}, {timing.GPU_MIB_PER_JOB}, "
                 f"{timing.MAX_PARALLEL}\n\n\n" + inspect.getsource(timing.choose_parallel) + "\n\n")
SANITY = t4_cell("RUN_ENV = dict(os.environ")
SANITY = swap(SANITY, 'Path(OUT_ROOT, "environment.json")', 'Path(OUT_ROOT, f"environment_{int(T_SESSION)}.json")')
HELPERS = t4_cell("def run_jobs(jobs")
HELPERS = HELPERS[:HELPERS.index("MAIN = ")].rstrip() + "\n"
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")})


md(f"""
# pi0.5 P2-P3: does constant noise found by search solve states where pi0.5 fails 32 of 32? (Colab L4)

P2 and P3 of `noise_reachability/README.md`, "Second VLA: pi0.5, P2 and P3". P2: the {N_SCREEN} states pi0.5 failed in
P1 (committed) screened with sampled noise ({a.FIRST_N}, then {a.SECOND_N} more), the states at 0 of 32 checked for a
fixed scene, up to {a.MAX_SELECTED} selected. P3: {a.B} `repeat` and {a.B} `sampled` episodes on each selected state,
only if at least {a.MIN_SELECTED} are selected. Every session first runs the harness, which must pass.

**Before running:** Runtime > Change runtime type > **L4 GPU** (nothing else is accepted), High-RAM if offered; the
`HF_TOKEN` secret with notebook access (as for P1). **Run all.**

**Two sessions are likely** (at most about 11 h with two processes at once, an estimate; about 5 h if P3 does not
run). Results are written to Google Drive (`MyDrive/efficient_vla_runs/pi05_main/{RUN_NAME}`) as they come. If the
session ends or disconnects, open the notebook again, set the L4 runtime and **Run all**: it resumes (step 6 prints
`RESUMING`). Do not start two sessions at once. Step 13 says whether work remains.

Download from step 14: `pi05_main_results.zip` (also in the Drive folder).
""")
md("## 1. Settings")
code(SETTINGS)
md("## 2. GPU (an L4 only), RAM, Drive and the Hugging Face token")
code(PARALLEL_RULE + '''
smi = sh("nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader")
gpus = [line.split(", ") for line in smi.stdout.strip().splitlines()]
assert len(gpus) == 1 and gpus[0][0] == GPU_TYPE, f"GPU {gpus}: set the runtime type to {GPU_TYPE}"
CUDA_DRIVER = float(re.search(r"CUDA Version: ([0-9.]+)", sh("nvidia-smi").stdout).group(1))
avail_gb = int(re.search(r"MemAvailable:\\s+(\\d+)", open("/proc/meminfo").read()).group(1)) / 1e6
PARALLEL = choose_parallel(float(gpus[0][1].split()[0]), avail_gb)
print(f"{gpus}, driver supports CUDA {CUDA_DRIVER}; {os.cpu_count()} CPU cores; {avail_gb:.0f} GB RAM available; "
      f"{PARALLEL} pi0.5 process(es) at once")
assert PARALLEL >= 2, "the first session's harness runs two repeat processes at once: High-RAM is needed"

from google.colab import drive, userdata
drive.mount("/content/drive")
os.makedirs(f"{OUT_ROOT}/logs", exist_ok=True)
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")   # the cells below pass it on in the environment; never printed
''')
md("## 3. Code")
code(t4_cell("log -1 --format='%H %s'"))
md("## 4. Environment (the package versions of the Kaggle runs; several minutes)")
code(t4_cell("uv venv"))
md("## 5. Sanity checks, tests, pi0.5's checkpoint (7.5 GB) and its tokenizer")
code(SANITY + '''
sh(f"""{PY} -c "from transformers import AutoTokenizer; print('tokenizer ok', len(AutoTokenizer.from_pretrained('{TOKENIZER_REPO}', revision='{TOKENIZER_REVISION}')))" """, env=RUN_ENV)
# lerobot loads the tokenizer at its latest revision: stop if that is no longer the pinned one
r = sh(f"""{PY} -c "from huggingface_hub import HfApi; print(HfApi().model_info('{TOKENIZER_REPO}').sha)" """, env=RUN_ENV)
assert r.stdout.split()[-1] == TOKENIZER_REVISION, f"{TOKENIZER_REPO} is now at {r.stdout.split()[-1]}, not {TOKENIZER_REVISION}"
Path(OUT_ROOT, f"tokenizer_{int(T_SESSION)}.txt").write_text(r.stdout.split()[-1] + "\\n")   # the revision checked this session
# the checkpoint's preprocessor must name the pinned tokenizer (pi0.5 builds its prompt from it)
pre = json.load(open(Path(POLICY_PATH, "policy_preprocessor.json")))
names = [s["config"].get("tokenizer_name") for s in pre["steps"] if s["registry_name"] == "tokenizer_processor"]
assert names == [TOKENIZER_REPO], f"the checkpoint's tokenizer is {names}"
''')
md("""
## 6. Resume: one commit for every session; a harness a dead session left unfinished is set aside

`repo_commit.txt` gets one line per session; every line must be this notebook's commit. A session that died inside its
harness leaves an unfinished `harness/session<k>`: it is renamed `harness/_aborted_session<k>`, and its episodes count
nowhere. A harness that failed (its check or its episodes) leaves a `FAILED` file: then the notebook stops here, on
every later run, until the cause is known. The first session with a harness that remains runs the repeat episodes
twice (`repeat_a`, `repeat_b`, at once); later sessions run `repeat_a` only.
""")
code('''
head = sh(f"git -C {REPO} log -1 --format='%H'").stdout.strip()
assert head == REPO_REF, f"the code is at {head}, not {REPO_REF}"
commits_file = Path(OUT_ROOT, "repo_commit.txt")
earlier = commits_file.read_text().split() if commits_file.exists() else []
assert all(c == REPO_REF for c in earlier), f"{OUT_ROOT} was run at {set(earlier)}: a new run needs a new folder"
SESSION = len(earlier)
with open(commits_file, "a") as f:
    f.write(REPO_REF + "\\n")
print("RESUMING" if SESSION else "NEW RUN", "- session", SESSION, flush=True)


def read_csv(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


HARNESS_FILES = {"base": "base/per_episode_base.csv", "repeat_a": f"repeat_a/per_episode_repeat_state{HARNESS_STATE}.csv",
                 "repeat_b": f"repeat_b/per_episode_repeat_state{HARNESS_STATE}.csv"}


def harness_complete(d, jobs):
    check = Path(d, "check_step5a.txt")
    return check.exists() and "[check] all passed" in check.read_text().splitlines() \\
        and all(len(read_csv(Path(d, HARNESS_FILES[j]))) >= 3 for j in jobs)


marks = sorted(str(q.parent.name) for q in Path(OUT_ROOT, "harness").glob("*/FAILED"))
assert not marks, (f"the harness failed in {marks} (see its FAILED file): the run stops until the cause is known; "
                   "a new run needs a new folder")
kept = []
for d in sorted(Path(OUT_ROOT, "harness").glob("session*"), key=lambda q: int(q.name.removeprefix("session"))):
    k = int(d.name.removeprefix("session"))
    if k < SESSION and not harness_complete(d, ["repeat_a", "repeat_b", "base"] if not kept else ["repeat_a", "base"]):
        print("set aside an unfinished harness:", d.name, flush=True)
        d.rename(d.parent / f"_aborted_session{k}")
    elif k < SESSION:
        kept.append(k)
# the repeat jobs first: in the first session repeat_a and repeat_b start together, in two processes at once
HARNESS_JOBS = ["repeat_a", "base"] if kept else ["repeat_a", "repeat_b", "base"]
print("harness jobs this session:", HARNESS_JOBS, flush=True)
''')
md("## 7. Helpers: parallel jobs with resume, a deadline and the weight-load guard")
code(HELPERS + '''
RENAME = "--rename_map '{}'"
COMMON = f"--policy_path {POLICY_PATH} {RENAME} --n_action_steps {N_ACTION_STEPS}"
SEARCH = f"cd {REPO} && {PY} -u noise_reachability/deep_noise_search.py {COMMON}"
EVAL = f"cd {REPO} && {PY} -u noise_reachability/eval_noise_selection.py --policies base {COMMON}"
SCENE = f"cd {REPO} && {PY} -u noise_reachability/check_scene.py {COMMON}"
STEP5A = f"cd {REPO} && {PY} -u noise_reachability/check_step5a.py --task_id {CHECK_TASK} {COMMON}"
ANALYZE = f"cd {REPO} && {PY} -S noise_reachability/analyze_pi05_main.py --root {OUT_ROOT}"
BAD_LOAD = r"Could not load|Missing keys|Unexpected keys"


def loaded_cleanly(text):
    """lerobot loads a checkpoint whose keys it cannot match with random weights and only prints a warning."""
    return "All keys loaded successfully!" in text and not re.search(BAD_LOAD, text)


def n_ids(spec):
    return sum(int(q.split("-")[1]) - int(q.split("-")[0]) + 1 if "-" in q else 1 for q in spec.split(","))


def done(path, n):
    return len(read_csv(path)) >= n


def run_stage(name, jobs, total):
    """True when the stage has no work left: a job that failed, or one whose weights did not load cleanly, stops the
    run; the deadline leaves work for a next session."""
    print(f"{name}: {len(jobs)} of {total} jobs to run; {hours_left():.1f} h left", flush=True)
    if not jobs:
        return True
    if hours_left() <= 0:
        return False
    codes = run_jobs(jobs, max_parallel=PARALLEL)
    if failed(codes):
        fail(f"{name} failed: {failed(codes)}")
        return False
    for job, c in codes.items():
        if c == 0 and not loaded_cleanly(Path(f"{OUT_ROOT}/logs/{job}.log").read_text()):
            fail(f"pi0.5's weights did not load cleanly in {job}: see logs/{job}.log")
            return False
    return all(c == 0 for c in codes.values()) and len(codes) == len(jobs)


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
md("""
## 8. The fixed-noise wrapper check on pi0.5 (task 0), every session; stops the run if it fails

`check_step5a.py`: the base's own noise, fixed, must give its chunk bit for bit through the wrapper, and a fixed noise
must repeat and reach every inference. This is the first run of the fixed-noise wrapper on pi0.5.
""")
code('''
HARNESS_DIR = f"{OUT_ROOT}/harness/session{SESSION}"
CHECK_DONE = False
if hours_left() > 0:                     # out of time: no check, and the run is resumed in a new session
    os.makedirs(HARNESS_DIR, exist_ok=True)
    r = sh(STEP5A, check=False, env=RUN_ENV)
    Path(HARNESS_DIR, "check_step5a.txt").write_text(r.stdout[-20000:] + r.stderr[-5000:])
    CHECK_DONE = r.returncode == 0 and loaded_cleanly(r.stdout + r.stderr)
    if not CHECK_DONE:
        fail("check_step5a failed on pi0.5 (or its weights did not load cleanly): see harness/session*/check_step5a.txt")
        Path(HARNESS_DIR, "FAILED").write_text(FAILURE + "\\n")   # a later run stops at step 6, not set aside
''')
md("""
## 9. Harness, every session: P1's 3 harness episodes again, and 3 `repeat` episodes; all must repeat

The base episodes must equal P1 run 1's (committed); the first session runs the repeat episodes twice at once, which
must agree, and every later session's must agree with the first. A failed harness stops the run: do not run the
notebook again before the cause is known.
""")
code('''
HARNESS_DONE = False
if CHECK_DONE and not FAILURE:
    jobs = {}
    for j in HARNESS_JOBS:
        if done(f"{HARNESS_DIR}/{HARNESS_FILES[j]}", 3):
            continue
        if j == "base":
            cmd = f"{EVAL} --task_id {HARNESS_TASK} --init_states {HARNESS_STATE} --seeds {HARNESS_SEEDS} --output_dir {HARNESS_DIR}/base"
        else:
            cmd = (f"{SEARCH} --family repeat --task_id {HARNESS_TASK} --init_state {HARNESS_STATE} --noise_ids {HARNESS_IDS} "
                   f"--output_dir {HARNESS_DIR}/{j}")
        jobs[f"harness{SESSION}_{j}"] = (cmd, 0)
    if run_stage("harness", jobs, len(HARNESS_JOBS)):
        HARNESS_DONE = gate("harness") is not None
    if FAILURE:                          # a failed job, weight load or gate: a later run stops at step 6
        Path(HARNESS_DIR, "FAILED").write_text(FAILURE + "\\n")
''')
md(f"## 10. P2 screen: `sampled`, {a.FIRST_N} episodes on each of the {N_SCREEN} P1 failures, then {a.SECOND_N} more on every state at 0")
code('''
SCREEN_DONE = False
if HARNESS_DONE and not FAILURE:
    SCREEN = gate("screen")

    def screen_jobs(part, states, ids):
        jobs = {}
        for t, s in states:
            out = f"{OUT_ROOT}/p2/task_{t}/screen{part}/state{s}"
            spec = ids[f"{t}/{s}"]
            if not done(f"{out}/per_episode_sampled_state{s}.csv", n_ids(spec)):
                jobs[f"screen{part}_task{t}_state{s}"] = (f"{SEARCH} --family sampled --task_id {t} --init_state {s} "
                                                          f"--noise_ids {spec} --output_dir {out}", 0)
        return jobs
    if SCREEN is not None:
        screen = [tuple(k) for k in SCREEN["screen"]]
        if run_stage("screen, first part", screen_jobs(1, screen, SCREEN["screen1"]), len(screen)):
            second = gate("second")
            if second is not None:
                states = [tuple(k) for k in second["second"]]
                print("second part:", states, flush=True)
                SCREEN_DONE = run_stage("screen, second part", screen_jobs(2, states, SCREEN["screen2"]), len(states))
''')
md(f"""
## 11. Scene checks, in selection order, until {a.MAX_SELECTED} eligible states pass or none is left

`check_scene.py`: a state whose scene moves between two resets is passed over (on tasks 2, 3, 5, 8 and 9 the fixtures
LIBERO places at random may move, nothing else).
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
        jobs = {f"scene_task{t}_state{s}": (f"{SCENE} --task_id {t} --init_state {s} --output_dir {OUT_ROOT}/p2/task_{t}/scene", 0)
                for t, s in todo[start:start + PARALLEL]}
        if not run_stage("scene checks", jobs, len(jobs)):
            break
    if SELECTED is not None:
        print("eligible:", SELECTED["eligible"], "selected:", SELECTED["selected"], flush=True)
''')
md(f"## 12. P3: `repeat` and `sampled`, {a.B} episodes each on every selected state, in blocks of {a.BLOCK} (the arms interleaved)")
code('''
P3_DONE = False
REPORT = f"{OUT_ROOT}/pi05_report.txt"
if SELECTED is not None and not FAILURE and len(SELECTED["selected"]) < ''' + str(a.MIN_SELECTED) + ''':
    print(f"only {len(SELECTED['selected'])} selected states: P3 is not run and nothing is read", flush=True)
    P3_DONE = True
elif SELECTED is not None and not FAILURE:
    jobs, total = {}, 0
    selected = [tuple(k) for k in SELECTED["selected"]]
    for b in range(''' + str(a.B // a.BLOCK) + '''):
        for t, s in selected:
            for arm in ''' + repr(list(a.ARMS)) + ''':
                spec = SELECTED["blocks"][f"{t}/{s}"][b]
                total += 1
                out = f"{OUT_ROOT}/p3/task_{t}/{arm}/state{s}_block{b}"
                if not done(f"{out}/per_episode_{arm}_state{s}.csv", n_ids(spec)):
                    jobs[f"p3_{arm}_task{t}_state{s}_block{b}"] = (
                        f"{SEARCH} --family {arm} --task_id {t} --init_state {s} --noise_ids {spec} --output_dir {out}", 0)
    P3_DONE = run_stage("P3", jobs, total)
if P3_DONE and not FAILURE:
    r = sh(f"{ANALYZE} --out {REPORT} --table {OUT_ROOT}/pi05_table.csv", check=False, env=RUN_ENV)
    if r.returncode != 0:
        fail("the analysis failed: the episodes are in the zip")
''')
md("## 13. Work left?")
code('''
if FAILURE:
    print("FAILED:", FAILURE)
elif P3_DONE:
    reading = [x for x in Path(REPORT).read_text().splitlines() if x.startswith("READING")]
    print("P2-P3 DONE: download pi05_main_results.zip;", reading[0])
else:
    print("WORK REMAINS: open the notebook again, L4 runtime, Run all (it resumes)")
''')
md("## 14. Download")
code('''
sh(f"cd '{OUT_ROOT}' && zip -q -r /content/pi05_main_results.zip . -x '*.npz' '*.mp4'")
sh(f"du -h /content/pi05_main_results.zip; du -sh '{OUT_ROOT}'")
print(f"session time used: {(time.time() - T_SESSION) / 3600:.1f} h")
from google.colab import files
files.download("/content/pi05_main_results.zip")
if FAILURE:
    raise RuntimeError(FAILURE)
''')

metadata = json.loads(json.dumps(t4["metadata"]))
if "colab" in metadata:
    metadata["colab"]["gpuType"] = "L4"
nb = {"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    lines = c["source"].split("\n")
    c["source"] = [x + "\n" for x in lines[:-1]] + [lines[-1]]
OUT.write_text(json.dumps(nb, indent=1) + "\n")
print("wrote", OUT, len(cells), "cells")
