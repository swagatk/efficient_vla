"""Builds noise_reachability/colab_smolvla_census.ipynb (run from the repo root).

    python noise_reachability/build_colab_smolvla_census_notebook.py <commit> [output path]

README "Diagnostic: SmolVLA's census on pi0's rule" on a Colab L4: P1's base rate, the screen of every P1 failure and the
scene checks, P3's `repeat` and `sampled` episodes on the selected states; pi0's notebook (build_colab_pi0_main_notebook)
with SmolVLA's checkpoint and rename map, no gated tokenizer, the screen without a cap, and a harness that checks
repeatability within the run (first session: a and b at once; later sessions: a, equal to the first). Output on Google
Drive in one fixed folder, resumed by running the notebook again. States, ids and flags are analyze_smolvla_census.py's;
the notebook reads them from its gates. Edit this builder, not the notebook.
"""
import inspect
import json
import sys
from pathlib import Path

REPO = Path.cwd()
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_pi0_main as a  # noqa: E402
import analyze_smolvla_census as m  # noqa: E402

REF = sys.argv[1] if len(sys.argv) > 1 else "SET_AFTER_COMMIT"
assert REF == "SET_AFTER_COMMIT" or len(REF) == 40, "the full commit is needed: the code cell pulls it by name"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "noise_reachability" / "colab_smolvla_census.ipynb"
t4 = json.load(open(REPO / "noise_reachability/colab_t4_check.ipynb"))
RUN_NAME = "run1"
GB_PER_JOB = 6               # host RAM per SmolVLA process (the Colab T4 check's figure)
GPU_MIB_PER_JOB = 3_000      # GPU memory per SmolVLA process: an estimate (pi0 took 9,659 MiB, SmolVLA is ~1/6 its size)
MAX_PARALLEL = 4


def choose_parallel(gpu_mib: float, ram_available_gb: float) -> int:
    """SmolVLA processes that fit at once: by GPU memory (95% of it) and host RAM (2 GB kept free), 1 to MAX_PARALLEL."""
    by_gpu = int(0.95 * gpu_mib // GPU_MIB_PER_JOB)
    by_ram = int((ram_available_gb - 2) // GB_PER_JOB)
    return max(1, min(MAX_PARALLEL, by_gpu, by_ram))


def t4_cell(marker):
    found = ["".join(c["source"]) for c in t4["cells"] if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(found) == 1, marker
    return found[0]


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


P1_JOBS = {t: (f"{a.P1_STATES[0]}-{a.P1_STATES[-1]}", str(a.p1_seed(t))) for t in a.TASKS}
SETTINGS = t4_cell("T_SESSION = time.time()")
SETTINGS = swap(SETTINGS, SETTINGS.split('REPO_REF = "')[1].split('"')[0], REF)
SETTINGS = SETTINGS[:SETTINGS.index("# The check of README.md")] + f'''# README.md "Diagnostic: SmolVLA's census on pi0's rule"; nothing here is meant to be edited. The analysis refuses anything else.
CHECKPOINT_REPO, CHECKPOINT_REVISION = "lerobot/smolvla_libero", "{m.POLICY_REVISION}"
RENAME_MAP = {json.dumps(m.RENAME_MAP)!r}   # SmolVLA's cameras (the programs' default), passed explicitly
N_ACTION_STEPS = 10
GPU_TYPE = "{m.GPU}"                    # pi0's and pi0.5's GPU; fixed-noise episodes differ between GPU types
CHECK_TASK = 0                     # check_step5a on task 0 (task 5's caddy and task 8's stove move with the seed)
HARNESS_TASK, HARNESS_STATE, HARNESS_IDS, HARNESS_SEEDS = {m.HARNESS_TASK}, {m.HARNESS_STATE}, "{a.ids_spec(m.HARNESS_IDS)}", "{m.HARNESS_SEEDS}"
P1_JOBS = {P1_JOBS!r}   # {{task: (init states, its one seed)}}
DRIVE_DIR = "/content/drive/MyDrive/efficient_vla_runs/smolvla_census"
OUT_ROOT = f"{{DRIVE_DIR}}/{RUN_NAME}"      # one folder for every session of this run: a new session resumes it
STOP_AT_H = 22.0                   # no new work after this many hours of the session; running jobs are stopped

''' + SETTINGS[SETTINGS.index("# Commits of the editable installs"):]
SETTINGS = SETTINGS[:SETTINGS.index('print(f"Colab')] + f'''print(f"SmolVLA census at {{REPO_REF}}: {{CHECKPOINT_REPO}} on a Colab {{GPU_TYPE}}; P1 {len(a.TASKS) * len(a.P1_STATES)} episodes "
      f"(gate {m.P1_MIN}-{m.P1_MAX}), screen of every P1 failure (second part on at most {m.MAX_SECOND}), P3 {len(a.ARMS)} arms x {a.B} "
      f"episodes on up to {a.MAX_SELECTED} states; stop after {{STOP_AT_H}} h; output {{OUT_ROOT}}")


''' + SETTINGS[SETTINGS.index("def sh(cmd"):]
PARALLEL_RULE = (f"GB_PER_JOB, GPU_MIB_PER_JOB, MAX_PARALLEL = {GB_PER_JOB}, {GPU_MIB_PER_JOB}, {MAX_PARALLEL}\n\n\n"
                 + inspect.getsource(choose_parallel) + "\n\n")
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
# SmolVLA's census on pi0's rule: which failed states survive 32 sampled draws, and does constant noise solve them? (Colab L4)

`noise_reachability/README.md`, "Diagnostic: SmolVLA's census on pi0's rule". P1: one sampled episode on states 0-29 of
every task (gate: {m.P1_MIN}-{m.P1_MAX} of 300). Screen: every P1 failure with sampled noise (8, then 24 more on at most
{m.MAX_SECOND} at 0 of 8), the states at 0 of 32 checked for a fixed scene, up to {a.MAX_SELECTED} selected. P3: {a.B}
`repeat` and {a.B} `sampled` episodes on each selected state. Every session first runs the harness (repeatability
within the run).

**Before running:** Runtime > Change runtime type > **L4 GPU** (nothing else is accepted), High-RAM if offered; the
`HF_TOKEN` secret with notebook access (as for pi0). **Run all.**

**Several sessions may be needed** (at most about 11 h of episodes plus loading, an upper bound; expected much less).
Results are written to Google Drive (`MyDrive/efficient_vla_runs/smolvla_census/{RUN_NAME}`) as they come. If the
session ends or disconnects, open the notebook again, set the L4 runtime and **Run all**: it resumes where it stopped
(step 6 prints `RESUMING`). Do not start two sessions at once. Step 14 says whether work remains.

Download from step 15: `smolvla_census_results.zip` (also in the Drive folder).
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
      f"{PARALLEL} SmolVLA process(es) at once")

from google.colab import drive, userdata
drive.mount("/content/drive")
os.makedirs(f"{OUT_ROOT}/logs", exist_ok=True)
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")   # the cells below pass it on in the environment; never printed
''')
md("## 3. Code")
code(t4_cell("log -1 --format='%H %s'"))
md("## 4. Environment (the package versions of the Kaggle runs; several minutes)")
code(t4_cell("uv venv"))
md("## 5. Sanity checks, tests and SmolVLA's checkpoint")
code(SANITY)
md("""
## 6. Resume: one commit for every session; a harness a dead session left unfinished is set aside

`repo_commit.txt` gets one line per session; every line must be this notebook's commit. A session that died inside its
harness leaves an unfinished `harness/session<k>`: it is renamed `harness/_aborted_session<k>`, and its episodes count
nowhere.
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


def harness_files(xs):
    """The harness files of a session that runs ``xs`` (a, and b too in the first kept session)."""
    return [f"base_{x}/per_episode_base.csv" for x in xs] + [f"repeat_{x}/per_episode_repeat_state{HARNESS_STATE}.csv" for x in xs]


def harness_complete(d, xs):
    return all(len(read_csv(Path(d, f))) >= 3 for f in harness_files(xs))


def read_csv(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


kept = []
for d in sorted(Path(OUT_ROOT, "harness").glob("session*"), key=lambda q: int(q.name.removeprefix("session"))):
    k = int(d.name.removeprefix("session"))
    if k < SESSION and not harness_complete(d, ("a",) if kept else ("a", "b")):
        print("set aside an unfinished harness:", d.name, flush=True)
        d.rename(d.parent / f"_aborted_session{k}")
    elif k < SESSION:
        kept.append(k)
HARNESS_XS = ("a",) if kept else ("a", "b")   # the first kept session runs both; this one is the first if none is kept
print("harness jobs this session:", HARNESS_XS, flush=True)
''')
md("## 7. Helpers: parallel jobs with resume and a deadline")
code(HELPERS + '''
RENAME = f"--rename_map '{RENAME_MAP}'"
COMMON = f"--policy_path {POLICY_PATH} {RENAME} --n_action_steps {N_ACTION_STEPS}"
SEARCH = f"cd {REPO} && {PY} -u noise_reachability/deep_noise_search.py {COMMON}"
EVAL = f"cd {REPO} && {PY} -u noise_reachability/eval_noise_selection.py --policies base {COMMON}"
SCENE = f"cd {REPO} && {PY} -u noise_reachability/check_scene.py {COMMON}"
ANALYZE = f"cd {REPO} && {PY} -S noise_reachability/analyze_smolvla_census.py --root {OUT_ROOT}"


def n_ids(spec):
    return sum(int(p.split("-")[1]) - int(p.split("-")[0]) + 1 if "-" in p else 1 for p in spec.split(","))


def done(path, n):
    return len(read_csv(path)) >= n


def run_stage(name, jobs, total):
    """True when the stage has no work left: a job that failed stops the run, the deadline leaves work for a next session."""
    print(f"{name}: {len(jobs)} of {total} jobs to run; {hours_left():.1f} h left", flush=True)
    if not jobs:
        return True
    if hours_left() <= 0:
        return False
    codes = run_jobs(jobs, max_parallel=PARALLEL)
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
        fail(f"the {which} gate failed: investigate before spending more")
        return None
    return json.loads(Path(path).read_text())
''')
md("## 8. The fixed-noise wrapper check on SmolVLA (task 0), every session; stops the run if it fails")
code('''
r = sh(f"cd {REPO} && {PY} -u noise_reachability/check_step5a.py --task_id {CHECK_TASK} {COMMON}", check=False, env=RUN_ENV)
Path(OUT_ROOT, f"check_step5a_session{SESSION}.txt").write_text(r.stdout[-20000:] + r.stderr[-5000:])
CHECK_DONE = r.returncode == 0
if not CHECK_DONE:
    fail("check_step5a failed on SmolVLA")
''')
md("""
## 9. Harness, every session: task 5 state 0, 3 sampled episodes through P1's program and 3 `repeat` ones through P3's

The first session runs each twice, two processes at once (`a`, `b`), which must agree in success and steps; a later
session runs `a` only, equal to the first session's `a` (if the first session died inside its harness and was set
aside, the next one runs both). A session whose harness fails stops: do not run the notebook
again before the cause is known (the stack or the GPU changed).
""")
code('''
HARNESS_DONE = False
if CHECK_DONE and not FAILURE:
    out = f"{OUT_ROOT}/harness/session{SESSION}"
    jobs = {}
    for x in HARNESS_XS:
        if not done(f"{out}/base_{x}/per_episode_base.csv", 3):
            jobs[f"harness{SESSION}_base_{x}"] = (f"{EVAL} --task_id {HARNESS_TASK} --init_states {HARNESS_STATE} "
                                                  f"--seeds {HARNESS_SEEDS} --output_dir {out}/base_{x}", 0)
        if not done(f"{out}/repeat_{x}/per_episode_repeat_state{HARNESS_STATE}.csv", 3):
            jobs[f"harness{SESSION}_repeat_{x}"] = (f"{SEARCH} --family repeat --task_id {HARNESS_TASK} --init_state "
                                                    f"{HARNESS_STATE} --noise_ids {HARNESS_IDS} --output_dir {out}/repeat_{x}", 0)
    if run_stage("harness", jobs, len(harness_files(HARNESS_XS))):
        HARNESS_DONE = gate("harness") is not None
''')
md(f"## 10. P1: one sampled episode on states 0-29 of every task (eval_noise_selection `base`); gate {m.P1_MIN}-{m.P1_MAX} of 300")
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
md(f"## 11. Screen: `sampled`, {a.FIRST_N} episodes on every P1 failure, then {a.SECOND_N} more on the first {m.MAX_SECOND} at 0")
code('''
SCREEN_DONE = False
if P1 is not None and not FAILURE:
    def screen_jobs(part, states, ids):
        jobs = {}
        for t, s in states:
            out = f"{OUT_ROOT}/p2/task_{t}/screen{part}/state{s}"
            spec = ids[f"{t}/{s}"]
            if not done(f"{out}/per_episode_sampled_state{s}.csv", n_ids(spec)):
                jobs[f"screen{part}_task{t}_state{s}"] = (f"{SEARCH} --family sampled --task_id {t} --init_state {s} "
                                                          f"--noise_ids {spec} --output_dir {out}", 0)
        return jobs
    screen = [tuple(k) for k in P1["screen"]]
    if run_stage("screen, first part", screen_jobs(1, screen, P1["screen1"]), len(screen)):
        second = gate("second")
        if second is not None:
            states = [tuple(k) for k in second["second"]]
            print("second part:", states, flush=True)
            SCREEN_DONE = run_stage("screen, second part", screen_jobs(2, states, P1["screen2"]), len(states))
''')
md(f"""
## 12. Scene checks, in selection order, until {a.MAX_SELECTED} eligible states pass or none is left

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
md(f"## 13. P3: `repeat` and `sampled`, {a.B} episodes each on every selected state, in blocks of {a.BLOCK} (the arms interleaved)")
code('''
P3_DONE = False
if SELECTED is not None and not FAILURE and len(SELECTED["selected"]) < ''' + str(a.MIN_SELECTED) + ''':
    print(f"only {len(SELECTED['selected'])} selected states: P3 is not run and nothing is read", flush=True)
    P3_DONE = sh(f"{ANALYZE} --out {OUT_ROOT}/smolvla_census_report.txt", check=False, env=RUN_ENV).returncode == 0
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
    if P3_DONE and sh(f"{ANALYZE} --out {OUT_ROOT}/smolvla_census_report.txt --table {OUT_ROOT}/smolvla_census_table.csv",
                      check=False, env=RUN_ENV).returncode != 0:
        fail("the analysis failed: the episodes are in the zip")
''')
md("## 14. Work left?")
code('''
if FAILURE:
    print("FAILED:", FAILURE)
elif P3_DONE:
    print("CENSUS DONE: download smolvla_census_results.zip")
else:
    print("WORK REMAINS: open the notebook again, L4 runtime, Run all (it resumes)")
''')
md("## 15. Download")
code('''
sh(f"cd '{OUT_ROOT}' && zip -q -r /content/smolvla_census_results.zip . -x '*.npz'")
sh(f"du -h /content/smolvla_census_results.zip; du -sh '{OUT_ROOT}'")
print(f"session time used: {(time.time() - T_SESSION) / 3600:.1f} h")
from google.colab import files
files.download("/content/smolvla_census_results.zip")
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
