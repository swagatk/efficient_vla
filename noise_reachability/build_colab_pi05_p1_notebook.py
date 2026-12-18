"""Builds noise_reachability/colab_pi05_p1.ipynb (run from the repo root).

    python noise_reachability/build_colab_pi05_p1_notebook.py <commit> [output path]

P1 of README "Second VLA: pi0.5, P1" on a Colab L4: a harness every session (3 sampled episodes; the first session runs
them twice, two processes at once), then pi0.5's 300 P1 episodes. Output on Google Drive in one fixed folder, so a
session that ends is resumed by running the notebook again. The code, environment, sanity and job cells are the Colab
T4 check's, as in the pi0 notebooks. States, seeds and gates are analyze_pi05_p1.py's. Edit this builder, not the
notebook.
"""
import inspect
import json
import sys
from pathlib import Path

REPO = Path.cwd()
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_pi05_p1 as p  # noqa: E402
import analyze_pi0_timing as timing  # noqa: E402

REF = sys.argv[1] if len(sys.argv) > 1 else "SET_AFTER_COMMIT"
assert REF == "SET_AFTER_COMMIT" or len(REF) == 40, "the full commit is needed: the code cell pulls it by name"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "noise_reachability" / "colab_pi05_p1.ipynb"
t4 = json.load(open(REPO / "noise_reachability/colab_t4_check.ipynb"))
RUN_NAME = "run1"
N_EPISODES = len(p.TASKS) * len(p.P1_STATES)


def t4_cell(marker):
    found = ["".join(c["source"]) for c in t4["cells"] if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(found) == 1, marker
    return found[0]


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


P1_JOBS = {t: (f"{p.P1_STATES[0]}-{p.P1_STATES[-1]}", str(p.p1_seed(t))) for t in p.TASKS}
SETTINGS = t4_cell("T_SESSION = time.time()")
SETTINGS = swap(SETTINGS, SETTINGS.split('REPO_REF = "')[1].split('"')[0], REF)
SETTINGS = SETTINGS[:SETTINGS.index("# The check of README.md")] + f'''# P1 of README.md "Second VLA: pi0.5, P1"; nothing here is meant to be edited. The analysis refuses anything else.
CHECKPOINT_REPO, CHECKPOINT_REVISION = "lerobot/pi05_libero_finetuned_v044", "{p.POLICY_REVISION}"
TOKENIZER_REPO, TOKENIZER_REVISION = "google/paligemma-3b-pt-224", "35e4f46485b4d07967e7e9935bc3786aad50687c"   # gated: the HF_TOKEN secret's account must have accepted its licence
N_ACTION_STEPS = 10
GPU_TYPE = "{p.GPU}"                    # every episode on one GPU type
HARNESS_TASK, HARNESS_STATE, HARNESS_SEEDS = {p.HARNESS_TASK}, {p.HARNESS_STATE}, "{p.HARNESS_SEEDS}"
P1_JOBS = {P1_JOBS!r}   # {{task: (init states, its one seed)}}
DRIVE_DIR = "/content/drive/MyDrive/efficient_vla_runs/pi05_p1"
OUT_ROOT = f"{{DRIVE_DIR}}/{RUN_NAME}"      # one folder for every session of this run: a new session resumes it
STOP_AT_H = 22.0                   # no new work after this many hours of the session; running jobs are stopped

''' + SETTINGS[SETTINGS.index("# Commits of the editable installs"):]
SETTINGS = SETTINGS[:SETTINGS.index('print(f"Colab')] + f'''print(f"pi0.5 P1 at {{REPO_REF}}: {{CHECKPOINT_REPO}} on a Colab {{GPU_TYPE}}; harness 3 episodes (task {p.HARNESS_TASK} "
      f"state {p.HARNESS_STATE}, twice in the first session); P1 {N_EPISODES} episodes (tasks 0-9 x states 0-29, seed 71000 + task), "
      f"gate >= {p.P1_MIN}; n_action_steps {{N_ACTION_STEPS}}, 520 steps; stop after {{STOP_AT_H}} h; output {{OUT_ROOT}}")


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
# pi0.5 P1: base rate and failed states on LIBERO-10 (Colab L4)

P1 of `noise_reachability/README.md`, "Second VLA: pi0.5, P1": one sampled episode of `lerobot/pi05_libero_finetuned_v044`
on states 0-29 of every task, the same seeds as pi0's P1 (gate: at least {p.P1_MIN} of {N_EPISODES}). Every session first
runs a harness of 3 episodes; the first session runs them twice at once, and they must repeat.

**Before running:** Runtime > Change runtime type > **L4 GPU** (nothing else is accepted), High-RAM if offered; the
`HF_TOKEN` secret with notebook access (as for pi0). **Run all.**

**One session should be enough** (under 3 h, an estimate). Results are written to Google Drive
(`MyDrive/efficient_vla_runs/pi05_p1/{RUN_NAME}`) as they come. If the session ends or disconnects, open the notebook again,
set the L4 runtime and **Run all**: it resumes (step 6 prints `RESUMING`). Do not start two sessions at once. Step 10
says whether work remains.

Download from step 11: `pi05_p1_results.zip` (also in the Drive folder).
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
assert PARALLEL >= 2, "the first session's harness runs two processes at once: High-RAM is needed"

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
nowhere. The first session with a harness that remains runs it twice (`a` and `b`); later sessions run `a` only.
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


def harness_complete(d, jobs):
    return all(len(read_csv(Path(d, j, "per_episode_base.csv"))) >= 3 for j in jobs)


kept = []
for d in sorted(Path(OUT_ROOT, "harness").glob("session*"), key=lambda q: int(q.name.removeprefix("session"))):
    k = int(d.name.removeprefix("session"))
    if k < SESSION and not harness_complete(d, ["a", "b"] if not kept else ["a"]):
        print("set aside an unfinished harness:", d.name, flush=True)
        d.rename(d.parent / f"_aborted_session{k}")
    elif k < SESSION:
        kept.append(k)
HARNESS_JOBS = ["a"] if kept else ["a", "b"]   # the first kept session ran both; this one is the first if none is kept
print("harness jobs this session:", HARNESS_JOBS, flush=True)
''')
md("## 7. Helpers: parallel jobs with resume and a deadline")
code(HELPERS + '''
RENAME = "--rename_map '{}'"
COMMON = f"--policy_path {POLICY_PATH} {RENAME} --n_action_steps {N_ACTION_STEPS}"
EVAL = f"cd {REPO} && {PY} -u noise_reachability/eval_noise_selection.py --policies base {COMMON}"
ANALYZE = f"cd {REPO} && {PY} -S noise_reachability/analyze_pi05_p1.py --root {OUT_ROOT}"


def n_ids(spec):
    return sum(int(q.split("-")[1]) - int(q.split("-")[0]) + 1 if "-" in q else 1 for q in spec.split(","))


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
''')
md("""
## 8. Harness, every session: 3 sampled episodes (task 5 state 0) through P1's program; stops the run if they differ

The first session runs them twice at once (`a` and `b`), which must agree in success and steps; every later session's `a`
must agree with the first. Each process must also report that pi0.5's weights loaded with every key (lerobot
only warns otherwise). A failed harness stops the run: do not run the notebook again before the cause is known.
""")
code('''
HARNESS_DONE = False
if not FAILURE:
    out = f"{OUT_ROOT}/harness/session{SESSION}"
    jobs = {f"harness{SESSION}_{j}": (f"{EVAL} --task_id {HARNESS_TASK} --init_states {HARNESS_STATE} --seeds {HARNESS_SEEDS} "
                                      f"--output_dir {out}/{j}", 0)
            for j in HARNESS_JOBS if not done(f"{out}/{j}/per_episode_base.csv", 3)}
    harness_ok = run_stage("harness", jobs, len(HARNESS_JOBS))
    # lerobot loads a checkpoint whose keys it cannot match with random weights and only prints a warning: every
    # harness process of this session must report a clean load
    for name in jobs if harness_ok else []:
        text = Path(f"{OUT_ROOT}/logs/{name}.log").read_text()
        if "All keys loaded successfully!" not in text or re.search(r"Could not load|Missing keys|Unexpected keys", text):
            fail(f"pi0.5's weights did not load cleanly in {name}: see logs/{name}.log")
            harness_ok = False
            break
    if harness_ok:
        r = sh(f"{ANALYZE} --gate harness --out {OUT_ROOT}/gate_harness.json", check=False, env=RUN_ENV)
        print(r.stdout[-3000:], r.stderr[-2000:])
        if r.returncode != 0:
            fail("the harness gate failed: the episodes did not repeat (or a record is wrong); investigate")
        else:
            HARNESS_DONE = True
''')
md(f"## 9. P1: one sampled episode on states 0-29 of every task (eval_noise_selection `base`); gate >= {p.P1_MIN} of {N_EPISODES}")
code('''
P1_DONE = False
if HARNESS_DONE and not FAILURE:
    jobs = {}
    for t, (states, seed) in P1_JOBS.items():
        out = f"{OUT_ROOT}/p1/task_{t}"
        if not done(f"{out}/per_episode_base.csv", n_ids(states)):
            jobs[f"p1_task{t}"] = (f"{EVAL} --task_id {t} --init_states {states} --seeds {seed} --output_dir {out}", 0)
    if run_stage("P1", jobs, len(P1_JOBS)):
        r = sh(f"{ANALYZE} --out {OUT_ROOT}/pi05_p1_report.txt", check=False, env=RUN_ENV)
        print(r.stdout[-5000:], r.stderr[-3000:])
        if r.returncode != 0:
            fail("the analysis failed: the episodes are in the zip")
        else:
            P1_DONE = True
''')
md("## 10. Work left?")
code('''
if FAILURE:
    print("FAILED:", FAILURE)
elif P1_DONE:
    reading = [x for x in Path(OUT_ROOT, "pi05_p1_report.txt").read_text().splitlines() if x.startswith("READING")]
    print("P1 DONE: download pi05_p1_results.zip;", reading[0])
else:
    print("WORK REMAINS: open the notebook again, L4 runtime, Run all (it resumes)")
''')
md("## 11. Download")
code('''
sh(f"cd '{OUT_ROOT}' && zip -q -r /content/pi05_p1_results.zip . -x '*.npz' '*.mp4'")
sh(f"du -h /content/pi05_p1_results.zip; du -sh '{OUT_ROOT}'")
print(f"session time used: {(time.time() - T_SESSION) / 3600:.1f} h")
from google.colab import files
files.download("/content/pi05_p1_results.zip")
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
