"""Builds noise_reachability/kaggle_broad_pilot.ipynb (run from the repo root).

    python noise_reachability/build_broad_pilot_notebook.py <commit> [output path]

"Broad distillation pilot" of README.md: search successes on generated layouts of tasks 0, 4, 6 and 8, collect as many
ordinary ones, train one adapter per arm and training seed, and evaluate all on the official states. Built as Stage 2
S4's builder: step 8's setup, resume and job cells, step 16's harness every session. Every number comes from
analyze_broad_pilot.py. Edit this builder, not the notebook.
"""
import json
import sys
from pathlib import Path

REPO = Path.cwd()
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_broad_pilot as a  # noqa: E402
import analyze_step16 as s16  # noqa: E402

REF = sys.argv[1] if len(sys.argv) > 1 else "SET_AFTER_COMMIT"
assert REF == "SET_AFTER_COMMIT" or len(REF) == 40, "the full commit is needed: the code cell pulls it by name"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "noise_reachability" / "kaggle_broad_pilot.ipynb"
step8 = json.load(open(REPO / "noise_reachability/kaggle_step8_resistant_states.ipynb"))


def step8_cell(marker):
    found = [c for c in step8["cells"] if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(found) == 1, marker
    return "".join(found[0]["source"])


SETTINGS = step8_cell("T_SESSION = time.time()")
old_ref = SETTINGS.split('REPO_REF = "')[1].split('"')[0]
assert SETTINGS.count(old_ref) == 1
SETTINGS = SETTINGS.replace(old_ref, REF)
SETTINGS = SETTINGS[:SETTINGS.index("# The protocol of README.md step 8")] + f'''# The protocol of README.md "Broad distillation pilot"; nothing here is meant to be edited. The analysis refuses anything else.
CHECKPOINT_REPO, CHECKPOINT_REVISION = "lerobot/smolvla_libero", "{a.CHECKPOINT_REVISION}"
TASKS, OTHER_TASKS = {list(a.TASKS)}, {list(a.OTHER_TASKS)}
N_ACTION_STEPS, FRAME_STRIDE = {a.N_ACTION_STEPS}, {a.FRAME_STRIDE}
LAYOUT_DIR, SHARED, ORDINARY = "{a.LAYOUT_DIR}", "{a.SHARED[0]}-{a.SHARED[-1]}", "{a.ORDINARY[0]}-{a.ORDINARY[-1]}"
FIRST_LAYOUTS = {[a.spec(a.part_of("first", a.SHARED, j)) for j in range(a.PARTS["first"])]!r}
TRAIN_TASK, TRAIN_TASK_IDS = {a.TRAIN_TASK}, "{a.TRAIN_TASK_IDS}"
TRAIN_SETTINGS = {a.TRAIN_SETTINGS!r}
ADAPTERS, POLICIES, S_POLICIES = {list(a.ADAPTERS)!r}, {list(a.POLICIES)!r}, {list(a.S_POLICIES)!r}
EVAL_SEEDS, EVAL_STATE_PARTS = "{a.EVAL_SEEDS}", {list(a.EVAL_STATE_PARTS)!r}
GUARD_SEED, GUARD_STATES = "{a.GUARD_SEED}", "{a.GUARD_STATES}"
HARNESS_TASK, HARNESS_STATE, HARNESS_SPEC = {s16.HARNESS_TASK}, {s16.HARNESS_STATE}, "{a.spec(s16.HARNESS_IDS)}"
MMAP_DIR = "/tmp/broad_pilot_images"   # training images, memory-mapped; not saved as output
OUT_NAME = "broad_pilot"
OUT_ROOT = f"/kaggle/working/{{OUT_NAME}}"
STOP_AT_H = 11.0                   # no new work after this many hours of the session; running jobs are stopped
TMP_GB = 30                        # free space in /tmp for the training images: about 21 GB expected, and a margin
GB_PER_JOB = 6                     # base policy + one episode in RAM per simulator process

''' + SETTINGS[SETTINGS.index("# Commits of the editable installs"):]
start, end = SETTINGS.index('print(f"step 8 at'), SETTINGS.index("def sh(cmd")
SETTINGS = SETTINGS[:start] + '''print(f"Broad distillation pilot at {REPO_REF}: adapters {ADAPTERS}, stop after {STOP_AT_H} h, output {OUT_ROOT}")


''' + SETTINGS[end:]
JOBS = step8_cell("def run_jobs(jobs")
JOBS = JOBS[:JOBS.index("SEARCH = f")]
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")})


md(f"""
# Broad distillation pilot: does SmolVLA improve on unseen states after training on searched successes? (Kaggle, 2 x T4)

"Broad distillation pilot" of `noise_reachability/README.md`. Searches a success on each of {len(a.SHARED)} generated layouts
of tasks 0, 4, 6 and 8 (arm S), collects as many ordinary first-draw successes (arm O), trains three adapters per arm and
evaluates them and the base on LIBERO's 50 official states per task, which no training episode uses.

**Needs no input in the first session. Run with Save & Run All (Accelerator: GPU T4 x2, Internet on).** Nothing needs
editing. **About 49 h (an estimate): five or six sessions.** While the last step says `WORK REMAINS`, add this version's
output as input (**Add Input > Your Work**, only the latest version of this notebook) and Save & Run All again. Step 6
must then print `RESUMING`.

Download from the Output tab at the end: `broad_pilot_results.zip`. The last version's output also holds the recordings
and the adapters: keep it.
""")
md("## 1. Settings")
code(SETTINGS)
md("## 2. Hardware")
code(step8_cell("JOBS = max(1"))
md("## 3. Code")
code(step8_cell("log -1 --format='%H %s'"))
md("""
## 4. Environment

The package versions of the local `lerobot_env` (as the earlier Kaggle notebooks). Takes several minutes.
""")
code(step8_cell("uv venv"))
md("## 5. Sanity checks, tests and the base checkpoint")
SANITY = step8_cell("RUN_ENV = dict(os.environ")
WHOLE_SUITE = 'sh(f"cd {REPO} && {PY} -m pytest tests/ -q -p no:cacheprovider", env=RUN_ENV)'
assert SANITY.count(WHOLE_SUITE) == 1
# every test file, in four processes: one process takes 22 minutes of every session
code(SANITY.replace(WHOLE_SUITE, '''PARTS = [sorted(glob.glob(f"{REPO}/tests/test_*.py"), key=os.path.getsize)[k::4] for k in range(4)]
tests = [subprocess.Popen([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", *part], cwd=REPO, env=RUN_ENV, text=True,
                          stdout=open(f"/tmp/tests{k}.log", "w"), stderr=subprocess.STDOUT) for k, part in enumerate(PARTS)]
codes = [p.wait() for p in tests]
for k, c in enumerate(codes):
    print(f"tests, part {k}: exit {c}:", Path(f"/tmp/tests{k}.log").read_text()[-3000 if c else -200:], flush=True)
assert codes == [0] * 4, f"tests failed: exit codes {codes}"'''))
md("## 6. Resume from an earlier version's output")
code(step8_cell("repo_commit.txt"))
md("## 7. Helpers: parallel jobs with resume and a deadline")
code(JOBS + r'''
free_gb = shutil.disk_usage("/tmp").free / 1e9            # now, not after the collection
print(f"/tmp has {free_gb:.0f} GB free, {TMP_GB} needed for the training images", flush=True)
assert free_gb >= TMP_GB, "too little space in /tmp for the training images"

LAYOUTS = f"cd {REPO} && {PY} -u noise_reachability/layout_search.py --policy_path {POLICY_PATH} --n_action_steps {N_ACTION_STEPS}"
SEARCH = f"cd {REPO} && {PY} -u noise_reachability/deep_noise_search.py --policy_path {POLICY_PATH} --n_action_steps {N_ACTION_STEPS}"
ANALYZE = f"cd {REPO} && {PY} -S noise_reachability/analyze_broad_pilot.py --root {OUT_ROOT}"

# this session's index: step 6 appends one line to repo_commit.txt per session (0 = the first)
SESSION = len(Path(OUT_ROOT, "repo_commit.txt").read_text().split()) - 1
print("session", SESSION, flush=True)


def sfbc(task):
    return f"cd {REPO} && {PY} -u self_filtered_bc/self_filtered_bc.py --task_id {task} --n_action_steps {N_ACTION_STEPS} --policy_path {POLICY_PATH}"


def count(spec):
    return sum(n_range(p) for p in spec.split(","))


def stage_done(name):
    return Path(OUT_ROOT, "stages", name).exists()


def run_stage(name, jobs, max_parallel=4):
    """True when every job has finished. A finished stage is marked, so a later session does not start it again; a job that
    failed stops the run; the deadline leaves work for a next version."""
    if stage_done(name):
        print(f"{name}: done", flush=True)
        return True
    print(f"{name}: {len(jobs)} jobs; {hours_left():.1f} h left", flush=True)
    if jobs and hours_left() <= 0:
        return False
    codes = run_jobs(jobs, max_parallel=max_parallel) if jobs else {}
    if failed(codes):
        fail(f"{name} failed: {failed(codes)}")
        return False
    if len(codes) != len(jobs) or any(c != 0 for c in codes.values()):
        return False
    os.makedirs(f"{OUT_ROOT}/stages", exist_ok=True)
    Path(OUT_ROOT, "stages", name).write_text(time.strftime("%Y-%m-%d %H:%M") + "\n")
    return True


def gate(which):
    """Run an analysis gate; its JSON (or {} for a gate without one), or None after fail()."""
    path = f"{OUT_ROOT}/gate_{which}.json"
    if sh(f"{ANALYZE} --gate {which} --out {path}", check=False, env=RUN_ENV).returncode != 0:
        fail(f"the {which} gate failed")
        return None
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def adapter_done(name):
    return Path(OUT_ROOT, "runs", name, "adapter", "run_config.json").exists()


def collect_cmd(stage, t, j, layouts, extra=""):
    return (f"{LAYOUTS} --stage {stage} --task_id {t} --layouts {layouts} --layout_file {REPO}/{LAYOUT_DIR}/task_{t}.npz "
            f"--output_dir {OUT_ROOT}/collect/{stage}/task_{t}/part{j} --frame_stride {FRAME_STRIDE}{extra}")


def two_gpus(commands):
    return {name: (cmd, k % 2) for k, (name, cmd) in enumerate(commands.items())}
''')
md("## 8. Fixed-noise wrapper checks on each task's real model (a few minutes); stop the run if they fail")
WRAPPER = step8_cell("CHECK_DONE = True")
assert WRAPPER.count("--n_action_steps {N_ACTION_STEPS}\",") == 1
# task 8: the init state does not fix the stove's pose, so the check on the environment seed is reported, not required (step 7)
code(WRAPPER.replace("--n_action_steps {N_ACTION_STEPS}\",", "--n_action_steps {N_ACTION_STEPS}\" + (\" --scene_varies\" if t == 8 else \"\"),"))
md(f"""
## 9. Harness, every session: step 16's 12 committed 7/38 episodes; stops the run if it fails

At least {s16.HARNESS_MIN_SAME} of the 12 must reproduce the committed rows exactly (success and number of steps). A session
whose harness fails or is incomplete must not be attached as input to the next one: stop and investigate (the stack changed).
""")
code('''
HARNESS_DONE = False
if CHECK_DONE and not FAILURE:
    cmd = (f"{SEARCH} --family repeat --task_id {HARNESS_TASK} --init_state {HARNESS_STATE} --noise_ids {HARNESS_SPEC} "
           f"--output_dir {OUT_ROOT}/harness/session{SESSION}")
    if run_stage(f"harness{SESSION}", {"harness": (cmd, 0)}):
        HARNESS_DONE = gate("harness") is not None
''')
md(f"""
## 10. Collection: first draws (and the layout gate), then the search on the layouts that failed, then the control

First draws on layouts {a.SHARED[0]}-{a.SHARED[-1]} must succeed in {a.FIRST_RATE[0]:.0%} to {a.FIRST_RATE[1]:.0%} of the episodes. Each failed layout then
gets up to {a.RETRIES} more sampled draws and, if still unsolved, up to {a.CONSTANTS} constant noises. The control draws once on each of
layouts {a.ORDINARY[0]}, {a.ORDINARY[0] + 1}, ... until it has as many solved layouts as the search. Successes are recorded.
""")
code('''
MATCHED = None
if HARNESS_DONE and not FAILURE:
    g = None
    if run_stage("first", two_gpus({f"first_task{t}_part{j}": collect_cmd("first", t, j, s)
                                    for t in TASKS for j, s in enumerate(FIRST_LAYOUTS)})):
        g = gate("first")
    for stage, after in (("retry", "retry"), ("constant", "constant")):
        if g is None:
            break
        todo = {f"{stage}_task{t}_part{j}": collect_cmd(stage, t, j, ",".join(map(str, part)))
                for t in TASKS for j, part in enumerate(g["layouts"][str(t)]) if part}
        g = gate(after) if run_stage(stage, two_gpus(todo)) else None
    if g is not None and run_stage("ordinary", two_gpus({
            f"ordinary_task{t}": collect_cmd("ordinary", t, 0, ORDINARY, f" --target {g['target'][str(t)]}")
            for t in TASKS if g["target"][str(t)]})):
        MATCHED = gate("match")
''')
md("## 11. The matched training data: one folder per arm (linked from the recordings by the gate's lists)")
code('''
DATA_READY = False
if MATCHED is not None and not FAILURE:
    for arm in ("S", "O"):
        d = Path("/tmp/train_data", arm, "episodes")
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        for x in MATCHED["train"][arm]:
            src = Path(OUT_ROOT, x["src"])
            if not src.exists():
                fail(f"recording missing: {src}")
                break
            os.symlink(src, d / x["name"])
        print(arm, len(list(d.glob("*.npz"))), "training episodes", flush=True)
    DATA_READY = not FAILURE
''')
md("""
## 12. Training: S0-S2 and O0-O2, one adapter each for tasks 0, 4, 6 and 8

Two adapters at a time, one per T4. A run starts only if the session can finish it (1.25 x the measured time plus 15
minutes); an unfinished run restarts from scratch in the next session.
""")
code('''
TIMING = Path(OUT_ROOT, "train_timing.json")
SETTING_FLAGS = " ".join(f"--{k} {v}" for k, v in TRAIN_SETTINGS.items())


def train_cmd(name):
    return (f"{sfbc(TRAIN_TASK)} --stage train --task_ids {TRAIN_TASK_IDS} --seed {name[1:]} {SETTING_FLAGS} "
            f"--mmap_dir {MMAP_DIR} --data_dir /tmp/train_data/{name[0]} --output_dir {OUT_ROOT}/runs/{name}")


if DATA_READY and not all(adapter_done(n) for n in ADAPTERS):
    # both arms' images uncompressed: two 256 x 256 RGB images per recorded frame, at most 260 frames per episode
    recordings = {x["src"] for arm in MATCHED["train"].values() for x in arm}
    need, free = len(recordings) * 260 * 2 * 256 * 256 * 3 / 1e9, shutil.disk_usage("/tmp").free / 1e9
    print(f"training images: {len(recordings)} recordings, at most {need:.0f} GB (about 60% of it expected) in {MMAP_DIR}; {free:.0f} GB free")
    if free < 0.7 * need:
        fail(f"/tmp has {free:.0f} GB free, the training images may need {need:.0f}")
if DATA_READY and not FAILURE and not TIMING.exists() and hours_left() > 0.5:
    cmd = train_cmd("S0").replace(f"--train_steps {TRAIN_SETTINGS['train_steps']}", "--train_steps 20")
    cmd = cmd.replace(f"{OUT_ROOT}/runs/S0", "/tmp/broad_pilot_timing") + " --log_every 5"
    r = sh(cmd, check=False, env=dict(RUN_ENV, CUDA_VISIBLE_DEVICES="0"))
    found = re.findall(r"sec_per_step=([0-9.]+)", r.stdout)
    if r.returncode != 0 or not found:
        fail("the training timing run failed")
    else:
        TIMING.write_text(json.dumps({"sec_per_step": float(found[-1]), "date": time.strftime("%Y-%m-%d %H:%M")}) + "\\n")
ready = [n for n in ADAPTERS if not adapter_done(n)] if DATA_READY and TIMING.exists() else []
if ready:
    TRAIN_NEEDS_H = 1.25 * TRAIN_SETTINGS["train_steps"] * json.loads(TIMING.read_text())["sec_per_step"] / 3600 + 0.25
    print(f"adapters to train: {ready}; a run starts only with more than {TRAIN_NEEDS_H:.2f} h left", flush=True)
    if TRAIN_NEEDS_H > STOP_AT_H - 1:
        fail("one training run does not fit in a session")
while ready and hours_left() > TRAIN_NEEDS_H and not FAILURE:
    batch, ready = ready[:2], ready[2:]
    for n in batch:
        shutil.rmtree(f"{OUT_ROOT}/runs/{n}", ignore_errors=True)   # an unfinished run restarts from scratch
    codes = run_jobs({f"train_{n}": (train_cmd(n), k) for k, n in enumerate(batch)}, max_parallel=2)
    if failed(codes):
        fail(f"training failed: {failed(codes)}")
print("adapters done:", [n for n in ADAPTERS if adapter_done(n)])
''')
md("## 13. Evaluation on the official states, and on S's hard training layouts: the base and every adapter that is ready")
code('''
def eval_cmd(policy, t, out, states, seeds, other=0):
    lora = "" if policy == "base" else f" --lora_dir {OUT_ROOT}/runs/{policy}/adapter --lora_other_tasks {other}"
    return (f"{sfbc(t)} --stage eval --eval_policies {'base' if policy == 'base' else 'lora'}{lora} --eval_seeds {seeds} "
            f"--eval_init_states {states} --eval_output_dir {out} --output_dir {out} --max_episodes_per_process 10")


def trained_cmd(policy, t, layouts):
    lora = "" if policy == "base" else f" --lora_dir {OUT_ROOT}/runs/{policy}/adapter"
    return (f"{LAYOUTS} --stage trained --record 0 --task_id {t} --layouts {layouts} --layout_file {REPO}/{LAYOUT_DIR}/task_{t}.npz "
            f"--output_dir {OUT_ROOT}/trained/{policy}/task_{t}{lora}")


EVALUATED = []
if DATA_READY and not FAILURE:
    for policy in POLICIES:
        if policy != "base" and not adapter_done(policy) or FAILURE:
            continue
        todo = {f"eval_{policy}_task{t}_part{j}": eval_cmd(policy, t, f"{OUT_ROOT}/eval/{policy}/task_{t}/part{j}", s, EVAL_SEEDS)
                for t in TASKS for j, s in enumerate(EVAL_STATE_PARTS)}
        if policy in S_POLICIES:
            todo |= {f"trained_{policy}_task{t}": trained_cmd(policy, t, ",".join(map(str, MATCHED["trained"][str(t)])))
                     for t in TASKS if MATCHED["trained"][str(t)]}
        if run_stage(f"evaluation_{policy}", two_gpus(todo)):
            EVALUATED.append(policy)
print("evaluated:", EVALUATED)
''')
md("## 14. The other six tasks (only if test 1 passes), then the analysis")
code('''
ALL_DONE = False
if EVALUATED == POLICIES and not FAILURE:
    g = gate("main")
    if g is not None:
        todo = {f"guard_{p}_task{t}": eval_cmd(p, t, f"{OUT_ROOT}/guard/{p}/task_{t}", GUARD_STATES, GUARD_SEED, other=1)
                for p in S_POLICIES for t in OTHER_TASKS} if g["test1_passes"] else {}
        ALL_DONE = run_stage("guard", two_gpus(todo))
if ALL_DONE and not FAILURE:
    if sh(f"{ANALYZE} --out {OUT_ROOT}/broad_pilot_report.txt", check=False, env=RUN_ENV).returncode != 0:
        fail("the analysis failed: the episodes are in the zip")
''')
md("## 15. Files for the repo, and whether work is left")
code('''
sh(f"cd '{OUT_ROOT}' && rm -f /kaggle/working/broad_pilot_results.zip && zip -q -r /kaggle/working/broad_pilot_results.zip . -x '*.npz' '*.safetensors' '*.pt'")
sh(f"du -h /kaggle/working/broad_pilot_results.zip; du -sh {OUT_ROOT}")
print(f"session time used: {(time.time() - T_SESSION) / 3600:.1f} h")
if FAILURE:
    raise RuntimeError(FAILURE)
print("PILOT DONE: download broad_pilot_results.zip" if ALL_DONE else
      "WORK REMAINS: add this version's output as input and Save & Run All again")
''')

nb = {"cells": cells, "metadata": step8["metadata"], "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    lines = c["source"].split("\n")
    c["source"] = [x + "\n" for x in lines[:-1]] + [lines[-1]]
OUT.write_text(json.dumps(nb, indent=1) + "\n")
print("wrote", OUT, len(cells), "cells")
