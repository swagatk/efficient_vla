"""Builds noise_reachability/kaggle_stage2_s4_offset_distillation.ipynb (run from the repo root).

    python noise_reachability/build_stage2_s4_notebook.py <commit> [output path]

Stage 2 S4 of README.md (do constant-offset successes distil as constant-noise successes do?): replay and record every
committed offset and noise success on the 8 states, match them per state (the replay gate writes the training lists),
train one multi-task LoRA per arm and training seed, then evaluate the base and the six adapters with sampled noise.
Built as Stage 2 S3's builder (settings, hardware, code, environment, sanity, resume, job and wrapper-check cells from
step 8's notebook, step 16's harness every session) with step 10's training and evaluation cells. The replay jobs and
the evaluation design are analyze_stage2_s4.py's. Edit this builder, not the notebook.
"""
import json
import sys
from pathlib import Path

REPO = Path.cwd()
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_stage2_s4 as a  # noqa: E402
import analyze_step16 as s16  # noqa: E402

REF = sys.argv[1] if len(sys.argv) > 1 else "SET_AFTER_COMMIT"
assert REF == "SET_AFTER_COMMIT" or len(REF) == 40, "the full commit is needed: the code cell pulls it by name"
OUT = (Path(sys.argv[2]) if len(sys.argv) > 2
       else REPO / "noise_reachability" / "kaggle_stage2_s4_offset_distillation.ipynb")
step8 = json.load(open(REPO / "noise_reachability/kaggle_step8_resistant_states.ipynb"))


def step8_cell(marker):
    found = [c for c in step8["cells"] if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(found) == 1, marker
    return "".join(found[0]["source"])


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


JOBS_LIST = a.replay_jobs()
N_REPLAYS = sum(len(a.ids_of(j["ids"])) for j in JOBS_LIST)
EVAL_STATES = {t: a.ids_spec(a.task_states(t)) for t in a.TASKS}
N_EVAL = len(a.POLICIES) * len(a.eval_keys())
ADAPTERS = [p for p in a.POLICIES if p != "base"]

SETTINGS = step8_cell("T_SESSION = time.time()")
SETTINGS = swap(SETTINGS, SETTINGS.split('REPO_REF = "')[1].split('"')[0], REF)
SETTINGS = SETTINGS[:SETTINGS.index("# The protocol of README.md step 8")] + f'''# The protocol of README.md "Stage 2 S4"; nothing here is meant to be edited. The analysis refuses anything else.
CHECKPOINT_REPO, CHECKPOINT_REVISION = "lerobot/smolvla_libero", "{a.CHECKPOINT_REVISION}"
TASKS = {list(a.TASKS)}                 # the wrapper checks run on each
N_ACTION_STEPS = {a.N_ACTION_STEPS}
REPLAY_JOBS = {JOBS_LIST!r}   # analyze_stage2_s4.replay_jobs(): one recorded search per arm, task, state and offset scale
FRAME_STRIDE = {a.FRAME_STRIDE}
TRAIN_TASK, TRAIN_TASK_IDS = {a.TRAIN_TASK}, "{a.TRAIN_TASK_IDS}"
TRAIN_SETTINGS = {a.TRAIN_SETTINGS!r}
ADAPTERS = {ADAPTERS!r}   # arm and training seed
POLICIES = {list(a.POLICIES)!r}
EVAL_STATES = {EVAL_STATES!r}   # per task: its trained states
EVAL_SEED_PARTS = {list(a.EVAL_SEED_PARTS)!r}
TRAIN_NEEDS_H = 3.8                # before the timing check: no training run starts with less time left
HARNESS_TASK, HARNESS_STATE, HARNESS_SPEC = {s16.HARNESS_TASK}, {s16.HARNESS_STATE}, "{a.ids_spec(s16.HARNESS_IDS)}"
OUT_NAME = "stage2_s4"
OUT_ROOT = f"/kaggle/working/{{OUT_NAME}}"
STOP_AT_H = 11.0                   # no new work after this many hours of the session; running jobs are stopped
GB_PER_JOB = 6                     # base policy + one episode in RAM per simulator process

''' + SETTINGS[SETTINGS.index("# Commits of the editable installs"):]
start = SETTINGS.index('print(f"step 8 at')
end = SETTINGS.index("def sh(cmd")
SETTINGS = SETTINGS[:start] + f'''print(f"Stage 2 S4 at {{REPO_REF}}: replay {N_REPLAYS} successes in {len(JOBS_LIST)} recorded searches, match per state, "
      f"train {len(ADAPTERS)} multi-task adapters, evaluate {len(a.POLICIES)} policies x {len(a.eval_keys())} episodes "
      f"({N_EVAL}); stop after {{STOP_AT_H}} h, output {{OUT_ROOT}}")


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
# noise_reachability Stage 2 S4: do constant-offset successes distil as constant-noise successes do? (Kaggle, 2 x T4)

"Stage 2 S4" of `noise_reachability/README.md`. Replays and records {N_REPLAYS} committed successes on step 18's 8
resistant states (constant-offset ones for arm O, constant-noise ones for arm N), keeps the same number per state in
both arms, trains one multi-task LoRA per arm and training seed (step 10's update), then evaluates the base and the six
adapters with sampled noise and no offset ({N_EVAL} episodes). Step 16's 12-episode harness runs first in every
session.

**Needs no input on the first session. Run with Save & Run All (Accelerator: GPU T4 x2, Internet on).** Nothing
needs editing. The wrapper checks and the harness run first; a failure stops the run.

**About 19 h (an estimate): two or three sessions.** If step 15 says work remains, add this version's output as input
(**Add Input > Your Work**, only the latest version of this notebook) and Save & Run All again. Step 6 must then print
`RESUMING`.

Download from the Output tab: `stage2_s4_results.zip`.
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
code(JOBS + """
SEARCH = f"cd {REPO} && {PY} -u noise_reachability/deep_noise_search.py --policy_path {POLICY_PATH} --n_action_steps {N_ACTION_STEPS}"
ANALYZE = f"cd {REPO} && {PY} -S noise_reachability/analyze_stage2_s4.py --root {OUT_ROOT}"
MAIN = f"{REPO}/self_filtered_bc/self_filtered_bc.py"


def ids_of(spec):
    out = []
    for p in spec.split(","):
        lo, hi = (p.split("-") + [p])[:2]
        out += list(range(int(lo), int(hi) + 1))
    return out


def sfbc(task):
    return f"cd {REPO} && {PY} -u {MAIN} --task_id {task} --n_action_steps {N_ACTION_STEPS} --policy_path {POLICY_PATH}"


# this session's index: step 6 appends one line to repo_commit.txt per session (0 = the first)
SESSION = len(Path(OUT_ROOT, "repo_commit.txt").read_text().split()) - 1
print("session", SESSION, flush=True)


def done(path, spec):
    return len(read_csv(path)) >= len(ids_of(spec))


def run_stage(name, jobs, total, max_parallel=4):
    \"\"\"True when the stage has no work left: a job that failed stops the run, the deadline leaves work for a next version.\"\"\"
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
    \"\"\"Run an analysis gate; its JSON (or {} for a gate without one), or None after fail().\"\"\"
    path = f"{OUT_ROOT}/gate_{which}.json"
    r = sh(f"{ANALYZE} --gate {which} --out {path}", check=False, env=RUN_ENV)
    print(r.stdout[-3000:], r.stderr[-2000:])
    if r.returncode != 0:
        fail(f"the {which} gate failed")
        return None
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def adapter_done(name):
    return Path(OUT_ROOT, "runs", name, "adapter", "run_config.json").exists()


def replay_dir(job):
    tail = "" if job["arm"] == "N" else f"_offset{job['scale']:g}"
    return f"{OUT_ROOT}/replay/{job['arm']}/task_{job['task']}/state{job['state']}{tail}"


def replay_label(job):
    return "repeat" if job["arm"] == "N" else f"sampled_offset{job['scale']:g}"
""")

md("## 8. Fixed-noise wrapper checks on each task's real model (a few minutes); stop the run if they fail")
code(CHECK)

md(f"""
## 9. Harness, every session: step 16's 12 committed 7/38 episodes; stops the run if it fails

At least {s16.HARNESS_MIN_SAME} of the 12 must reproduce the committed rows exactly (success and number of steps), in
every session, before any other episode of that session. The analysis reads every session's harness, so a session
whose harness fails or is incomplete must not be attached as input to the next one: stop and investigate (the stack changed).
""")
code("""
HARNESS_DONE = False
if CHECK_DONE and not FAILURE:
    out = f"{OUT_ROOT}/harness/session{SESSION}"
    jobs = {}
    if not done(f"{out}/per_episode_repeat_state{HARNESS_STATE}.csv", HARNESS_SPEC):
        jobs["harness"] = (f"{SEARCH} --family repeat --task_id {HARNESS_TASK} --init_state {HARNESS_STATE} "
                           f"--noise_ids {HARNESS_SPEC} --output_dir {out}", 0)
    if run_stage("harness", jobs, 1):
        HARNESS_DONE = gate("harness") is not None
""")

md(f"""
## 10. Replay and record every committed success; match per state (at least {a.MIN_MATCHED} per arm)

Offset successes replay with their offset (`--action_offset_scale`) and are recorded with it; noise successes with their
noise. Only successful replays are saved; the gate keeps, per state, the same number in both arms and writes the
training lists to `gate_replay.json`.
""")
code("""
MATCHED = None
if HARNESS_DONE and not FAILURE:
    jobs = {}
    for j in REPLAY_JOBS:
        out = replay_dir(j)
        if not done(f"{out}/per_episode_{replay_label(j)}_state{j['state']}.csv", j["ids"]):
            offset = "" if j["arm"] == "N" else f" --action_offset_scale {j['scale']:g}"
            family = "repeat" if j["arm"] == "N" else "sampled"
            jobs[f"replay_{j['arm']}_task{j['task']}_state{j['state']}{offset.replace(' --action_offset_scale ', '_c')}"] = (
                f"{SEARCH} --family {family}{offset} --task_id {j['task']} --init_state {j['state']} --noise_ids {j['ids']} "
                f"--output_dir {out} --record_dir {out}/record --frame_stride {FRAME_STRIDE} --record_successes_only 1",
                len(jobs) % 2)
    if run_stage("replay", jobs, len(REPLAY_JOBS)):
        MATCHED = gate("replay")
""")

md("## 11. The matched training data: one folder per arm (copied from the replays by the gate's lists)")
code("""
DATA_READY = False
if MATCHED is not None and not FAILURE:
    for arm in ("O", "N"):
        d = Path(OUT_ROOT, "train_data", arm, "episodes")
        d.mkdir(parents=True, exist_ok=True)
        want = {x["name"]: Path(OUT_ROOT, x["src"]) for x in MATCHED["train"][arm]}
        extra = [p.name for p in d.glob("*.npz") if p.name not in want]
        if extra:
            fail(f"train_data/{arm} holds files not on the list: {extra[:3]}")
        for name, src in want.items():
            if not (d / name).exists():
                shutil.copy2(src, d / name)
        print(arm, len(list(d.glob("*.npz"))), "training episodes", flush=True)
    DATA_READY = not FAILURE
""")

md("""
## 12. Training: O0-O2 and N0-N2, one multi-task adapter each (tasks 0, 4, 6, 7)

Two adapters at a time, one per T4. A run starts only if the session can finish it (1.25 x the measured time plus 10
minutes); an unfinished run restarts from scratch in the next session.
""")
code('''
TIMING = Path(OUT_ROOT, "train_timing.json")
SETTING_FLAGS = " ".join(f"--{k} {v}" for k, v in TRAIN_SETTINGS.items())
if DATA_READY and not TIMING.exists() and hours_left() > 0.5:
    r = sh(f"{sfbc(TRAIN_TASK)} --stage train --task_ids {TRAIN_TASK_IDS} --seed 0 --selection success "
           f"--data_dir {OUT_ROOT}/train_data/N --train_steps 20 --batch_size {TRAIN_SETTINGS['batch_size']} "
           f"--log_every 5 --val_every 1000 --output_dir /tmp/s4_train_timing",
           check=False, env=dict(RUN_ENV, CUDA_VISIBLE_DEVICES="0"))
    found = re.findall(r"sec_per_step=([0-9.]+)", r.stdout)
    if r.returncode != 0 or not found:
        fail("the training timing run failed")
    else:
        TIMING.write_text(json.dumps({"sec_per_step": float(found[-1]), "date": time.strftime("%Y-%m-%d %H:%M")}) + "\\n")
if TIMING.exists():
    TRAIN_NEEDS_H = 1.25 * TRAIN_SETTINGS["train_steps"] * json.loads(TIMING.read_text())["sec_per_step"] / 3600 + 10 / 60
print(f"a training run starts only with more than {TRAIN_NEEDS_H:.2f} h left")


def train_cmd(name):
    return (f"{sfbc(TRAIN_TASK)} --stage train --task_ids {TRAIN_TASK_IDS} --seed {name[1:]} {SETTING_FLAGS} "
            f"--data_dir {OUT_ROOT}/train_data/{name[0]} --output_dir {OUT_ROOT}/runs/{name}")


ready = [n for n in ADAPTERS if not adapter_done(n)] if DATA_READY else []
print("adapters to train now:", ready or "none", flush=True)
while ready and hours_left() > TRAIN_NEEDS_H and not FAILURE:
    batch, ready = ready[:2], ready[2:]
    for n in batch:
        shutil.rmtree(f"{OUT_ROOT}/runs/{n}", ignore_errors=True)   # an unfinished run restarts from scratch
    codes = run_jobs({f"train_{n}": (train_cmd(n), k) for k, n in enumerate(batch)}, max_parallel=2)
    if failed(codes):
        fail(f"training failed: {failed(codes)}")
    for n in batch:
        lines = open(f"{OUT_ROOT}/logs/train_{n}.log").read().splitlines()
        print(n, [l for l in lines if "training episodes" in l or "training frames" in l or "peak GPU" in l])
DONE_ADAPTERS = [n for n in ADAPTERS if adapter_done(n)]
print("adapters done:", DONE_ADAPTERS)
''')

md("## 13. Evaluation with sampled noise and no offset: the base and every adapter that is ready")
code('''
def eval_out(policy, t, j):
    return f"{OUT_ROOT}/eval/{policy}/task_{t}/part{j}"


def eval_cmd(policy, t, j):
    common = (f"{sfbc(t)} --stage eval --eval_seeds {EVAL_SEED_PARTS[j]} --eval_init_states {EVAL_STATES[t]} "
              f"--eval_output_dir {eval_out(policy, t, j)} --max_episodes_per_process 10")
    if policy == "base":
        return f"{common} --eval_policies base"
    return f"{common} --eval_policies lora --lora_dir {OUT_ROOT}/runs/{policy}/adapter --output_dir {OUT_ROOT}/runs/{policy}"


def part_size(t, j):
    return len(ids_of(EVAL_SEED_PARTS[j])) * len(ids_of(EVAL_STATES[t]))


def eval_rows(policy):
    name = "base" if policy == "base" else "lora"
    return [r for t in TASKS for j in range(len(EVAL_SEED_PARTS))
            for r in read_csv(f"{eval_out(policy, t, j)}/per_episode_{name}.csv")]


N_PER_POLICY = sum(part_size(t, j) for t in TASKS for j in range(len(EVAL_SEED_PARTS)))
jobs, k = {}, 0
if HARNESS_DONE and not FAILURE:
    for policy in POLICIES:
        if policy != "base" and not adapter_done(policy):
            continue
        name = "base" if policy == "base" else "lora"
        for t in TASKS:
            for j in range(len(EVAL_SEED_PARTS)):
                if len(read_csv(f"{eval_out(policy, t, j)}/per_episode_{name}.csv")) < part_size(t, j):
                    jobs[f"eval_{policy}_task{t}_part{j}"] = (eval_cmd(policy, t, j), k % 2)
                    k += 1
    run_stage("evaluation", jobs, len(jobs))
print({p: len(eval_rows(p)) for p in POLICIES}, f"of {N_PER_POLICY} each")
ALL_DONE = len(DONE_ADAPTERS) == len(ADAPTERS) and all(len(eval_rows(p)) == N_PER_POLICY for p in POLICIES)
''')

md("## 14. Analysis (when every episode is done)")
code('''
if ALL_DONE and not FAILURE:
    if sh(f"{ANALYZE} --out {OUT_ROOT}/s4_report.txt", check=False, env=RUN_ENV).returncode != 0:
        fail("the analysis failed: the episodes are in the zip")
''')

md("## 15. Work left?")
code('''
if FAILURE:
    print("FAILED:", FAILURE)
elif ALL_DONE:
    print("S4 DONE: download stage2_s4_results.zip")
else:
    print("WORK REMAINS: add this version's output as input and Save & Run All again")
''')

md("## 16. Files for the repo")
code('''
sh(f"cd '{OUT_ROOT}' && zip -q -r /kaggle/working/stage2_s4_results.zip . -x '*.npz' '*.safetensors' '*.pt'")
sh(f"du -h /kaggle/working/stage2_s4_results.zip; du -sh {OUT_ROOT}")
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
