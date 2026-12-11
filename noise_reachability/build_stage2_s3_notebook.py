"""Builds noise_reachability/kaggle_stage2_s3_perturbed_scenes.ipynb (run from the repo root).

    python noise_reachability/build_stage2_s3_notebook.py <commit> [output path]

Stage 2 S3 of README.md (do constant-noise successes survive a perturbed scene?): replay the 52 tested hits and their
matched controls unperturbed, check the perturbed scenes of every state with a valid pair, then run each valid pair on
the first K valid scenes of each scale, the primary scale first. Built as Stage 2 S2's builder (settings, hardware, code, environment, sanity, resume,
job and wrapper-check cells from step 8's notebook), with step 16's harness every session. Pairs, seed pools and scales
are analyze_stage2_s3.py's; the notebook reads what to run from its gates. Edit this builder, not the
notebook.
"""
import json
import sys
from pathlib import Path

REPO = Path.cwd()
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_stage2_s3 as a  # noqa: E402
import analyze_step16 as s16  # noqa: E402

REF = sys.argv[1] if len(sys.argv) > 1 else "SET_AFTER_COMMIT"
assert REF == "SET_AFTER_COMMIT" or len(REF) == 40, "the full commit is needed: the code cell pulls it by name"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "noise_reachability" / "kaggle_stage2_s3_perturbed_scenes.ipynb"
step8 = json.load(open(REPO / "noise_reachability/kaggle_step8_resistant_states.ipynb"))


def step8_cell(marker):
    found = [c for c in step8["cells"] if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(found) == 1, marker
    return "".join(found[0]["source"])


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


PAIRS = a.design()
STATES = [list(k) for k in a.states(PAIRS)]
REPLAY = {f"{t}/{s}": a.ids_spec(a.state_ids(PAIRS, t, s)) for t, s in a.states(PAIRS)}
SCALES = [a.scale_label(f) for f in a.SCALES]
ORDER = [a.scale_label(a.PRIMARY)] + [x for x in SCALES if x != a.scale_label(a.PRIMARY)]
POOLS = ";".join(f"{a.scale_label(f)}:{a.ids_spec(a.SEED_POOL[f])}" for f in a.SCALES)
N_SCENE_ROWS = 1 + sum(len(v) for v in a.SEED_POOL.values())
N_EPISODES = 2 * len(PAIRS) * (1 + a.K * len(a.SCALES))

SETTINGS = step8_cell("T_SESSION = time.time()")
SETTINGS = swap(SETTINGS, SETTINGS.split('REPO_REF = "')[1].split('"')[0], REF)
SETTINGS = SETTINGS[:SETTINGS.index("# The protocol of README.md step 8")] + f'''# The protocol of README.md "Stage 2 S3"; nothing here is meant to be edited. The analysis refuses anything else.
CHECKPOINT_REPO, CHECKPOINT_REVISION = "lerobot/smolvla_libero", "a24f1f380461b665158d52acd140152c79e8b36d"
TASKS = {list(a.TASKS)}                 # the wrapper checks run on each
N_ACTION_STEPS = 10
STATES = {STATES}   # the states with a tested pair
REPLAY = {REPLAY!r}   # {{"task/state": its pairs' hit and control ids}}
SCALE_FLAGS = "{",".join(SCALES)}"   # check_perturbed_scene.py --scales
POOLS = "{POOLS}"   # --seeds: each scale's seed pool
N_SCENE_ROWS = {N_SCENE_ROWS}   # the benchmark row and every pool seed
ORDER = {ORDER!r}   # perturbed runs: the primary scale first
HARNESS_TASK, HARNESS_STATE, HARNESS_SPEC = {s16.HARNESS_TASK}, {s16.HARNESS_STATE}, "{a.ids_spec(s16.HARNESS_IDS)}"
OUT_NAME = "stage2_s3"
OUT_ROOT = f"/kaggle/working/{{OUT_NAME}}"
STOP_AT_H = 11.0                   # no new work after this many hours of the session; running jobs are stopped
GB_PER_JOB = 6                     # base policy + one episode in RAM per simulator process

''' + SETTINGS[SETTINGS.index("# Commits of the editable installs"):]
start = SETTINGS.index('print(f"step 8 at')
end = SETTINGS.index("def sh(cmd")
SETTINGS = SETTINGS[:start] + f'''print(f"Stage 2 S3 at {{REPO_REF}}: replay {len(PAIRS)} hit/control pairs on {len(STATES)} states, then each valid pair on {a.K} "
      f"scenes at scales {", ".join(SCALES)} ({N_EPISODES} episodes at most); stop after {{STOP_AT_H}} h, output {{OUT_ROOT}}")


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
# noise_reachability Stage 2 S3: do constant-noise successes survive a perturbed scene? (Kaggle, 2 x T4)

"Stage 2 S3" of `noise_reachability/README.md`. No training. Replays {len(PAIRS)} known constant-noise hits on
resistant states ({len(STATES)} states), each with a matched control noise that failed on the same state, once
unperturbed; checks the perturbed scenes of each state with a valid pair (no policy), then runs every valid pair on the
first {a.K} valid scenes of each scale ({", ".join(SCALES)} of the
benchmark's own spread), {a.scale_label(a.PRIMARY)} first. Step 16's 12-episode harness runs first in every session.

**Needs no input on the first session. Run with Save & Run All (Accelerator: GPU T4 x2, Internet on).** Nothing
needs editing. The wrapper checks and the harness run first; a failure stops the run.

**About 7 h of episodes (an estimate): one long session or two.** If step 13 says work remains, add this version's
output as input (**Add Input > Your Work**, only the latest version of this notebook) and Save & Run All again. Step 6
must then print `RESUMING`.

Download from the Output tab: `stage2_s3_results.zip`.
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
PSCENE = f"cd {REPO} && {PY} -u noise_reachability/check_perturbed_scene.py"
ANALYZE = f"cd {REPO} && {PY} -S noise_reachability/analyze_stage2_s3.py --root {OUT_ROOT}"


def ids_of(spec):
    out = []
    for p in spec.split(","):
        lo, hi = (p.split("-") + [p])[:2]
        out += list(range(int(lo), int(hi) + 1))
    return out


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
    \"\"\"Run an analysis gate; its JSON, or None after fail().\"\"\"
    path = f"{OUT_ROOT}/gate_{which}.json"
    r = sh(f"{ANALYZE} --gate {which} --out {path}", check=False, env=RUN_ENV)
    print(r.stdout[-3000:], r.stderr[-2000:])
    if r.returncode != 0:
        fail(f"the {which} gate failed")
        return None
    return json.loads(Path(path).read_text())
""")

md("## 8. Fixed-noise wrapper checks on each task's real model (a few minutes); stop the run if they fail")
code(CHECK)

md(f"""
## 9. Harness, every session: step 16's 12 committed 7/38 episodes; stops the run if it fails

At least {s16.HARNESS_MIN_SAME} of the 12 must reproduce the committed rows exactly (success and number of steps), in
every session, before any other episode of that session. The analysis reads every session's harness, so a session
whose harness fails must not be attached as input to the next one: stop and investigate (the stack changed).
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
        r = sh(f"{ANALYZE} --gate harness", check=False, env=RUN_ENV)
        print(r.stdout, r.stderr[-2000:])
        if r.returncode != 0:
            fail("the harness gate failed: investigate before spending more")
        else:
            HARNESS_DONE = True
""")

md(f"""
## 10. Replay every pair once, unperturbed; at least {a.MIN_PAIRS} must be valid (hit succeeds, control fails again)
""")
code("""
REPLAYED = None
if HARNESS_DONE and not FAILURE:
    jobs = {}
    for t, s in STATES:
        out = f"{OUT_ROOT}/task_{t}/replay/state{s}"
        spec = REPLAY[f"{t}/{s}"]
        if not done(f"{out}/per_episode_repeat_state{s}.csv", spec):
            jobs[f"replay_task{t}_state{s}"] = (f"{SEARCH} --family repeat --task_id {t} --init_state {s} "
                                                f"--noise_ids {spec} --output_dir {out}", len(jobs) % 2)
    if run_stage("replay", jobs, len(STATES)):
        REPLAYED = gate("replay")
""")

md(f"""
## 11. Perturbed-scene checks: every state with a valid pair, every scale's seed pool (no policy; a few minutes)

`check_perturbed_scene.py`: a scene whose objects come to rest more than 1 cm away from where the benchmark state's
objects do, relative to their start, is invalid; the analysis takes each scale's first {a.K} valid seeds.
""")
code("""
SCENES = None
if REPLAYED is not None and not FAILURE:
    jobs = {}
    for t, s in [tuple(k) for k in REPLAYED["states"]]:
        out = f"{OUT_ROOT}/task_{t}/scene"
        path = Path(out, f"perturbed_scene_state{s}.jsonl")
        if not path.exists() or len(path.read_text().splitlines()) < N_SCENE_ROWS:
            jobs[f"pscene_task{t}_state{s}"] = (f"{PSCENE} --task_id {t} --init_state {s} --scales {SCALE_FLAGS} "
                                                f"--seeds '{POOLS}' --output_dir {out}", len(jobs) % 2)
    if run_stage("scene checks", jobs, len(REPLAYED["states"])):
        SCENES = gate("scenes")
""")

md(f"""
## 12. Each valid pair on the valid scenes, scale by scale ({", ".join(ORDER)})
""")
code("""
PERTURBED_DONE = False
if SCENES is not None and not FAILURE:
    jobs, total = {}, 0
    for f in ORDER:
        for key, run in SCENES["runs"].items():
            if f not in run["seeds"]:
                continue
            t, s = (int(x) for x in key.split("/"))
            out = f"{OUT_ROOT}/task_{t}/perturb/state{s}"
            total += 1
            if not all(done(f"{out}/perturb_repeat_f{f}_n{k}_state{s}.csv", run["seeds"][f]) for k in ids_of(run["noise_ids"])):
                jobs[f"perturb_f{f}_task{t}_state{s}"] = (
                    f"{SEARCH} --family repeat --task_id {t} --init_state {s} --noise_ids {run['noise_ids']} "
                    f"--perturb_scale {f} --perturb_seeds {run['seeds'][f]} --output_dir {out}", len(jobs) % 2)
    PERTURBED_DONE = run_stage("perturbed", jobs, total)
    if PERTURBED_DONE and sh(f"{ANALYZE} --out {OUT_ROOT}/s3_report.txt --table {OUT_ROOT}/s3_table.csv",
                             check=False, env=RUN_ENV).returncode != 0:
        fail("the analysis failed: the episodes are in the zip")
""")

md("## 13. Work left?")
code("""
if FAILURE:
    print("FAILED:", FAILURE)
elif PERTURBED_DONE:
    print("S3 DONE: download stage2_s3_results.zip")
else:
    print("WORK REMAINS: add this version's output as input and Save & Run All again")
""")

md("## 14. Files for the repo")
code("""
sh(f"cd '{OUT_ROOT}' && zip -q -r /kaggle/working/stage2_s3_results.zip . -x '*.npz' '*.safetensors' '*.pt'")
sh(f"du -h /kaggle/working/stage2_s3_results.zip; du -sh {OUT_ROOT}")
print(f"session time used: {(time.time() - T_SESSION) / 3600:.1f} h")
if FAILURE:
    raise RuntimeError(FAILURE)
""")

nb = {"cells": cells, "metadata": step8["metadata"], "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    lines = c["source"].split("\n")
    c["source"] = [l + "\n" for l in lines[:-1]] + [lines[-1]]
OUT.write_text(json.dumps(nb, indent=1) + "\n")
print("wrote", OUT, len(cells), "cells")
