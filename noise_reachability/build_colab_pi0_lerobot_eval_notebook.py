"""Builds noise_reachability/colab_pi0_lerobot_eval.ipynb (run from the repo root).

    python noise_reachability/build_colab_pi0_lerobot_eval_notebook.py <commit> [output path]

README "Second VLA: pi0", "Cross-check of P1 against lerobot-eval": pi0 through LeRobot's own lerobot-eval
(baseline_performance/evaluate_all.py) on P1's 300 (task, init state) pairs, on a Colab L4, then
analyze_pi0_lerobot_eval.py. The settings, GPU, code, environment and sanity cells are those of the P1-P3 notebook
(colab_t4_check.ipynb's, as there). Every setting comes from analyze_pi0_lerobot_eval.SETTINGS. Edit this builder,
not the notebook.
"""
import inspect
import json
import sys
from pathlib import Path

REPO = Path.cwd()
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_pi0_lerobot_eval as x  # noqa: E402
import analyze_pi0_main as a  # noqa: E402
import analyze_pi0_timing as timing  # noqa: E402

REF = sys.argv[1] if len(sys.argv) > 1 else "SET_AFTER_COMMIT"
assert REF == "SET_AFTER_COMMIT" or len(REF) == 40, "the full commit is needed: the code cell pulls it by name"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "noise_reachability" / "colab_pi0_lerobot_eval.ipynb"
t4 = json.load(open(REPO / "noise_reachability/colab_t4_check.ipynb"))
RUN_NAME = "run1"
S = x.SETTINGS


def t4_cell(marker):
    found = ["".join(c["source"]) for c in t4["cells"] if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(found) == 1, marker
    return found[0]


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


SETTINGS = t4_cell("T_SESSION = time.time()")
SETTINGS = swap(SETTINGS, SETTINGS.split('REPO_REF = "')[1].split('"')[0], REF)
SETTINGS = SETTINGS[:SETTINGS.index("# The check of README.md")] + f'''# README "Cross-check of P1 against lerobot-eval"; nothing here is meant to be edited. The analysis refuses anything else.
CHECKPOINT_REPO, CHECKPOINT_REVISION = "lerobot/pi0_libero_finetuned_v044", "{a.POLICY_REVISION}"
TOKENIZER_REPO, TOKENIZER_REVISION = "google/paligemma-3b-pt-224", "35e4f46485b4d07967e7e9935bc3786aad50687c"   # gated: the HF_TOKEN secret's account must have accepted its licence
GPU_TYPE = "{x.GPU}"
TASKS, SEEDS, N_EPISODES = {S["tasks"]!r}, {S["seeds"]!r}, {S["n_episodes"]}   # episode i starts from init state i: P1's states 0-{S["n_episodes"] - 1}
N_ACTION_STEPS, EPISODE_LENGTH, OBSERVATION_SIZE = {S["n_action_steps"]}, {S["episode_length"]}, {S["observation_size"]}
COMPILE_MODEL = "{S["compile_model"]}"   # the checkpoint asks for torch.compile; P1 ran without it
DRIVE_DIR = "/content/drive/MyDrive/efficient_vla_runs/pi0_lerobot_eval"
OUT_ROOT = f"{{DRIVE_DIR}}/{RUN_NAME}"      # every session of this run: a new session resumes it
STOP_AT_H = 22.0                   # no new task after this many hours of the session, less 30 min; running ones are stopped at it

''' + SETTINGS[SETTINGS.index("# Commits of the editable installs"):]
SETTINGS = SETTINGS[:SETTINGS.index('print(f"Colab')] + '''print(f"pi0 lerobot-eval cross-check at {REPO_REF}: {CHECKPOINT_REPO} on a Colab {GPU_TYPE}; tasks {TASKS[0]}-{TASKS[-1]} x "
      f"{N_EPISODES} episodes (init states 0-{N_EPISODES - 1}), seed {SEEDS}, n_action_steps {N_ACTION_STEPS}, "
      f"{OBSERVATION_SIZE} px, {EPISODE_LENGTH} steps, compile_model {COMPILE_MODEL}; stop after {STOP_AT_H} h; output {OUT_ROOT}")


''' + SETTINGS[SETTINGS.index("def sh(cmd"):]
PARALLEL_RULE = (f"GB_PER_JOB, GPU_MIB_PER_JOB, MAX_PARALLEL = {timing.GB_PER_JOB}, {timing.GPU_MIB_PER_JOB}, "
                 f"{timing.MAX_PARALLEL}\n\n\n" + inspect.getsource(timing.choose_parallel) + "\n\n")
SANITY = t4_cell("RUN_ENV = dict(os.environ")
SANITY = swap(SANITY, 'Path(OUT_ROOT, "environment.json")', 'Path(OUT_ROOT, f"environment_{int(T_SESSION)}.json")')
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")})


md(f"""
# pi0 through LeRobot's own `lerobot-eval` on P1's 300 (task, state) pairs: is P1's 147 of 300 the checkpoint or our harness? (Colab L4)

`noise_reachability/README.md`, "Second VLA: pi0", "Cross-check of P1 against lerobot-eval". `baseline_performance/evaluate_all.py`
runs `lerobot-eval` once per task ({S["n_episodes"]} episodes, batch size 1, so episode i starts from init state i), with
the checkpoint at its pinned revision, `n_action_steps` {S["n_action_steps"]}, {S["episode_length"]} steps,
{S["observation_size"]} px images, as P1. `analyze_pi0_lerobot_eval.py` pairs every (task, state) with P1's episode:
exact McNemar, **agrees** if p >= 0.05.

**Before running:** Runtime > Change runtime type > **L4 GPU**, High-RAM if offered; the `HF_TOKEN` secret with
notebook access (as before). **Run all.** About 1.5-2 h plus setup (an estimate).

Results go to Google Drive (`MyDrive/efficient_vla_runs/pi0_lerobot_eval/{RUN_NAME}`) as each task finishes. If the
session ends, open the notebook again, L4 runtime, **Run all**: finished tasks are skipped. Step 8 says whether work
remains. Download from step 9: `pi0_lerobot_eval_results.zip` (videos left out; they stay on Drive).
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
      f"{PARALLEL} pi0 process(es) at once")

from google.colab import drive, userdata
drive.mount("/content/drive")
os.makedirs(OUT_ROOT, exist_ok=True)
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")   # the cells below pass it on in the environment; never printed
''')
md("## 3. Code")
code(t4_cell("log -1 --format='%H %s'"))
md("## 4. Environment (the package versions of the Kaggle runs; several minutes)")
code(t4_cell("uv venv"))
md("## 5. Sanity checks, tests, pi0's checkpoint (7 GB) and its tokenizer")
code(SANITY + '''
sh(f"""{PY} -c "from transformers import AutoTokenizer; print('tokenizer ok', len(AutoTokenizer.from_pretrained('{TOKENIZER_REPO}', revision='{TOKENIZER_REVISION}')))" """, env=RUN_ENV)
# lerobot loads the tokenizer at its latest revision: stop if that is no longer the pinned one
r = sh(f"""{PY} -c "from huggingface_hub import HfApi; print(HfApi().model_info('{TOKENIZER_REPO}').sha)" """, env=RUN_ENV)
assert r.stdout.split()[-1] == TOKENIZER_REVISION, f"{TOKENIZER_REPO} is now at {r.stdout.split()[-1]}, not {TOKENIZER_REVISION}"
Path(OUT_ROOT, f"tokenizer_{int(T_SESSION)}.txt").write_text(r.stdout.split()[-1] + "\\n")   # the revision checked this session
# lerobot-eval gets robosuite_mujoco_patch only through sitecustomize on PYTHONPATH (FAIL-003): stop if it does not load
sh(f"""{PY} -c "import sys; assert 'robosuite_mujoco_patch' in sys.modules; print('mujoco patch loaded')" """, env=RUN_ENV)''')
md("## 6. Resume: one commit for every session of this folder")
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
''')
md("""
## 7. lerobot-eval: a one-episode smoke run first (task 0, in `_smoke/`, not analysed), then every task

Finished tasks are skipped. Progress in `lerobot_eval/evaluate_all.log`; each task's own log in
`lerobot_eval/task_<t>_seed_0/eval.log`. A task that crashes stops the run (step 8 says FAILED).
""")
code('''
def run_eval(resume_dir, tasks, n_episodes):
    left_min = hours_left() * 60
    cmd = (f"cd {REPO} && {PY} -u baseline_performance/evaluate_all.py --resume_dir {resume_dir} "
           f"--tasks {' '.join(map(str, tasks))} --seeds {' '.join(map(str, SEEDS))} --n_episodes {n_episodes} "
           f"--policy_path {POLICY_PATH} --n_action_steps {N_ACTION_STEPS} --episode_length {EPISODE_LENGTH} "
           f"--observation_size {OBSERVATION_SIZE} --compile_model {COMPILE_MODEL} "
           f"--lerobot_eval {VENV}/bin/lerobot-eval --jobs {PARALLEL} "
           f"--launch_deadline_min {max(left_min - 30, 0):.0f} --hard_stop_min {max(left_min, 0):.0f}")
    print("$", cmd, flush=True)
    os.makedirs(resume_dir, exist_ok=True)
    lines = []
    with open(f"{resume_dir}/evaluate_all.log", "a") as log:
        proc = subprocess.Popen(cmd, shell=True, executable="/bin/bash", env=RUN_ENV, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:      # evaluate_all prints one line per task started and finished
            print(line, end="", flush=True)
            log.write(line)
            lines.append(line)
    code = proc.wait()
    failed = [line.strip() for line in lines if "FAILED (exit" in line]   # a crash; a stop at the deadline is not one
    for t in tasks:
        f = Path(resume_dir, f"task_{t}_seed_{SEEDS[0]}", "eval.log")
        if any(f"task {t} seed" in line for line in failed) and f.exists():
            print(f"--- end of {f} ---", f.read_text()[-3000:], sep="\\n", flush=True)
    return code, failed


EVAL_CODE, EVAL_FAILED = None, []
SMOKE_CODE, smoke_failed = run_eval(f"{OUT_ROOT}/_smoke", TASKS[:1], 1)
if SMOKE_CODE != 0 or smoke_failed:
    EVAL_FAILED = ["smoke run: " + (", ".join(smoke_failed) or f"evaluate_all exit code {SMOKE_CODE}")]
else:
    EVAL_CODE, EVAL_FAILED = run_eval(f"{OUT_ROOT}/lerobot_eval", TASKS, N_EPISODES)
print("evaluate_all exit code", EVAL_CODE, "(0: every task finished; 2: some left);", "failed:", EVAL_FAILED or "none")
''')
md("## 8. The analysis (only when every task has finished and none crashed)")
code('''
if EVAL_FAILED:
    print("FAILED:", EVAL_FAILED, "- send the output above; do not run again before the cause is known")
elif EVAL_CODE == 0:
    r = sh(f"cd {REPO} && {PY} -S noise_reachability/analyze_pi0_lerobot_eval.py --root {OUT_ROOT} "
           f"--out {OUT_ROOT}/pi0_lerobot_eval_report.txt", check=False, env=RUN_ENV)
    print("CROSS-CHECK DONE: download pi0_lerobot_eval_results.zip" if r.returncode == 0 else
          "FAILED: the analysis refused the run (see above); the episodes are in the zip")
elif EVAL_CODE == 2:
    print("WORK REMAINS: open the notebook again, L4 runtime, Run all (it resumes)")
else:
    print(f"FAILED: evaluate_all exited with {EVAL_CODE}; see lerobot_eval/evaluate_all.log and task_*/ logs")
''')
md("## 9. Download")
code('''
sh(f"cd '{OUT_ROOT}' && rm -f /content/pi0_lerobot_eval_results.zip && zip -q -r /content/pi0_lerobot_eval_results.zip . -x '*.mp4' '*.npz'")
sh(f"du -h /content/pi0_lerobot_eval_results.zip; du -sh '{OUT_ROOT}'")
print(f"session time used: {(time.time() - T_SESSION) / 3600:.1f} h")
from google.colab import files
files.download("/content/pi0_lerobot_eval_results.zip")
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
OUT.write_text(json.dumps(nb, indent=1) + "\n")
print(f"wrote {OUT} {len(cells)} cells")
