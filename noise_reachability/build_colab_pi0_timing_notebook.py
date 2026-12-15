"""Builds noise_reachability/colab_pi0_timing.ipynb (run from the repo root).

    python noise_reachability/build_colab_pi0_timing_notebook.py <commit> [output path]

P0 of README "Second VLA: pi0": can a Colab L4 run pi0, how fast, with how much memory, and do episodes repeat exactly
(executed actions bit for bit, from recordings)?
The code, environment, sanity and job cells are the Colab T4 check's, unchanged. Edit this builder, not the notebook.
"""
import json
import sys
from pathlib import Path

REPO = Path.cwd()
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_pi0_timing as a  # noqa: E402

REF = sys.argv[1] if len(sys.argv) > 1 else "SET_AFTER_COMMIT"
assert REF == "SET_AFTER_COMMIT" or len(REF) == 40, "the full commit is needed: the code cell pulls it by name"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "noise_reachability" / "colab_pi0_timing.ipynb"
t4 = json.load(open(REPO / "noise_reachability/colab_t4_check.ipynb"))


def t4_cell(marker):
    found = ["".join(c["source"]) for c in t4["cells"] if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(found) == 1, marker
    return found[0]


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


SETTINGS = t4_cell("T_SESSION = time.time()")
SETTINGS = swap(SETTINGS, SETTINGS.split('REPO_REF = "')[1].split('"')[0], REF)
SETTINGS = SETTINGS[:SETTINGS.index("# The check of README.md")] + f'''# P0 of README.md "Second VLA: pi0"; nothing here is meant to be edited.
CHECKPOINT_REPO, CHECKPOINT_REVISION = "lerobot/pi0_libero_finetuned_v044", "45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f"
TOKENIZER_REPO, TOKENIZER_REVISION = "google/paligemma-3b-pt-224", "35e4f46485b4d07967e7e9935bc3786aad50687c"   # gated: the HF_TOKEN secret's account must have accepted its licence
N_ACTION_STEPS = 10
TASK, STATE, IDS = {a.TASK}, {a.STATE}, "{a.IDS[0]}-{a.IDS[-1]}"
CHECK_TASK = 0                     # check_step5a on task 0: task 5's caddy moves 1.8 mm with the environment seed, so its
                                   # seed check fails there (diag_fixture.py, 2026-12-15); P0 uses the same seeds in both stages
TIMING_JOBS = {list(a.JOBS)!r}
FRAME_STRIDE = {a.FRAME_STRIDE}                 # each episode is recorded: actions every step, states every FRAME_STRIDE steps
GB_PER_JOB = 20                    # measured on the laptop: 18-19 GB of host RAM per process while loading
DRIVE_DIR = "/content/drive/MyDrive/efficient_vla_runs/pi0_timing"
OUT_ROOT = f"{{DRIVE_DIR}}/{{time.strftime('%Y%m%d_%H%M%S')}}"   # a new folder per run: timings are not resumed
STOP_AT_H = 2.0                    # no new work after this many hours of the session

''' + SETTINGS[SETTINGS.index("# Commits of the editable installs"):]
SETTINGS = SETTINGS[:SETTINGS.index('print(f"Colab')] + '''print(f"pi0 timing at {REPO_REF}: {CHECKPOINT_REPO}, task {TASK} state {STATE}, ids {IDS}, jobs {TIMING_JOBS}, "
      f"n_action_steps {N_ACTION_STEPS}, recorded (states every {FRAME_STRIDE} steps), one process, then two at once, "
      f"output {OUT_ROOT}")


''' + SETTINGS[SETTINGS.index("def sh(cmd"):]
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")})


md("""
# pi0 on a Colab L4: speed, memory, repeatability

P0 of `noise_reachability/README.md`, "Second VLA: pi0". The same 6 episodes run with one process and then with two
processes at once (or, without the RAM for two, with one process again). It measures cost and checks that episodes
repeat exactly: every episode is recorded, and the report compares the executed actions bit for bit at every step. It
is no evidence about pi0's success rate.

**Before running:** Runtime > Change runtime type > **L4 GPU**; and in the key icon on the left, a secret named `HF_TOKEN`
with notebook access, from a Hugging Face account that has accepted the licence of `google/paligemma-3b-pt-224`.
The token is passed on to the programs and never printed. **Run all.** About 45 min with the install (an estimate).

Download from step 10: `pi0_timing.zip`.
""")
md("## 1. Settings")
code(SETTINGS)
md("## 2. GPU, RAM, Drive and the Hugging Face token")
code('''
smi = sh("nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader")
gpus = [line.split(", ") for line in smi.stdout.strip().splitlines()]
assert len(gpus) == 1 and "L4" in gpus[0][0], f"GPU {gpus}: set the runtime type to L4 GPU (the protocol's GPU)"
CUDA_DRIVER = float(re.search(r"CUDA Version: ([0-9.]+)", sh("nvidia-smi").stdout).group(1))
avail_gb = int(re.search(r"MemAvailable:\\s+(\\d+)", open("/proc/meminfo").read()).group(1)) / 1e6
assert avail_gb > GB_PER_JOB + 2, f"{avail_gb:.0f} GB of host RAM available: too little for one pi0 process"
TWO = avail_gb > 2 * GB_PER_JOB + 2
print(f"{gpus}, driver supports CUDA {CUDA_DRIVER}; {os.cpu_count()} CPU cores; {avail_gb:.0f} GB RAM available; "
      f"two processes at once: {'yes' if TWO else 'no, not enough RAM (one process twice instead)'}")

from google.colab import drive, userdata
drive.mount("/content/drive")
os.makedirs(f"{OUT_ROOT}/logs", exist_ok=True)
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")   # the cells below pass it on in the environment; never printed
''')
md("## 3. Code")
code(t4_cell("log -1 --format='%H %s'"))
md("## 4. Environment (the package versions of the Kaggle runs; several minutes)")
code(t4_cell("uv venv"))
md("## 5. Sanity checks, tests, pi0's checkpoint (7 GB) and its tokenizer")
code(t4_cell("RUN_ENV = dict(os.environ") + '''
sh(f"""{PY} -c "from transformers import AutoTokenizer; print('tokenizer ok', len(AutoTokenizer.from_pretrained('{TOKENIZER_REPO}', revision='{TOKENIZER_REVISION}')))" """, env=RUN_ENV)
# lerobot loads the tokenizer at its latest revision: stop if that is no longer the pinned one
r = sh(f"""{PY} -c "from huggingface_hub import HfApi; print(HfApi().model_info('{TOKENIZER_REPO}').sha)" """, env=RUN_ENV)
assert r.stdout.split()[-1] == TOKENIZER_REVISION, f"{TOKENIZER_REPO} is now at {r.stdout.split()[-1]}, not {TOKENIZER_REVISION}"
Path(OUT_ROOT, "repo_commit.txt").write_text(sh(f"git -C {REPO} log -1 --format='%H'").stdout)''')
md("## 6. Helpers")
code(t4_cell("def run_jobs(jobs"))
md("## 7. The fixed-noise wrapper check on pi0 (task 0, whose scene the init state fixes); stops the run if it fails")
code('''
r = sh(f"cd {REPO} && {PY} -u noise_reachability/check_step5a.py --task_id {CHECK_TASK} --policy_path {POLICY_PATH} "
       f"--rename_map '{{}}' --n_action_steps {N_ACTION_STEPS}", check=False, env=RUN_ENV)
if r.returncode != 0:
    fail("check_step5a failed on pi0")
''')
md("## 8. The timing: the two jobs one after the other, then at once (or once more one after the other)")
code('''
import threading


def sample_memory(stage, stop):
    """One row every 2 s: the GPU memory in use and the host RAM still available."""
    while not stop.wait(2):
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.split()[0]
        ram = int(re.search(r"MemAvailable:\\s+(\\d+)", open("/proc/meminfo").read()).group(1)) / 1e6
        with open(f"{OUT_ROOT}/memory.csv", "a") as f:
            f.write(f"{stage},{gpu},{ram:.2f}\\n")


Path(OUT_ROOT, "memory.csv").write_text("stage,gpu_mib,ram_available_gb\\n")
for stage, parallel in (("one", 1), ("two", 2) if TWO else ("again", 1)):
    if FAILURE:
        continue
    stop = threading.Event()
    sampler = threading.Thread(target=sample_memory, args=(stage, stop))
    sampler.start()
    jobs = {f"{stage}_{family}": (
        f"cd {REPO} && {PY} -u noise_reachability/deep_noise_search.py --policy_path {POLICY_PATH} --rename_map '{{}}' "
        f"--n_action_steps {N_ACTION_STEPS} --task_id {TASK} --init_state {STATE} --family {family} --noise_ids {IDS} "
        f"--output_dir {OUT_ROOT}/{stage}/{family} --record_dir {OUT_ROOT}/{stage}/{family}/record "
        f"--frame_stride {FRAME_STRIDE}", 0) for family in TIMING_JOBS}
    try:
        codes = run_jobs(jobs, max_parallel=parallel, poll_s=2)
    finally:
        stop.set()
        sampler.join()
    if any(c != 0 for c in codes.values()):
        fail(f"stage {stage} failed: {codes}; see {OUT_ROOT}/logs")
''')
md("## 9. Report")
code('''
if not FAILURE:
    r = sh(f"cd {REPO} && {PY} noise_reachability/analyze_pi0_timing.py --root {OUT_ROOT} --out {OUT_ROOT}/pi0_timing.txt",
           check=False, env=RUN_ENV)
    if r.returncode != 0:
        fail("the timing analysis failed")
''')
md("## 10. Download")
code('''
sh(f"cd '{OUT_ROOT}' && zip -q -r /content/pi0_timing.zip .")
from google.colab import files
files.download("/content/pi0_timing.zip")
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
