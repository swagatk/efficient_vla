"""Builds noise_reachability/colab_noise_sensitivity_pi0.ipynb (run from the repo root).

    python noise_reachability/build_colab_noise_sensitivity_pi0_notebook.py <commit> [output path]

README "Diagnostic: how much does the noise move pi0's hand?" on a Colab L4: measure_noise_sensitivity.py for pi0 (one
process), then analyze_noise_sensitivity_pi0.py (beside run 1's committed X-VLA, pi0.5 and SmolVLA). Run 1's notebook
(build_colab_noise_sensitivity_notebook) with pi0 only and pi0's tokenizer pin. Output on Google Drive in one fixed
folder; a rerun resumes. Edit this builder, not the notebook.
"""
import inspect
import json
import sys
from pathlib import Path

REPO = Path.cwd()
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_noise_sensitivity as ns  # noqa: E402
import analyze_noise_sensitivity_pi0 as a  # noqa: E402
import analyze_pi0_timing as timing  # noqa: E402

REF = sys.argv[1] if len(sys.argv) > 1 else "SET_AFTER_COMMIT"
assert REF == "SET_AFTER_COMMIT" or len(REF) == 40, "the full commit is needed: the code cell pulls it by name"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "noise_reachability" / "colab_noise_sensitivity_pi0.ipynb"
t4 = json.load(open(REPO / "noise_reachability/colab_t4_check.ipynb"))
RUN_NAME = "run1"


def revision(name):
    return a.PI0[name][0].rsplit("/", 1)[1]


def repo_id(name):
    return a.PI0[name][0].split("/snapshots/")[0].removeprefix("models--").replace("--", "/")


POLICY_JOBS = {name: (repo_id(name), revision(name), json.dumps(rename)) for name, (_, _, rename) in a.PI0.items()}


def t4_cell(marker):
    found = ["".join(c["source"]) for c in t4["cells"] if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(found) == 1, marker
    return found[0]


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


SETTINGS = t4_cell("T_SESSION = time.time()")
SETTINGS = swap(SETTINGS, SETTINGS.split('REPO_REF = "')[1].split('"')[0], REF)
SETTINGS = SETTINGS[:SETTINGS.index("# The check of README.md")] + f'''# README.md "Diagnostic: how much does the noise move pi0's hand?"; nothing here is meant to be edited. The analysis refuses anything else.
CHECKPOINT_REPO, CHECKPOINT_REVISION = "{repo_id('pi0')}", "{revision('pi0')}"   # downloaded by step 5's sanity code
POLICY_JOBS = {POLICY_JOBS!r}   # {{name: (repo, revision, rename map)}}
TOKENIZER_REPO, TOKENIZER_REVISION = "google/paligemma-3b-pt-224", "35e4f46485b4d07967e7e9935bc3786aad50687c"   # gated: the HF_TOKEN secret's account must have accepted its licence
N_ACTION_STEPS = {ns.N_ACTION_STEPS}
GPU_TYPE = "{ns.GPU}"
DRIVE_DIR = "/content/drive/MyDrive/efficient_vla_runs/noise_sensitivity_pi0"
OUT_ROOT = f"{{DRIVE_DIR}}/{RUN_NAME}"      # one folder for every session of this run: a new session resumes it
STOP_AT_H = 22.0                   # no new work after this many hours of the session; running jobs are stopped

''' + SETTINGS[SETTINGS.index("# Commits of the editable installs"):]
SETTINGS = SETTINGS[:SETTINGS.index('print(f"Colab')] + f'''print(f"pi0 noise sensitivity at {{REPO_REF}} on a Colab {{GPU_TYPE}}: pi0 (beside run 1's X-VLA, pi0.5, SmolVLA); tasks 0-9 state 0 seed 71000 + task, "
      f"observations at steps 0, 50, 150; full noises 0-31; n_action_steps {{N_ACTION_STEPS}}; output {{OUT_ROOT}}")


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
# How much does the noise move pi0's hand? (Colab L4)

`noise_reachability/README.md`, "Diagnostic: how much does the noise move pi0's hand?": run 1's measurement for pi0 (tasks
0-9, steps 0, 50, 150 of its own rollout, 32 fixed noises each; the measured hand position after the 10 executed actions
of a chunk), reported beside run 1's X-VLA, pi0.5 and SmolVLA. The reading is stated in the README before the run.

**Before running:** Runtime > Change runtime type > **L4 GPU** (nothing else is accepted), High-RAM if offered; the
`HF_TOKEN` secret with notebook access (pi0's tokenizer is gated). **Run all.**

**Under 1 h, an estimate.** Results are written to Google Drive (`MyDrive/efficient_vla_runs/noise_sensitivity_pi0/{RUN_NAME}`)
as they come; if the session ends, open the notebook again, L4 runtime, **Run all**: it resumes. Step 9 says whether work
remains. Download from step 10: `pi0_sensitivity_results.zip`.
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
PARALLEL = choose_parallel(float(gpus[0][1].split()[0]), avail_gb)   # pi0's rule
print(f"{gpus}, driver supports CUDA {CUDA_DRIVER}; {os.cpu_count()} CPU cores; {avail_gb:.0f} GB RAM available; "
      f"{PARALLEL} process(es) at once")
assert avail_gb - 2 >= GB_PER_JOB, f"{avail_gb:.0f} GB RAM available, pi0 needs {GB_PER_JOB}: High-RAM is needed"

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
code(SANITY + '''
PATHS = {}
for name, (repo, rev, _) in POLICY_JOBS.items():
    r = sh(f"""{PY} -c "from huggingface_hub import snapshot_download; print(snapshot_download('{repo}', revision='{rev}'))" """, env=RUN_ENV)
    PATHS[name] = r.stdout.strip().splitlines()[-1]
    assert PATHS[name].endswith(f"/snapshots/{rev}"), PATHS[name]
    cfg = json.load(open(Path(PATHS[name], "config.json")))
    print(name, PATHS[name], cfg["type"], flush=True)
    assert cfg["type"] == "pi0", cfg["type"]
assert PATHS["pi0"] == POLICY_PATH
sh(f"""{PY} -c "from transformers import AutoTokenizer; print('pi0 tokenizer ok', len(AutoTokenizer.from_pretrained('{TOKENIZER_REPO}', revision='{TOKENIZER_REVISION}')))" """, env=RUN_ENV)
# lerobot loads the tokenizer at its latest revision: stop if that is no longer the pinned one
r = sh(f"""{PY} -c "from huggingface_hub import HfApi; print(HfApi().model_info('{TOKENIZER_REPO}').sha)" """, env=RUN_ENV)
assert r.stdout.split()[-1] == TOKENIZER_REVISION, f"{TOKENIZER_REPO} is now at {r.stdout.split()[-1]}, not {TOKENIZER_REVISION}"
Path(OUT_ROOT, f"tokenizer_{int(T_SESSION)}.txt").write_text(r.stdout.split()[-1] + "\\n")   # the revision checked this session
''')
md("## 6. Resume: one commit for every session")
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
md("## 7. Helpers")
code(HELPERS + '''
MEASURE = f"cd {REPO} && {PY} -u noise_reachability/measure_noise_sensitivity.py --n_action_steps {N_ACTION_STEPS}"
ANALYZE = f"cd {REPO} && {PY} -S noise_reachability/analyze_noise_sensitivity_pi0.py --root {OUT_ROOT}"
N_LINES = 30 * 32                       # at most: 10 tasks x 3 steps x 32 noises


def measured(name):
    """Every observation of the policy measured or recorded as after the episode's end."""
    d = Path(OUT_ROOT, name)
    lines = sum(1 for _ in open(d / "actions.jsonl")) if (d / "actions.jsonl").exists() else 0
    ended = len({(json.loads(x)["task_id"], json.loads(x)["step"]) for x in open(d / "ended.jsonl")}) if (d / "ended.jsonl").exists() else 0
    return lines + 32 * ended >= N_LINES
''')
md("## 8. The measurement: one pi0 process; then the analysis")
code('''
DONE = False
if not FAILURE:
    jobs = {f"measure_{name}": (f"{MEASURE} --policy_path {PATHS[name]} --rename_map '{rename}' --output_dir {OUT_ROOT}/{name}", 0)
            for name, (_, _, rename) in POLICY_JOBS.items() if not measured(name)}
    print(f"measure: {len(jobs)} of {len(POLICY_JOBS)} jobs to run; {hours_left():.1f} h left", flush=True)
    codes = run_jobs(jobs, max_parallel=min(PARALLEL, 2)) if jobs and hours_left() > 0 else {}
    if failed(codes):
        fail(f"measure failed: {failed(codes)}")
    for name in codes if not FAILURE else []:          # the jobs that ran this session
        text = Path(f"{OUT_ROOT}/logs/{name}.log").read_text()
        if (re.search(r"Could not load|Missing key|Unexpected key|size mismatch", text, re.I)
                or "All keys loaded successfully!" not in text):   # pi0's loader says so
            fail(f"weights did not load cleanly in {name}: see logs/{name}.log")
            break
    if not FAILURE and all(measured(name) for name in POLICY_JOBS):
        r = sh(f"{ANALYZE} --out {OUT_ROOT}/pi0_sensitivity_report.txt", check=False, env=RUN_ENV)
        print(r.stdout[-5000:], r.stderr[-3000:])
        if r.returncode != 0:
            fail("the analysis failed: the measurements are in the zip")
        else:
            DONE = True
''')
md("## 9. Work left?")
code('''
if FAILURE:
    print("FAILED:", FAILURE)
elif DONE:
    reading = [x for x in Path(OUT_ROOT, "pi0_sensitivity_report.txt").read_text().splitlines() if x.startswith("READING")]
    print("DONE: download pi0_sensitivity_results.zip;", reading[0])
else:
    print("WORK REMAINS: open the notebook again, L4 runtime, Run all (it resumes)")
''')
md("## 10. Download")
code('''
sh(f"cd '{OUT_ROOT}' && zip -q -r /content/pi0_sensitivity_results.zip . -x '*.npz' '*.mp4'")
sh(f"du -h /content/pi0_sensitivity_results.zip; du -sh '{OUT_ROOT}'")
print(f"session time used: {(time.time() - T_SESSION) / 3600:.1f} h")
from google.colab import files
files.download("/content/pi0_sensitivity_results.zip")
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
