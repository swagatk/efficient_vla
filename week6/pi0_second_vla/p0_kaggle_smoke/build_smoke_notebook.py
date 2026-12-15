"""One-off Kaggle smoke of the uncommitted P0 change (recordings + bit-for-bit comparison) on the real pi0.
Run from the repo root: python <this> <out.ipynb>. Clones d319a45 and overlays the two changed files, sha256-checked."""
import base64, hashlib, json, sys
from pathlib import Path

REPO = Path.cwd()
OVERLAY = ["noise_reachability/analyze_pi0_timing.py", "noise_reachability/build_colab_pi0_timing_notebook.py", "tests/test_pi0_timing.py"]
s68 = json.load(open(REPO / "noise_reachability/kaggle_s4_state68.ipynb"))
src = ["".join(c["source"]) for c in s68["cells"]]


def cell_with(marker):
    found = [s for s, c in zip(src, s68["cells"]) if c["cell_type"] == "code" and marker in s]
    assert len(found) == 1, marker
    return found[0]


settings = cell_with("T_SESSION = time.time()")
head = settings[:settings.index("# README.md")]
head = head.replace('REPO_REF = "cbadbc7905f0644d892ab70eb4709dbf29f41ede"', 'REPO_REF = "d319a45bab2c11a90ff6098f64292f1ca7fe8d90"')
assert "d319a45bab2c" in head
tail = settings[settings.index("# Commits of the editable installs"):]
tail = tail[:tail.index("print(f\"S4 state")] + tail[tail.index("def sh(cmd"):]
files = {p: base64.b64encode((REPO / p).read_bytes()).decode() for p in OVERLAY}
shas = {p: hashlib.sha256((REPO / p).read_bytes()).hexdigest() for p in OVERLAY}
SETTINGS = head + f'''# SMOKE of the uncommitted P0 change: README "Second VLA: pi0", P0, on a Kaggle T4 (not the protocol's L4).
CHECKPOINT_REPO, CHECKPOINT_REVISION = "lerobot/pi0_libero_finetuned_v044", "45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f"
TOKENIZER_REPO, TOKENIZER_REVISION = "google/paligemma-3b-pt-224", "35e4f46485b4d07967e7e9935bc3786aad50687c"
N_ACTION_STEPS = 10
TASK, STATE, IDS, FRAME_STRIDE = 5, 0, "0-2", 100
TIMING_JOBS = ["sampled", "repeat"]
OUT_ROOT = "/kaggle/working/pi0_smoke"
STOP_AT_H = 3.0
OVERLAY_SHA256 = {shas!r}
OVERLAY_B64 = {files!r}

''' + tail + '''

FAILURE = None


def fail(msg):
    global FAILURE
    FAILURE = FAILURE or msg
    print("FAILURE:", msg, flush=True)
'''

cells = []


def md(t):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n")})


def code(t):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n")})


md("""
# Smoke: pi0 P0 with recordings (Kaggle T4)

Checks the uncommitted change to `analyze_pi0_timing.py` end to end on the real pi0: the two jobs (task 5, state 0,
`sampled` and `repeat`, ids 0-2) recorded, run twice one after the other, then compared bit for bit. A smoke run on a
T4, not P0: P0 is on a Colab L4. Needs a Kaggle secret `HF_TOKEN` attached (Add-ons > Secrets) from an account that
has accepted the licence of `google/paligemma-3b-pt-224`; without it the first cell stops at once.
""")
code('''
import os
from kaggle_secrets import UserSecretsClient
try:
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")   # never printed
except Exception as e:
    raise SystemExit(f"attach the Kaggle secret HF_TOKEN to this notebook (Add-ons > Secrets), then run again ({type(e).__name__})")
print("HF_TOKEN found")
''')
code(SETTINGS)
code('''
smi = sh("nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader")
gpus = [line.split(", ") for line in smi.stdout.strip().splitlines()]
assert gpus and float(gpus[0][2]) >= 7.5, f"GPU {gpus}: set Accelerator to GPU T4 x2"
CUDA_DRIVER = float(re.search(r"CUDA Version: ([0-9.]+)", sh("nvidia-smi").stdout).group(1))
avail_gb = int(re.search(r"MemAvailable:\\s+(\\d+)", open("/proc/meminfo").read()).group(1)) / 1e6
assert avail_gb > 22, f"{avail_gb:.0f} GB RAM available: too little for one pi0 process"
print(gpus, f"CUDA {CUDA_DRIVER}, {avail_gb:.0f} GB RAM available; one process at a time")
os.makedirs(f"{OUT_ROOT}/logs", exist_ok=True)
''')
code(cell_with("git clone {REPO_URL}") + '''
for p, b in OVERLAY_B64.items():   # the uncommitted change, checked against the files it was built from
    data = base64.b64decode(b)
    assert hashlib.sha256(data).hexdigest() == OVERLAY_SHA256[p], p
    Path(REPO, p).write_bytes(data)
Path(OUT_ROOT, "overlay.json").write_text(json.dumps({"base_commit": REPO_REF, "overlay_sha256": OVERLAY_SHA256}, indent=1) + "\\n")
sh(f"git -C {REPO} status --short")
''')
cells[-1]["source"] = "import base64\n" + cells[-1]["source"]
code(cell_with("uv venv"))
code(cell_with("RUN_ENV = dict(os.environ").split("r = sh(")[0] + f'''r = sh(f"""{{PY}} -c "from huggingface_hub import snapshot_download; print(snapshot_download('{{CHECKPOINT_REPO}}', revision='{{CHECKPOINT_REVISION}}'))" """, env=RUN_ENV)
POLICY_PATH = r.stdout.strip().splitlines()[-1]
print("checkpoint", POLICY_PATH)
r = sh(f"""{{PY}} -c "from huggingface_hub import HfApi; print(HfApi().model_info('{{TOKENIZER_REPO}}').sha)" """, env=RUN_ENV)
assert r.stdout.split()[-1] == TOKENIZER_REVISION, f"tokenizer now at {{r.stdout.split()[-1]}}"
''')
code('''
r = sh(f"cd {REPO} && {PY} -u noise_reachability/check_step5a.py --task_id 0 --policy_path {POLICY_PATH} "
       f"--rename_map '{{}}' --n_action_steps {N_ACTION_STEPS}", check=False, env=dict(RUN_ENV, CUDA_VISIBLE_DEVICES="0"))
if r.returncode != 0:
    fail("check_step5a failed on pi0")
''')
code('''
import threading


def sample_memory(stage, stop):
    while not stop.wait(2):
        gpu = subprocess.run(["nvidia-smi", "--id=0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.split()[0]
        ram = int(re.search(r"MemAvailable:\\s+(\\d+)", open("/proc/meminfo").read()).group(1)) / 1e6
        with open(f"{OUT_ROOT}/memory.csv", "a") as f:
            f.write(f"{stage},{gpu},{ram:.2f}\\n")


Path(OUT_ROOT, "memory.csv").write_text("stage,gpu_mib,ram_available_gb\\n")
for stage in ("one", "again"):
    for family in TIMING_JOBS:
        if FAILURE or hours_left() <= 0:
            fail(FAILURE or "out of time")
            continue
        stop = threading.Event()
        t = threading.Thread(target=sample_memory, args=(stage, stop))
        t.start()
        cmd = (f"cd {REPO} && {PY} -u noise_reachability/deep_noise_search.py --policy_path {POLICY_PATH} --rename_map '{{}}' "
               f"--n_action_steps {N_ACTION_STEPS} --task_id {TASK} --init_state {STATE} --family {family} --noise_ids {IDS} "
               f"--output_dir {OUT_ROOT}/{stage}/{family} --record_dir {OUT_ROOT}/{stage}/{family}/record "
               f"--frame_stride {FRAME_STRIDE} > {OUT_ROOT}/logs/{stage}_{family}.log 2>&1")
        try:
            r = sh(cmd, check=False, env=dict(RUN_ENV, CUDA_VISIBLE_DEVICES="0"))
        finally:
            stop.set()
            t.join()
        sh(f"grep '^\\\\[search\\\\]' {OUT_ROOT}/logs/{stage}_{family}.log", check=False)
        if r.returncode != 0:
            fail(f"{stage}/{family} exited {r.returncode}; see logs")
''')
code('''
if not FAILURE:
    r = sh(f"cd {REPO} && {PY} noise_reachability/analyze_pi0_timing.py --root {OUT_ROOT} --out {OUT_ROOT}/pi0_timing.txt",
           check=False, env=RUN_ENV)
    if r.returncode != 0:
        fail("the analysis failed")
sh(f"cd {OUT_ROOT} && zip -q -r /kaggle/working/pi0_smoke.zip . && du -h /kaggle/working/pi0_smoke.zip")
print(f"session time used: {(time.time() - T_SESSION) / 3600:.2f} h")
if FAILURE:
    raise RuntimeError(FAILURE)
''')
nb = {"cells": cells, "metadata": s68["metadata"], "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    lines = c["source"].split("\n")
    c["source"] = [x + "\n" for x in lines[:-1]] + [lines[-1]]
Path(sys.argv[1]).write_text(json.dumps(nb, indent=1) + "\n")
print("wrote", sys.argv[1], len(cells), "cells")
