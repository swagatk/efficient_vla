"""Builds noise_reachability/kaggle_s4_state68.ipynb (run from the repo root).

    python noise_reachability/build_s4_state68_notebook.py <commit> [output path]

README "Stage 2 S4 follow-up": rerun S4's 192 episodes of O0-O2 and N0-N2 on 6/8 with step logs. The hardware, code,
environment, sanity, resume, helper, wrapper-check and harness cells are S4's own notebook's, unchanged; S4's output is
attached as input for its adapters (sha256 fixed here from the archive's manifest). Edit this builder, not the notebook.
"""
import json
import sys
from pathlib import Path

REPO = Path.cwd()
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_s4_state68 as a  # noqa: E402

REF = sys.argv[1] if len(sys.argv) > 1 else "SET_AFTER_COMMIT"
assert REF == "SET_AFTER_COMMIT" or len(REF) == 40, "the full commit is needed: the code cell pulls it by name"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "noise_reachability" / "kaggle_s4_state68.ipynb"
s4 = json.load(open(REPO / "noise_reachability/kaggle_stage2_s4_offset_distillation.ipynb"))

# S4's adapters (archive noise-reachability-stage2-s4-v2, MANIFEST.sha256)
ADAPTER_SHA256 = {
    "O0": "d076d5bd025464feb1082a393f0081583d9bd7843ff3824ad1795fe745ee8508",
    "O1": "fb07d92380bc2de4c832e392782e213cbd82f2cdd1fc4bcf8e4930862934eb10",
    "O2": "c17b3057eade00ec9d8b7ba8f269e8b10e49c588e57151699885c393a04d90e2",
    "N0": "44cfa7350d6b4c831066188a3ea38cdbf3796ee2cb290d4e39419c5fe3bcb8f4",
    "N1": "29df81d977164e48455f6aed690fb523eda0bfc721534cbff05f137ac3231bb2",
    "N2": "ddde67340a2bd55ef5964d7521151504dbd93ffff456c8c000baf46af8619a7d",
}
assert tuple(ADAPTER_SHA256) == a.POLICIES


def s4_cell(marker):
    found = ["".join(c["source"]) for c in s4["cells"] if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(found) == 1, marker
    return found[0]


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


SETTINGS = s4_cell("T_SESSION = time.time()")
SETTINGS = swap(SETTINGS, SETTINGS.split('REPO_REF = "')[1].split('"')[0], REF)
harness = next(x for x in SETTINGS.splitlines() if x.startswith("HARNESS_TASK, "))
SETTINGS = SETTINGS[:SETTINGS.index("# The protocol of README.md")] + f'''# README.md "Stage 2 S4 follow-up"; nothing here is meant to be edited. The analysis refuses anything else.
CHECKPOINT_REPO, CHECKPOINT_REVISION = "lerobot/smolvla_libero", "a24f1f380461b665158d52acd140152c79e8b36d"
TASKS = [{a.TASK}]                        # the wrapper check runs on it
N_ACTION_STEPS = 10
ADAPTER_SHA256 = {ADAPTER_SHA256!r}   # S4's adapters, from the attached output of S4's notebook
SEED_PARTS = {list(a.SEED_PARTS)!r}
{harness}
OUT_NAME = "s4_state68"
OUT_ROOT = f"/kaggle/working/{{OUT_NAME}}"
STOP_AT_H = 5.0                    # no new work after this many hours of the session; running jobs are stopped
GB_PER_JOB = 6                     # base policy + one episode in RAM per simulator process

''' + SETTINGS[SETTINGS.index("# Commits of the editable installs"):]
SETTINGS = SETTINGS[:SETTINGS.index('print(f"Stage 2 S4 at')] + f'''print(f"S4 state 6/8 follow-up at {{REPO_REF}}: {len(a.POLICIES)} adapters x {len(a.SEEDS)} seeds on {a.TASK}/{a.STATE} = "
      f"{len(a.POLICIES) * len(a.SEEDS)} episodes; stop after {{STOP_AT_H}} h, output {{OUT_ROOT}}")


''' + SETTINGS[SETTINGS.index("def sh(cmd"):]
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")})


md(f"""
# Stage 2 S4 follow-up: where do the offset and noise adapters fail on 6/8? (Kaggle, 2 x T4)

`noise_reachability/README.md`, "Stage 2 S4 follow-up". Reruns S4's {len(a.POLICIES) * len(a.SEEDS)} evaluation episodes
on task 6, state 8 (six adapters, seeds 16-47) with a log of every step, checks that they are S4's episodes, and reports
where each one fails. No training.

**Input: the output of `stage2-s4-offset-distillation` (version 2), for its adapters.** Save & Run All, Accelerator GPU T4
x2, Internet on. Nothing needs editing. About 2 h with the install and tests (an estimate), one session.

Download from the Output tab: `s4_state68_results.zip`.
""")
md("## 1. Settings")
code(SETTINGS)
md("## 2. Hardware")
code(s4_cell("JOBS = max(1"))
md("## 3. Code")
code(s4_cell("log -1 --format='%H %s'"))
md("## 4. Environment")
code(s4_cell("uv venv"))
md("## 5. Sanity checks, tests and the base checkpoint")
code(s4_cell("RUN_ENV = dict(os.environ"))
md("## 6. Resume, and S4's adapters from the attached output")
code(s4_cell('raise RuntimeError(f"the run started at commit') + """

ADAPTER_DIR = {}
for name, want in ADAPTER_SHA256.items():
    found = glob.glob(f"/kaggle/input/**/stage2_s4/runs/{name}/adapter", recursive=True)
    assert len(found) == 1, f"attach the output of stage2-s4-offset-distillation version 2 (found {found} for {name})"
    got = hashlib.sha256(Path(found[0], "adapter_model.safetensors").read_bytes()).hexdigest()
    assert got == want, f"{found[0]}: sha256 {got}, S4's archive has {want}"
    trained_with = json.loads(Path(found[0], "run_config.json").read_text())["policy_path"]
    assert trained_with == POLICY_PATH, f"{name} was trained with {trained_with}, this session has {POLICY_PATH}"
    ADAPTER_DIR[name] = found[0]
print("six adapters: sha256 equal to S4's archive")
""")
md("## 7. Helpers: parallel jobs with resume and a deadline")
code(s4_cell("def run_jobs(jobs") + """

HARNESS_ROOT = f"{OUT_ROOT}/s4_harness"    # S4's harness gate reads only this folder (see section 9)
ANALYZE = f"cd {REPO} && {PY} -S noise_reachability/analyze_stage2_s4.py --root {HARNESS_ROOT}"
""")
md("## 8. Fixed-noise wrapper check on task 6; stops the run if it fails")
code(s4_cell("CHECK_DONE = True"))
md("## 9. Harness: step 16's 12 committed 7/38 episodes, at least 11 reproduced; stops the run if it fails")
# The harness lives in its own folder: S4's gate checks every provenance record under its root, and would refuse
# record68/'s in a resumed session.
code(swap(s4_cell("HARNESS_DONE = False"), 'out = f"{OUT_ROOT}/harness/session{SESSION}"',
          'out = f"{HARNESS_ROOT}/harness/session{SESSION}"'))
md("## 10. The 192 episodes, 4 processes at a time")
code("""
def out68(name, j):
    return f"{OUT_ROOT}/record68/{name}/part{j}"


ALL_DONE = False
if HARNESS_DONE and not FAILURE:
    jobs = {}
    for name in ADAPTER_SHA256:
        for j, seeds in enumerate(SEED_PARTS):
            if not done(f"{out68(name, j)}/per_episode_lora.csv", seeds):
                jobs[f"record68_{name}_part{j}"] = (
                    f"cd {REPO} && {PY} -u noise_reachability/record_s4_state68.py --lora_dir {ADAPTER_DIR[name]} "
                    f"--policy_path {POLICY_PATH} --seeds {seeds} --output_dir {out68(name, j)}", len(jobs) % 2)
    ALL_DONE = run_stage("record68", jobs, len(ADAPTER_SHA256) * len(SEED_PARTS))
""")
md("## 11. Analysis: are these S4's episodes, and where do they fail?")
code("""
if ALL_DONE and not FAILURE:
    r = sh(f"cd {REPO} && {PY} noise_reachability/analyze_s4_state68.py --root {OUT_ROOT} --out {OUT_ROOT}/s4_state68_report.txt",
           check=False, env=RUN_ENV)
    if r.returncode != 0:
        fail("the analysis did not read the run: see its message; the episodes are in the zip")
if not FAILURE:
    print("DONE" if ALL_DONE else "WORK REMAINS: add this version's output as a second input and Save & Run All again")
""")
md("## 12. Files for the repo")
code("""
sh(f"cd '{OUT_ROOT}' && zip -q -r /kaggle/working/s4_state68_results.zip . && du -h /kaggle/working/s4_state68_results.zip")
print(f"session time used: {(time.time() - T_SESSION) / 3600:.1f} h")
if FAILURE:
    raise RuntimeError(FAILURE)
""")

nb = {"cells": cells, "metadata": s4["metadata"], "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    lines = c["source"].split("\n")
    c["source"] = [x + "\n" for x in lines[:-1]] + [lines[-1]]
OUT.write_text(json.dumps(nb, indent=1) + "\n")
print("wrote", OUT, len(cells), "cells")
