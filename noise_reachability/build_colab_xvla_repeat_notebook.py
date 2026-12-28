"""Builds noise_reachability/colab_xvla_repeat.ipynb (run from the repo root).

    python noise_reachability/build_colab_xvla_repeat_notebook.py <commit> [output path]

README "Diagnostic: does X-VLA repeat an episode on the L4?". GPU, code, environment and sanity cells are the census
notebook's (its builder is run and its cells are reused), so the machine is set up as in run 1. The jobs are
analyze_xvla_repeat.py's STAGES. Edit this builder, not the notebook.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path.cwd()
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_xvla_repeat as r  # noqa: E402

REF = sys.argv[1] if len(sys.argv) > 1 else "SET_AFTER_COMMIT"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "noise_reachability" / "colab_xvla_repeat.ipynb"
N_EPISODES = sum(len(r.states_of(j)) for j in r.JOBS.values())
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run([sys.executable, "noise_reachability/build_colab_xvla_census_notebook.py", REF, f"{tmp}/c.ipynb"],
                   check=True, capture_output=True)
    census = json.load(open(f"{tmp}/c.ipynb"))
    subprocess.run([sys.executable, "noise_reachability/build_colab_xvla_p1_notebook.py", REF, f"{tmp}/p1.ipynb"],
                   check=True, capture_output=True)
    p1 = json.load(open(f"{tmp}/p1.ipynb"))
CENSUS = ["".join(c["source"]) for c in census["cells"] if c["cell_type"] == "code"]
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")})


def census_cell(marker):
    found = [s for s in CENSUS if marker in s]
    assert len(found) == 1, marker
    return found[0]


def cut(text, start, end, new=""):
    """``text`` with everything from ``start`` up to ``end`` replaced; each must occur exactly once."""
    assert text.count(start) == 1 and text.count(end) == 1, (start, end)
    i, j = text.index(start), text.index(end)
    assert i < j
    return text[:i] + new + text[j:]


SETTINGS = census_cell("T_SESSION = time.time()")
SETTINGS = cut(SETTINGS, "# README.md \"Diagnostic: X-VLA's base run", "CHECKPOINT_REPO, CHECKPOINT_REVISION",
               '# README.md "Diagnostic: does X-VLA repeat an episode on the L4?"; nothing here is meant to be edited.\n')
SETTINGS = cut(SETTINGS, "RUN1_COMMIT = ", "N_ACTION_STEPS = 10")   # the census continues run 1, this test does not
SETTINGS = cut(SETTINGS, "MIN_NOISE_CHANGE = ", "GPU_TYPE = ")
SETTINGS = cut(SETTINGS, "HARNESS_TASK, ", "STOP_AT_H = ", f'''STAGES = {r.STAGES!r}
DRIVE_DIR = "/content/drive/MyDrive/efficient_vla_runs/xvla_repeat"   # not the census's folder, which stays as it is
OUT_ROOT = f"{{DRIVE_DIR}}/run1"
IMAGES = "/content/xvla_repeat_images"      # camera images stay on this machine; the report measures them here
''')
SETTINGS = cut(SETTINGS, 'print(f"X-VLA census at', "def sh(cmd", f'''print(f"X-VLA repeatability at {{REPO_REF}}: {N_EPISODES} episodes in {{len(STAGES)}} stages on a Colab {{GPU_TYPE}}; output {{OUT_ROOT}}")


''')
SETTINGS = SETTINGS.replace("STOP_AT_H = 22.0", "STOP_AT_H = 5.0")
RESUME, = ["".join(c["source"]) for c in p1["cells"] if c["cell_type"] == "code" and "RESUMING" in "".join(c["source"])]
RESUME = RESUME[:RESUME.index("def read_csv")].rstrip() + '''

hosts = {json.loads(q)["host"] for f in Path(OUT_ROOT, "runs").glob("*/provenance.jsonl") for q in f.read_text().splitlines()}
if hosts - {os.uname().nodename}:                        # another machine is not a repeat: start again, keep the old jobs
    print("another machine than the earlier jobs': they are set aside and every job runs again", flush=True)
    Path(OUT_ROOT, "runs").rename(Path(OUT_ROOT, f"other_machine_session{SESSION}"))
for d in sorted(Path(OUT_ROOT, "runs").glob("*")):       # a job is one process from its first episode: never continued
    if not d.name.startswith("_aborted_") and not (d / "done.json").exists():
        print("set aside an unfinished job:", d.name, flush=True)
        d.rename(d.parent / f"_aborted_{d.name}_session{SESSION}")
'''
HELPERS = census_cell("def run_jobs(jobs")
HELPERS = HELPERS[:HELPERS.index("RENAME = ")].rstrip() + '''


TRACE = (f"cd {REPO} && {PY} -u noise_reachability/replay_trace.py --policy_path {POLICY_PATH} --rename_map '{{}}' "
         f"--n_action_steps {N_ACTION_STEPS} --max_steps 520")
ANALYZE = f"cd {REPO} && {PY} noise_reachability/analyze_xvla_repeat.py --root {OUT_ROOT} --images {IMAGES}"


def trace_command(name, job):
    return (f"{TRACE} --task_id {job['task']} --init_states {job['states']} --seed {71000 + job['task']} "
            f"--probe {job['probe']} --output_dir {OUT_ROOT}/runs/{name} --images_dir {IMAGES}/{name}")
'''

md(f"""
# Does X-VLA repeat an episode on the L4?

`noise_reachability/README.md`, "Diagnostic: does X-VLA repeat an episode on the L4?". The census stopped because task 2
state 5 failed in P1 and succeeded in its rerun with the same seed. This runs {N_EPISODES} of P1's episodes again,
several times each, and records where two runs of one episode first differ. No census draw is run.

**Before running:** Runtime > Change runtime type > **L4 GPU** (nothing else is accepted), High-RAM if offered; the
`HF_TOKEN` secret with notebook access. **Run all.** About 1 to 1.5 h (an estimate). Results go to Google Drive
(`MyDrive/efficient_vla_runs/xvla_repeat/run1`); the census's folder is not touched. If the session ends, open the
notebook again and **Run all**: finished jobs are kept if Colab gives the same machine, else all jobs run again.

Download from step 10: `xvla_repeat_results.zip` (also in the Drive folder).
""")
md("## 1. Settings")
code(SETTINGS)
md("## 2. GPU (an L4 only), RAM, Drive and the Hugging Face token")
code(census_cell("drive.mount"))
md("## 3. Code")
code(census_cell("log -1 --format='%H %s'"))
md("## 4. Environment (as in the census; several minutes)")
code(census_cell("uv venv"))
md("## 5. Sanity checks, tests, X-VLA's checkpoint (3.5 GB) and its tokenizer")
code(census_cell("RUN_ENV = dict(os.environ"))
md("## 6. Resume: one commit for every session; unfinished jobs are set aside and run again whole")
code(RESUME)
md("## 7. Helpers")
code(HELPERS)
md("## 8. The episodes, stage by stage (the jobs of one stage run at the same time)")
code('''
ALL_DONE = False
for i, stage in enumerate(STAGES, 1):
    todo = [n for n in stage if not Path(OUT_ROOT, "runs", n, "done.json").exists()]
    for n in stage if todo else []:                       # both jobs of a pair or none: they must run at the same time
        d = Path(OUT_ROOT, "runs", n)
        if d.exists():
            d.rename(d.parent / f"_aborted_{n}_session{SESSION}_{int(time.time() * 1000)}")
    todo = list(stage) if todo else []
    if hours_left() <= 0:
        break
    print(f"stage {i} of {len(STAGES)}: {todo or 'done'}; {hours_left():.1f} h left", flush=True)
    codes = run_jobs({n: (trace_command(n, stage[n]), 0) for n in todo}, max_parallel=len(stage)) if todo else {}
    if failed(codes):
        fail(f"stage {i} failed: {failed(codes)}; see logs/")
        break
else:
    ALL_DONE = all(Path(OUT_ROOT, "runs", n, "done.json").exists() for stage in STAGES for n in stage)
''')
md("## 9. The report")
code('''
if FAILURE:
    print("FAILED:", FAILURE)
elif not ALL_DONE:
    print("WORK REMAINS: open the notebook again, L4 runtime, Run all (finished jobs are kept)")
else:
    r = sh(f"{ANALYZE} --out {OUT_ROOT}/xvla_repeat_report.txt", check=False, env=RUN_ENV)
    if r.returncode != 0:
        fail("the analysis failed: the traces are in the zip")
''')
md("## 10. Download")
code('''
sh(f"cd '{OUT_ROOT}' && rm -f xvla_repeat_results.zip /content/xvla_repeat_results.zip && zip -q -r /content/xvla_repeat_results.zip . && cp /content/xvla_repeat_results.zip .")
sh("du -h /content/xvla_repeat_results.zip")
print(f"session time used: {(time.time() - T_SESSION) / 3600:.1f} h")
from google.colab import files
files.download("/content/xvla_repeat_results.zip")
if FAILURE:
    raise RuntimeError(FAILURE)
''')

nb = {"cells": cells, "metadata": census["metadata"], "nbformat": 4, "nbformat_minor": 5}
for cell in nb["cells"]:
    lines = cell["source"].split("\n")
    cell["source"] = [q + "\n" for q in lines[:-1]] + [lines[-1]]
OUT.write_text(json.dumps(nb, indent=1) + "\n")
print("wrote", OUT, len(cells), "cells")
