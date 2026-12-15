"""P0 of README "Second VLA: pi0": speed, memory and repeatability of pi0 on one Colab GPU (an L4 or an A100).

    python noise_reachability/analyze_pi0_timing.py --root <run> --out <txt>

Reads the two jobs run one after the other with one process (one/), then ``parallel`` processes at once (many/), as
many as the GPU's memory and the host RAM allow (``choose_parallel``, at most MAX_PARALLEL). In many/ each process is a
copy of one job (``copy_names``: at least two copies, so one process runs both jobs again where only one fits). Every
episode is recorded (``<stage>/<job>/record/episodes``), and an episode repeats only if its executed actions are bit for
bit the same at every step as in one/, its recorded states too, and its success and step count. Success and steps alone
cannot show it: two episodes that both run out of steps look the same however differently they moved (the first P0
run, 2026-12-15, where all 12 episodes did). No success rate is read here.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "self_filtered_bc"))
from rollout_data import load_episode  # noqa: E402

JOBS = ("sampled", "repeat")
IDS = (0, 1, 2)
TASK, STATE = 5, 0          # pi0 succeeded on 3 of 3 sampled episodes here on the laptop: episodes end at different steps
FRAME_STRIDE = 100          # recorded states every 100 steps; the actions are recorded at every step
GPUS = ("L4", "A100")       # P0 picks the GPU type of P1-P3; all their episodes then run on it
GB_PER_JOB = 20             # host RAM per pi0 process while loading (laptop: 18-19 GB)
GPU_MIB_PER_JOB = 10_500    # GPU memory per pi0 process (L4, first P0 run: peak 9,905 MiB for one, 19,807 for two)
MAX_PARALLEL = 4
PLAN_EPISODES, PLAN_STEPS = 1_740, 520   # P1-P3 at most (README "Second VLA: pi0", Cost), each at most 520 steps
TIME = re.compile(r"^\[search\] \S+ noise (\d+) seed \d+ init \d+: success=([01]) steps=(\d+) time=([0-9.]+)s$")


def choose_parallel(gpu_mib: float, ram_available_gb: float) -> int:
    """pi0 processes that fit at once: by GPU memory (95% of it) and host RAM (2 GB kept free), 1 to MAX_PARALLEL."""
    by_gpu = int(0.95 * gpu_mib // GPU_MIB_PER_JOB)
    by_ram = int((ram_available_gb - 2) // GB_PER_JOB)
    return max(1, min(MAX_PARALLEL, by_gpu, by_ram))


def copy_names(parallel: int) -> list[tuple[str, str]]:
    """(folder, family) of each process in many/: ``parallel`` copies, alternating the jobs, and at least one per job."""
    return [(f"{JOBS[k % len(JOBS)]}_{k}", JOBS[k % len(JOBS)]) for k in range(max(parallel, len(JOBS)))]


def load(root, stage, folder, family) -> dict[int, tuple[int, int, float]]:
    """{noise id: (success, steps, seconds)} from the log; the csv must hold the same episodes."""
    log = Path(root, "logs", f"{stage}_{folder}.log").read_text().splitlines()
    out = {int(m[1]): (int(m[2]), int(m[3]), float(m[4])) for m in map(TIME.match, log) if m}
    with open(Path(root, stage, folder, f"per_episode_{family}_state{STATE}.csv")) as f:
        rows = {int(r["seed"]) - 1000: (int(r["success"]), int(r["steps"])) for r in csv.DictReader(f)}
    if sorted(out) != list(IDS) or rows != {k: v[:2] for k, v in out.items()}:
        raise ValueError(f"{stage}/{folder}: log {out}, table {rows}; need ids {IDS}")
    return out


def load_records(root, stage, folder, family, outcomes) -> dict[int, dict]:
    """{noise id: recorded episode}; one per id, of this job's family, with the log's success and steps."""
    eps = [load_episode(p) for p in sorted(Path(root, stage, folder, "record", "episodes").glob("*.npz"))]
    out = {int(e["meta"]["noise_id"]): e for e in eps}
    if len(out) != len(eps) or sorted(out) != list(IDS):
        raise ValueError(f"{stage}/{folder}: recorded noise ids {sorted(e['meta']['noise_id'] for e in eps)}; need {IDS}")
    for k, e in out.items():
        m = e["meta"]
        if (m["noise_family"], m["task_id"], m["init_state"]) != (family, TASK, STATE):
            raise ValueError(f"{stage}/{folder} id {k}: recorded {m['noise_family']} task {m['task_id']} "
                             f"state {m['init_state']}; need {family} task {TASK} state {STATE}")
        if (int(m["success"]), int(m["steps"])) != outcomes[k][:2]:
            raise ValueError(f"{stage}/{folder} id {k}: record says {m['success']}, {m['steps']}; log {outcomes[k][:2]}")
    return out


def compare(a: dict, b: dict) -> dict:
    """Whether two recordings of one episode are the same, and where their actions first differ."""
    n = min(len(a["actions"]), len(b["actions"]))
    differ = np.flatnonzero((a["actions"][:n] != b["actions"][:n]).any(axis=1))
    same_actions = a["actions"].shape == b["actions"].shape and len(differ) == 0
    same_states = a["state"].shape == b["state"].shape and bool(np.array_equal(a["state"], b["state"]))
    same_outcome = (a["meta"]["success"], a["meta"]["steps"]) == (b["meta"]["success"], b["meta"]["steps"])
    first = int(differ[0]) if len(differ) else (None if same_actions else n)
    gap = float(np.abs(a["actions"][:n] - b["actions"][:n]).max()) if n else 0.0
    return {"same": same_actions and same_states and same_outcome, "same_actions": same_actions,
            "same_states": same_states, "same_outcome": same_outcome, "first_differing_step": first,
            "max_action_diff": gap}


def analyse(root) -> dict:
    timing = json.loads(Path(root, "timing.json").read_text())
    gpu, parallel = timing["gpu"], int(timing["parallel"])
    if not any(g in gpu for g in GPUS) or not 1 <= parallel <= MAX_PARALLEL:
        raise ValueError(f"timing.json: GPU {gpu!r}, {parallel} at once; need one of {GPUS}, 1 to {MAX_PARALLEL}")
    stages = sorted(p.name for p in Path(root).iterdir() if p.is_dir() and p.name not in ("logs",))
    if stages != ["many", "one"]:
        raise ValueError(f"stages {stages}: need one and many")
    copies = copy_names(parallel)
    found = sorted(p.name for p in Path(root, "many").iterdir() if p.is_dir())
    if found != sorted(f for f, _ in copies):
        raise ValueError(f"many/ holds {found}; {parallel} at once needs {sorted(f for f, _ in copies)}")
    runs = {"one": [(j, j) for j in JOBS], "many": copies}
    data = {s: {f: load(root, s, f, fam) for f, fam in runs[s]} for s in runs}
    recs = {s: {f: load_records(root, s, f, fam, data[s][f]) for f, fam in runs[s]} for s in runs}
    with open(Path(root, "memory.csv")) as f:
        mem = list(csv.DictReader(f))
    res = {"gpu": gpu, "parallel": parallel, "stages": {}}
    for s in runs:
        eps = [e for f in data[s] for e in data[s][f].values()]
        m = [r for r in mem if r["stage"] == s]
        res["stages"][s] = {"sec_per_step": sum(e[2] for e in eps) / sum(e[1] for e in eps),
                            "steps": sum(e[1] for e in eps), "successes": sum(e[0] for e in eps), "episodes": len(eps),
                            "peak_gpu_mib": max(int(r["gpu_mib"]) for r in m),
                            "min_ram_available_gb": min(float(r["ram_available_gb"]) for r in m)}
    res["episodes"] = {(f, k): compare(recs["one"][fam][k], recs["many"][f][k]) for f, fam in copies for k in IDS}
    res["same"] = sum(c["same"] for c in res["episodes"].values())
    one, many = res["stages"]["one"]["sec_per_step"], res["stages"]["many"]["sec_per_step"]
    res["speedup"] = parallel * one / many
    res["plan_hours"] = {"one": PLAN_EPISODES * PLAN_STEPS * one / 3600,
                         "many": PLAN_EPISODES * PLAN_STEPS * many / parallel / 3600}
    return res


def format_report(r) -> str:
    p = r["parallel"]
    names = {"one": "one process", "many": f"{p} processes at once" if p > 1 else "one process, second time"}
    lines = ['pi0 timing (README "Second VLA: pi0", P0); no success rate is read from these episodes',
             f"GPU {r['gpu']}; task {TASK} state {STATE}, noise ids {IDS[0]}-{IDS[-1]}, jobs {', '.join(JOBS)}"]
    for s, d in r["stages"].items():
        lines.append(f"{names[s]}: {d['sec_per_step']:.4f} s per step per process over {d['steps']} steps; peak GPU "
                     f"{d['peak_gpu_mib']} MiB; least host RAM available {d['min_ram_available_gb']:.1f} GB; "
                     f"{d['successes']} of {d['episodes']} episodes succeeded")
    total = len(r["episodes"])
    lines.append(f"repeatability: {r['same']} of {total} episodes of the second stage identical to the first "
                 "(every executed action bit for bit, recorded states, success and steps)")
    for (f, k), c in r["episodes"].items():
        if not c["same"]:
            lines.append(f"  {f} id {k}: actions {'same' if c['same_actions'] else 'differ'} (first at step "
                         f"{c['first_differing_step']}, largest difference {c['max_action_diff']:.3g}), states "
                         f"{'same' if c['same_states'] else 'differ'}, success and steps "
                         f"{'same' if c['same_outcome'] else 'differ'}")
    lines.append("P0: " + ("GO, every episode repeats" if r["same"] == total else "NO-GO, episodes do not repeat"))
    if p > 1:
        lines.append(f"{p} processes do {r['speedup']:.2f} x the steps per hour of one")
    else:
        lines.append("only one process fits (GPU memory or host RAM)")
    lines.append(f"P1-P3 at most ({PLAN_EPISODES} episodes of at most {PLAN_STEPS} steps), an estimate from these speeds: "
                 f"{r['plan_hours']['one']:.1f} h with one process"
                 + (f", {r['plan_hours']['many']:.1f} h with {p} at once" if p > 1 else ""))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    text = format_report(analyse(a.root))
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
