"""P0 of README "Second VLA: pi0": speed, memory and repeatability of pi0 on one Colab GPU.

    python noise_reachability/analyze_pi0_timing.py --root <run> --out <txt>

Reads the same two jobs run one after the other (one/), then at the same time (two/) or, where two processes do not fit
in RAM, one after the other once more (again/). Each episode is also recorded (``<stage>/<job>/record/episodes``), and an
episode repeats only if its executed actions are bit for bit the same at every step, its recorded states too, and its
success and step count. Success and steps alone cannot show it: two episodes that both run out of steps look the same
however differently they moved (the first P0 run, 2026-12-15, where all 12 episodes did). No success rate is read here.
"""
import argparse
import csv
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
NAMES = {"one": "one process", "two": "two processes at once", "again": "one process, second time"}
TIME = re.compile(r"^\[search\] \S+ noise (\d+) seed \d+ init \d+: success=([01]) steps=(\d+) time=([0-9.]+)s$")


def load(root, stage, job) -> dict[int, tuple[int, int, float]]:
    """{noise id: (success, steps, seconds)} from the log; the csv must hold the same episodes."""
    log = Path(root, "logs", f"{stage}_{job}.log").read_text().splitlines()
    out = {int(m[1]): (int(m[2]), int(m[3]), float(m[4])) for m in map(TIME.match, log) if m}
    with open(Path(root, stage, job, f"per_episode_{job}_state{STATE}.csv")) as f:
        rows = {int(r["seed"]) - 1000: (int(r["success"]), int(r["steps"])) for r in csv.DictReader(f)}
    if sorted(out) != list(IDS) or rows != {k: v[:2] for k, v in out.items()}:
        raise ValueError(f"{stage}/{job}: log {out}, table {rows}; need ids {IDS}")
    return out


def load_records(root, stage, job, outcomes) -> dict[int, dict]:
    """{noise id: recorded episode}; one per id, of this job's family, with the log's success and steps."""
    eps = [load_episode(p) for p in sorted(Path(root, stage, job, "record", "episodes").glob("*.npz"))]
    out = {int(e["meta"]["noise_id"]): e for e in eps}
    if len(out) != len(eps) or sorted(out) != list(IDS):
        raise ValueError(f"{stage}/{job}: recorded noise ids {sorted(e['meta']['noise_id'] for e in eps)}; need {IDS}")
    for k, e in out.items():
        m = e["meta"]
        if (m["noise_family"], m["task_id"], m["init_state"]) != (job, TASK, STATE):
            raise ValueError(f"{stage}/{job} id {k}: recorded {m['noise_family']} task {m['task_id']} "
                             f"state {m['init_state']}; need {job} task {TASK} state {STATE}")
        if (int(m["success"]), int(m["steps"])) != outcomes[k][:2]:
            raise ValueError(f"{stage}/{job} id {k}: record says {m['success']}, {m['steps']}; log {outcomes[k][:2]}")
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
    stages = [s for s in ("one", "two", "again") if Path(root, s).exists()]
    if len(stages) != 2 or stages[0] != "one":
        raise ValueError(f"stages {stages}: need one, then two or again")
    data = {s: {j: load(root, s, j) for j in JOBS} for s in stages}
    recs = {s: {j: load_records(root, s, j, data[s][j]) for j in JOBS} for s in stages}
    res = {"stages": {}}
    with open(Path(root, "memory.csv")) as f:
        mem = list(csv.DictReader(f))
    for s in stages:
        eps = [e for j in JOBS for e in data[s][j].values()]
        m = [r for r in mem if r["stage"] == s]
        res["stages"][s] = {"sec_per_step": sum(e[2] for e in eps) / sum(e[1] for e in eps),
                            "steps": sum(e[1] for e in eps), "successes": sum(e[0] for e in eps),
                            "peak_gpu_mib": max(int(r["gpu_mib"]) for r in m),
                            "min_ram_available_gb": min(float(r["ram_available_gb"]) for r in m)}
    res["episodes"] = {(j, k): compare(recs["one"][j][k], recs[stages[1]][j][k]) for j in JOBS for k in IDS}
    res["same"] = sum(c["same"] for c in res["episodes"].values())
    if "two" in stages:
        res["speedup"] = 2 * res["stages"]["one"]["sec_per_step"] / res["stages"]["two"]["sec_per_step"]
    return res


def format_report(r) -> str:
    lines = ['pi0 timing (README "Second VLA: pi0", P0); no success rate is read from these episodes',
             f"task {TASK} state {STATE}, noise ids {IDS[0]}-{IDS[-1]}, jobs {', '.join(JOBS)}"]
    for s, d in r["stages"].items():
        lines.append(f"{NAMES[s]}: {d['sec_per_step']:.4f} s per step per process over {d['steps']} steps; peak GPU "
                     f"{d['peak_gpu_mib']} MiB; least host RAM available {d['min_ram_available_gb']:.1f} GB; "
                     f"{d['successes']} of {len(JOBS) * len(IDS)} episodes succeeded")
    total = len(JOBS) * len(IDS)
    lines.append(f"repeatability: {r['same']} of {total} episodes identical in both stages "
                 "(every executed action bit for bit, recorded states, success and steps)")
    for (j, k), c in r["episodes"].items():
        if not c["same"]:
            lines.append(f"  {j} id {k}: actions {'same' if c['same_actions'] else 'differ'} (first at step "
                         f"{c['first_differing_step']}, largest difference {c['max_action_diff']:.3g}), states "
                         f"{'same' if c['same_states'] else 'differ'}, success and steps "
                         f"{'same' if c['same_outcome'] else 'differ'}")
    lines.append("P0: " + ("GO, every episode repeats" if r["same"] == total else "NO-GO, episodes do not repeat"))
    if "speedup" in r:
        lines.append(f"two processes do {r['speedup']:.2f} x the steps per hour of one")
    else:
        lines.append("two processes at once: not run (host RAM)")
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
