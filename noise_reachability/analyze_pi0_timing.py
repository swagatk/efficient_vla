"""P0 of README "Second VLA: pi0": speed, memory and repeatability of pi0 on one Colab GPU.

    python3 -S noise_reachability/analyze_pi0_timing.py --root <run> --out <txt>

Reads the same two jobs run one after the other (one/), then at the same time (two/) or, where two processes do not fit
in RAM, one after the other once more (again/). No success rate is read from it.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

JOBS = ("sampled", "repeat")
IDS = (0, 1, 2)
TASK, STATE = 0, 0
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


def analyse(root) -> dict:
    stages = [s for s in ("one", "two", "again") if Path(root, s).exists()]
    if len(stages) != 2 or stages[0] != "one":
        raise ValueError(f"stages {stages}: need one, then two or again")
    data = {s: {j: load(root, s, j) for j in JOBS} for s in stages}
    res = {"stages": {}}
    with open(Path(root, "memory.csv")) as f:
        mem = list(csv.DictReader(f))
    for s in stages:
        eps = [e for j in JOBS for e in data[s][j].values()]
        m = [r for r in mem if r["stage"] == s]
        res["stages"][s] = {"sec_per_step": sum(e[2] for e in eps) / sum(e[1] for e in eps), "steps": sum(e[1] for e in eps),
                            "peak_gpu_mib": max(int(r["gpu_mib"]) for r in m),
                            "min_ram_available_gb": min(float(r["ram_available_gb"]) for r in m)}
    res["same"] = sum(data["one"][j][k][:2] == data[stages[1]][j][k][:2] for j in JOBS for k in IDS)
    if "two" in stages:
        res["speedup"] = 2 * res["stages"]["one"]["sec_per_step"] / res["stages"]["two"]["sec_per_step"]
    return res


def format_report(r) -> str:
    lines = ['pi0 timing (README "Second VLA: pi0", P0); no success rate is read from these episodes']
    for s, d in r["stages"].items():
        lines.append(f"{NAMES[s]}: {d['sec_per_step']:.4f} s per step per process over {d['steps']} steps; peak GPU "
                     f"{d['peak_gpu_mib']} MiB; least host RAM available {d['min_ram_available_gb']:.1f} GB")
    lines.append(f"repeatability: {r['same']} of {len(JOBS) * len(IDS)} episodes identical (success, steps) in both stages")
    lines.append("P0: " + ("GO, every episode repeats" if r["same"] == len(JOBS) * len(IDS) else "NO-GO, episodes do not repeat"))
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
