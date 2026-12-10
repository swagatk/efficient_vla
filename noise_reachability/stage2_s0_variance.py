"""Stage 2 S0: Keller-style variance decomposition of the base policy's single-episode success (README "Stage 2 S0").

No new episodes. Reads the committed per-episode files of the base policy (`lerobot/smolvla_libero`,
`n_action_steps=10`, sampled noise, init states 0-9): step 0 (all 10 tasks, seeds 0-2), step 1 (tasks 0, 4, 6, 7, 8,
seeds 3-15) and step 6's base (tasks 4, 6, 7, 8, seeds 16-31), and splits the variance into task, reproducible
state-within-task and execution parts (`variance_decomposition.py`). Every source's sha256 is recorded; a duplicated
(task, seed, state) refuses the run.

    python -S noise_reachability/stage2_s0_variance.py --out week6/stage2_s0/variance
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import variance_decomposition as vd  # noqa: E402
from stage2_s0_stratified import git_state  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SOURCES = {
    "step0": "week6/noise_reachability_step0_kaggle/nas10_all_tasks/per_episode.csv",
    "step1": "week6/noise_reachability_step1_kaggle/nas10_step1/per_episode.csv",
    "step6_base": "week6/noise_reachability_step6_kaggle/run/eval/per_episode_base.csv",
}
# name: (tasks, seeds, what it is)
DESIGNS = {
    "weak5_k16": ((0, 4, 6, 7, 8), range(0, 16), "the five weak tasks, 16 runs per state (steps 0 + 1)"),
    "weak4_no_task8_k16": ((0, 4, 6, 7), range(0, 16), "without task 8 (its stove is not fixed by the init state)"),
    "weak5_k3": ((0, 4, 6, 7, 8), range(0, 3), "the five weak tasks at Keller's k = 3 (seeds 0-2)"),
    "all10_k3": (tuple(range(10)), range(0, 3), "all 10 tasks at Keller's k = 3 (step 0)"),
    "tasks4678_k32": ((4, 6, 7, 8), range(0, 32), "tasks 4, 6, 7, 8, 32 runs per state (steps 0 + 1 + 6)"),
}
STATES = range(10)
BOOT_REPS, BOOT_SEED = 2000, 0


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(repo: Path) -> tuple[dict, dict]:
    """{(task, seed, state): success} over all sources, and {source: (path, sha256)}."""
    episodes, sources = {}, {}
    for name, rel in SOURCES.items():
        path = repo / rel
        sources[name] = (rel, sha256(path))
        for r in csv.DictReader(open(path)):
            key = (int(r["task_id"]), int(r["seed"]), int(r["init_state"]))
            if key in episodes:
                raise SystemExit(f"duplicated episode {key} (second copy in {rel})")
            episodes[key] = int(r["success"])
    return episodes, sources


def design_cells(episodes: dict, tasks, seeds) -> dict:
    cells = {}
    for t in tasks:
        for s in STATES:
            runs = []
            for seed in seeds:
                if (t, seed, s) not in episodes:
                    raise SystemExit(f"missing episode task {t} seed {seed} state {s}")
                runs.append(episodes[(t, seed, s)])
            cells[(t, s)] = runs
    return cells


def run(episodes: dict) -> dict:
    out = {}
    for name, (tasks, seeds, what) in DESIGNS.items():
        cells = design_cells(episodes, tasks, seeds)
        d = vd.decompose(cells)
        d["interval95"] = vd.bootstrap(cells, reps=BOOT_REPS, seed=BOOT_SEED)
        d["what"] = what
        out[name] = d
    return out


def format_report(results: dict, sources: dict) -> str:
    lines = ["Variance of single-episode success: task / reproducible state within task / execution (shares of the",
             "sum; nested method of moments, variance_decomposition.py; 95% bootstrap intervals over tasks and states,",
             f"{BOOT_REPS} draws, seed {BOOT_SEED}; runs kept whole). Base policy, n_action_steps 10, init states 0-9.", ""]
    for name, d in results.items():
        sh, ci = d["shares"], d["interval95"]
        lines.append(f"{name}: {d['what']}; {len(d['tasks'])} tasks x {d['states_per_task']} states x "
                     f"{d['runs_per_state']} runs = {d['episodes']} episodes, success {100 * d['success_rate']:.1f}%")
        for key in ("task", "state", "execution"):
            lines.append(f"  {key:9s} {100 * sh[key]:5.1f}%  ({100 * ci[key][0]:.1f}-{100 * ci[key][1]:.1f})  "
                         f"raw {d['raw'][key]:+.4f}")
    lines.append("")
    lines.append("Keller et al. (arXiv 2610.29730, Sec. 4.4), for comparison: round 0, task 71-76%, within-task 3-7%;")
    lines.append("round 10, task 27-37%, within-task 20-25%, execution 44% (their primaries, 10 tasks x 50 states x 3).")
    lines.append("Sources: " + "; ".join(f"{k} {p} sha256 {h[:12]}" for k, (p, h) in sources.items()))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", type=Path, default=REPO)
    ap.add_argument("--out", type=Path, required=True, help="output stem: writes <out>.txt and <out>.json")
    args = ap.parse_args(argv)
    episodes, sources = load(args.repo)
    results = run(episodes)
    text = format_report(results, sources)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{args.out}.txt").write_text(text + "\n")
    Path(f"{args.out}.json").write_text(json.dumps({"provenance": git_state(args.repo), "sources": sources,
                                                    "results": results}, indent=1) + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
