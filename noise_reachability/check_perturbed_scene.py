#!/usr/bin/env python3
"""Stage 2 S3's perturbed-scene check (README.md, "Stage 2 S3"): is a perturbed init state a valid scene?

A perturbed state moves objects in x and y (``vla_core.envs.perturbed_init_state``); one that overlaps another object or
leaves a support is pushed or falls. For each (scale, seed) this resets the task to the perturbed state (no policy), then
runs REST_STEPS more no-op steps (here only; an episode starts right after the reset as always), and takes each object's
*shift*, rest position minus start position. The benchmark state's own objects shift too: in task 0 some objects lying
on their side are still in the air after LiberoEnv's 10 settling steps and come to rest about 5 steps later. So a scene
is *valid* if every object's shift differs from its shift from the unperturbed benchmark state (scale 0, measured
first) by at most MAX_EXCESS metres. The hit noise and its control run on the same scenes, so refusing a scene cannot
favour either.

The check also confirms the perturbation reached the simulator (``applied``): right after each reset, the objects' x/y
are compared with their x/y right after the benchmark reset. A perturbation that never arrived leaves them equal (the
simulator is deterministic) and would otherwise pass as a valid scene at small scales: if they moved by NOT_MOVED or
less, the check stops with an error. A scene that moved, but by less than half the injected offset's size (an object
pushed back while settling), is *invalid*, as one that fails the shift test (second review 2026-12-11: stopping on it
would end a whole run). Every row keeps its after-reset x/y (``after_xy``) for this.

Results are appended, one JSON line per reset, to ``<output_dir>/perturbed_scene_state<i>.jsonl`` (a rerun skips
finished resets); provenance to ``provenance_scene.jsonl`` (not ``provenance.jsonl``: these records have no policy).
At most --max_resets_per_process per call (exit code 3: call again). Run from the repo root with the repo root on
PYTHONPATH (FAIL-003).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "noise_reachability"))

EXIT_MORE = 3
MAX_EXCESS = 0.01               # metres between an object's shift and its shift from the benchmark state
NOT_MOVED = 1e-9                # metres: a perturbed scene this close to the benchmark reset never got the perturbation
REST_STEPS = 20                 # no-op steps after the reset before the rest positions are read
ARM_DIMS = range(1, 8)          # flattened-state indices of the arm joints (index 0 is time)


def scene_check_file(out, state: int) -> Path:
    return Path(out) / f"perturbed_scene_state{state}.jsonl"


def object_xyz(varying_idx) -> list[tuple[int, int, int]]:
    """(x, y, z) flattened-state indices of each object, from the varying dimensions: past the arm, they come in x, y
    pairs at the start of each object's free joint, z next."""
    obj = [int(i) for i in varying_idx if int(i) not in ARM_DIMS]
    if len(obj) % 2 or any(obj[j + 1] != obj[j] + 1 for j in range(0, len(obj), 2)):
        raise ValueError(f"varying object dimensions are not x, y pairs: {obj}")
    return [(obj[j], obj[j] + 1, obj[j] + 2) for j in range(0, len(obj), 2)]


def shifts(start, rest, xyz) -> list[list[float]]:
    """Each object's shift (x, y, z) from a start to a rest flattened state."""
    import numpy as np

    return [(np.asarray(rest)[list(i)] - np.asarray(start)[list(i)]).tolist() for i in xyz]


def object_xy(vector, xyz) -> list[float]:
    """The objects' x, y from a flattened state."""
    import numpy as np

    return np.asarray(vector, dtype=np.float64)[[i for x, y, _ in xyz for i in (x, y)]].tolist()


def applied(after_xy, after_xy_benchmark, start_xy, bench_xy) -> dict:
    """Did the injected offset (start - benchmark state) reach the simulator? A perturbation that never arrived leaves
    the after-reset x/y equal to the benchmark reset's (the simulator is deterministic), so it *arrived* if the scene
    moved from the benchmark reset by at least half the injected offset's size. ``error`` (how far the move is from the
    injected offset) is recorded only: an object pushed out of an overlap during the settling steps makes it large,
    and the validity check, not this one, refuses that scene (smoke 2026-12-11, 0/33 scale 1.0 seed 1004)."""
    import numpy as np

    a, ab, s, b = (np.asarray(v, dtype=np.float64) for v in (after_xy, after_xy_benchmark, start_xy, bench_xy))
    injected = float(np.linalg.norm(s - b))
    moved = float(np.linalg.norm(a - ab))
    err = float(np.linalg.norm((a - ab) - (s - b)))
    return {"injected": injected, "moved": moved, "error": err, "arrived": moved >= 0.5 * injected > 0}


def excess(shift, shift_benchmark) -> float:
    """Largest distance between an object's shift and its shift from the benchmark state."""
    import numpy as np

    return max(float(np.linalg.norm(np.subtract(a, b))) for a, b in zip(shift, shift_benchmark, strict=True))


def free_joint_positions(sim) -> set[int]:
    """Flattened-state indices of the x of every free joint (MuJoCo joint type 0); used to check object_xyz."""
    m = sim.model
    return {1 + int(m.jnt_qposadr[j]) for j in range(m.njnt) if int(m.jnt_type[j]) == 0}


def done_keys(path) -> dict:
    rows = [json.loads(line) for line in open(path)] if Path(path).exists() else []
    return {(r["scale"], r["seed"]): r for r in rows}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task_id", type=int, required=True)
    p.add_argument("--init_state", type=int, required=True)
    p.add_argument("--scales", required=True, help="e.g. 0.1,0.3,1")
    p.add_argument("--seeds", required=True, help="perturbation seeds per scale, e.g. 0-7 (each scale has its own seeds "
                                                  "only if given as SCALE:SEEDS;... )")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--max_resets_per_process", type=int, default=10)
    return p.parse_args(argv)


def plan(scales: list[float], seeds: dict, done: dict) -> list[tuple[float, int]]:
    """(scale, seed) resets still to run: the benchmark (0.0, 0) first, then each scale's seeds."""
    jobs = [(0.0, 0)] + [(f, s) for f in scales for s in seeds[f]]
    return [j for j in jobs if j not in done]


def parse_scale_seeds(scales: str, seeds: str) -> tuple[list[float], dict]:
    """'0.1,0.3' with '100-107' (the same seeds at every scale) or '0.1:100-107;0.3:300-307'."""
    from vla_core.envs import parse_index_ranges

    fs = [float(x) for x in scales.split(",")]
    if any(not f > 0 for f in fs) or len(set(fs)) != len(fs):
        raise ValueError(f"scales must be distinct and > 0: {scales}")
    if ":" in seeds:
        per = {float(a): parse_index_ranges(b) for a, b in (part.split(":") for part in seeds.split(";"))}
        if set(per) != set(fs):
            raise ValueError(f"seeds given for {sorted(per)}, scales {fs}")
        return fs, per
    return fs, {f: parse_index_ranges(seeds) for f in fs}


def main(argv=None) -> int:
    args = parse_args(argv)
    scales, seeds = parse_scale_seeds(args.scales, args.seeds)
    path = scene_check_file(args.output_dir, args.init_state)
    done = done_keys(path)
    jobs = plan(scales, seeds, done)
    print(f"[pscene] {path.name}: {len(jobs)} resets to run", flush=True)
    if not jobs:
        return 0
    if "robosuite_mujoco_patch" not in sys.modules:
        raise SystemExit("robosuite_mujoco_patch is not loaded: run with the repo root on PYTHONPATH (FAIL-003)")
    import numpy as np

    from check_scene import inner_env
    from vla_core.envs import (init_state_spread, libero_env_config, make_libero_env, override_init_state,
                               perturbed_init_state, reset_to_init_state, restore_init_states)
    from vla_core.provenance import append_jsonl, collect, git_state

    path.parent.mkdir(parents=True, exist_ok=True)
    record = collect(str(REPO_ROOT), vars(args))
    record["git_dirty_noise_reachability"] = git_state(str(REPO_ROOT), ("noise_reachability",))["git_dirty"]
    append_jsonl(str(path.parent / "provenance_scene.jsonl"), record)
    env = make_libero_env(libero_env_config(args.task_id, hard_reset=True))
    try:
        bench = env._init_states
        idx, _ = init_state_spread(bench)
        xyz = object_xyz(idx)
        shift0 = done.get((0.0, 0), {}).get("shift")
        after0 = done.get((0.0, 0), {}).get("after_xy")
        for f, seed in jobs[: args.max_resets_per_process]:
            start = perturbed_init_state(bench, args.task_id, args.init_state, f, seed)
            override_init_state(env, args.init_state, start)
            reset_to_init_state(env, args.init_state, seed=0)
            sim = inner_env(env).sim
            if not {x for x, _, _ in xyz} <= free_joint_positions(sim):
                raise RuntimeError(f"object dimensions {xyz} are not free-joint positions {free_joint_positions(sim)}")
            after = object_xy(sim.get_state().flatten(), xyz)
            for _ in range(REST_STEPS):
                env.step(np.zeros(7))
            shift = shifts(start, sim.get_state().flatten(), xyz)
            row = {"task_id": args.task_id, "init_state": args.init_state, "scale": f, "seed": seed, "shift": shift,
                   "after_xy": after}
            if f == 0.0:
                shift0, after0 = shift, after
            else:
                row["applied"] = applied(after, after0, object_xy(start, xyz), object_xy(bench[args.init_state], xyz))
                if not row["applied"]["moved"] > NOT_MOVED:
                    raise RuntimeError(f"scale {f} seed {seed}: the perturbation did not reach the simulator "
                                       f"{row['applied']}")
                row["excess"] = excess(shift, shift0)
                row["valid"] = row["excess"] <= MAX_EXCESS and row["applied"]["arrived"]
            with open(path, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"[pscene] task {args.task_id} state {args.init_state} scale {f} seed {seed}: "
                  f"{row.get('excess', 'benchmark')} {row.get('valid', '')}", flush=True)
    finally:
        restore_init_states(env)
        env.close()
    return EXIT_MORE if len(jobs) > args.max_resets_per_process else 0


if __name__ == "__main__":
    sys.exit(main())
