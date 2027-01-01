"""New starting layouts for one LIBERO-10 task (README, "Broad distillation pilot"); no policy, no renderer, no GPU.

A reset without an official initial state draws the objects, and the arm's small joint noise, as LIBERO's own initial
states were drawn. Layout i is the i-th kept reset; candidate c is drawn under seed 910000 + 1000 x task + c. A candidate
within ``--min_mm`` of an official state (largest horizontal displacement of any object) is skipped, so no training layout
is an official one. The states are saved, and the saved file is what the run uses: on a task whose fixture moves (8), the
same seed does not give the same state at every point of a process, so the seeds alone would not reproduce them.

    CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD python noise_reachability/make_layouts.py --task_id 0 --n 360 \
        --out week6/broad_pilot/layouts/task_0.npz
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

SEED_BASE, SEED_PER_TASK = 910_000, 1000


def displacement(a, b):
    """[len(a), len(b)] largest horizontal displacement over the objects; inputs are layouts x objects x 2."""
    return np.linalg.norm(a[:, None] - b[None], axis=-1).max(-1)


def select(n, draw, official_xy, xy_of, min_mm, max_candidates):
    """The first n candidates that are at least ``min_mm`` from every official state: (states, candidate numbers, skipped)."""
    kept, numbers, skipped = [], [], []
    for c in range(max_candidates):
        if len(kept) == n:
            break
        state = draw(c)
        if displacement(official_xy, xy_of(state[None])).min() < min_mm:
            skipped.append(c)
            continue
        kept.append(state)
        numbers.append(c)
    if len(kept) < n:
        raise RuntimeError(f"only {len(kept)} of {n} layouts from {max_candidates} candidates")
    return np.array(kept), numbers, skipped


class Task:
    """The task's simulator without cameras, its official states and the objects' places in the flattened state."""

    def __init__(self, task_id):
        import libero.libero.envs.bddl_utils as bddl
        import robosuite
        import torch
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import TASK_MAPPING
        task = benchmark.get_benchmark_dict()["libero_10"]().get_task(task_id)
        path = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        states = os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
        self.official = np.asarray(torch.load(states, weights_only=False), dtype=np.float64)
        self.env = TASK_MAPPING[bddl.get_problem_info(path)["problem_name"]](
            bddl_file_name=path, robots=["Panda"], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
            controller_configs=robosuite.load_controller_config(default_controller="OSC_POSE"), ignore_done=True,
            control_freq=20)
        self.draw(0)
        model = self.env.sim.model
        free = [j for j in range(model.njnt) if model.jnt_type[j] == 0]      # free joints: the movable objects
        self.names = [model.joint_id2name(j) for j in free]
        self.arm = [1 + model.jnt_qposadr[j] for j in range(model.njnt) if model.joint_id2name(j).startswith("robot0_joint")]
        self.at = np.array([[1 + model.jnt_qposadr[j], 2 + model.jnt_qposadr[j]] for j in free])    # entry 0 is the time

    def draw(self, seed):
        np.random.seed(seed)
        self.env.reset()
        state = self.env.sim.get_state().flatten()
        if state.shape != self.official[0].shape:
            raise RuntimeError(f"state of {state.shape}, the official ones have {self.official[0].shape}")
        return state

    def xy(self, states):
        """layouts x objects x 2, in mm."""
        return np.asarray(states)[:, self.at] * 1000


def unlike(official, new, normal=(), slack=0.25, floor=0.004):
    """State dimensions where the new layouts are not distributed like the official ones, each with the reason.

    Every dimension: a mean more than 5 standard errors away, or a spread under 0.6 or over 1.6 times the official one
    (50 states give a spread to about 10%). Object placements are bounded, so there also a value outside the official
    range by more than ``slack`` of it (at least ``floor``); not for the ``normal`` dimensions, the arm's joints, whose
    normal noise has no range: 360 draws reach further than 50."""
    out = {}
    lo, hi, sd0, sd1 = official.min(0), official.max(0), official.std(0), new.std(0)
    margin = np.maximum(floor, slack * (hi - lo))
    for d in range(official.shape[1]):
        se = np.hypot(sd0[d] / np.sqrt(len(official)), sd1[d] / np.sqrt(len(new)))
        if abs(new[:, d].mean() - official[:, d].mean()) > 5 * se + 1e-3:
            out[d] = "mean"
        elif max(sd0[d], sd1[d]) > 1e-3 and not 0.6 * sd0[d] <= sd1[d] <= 1.6 * sd0[d]:
            out[d] = "spread"
        elif d not in normal and (new[:, d].min() < lo[d] - margin[d] or new[:, d].max() > hi[d] + margin[d]):
            out[d] = "range"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task_id", type=int, required=True)
    ap.add_argument("--n", type=int, default=360)
    ap.add_argument("--min_mm", type=float, default=2.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    task = Task(a.task_id)
    base = SEED_BASE + SEED_PER_TASK * a.task_id
    states, numbers, skipped = select(a.n, lambda c: task.draw(base + c), task.xy(task.official), task.xy, a.min_mm,
                                      SEED_PER_TASK)
    bad = unlike(task.official, states, task.arm)
    if bad:
        raise SystemExit(f"state dimensions not distributed like the official states': {bad}")
    near = displacement(task.xy(task.official), task.xy(states)).min(0)
    meta = {"task_id": a.task_id, "n": a.n, "seed_base": base, "candidates": numbers, "skipped": skipped,
            "min_mm": a.min_mm, "nearest_official_mm": {"min": round(float(near.min()), 2), "median": round(float(np.median(near)), 2)},
            "objects": task.names}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, states=states, meta=np.array(json.dumps(meta)))
    print(json.dumps({k: v for k, v in meta.items() if k != "candidates"}))


if __name__ == "__main__":
    main()
