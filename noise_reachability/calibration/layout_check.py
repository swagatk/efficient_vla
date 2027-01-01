"""Do fresh resets draw layouts like LIBERO-10's official initial states? (README, "Broad distillation pilot")

For one task, N new layouts are drawn by resetting the simulator under N seeds, and every movable object's horizontal
position is compared with the 50 official states: mean, SD and range, and how far a layout is from the nearest official
one (largest displacement of any object). No renderer and no policy, so no GPU. Run from the repo root on PYTHONPATH.

    CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD python noise_reachability/calibration/layout_check.py --task_id 0 --out <file>
"""
import argparse
import os

import numpy as np


def nearest(a, b, same=False):
    """Per row of b, the distance to its nearest row of a: the largest displacement over the objects (rows x objects x 2)."""
    d = np.linalg.norm(a[:, None] - b[None], axis=-1).max(-1)
    if same:
        np.fill_diagonal(d, np.inf)
    return d.min(0)


def report(task_id, names, official, new):
    lines = [f"task {task_id}: {len(official)} official and {len(new)} new layouts; horizontal positions in mm"]
    for j, name in enumerate(names):
        def text(v):
            return f"mean {v.mean(0).round(0)} sd {v.std(0).round(1)} range {v.min(0).round(0)}..{v.max(0).round(0)}"
        lines.append(f"  {name}: official {text(official[:, j])} | new {text(new[:, j])}")
    n, o = nearest(official, new), nearest(official, official, same=True)
    lines.append(f"  distance to the nearest official layout: new, min {n.min():.1f} median {np.median(n):.1f}; "
                 f"official, min {o.min():.1f} median {np.median(o):.1f}")
    return lines


def draw(task_id, n, seed0):
    import libero.libero.envs.bddl_utils as bddl
    import robosuite
    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import TASK_MAPPING
    task = benchmark.get_benchmark_dict()["libero_10"]().get_task(task_id)
    path = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    states = os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
    official = np.asarray(torch.load(states, weights_only=False))
    env = TASK_MAPPING[bddl.get_problem_info(path)["problem_name"]](
        bddl_file_name=path, robots=["Panda"], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
        controller_configs=robosuite.load_controller_config(default_controller="OSC_POSE"), ignore_done=True, control_freq=20)
    new = []
    for i in range(n):
        np.random.seed(seed0 + i)
        env.reset()
        new.append(env.sim.get_state().flatten())
    new, model = np.array(new), env.sim.model
    assert new.shape[1] == official.shape[1]
    free = [j for j in range(model.njnt) if model.jnt_type[j] == 0]           # free joints: the movable objects
    at = np.array([[1 + model.jnt_qposadr[j], 2 + model.jnt_qposadr[j]] for j in free])      # the state starts with the time
    return [model.joint_id2name(j) for j in free], official[:, at] * 1000, new[:, at] * 1000


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task_id", type=int, required=True)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed0", type=int, default=900000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    lines = report(a.task_id, *draw(a.task_id, a.n, a.seed0))
    with open(a.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
