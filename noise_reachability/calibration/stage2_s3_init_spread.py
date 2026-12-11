"""Stage 2 S3 design input (no episodes): how much LIBERO-10's own init states of a task differ, per state dimension.

An init state is a flattened MuJoCo state: [time, qpos, qvel]. Across a task's 50 benchmark init states only the arm's
7 joints (qpos 1-7) and each object's x and y (the first two coordinates of its free joint) vary; this prints which
dimensions vary and their std. S3 perturbs a state by a fraction of these stds, so "1.0" is about the spread of the
benchmark's own layouts (two benchmark states differ by about 1.4 of it per dimension).

    MUJOCO_GL=egl PYTHONPATH=. python noise_reachability/calibration/stage2_s3_init_spread.py --out week6/stage2_s3/init_spread.txt
"""
import argparse
from pathlib import Path

import numpy as np

TASKS = (0, 4, 6, 7)
VARYING = 1e-4


def spread(states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(indices of dimensions that vary across states, their std)."""
    sd = np.asarray(states, float).std(0)
    idx = np.where(sd > VARYING)[0]
    return idx, sd[idx]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import torch
    from libero.libero import benchmark, get_libero_path

    suite = benchmark.get_benchmark_dict()["libero_10"]()
    lines = ["Stage 2 S3: spread of LIBERO-10 init states per task (std over the 50 benchmark states; dims with std > "
             f"{VARYING})"]
    for t in TASKS:
        task = suite.get_task(t)
        s = np.asarray(torch.load(Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file,
                                  weights_only=False))
        idx, sd = spread(s)
        arm = [(i, v) for i, v in zip(idx, sd) if 1 <= i <= 7]
        obj = [(i, v) for i, v in zip(idx, sd) if i > 7]
        lines.append(f"task {t} ({task.language}): {s.shape[0]} states x {s.shape[1]} dims; {len(idx)} vary")
        lines.append(f"  arm joints {[int(i) for i, _ in arm]}: std {np.round([v for _, v in arm], 4).tolist()} rad")
        lines.append(f"  object x/y {[int(i) for i, _ in obj]}: std {np.round([v for _, v in obj], 4).tolist()} m")
    text = "\n".join(lines)
    print(text)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
