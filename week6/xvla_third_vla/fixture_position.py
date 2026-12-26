#!/usr/bin/env python3
"""Does a LIBERO-10 scene depend on the episode's position in its process? Resets only: CPU, no rendering, no policy.

For every task: init state 3 with P1's seed (71000 + t) as the first episode of a process (twice, in two processes), as
the fourth episode (after states 0-2), and as the first episode with another seed. Prints the largest move of any body.

    MUJOCO_GL=egl python week6/xvla_third_vla/fixture_position.py > week6/xvla_third_vla/fixture_position.txt
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STATE = 3
OTHER_SEED = 81000


def scene(task: int, episodes: list) -> None:
    """Reset to every [seed, state] in one process, seeded as an episode is; print the last scene's bodies as JSON."""
    import random

    import numpy as np
    from lerobot.envs.libero import _get_suite, get_task_init_states
    from libero.libero import get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv
    suite = _get_suite("libero_10")
    t, init = suite.get_task(task), get_task_init_states(suite, task)
    env = None
    for seed, state in episodes:
        s = seed * 1000 + state
        random.seed(s)
        np.random.seed(s)
        if env is None:
            env = ControlEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file),
                             has_offscreen_renderer=False, use_camera_obs=False, control_freq=20, hard_reset=True)
            env.reset()
        env.seed(s)
        env.reset()
        env.set_init_state(init[state])
        for _ in range(10):
            env.step([0, 0, 0, 0, 0, 0, -1])
    sim = env.env.sim
    print("SCENE " + json.dumps({sim.model.body_id2name(i): sim.data.body_xpos[i].tolist() for i in range(sim.model.nbody)}))


def run(task: int, episodes: list) -> dict:
    r = subprocess.run([sys.executable, __file__, str(task), json.dumps(episodes)], cwd=REPO, capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(REPO)}, check=True)
    return json.loads([q for q in r.stdout.splitlines() if q.startswith("SCENE ")][-1][6:])


def moved(a: dict, b: dict) -> str:
    d = {k: max(abs(p - q) for p, q in zip(a[k], b[k])) for k in a}
    top = max(d, key=d.get)
    return f"{sum(v > 0 for v in d.values())} of {len(d)} bodies moved" + (f", most {top} {1000 * d[top]:.1f} mm" if d[top] else "")


def compare(task: int) -> str:
    seed = 71000 + task
    first = run(task, [[seed, STATE]])
    lines = [f"task {task}, state {STATE}, seed {seed}, first episode of a process, against"]
    for name, episodes in (("the same again in another process", [[seed, STATE]]),
                           ("the same as the fourth episode", [[seed, s] for s in range(STATE + 1)]),
                           (f"seed {OTHER_SEED + task}, first episode", [[OTHER_SEED + task, STATE]])):
        lines.append(f"  {name}: {moved(first, run(task, episodes))}")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        scene(int(sys.argv[1]), json.loads(sys.argv[2]))
    else:
        with ThreadPoolExecutor(4) as pool:
            print("\n".join(pool.map(compare, range(10))))
