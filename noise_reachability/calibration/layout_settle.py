"""Do the generated layouts settle as the official states do? Largest horizontal move of any object in the 10 settling steps.

    CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD python noise_reachability/calibration/layout_settle.py 0
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import make_layouts as ml  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def settle(task, states):
    """Move in mm, layouts x objects."""
    out = []
    for s in states:
        task.env.sim.reset()
        task.env.sim.set_state_from_flattened(s)
        task.env.sim.forward()
        for _ in range(10):
            task.env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
        out.append(task.env.sim.get_state().flatten())
    return np.linalg.norm(task.xy(out) - task.xy(states), axis=-1)


def main(t):
    task = ml.Task(t)
    with np.load(ROOT / "week6/broad_pilot/layouts" / f"task_{t}.npz") as z:
        new = z["states"]
    for name, states in (("official", task.official), ("generated", new[::3])):
        d = settle(task, states)
        m = d.max(1)
        thrown = {n: int((d[:, k] > 50).sum()) for k, n in enumerate(task.names) if (d[:, k] > 50).any()}
        print(f"task {t} {name}: {len(states)} layouts, largest move median {np.median(m):.1f} mm, max {m.max():.0f} mm; "
              f"over 50 mm in {int((m > 50).sum())} {thrown or ''}".rstrip())


if __name__ == "__main__":
    main(int(sys.argv[1]))
