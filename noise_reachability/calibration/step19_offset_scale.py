#!/usr/bin/env python3
"""Step 19's offset scale: how far, per action dimension, does a constant `repeat` noise move the executed actions for
a whole episode? (README "## Step 19", "Matching the size".)

For each of step 18's states: one episode of the base policy with sampled noise (episode seed 1000 + TRAJ_ID) records
the observation of every STRIDE-th inference. At each recorded observation o_j, the base computes the n_action_steps
executed actions (environment units, after all post-processing) under each of N_IDS `repeat` noises (ids CAL_IDS) and
under N_IDS fresh full noises (`full` ids CAL_IDS, standing in for sampling). The shift of repeat id k is

    shift_k = mean over j and the executed steps of [ a_repeat_k(o_j) - mean_m a_full_m(o_j) ]   (7 values),

the part of k's effect that is the same throughout the episode. Per state the std over k of shift_k is taken; the
offset std per dimension is the root mean square of that over the states. Written to <out_dir>/offset_scale.json with
every per-state number. Not an experiment: no episode outcome is used.

    python noise_reachability/calibration/step19_offset_scale.py --states 0:8,0:6,4:26 --out_dir <dir>   # per process
    python noise_reachability/calibration/step19_offset_scale.py --combine --out_dir <dir>

At most 3 states per process (FAIL-004: three resets per process under EGL). Run from the repo root with the repo root
on PYTHONPATH (FAIL-003), MUJOCO_GL=egl.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "noise_reachability"))

STATES = ((0, 8), (0, 6), (4, 26), (4, 11), (6, 12), (6, 8), (7, 33), (7, 47))   # analyze_step18.STATES
TRAJ_ID = 90_000          # fresh: no step used ids at or above 30,000 before step 19
CAL_IDS = tuple(range(90_000, 90_016))
N_IDS = len(CAL_IDS)
STRIDE = 2                # every second inference of the recorded episode
EPISODE_SEED_BASE = 1000


def combine(per_state: dict) -> dict:
    """RMS over states of the per-state std over ids, per dimension; per_state: {"t/s": {"std": [7]}}."""
    import numpy as np

    stds = np.array([v["std"] for v in per_state.values()], dtype=np.float64)
    if stds.ndim != 2 or stds.shape[1] != 7:
        raise ValueError(f"per-state std has shape {stds.shape}")
    return {"action_std": [float(x) for x in np.sqrt((stds ** 2).mean(axis=0))], "states": sorted(per_state)}


def shifts(rep, ful):
    """rep: (ids, obs, steps, 7) actions under repeat noises; ful: (draws, obs, steps, 7) under fresh noises.
    Returns (ids, 7): each id's mean shift from the fresh-noise mean, over observations and steps."""
    import numpy as np

    rep, ful = np.asarray(rep, dtype=np.float64), np.asarray(ful, dtype=np.float64)
    if rep.ndim != 4 or ful.ndim != 4 or rep.shape[1:] != ful.shape[1:]:
        raise ValueError(f"shapes {rep.shape} and {ful.shape}")
    return (rep - ful.mean(axis=0, keepdims=True)).mean(axis=(1, 2))


def executed_actions(base, obs, task: str, noise, n_steps: int):
    """The n_steps actions the policy executes from ``obs`` with every inference starting from ``noise``."""
    import numpy as np
    from deep_noise_search import install_fixed_noise, uninstall_fixed_noise

    uninstall_fixed_noise(base.policy)
    install_fixed_noise(base.policy, noise)
    base.reset()
    out = [base.act(obs, task)[0] for _ in range(n_steps)]   # one inference, then the queued actions
    uninstall_fixed_noise(base.policy)
    return np.stack(out)


def calibrate_state(task_id: int, state: int, args) -> dict:
    import numpy as np
    import torch
    from deep_noise_search import make_noise, uninstall_fixed_noise
    from vla_core.envs import libero_env_config, make_libero_env
    from vla_core.evaluation import run_episode
    from vla_core.policy import DEFAULT_RENAME_MAP, load_base_policy

    device = "cuda" if torch.cuda.is_available() else "cpu"
    env_cfg = libero_env_config(task_id, episode_length=args.max_steps, hard_reset=True)
    env = make_libero_env(env_cfg)
    base = load_base_policy(args.policy_path, env_cfg, device=device, n_action_steps=args.n_action_steps,
                            rename_map=DEFAULT_RENAME_MAP)
    cfg = base.policy.config
    try:
        recorded, calls = [], [0]

        def choose(obs):
            if calls[0] % (args.n_action_steps * STRIDE) == 0:
                recorded.append(obs)
            calls[0] += 1
            return base.act(obs, env.task_description)[0]
        uninstall_fixed_noise(base.policy)
        base.reset()
        r = run_episode(env, state, EPISODE_SEED_BASE + TRAJ_ID, choose, args.max_steps)
        rep = [[executed_actions(base, o, env.task_description,
                                 make_noise("repeat", k, cfg.chunk_size, cfg.max_action_dim), args.n_action_steps)
                for o in recorded] for k in CAL_IDS]
        ful = [[executed_actions(base, o, env.task_description,
                                 make_noise("full", k, cfg.chunk_size, cfg.max_action_dim), args.n_action_steps)
                for o in recorded] for k in CAL_IDS]
    finally:
        uninstall_fixed_noise(base.policy)
        env.close()
    sh = shifts(rep, ful)
    within = np.asarray(ful, dtype=np.float64).std(axis=0).mean(axis=(0, 1))   # spread of sampling at one obs, for scale
    return {"task_id": task_id, "init_state": state, "trajectory": {"success": int(r["success"]), "steps": r["steps"]},
            "observations": len(recorded), "std": [float(x) for x in sh.std(axis=0, ddof=1)],
            "mean": [float(x) for x in sh.mean(axis=0)], "sampling_std_per_step": [float(x) for x in within]}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--states", help="task:state,... (at most 3 per process)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--combine", action="store_true")
    p.add_argument("--policy_path", default="lerobot/smolvla_libero")
    p.add_argument("--n_action_steps", type=int, default=10)
    p.add_argument("--max_steps", type=int, default=520)
    a = p.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if a.combine:
        per = {}
        for t, s in STATES:
            f = out / f"state_{t}_{s}.json"
            if not f.exists():
                raise SystemExit(f"missing {f}: calibrate every state first")
            per[f"{t}/{s}"] = json.loads(f.read_text())
        res = dict(combine(per), per_state=per, cal_ids=[CAL_IDS[0], CAL_IDS[-1]], traj_id=TRAJ_ID, stride=STRIDE,
                   policy_path=a.policy_path, n_action_steps=a.n_action_steps)
        from vla_core.provenance import git_state

        import hashlib

        res["git"] = git_state(str(REPO_ROOT))   # tracked files only: the script's own hash identifies the code
        res["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        res["script_sha256_note"] = ("sha256 of step19_offset_scale.py at --combine; the per-state runs used the same file except "
                                       "this provenance block of --combine, added after they ran")
        (out / "offset_scale.json").write_text(json.dumps(res, indent=1) + "\n")
        print("action_std", [round(x, 5) for x in res["action_std"]])
        return 0
    pairs = [tuple(int(x) for x in ts.split(":")) for ts in a.states.split(",")]
    if len(pairs) > 3 or any(p not in STATES for p in pairs):
        raise SystemExit(f"{pairs}: at most 3 of step 18's states per process")
    if "robosuite_mujoco_patch" not in sys.modules:
        raise SystemExit("robosuite_mujoco_patch is not loaded: run with the repo root on PYTHONPATH (FAIL-003)")
    for t, s in pairs:
        res = calibrate_state(t, s, a)
        (out / f"state_{t}_{s}.json").write_text(json.dumps(res, indent=1) + "\n")
        print(f"{t}/{s}: obs {res['observations']} std {[round(x, 5) for x in res['std']]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
