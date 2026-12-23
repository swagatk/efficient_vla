#!/usr/bin/env python3
"""How far does a different noise move a policy's executed actions? (README "X-VLA: how much does the noise move the
actions?").

For each task, the policy's own ``sampled`` rollout from --init_state with seed --seed_base + task is run through
``vla_core.evaluation.run_episode`` (control mode checked in the simulator); at each of --capture_steps the
observation and the simulator's state (MuJoCo state, gripper actuation, step counter) are kept, as far as the episode
lasts. At every kept observation, for each noise of --noise_ids (``full`` by default, or --family repeat): the simulator is restored to the kept state,
the noise is installed with the fixed-noise wrapper, the chunk's --n_action_steps actions are taken in env units
through every processor (``BasePolicy.act``: one inference, then lerobot's queue) and executed, and the hand's real
position after each step is recorded (the controller's measured end-effector position). The same measurement for
both control modes: what the hand does, not what the action says. The first noise is executed twice from the restored
state and must give the same positions (``restore_repeats``). One JSON line per (observation, noise) goes to
``<output_dir>/actions.jsonl`` with a hash of the kept state, so a resumed run cannot mix two observations under one
key; a rerun skips finished (task, step, noise) lines and steps after an episode's end; provenance goes to
``provenance.jsonl``.

Run from the repo root with the repo root on PYTHONPATH (FAIL-003).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args(argv=None):
    from vla_core.policy import DEFAULT_RENAME_MAP

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy_path", required=True)
    p.add_argument("--rename_map", type=json.loads, default=DEFAULT_RENAME_MAP)
    p.add_argument("--n_action_steps", type=int, default=10)
    p.add_argument("--tasks", default="0-9")
    p.add_argument("--init_state", type=int, default=0)
    p.add_argument("--seed_base", type=int, default=71000, help="seed of task t is seed_base + t (P1's)")
    p.add_argument("--capture_steps", default="0,50,150", help="steps at which the observation is kept")
    p.add_argument("--noise_ids", default="0-31", help="noise ids of --family (deep_noise_search.make_noise)")
    p.add_argument("--family", choices=("full", "repeat"), default="full", help="the fixed noises' family")
    p.add_argument("--output_dir", required=True)
    return p.parse_args(argv)


def capture_choose(act, capture_steps, kept: dict):
    """A ``choose_action`` for run_episode that keeps a deep copy of the observation at each step in
    ``capture_steps`` (step 0 is the first observation after the reset) and acts with ``act(obs)``."""
    state = {"step": 0}

    def choose(obs):
        if state["step"] in capture_steps:
            kept[state["step"]] = copy.deepcopy(obs)
        state["step"] += 1
        return act(obs)

    return choose


def chunk_actions(base, obs, task, n_steps: int):
    """The ``n_steps`` executed actions of one chunk at ``obs``, in env units: one inference, then lerobot's queue."""
    base.reset()
    out = []
    for _ in range(n_steps):
        a, _ = base.act(obs, task)
        out.append([float(v) for v in a])
    return out


def controller_scaling(env) -> dict:
    """The arm controller's input and output ranges (robosuite ``scale_action``), as 6-vectors."""
    import numpy as np

    c = env._env.robots[0].controller
    return {k: np.broadcast_to(np.asarray(getattr(c, k), dtype=float), (6,)).tolist()
            for k in ("input_min", "input_max", "output_min", "output_max")}


def sim_snapshot(env) -> dict:
    """Everything a robosuite step carries over in the simulator: the MuJoCo state with the solver's warm start and
    the actuator controls, each gripper's accumulated
    actuation, the step counter, time and the done flag (the arm controller's goal is set anew from the action each step)."""
    r = env._env
    d = r.env.sim.data
    return {"state": r.env.sim.get_state().flatten().copy(), "warmstart": d.qacc_warmstart.copy(), "ctrl": d.ctrl.copy(),
            "grippers": [rb.gripper.current_action.copy() for rb in r.robots],
            "timestep": r.env.timestep, "cur_time": r.env.cur_time, "done": r.env.done}


def sim_restore(env, snap: dict) -> None:
    r = env._env
    r.env.sim.set_state_from_flattened(snap["state"].copy())
    r.env.sim.data.qacc_warmstart[:] = snap["warmstart"]
    r.env.sim.data.ctrl[:] = snap["ctrl"]
    r.env.sim.forward()
    for rb, g in zip(r.robots, snap["grippers"], strict=True):
        rb.gripper.current_action = g.copy()
        rb.controller.update(force=True)
    r.env.timestep, r.env.cur_time, r.env.done = snap["timestep"], snap["cur_time"], snap["done"]


def snapshot_hash(snap: dict) -> str:
    import hashlib

    h = hashlib.sha256(snap["state"].tobytes())
    h.update(snap["warmstart"].tobytes())
    for g in snap["grippers"]:
        h.update(g.tobytes())
    return h.hexdigest()[:16]


def hand_positions(env, actions) -> list[list[float]]:
    """Execute ``actions`` and return the hand's measured position (metres) after each."""
    import numpy as np

    out = []
    for a in actions:
        env.step(np.asarray(a, dtype=np.float32))
        c = env._env.robots[0].controller
        c.update(force=True)
        out.append([float(v) for v in c.ee_pos])
    return out


def ended_steps(path: Path, task: int) -> set:
    """Capture steps of ``task`` recorded as after its episode's end."""
    if not path.exists():
        return set()
    with open(path) as f:
        return {r["step"] for r in map(json.loads, f) if r["task_id"] == task}


def done_keys(path: Path) -> set:
    if not path.exists():
        return set()
    with open(path) as f:
        return {(r["task_id"], r["step"], r["noise_id"]) for r in map(json.loads, f)}


def check_one_family(path: Path, family: str) -> None:
    """Refuse a folder measured with another noise family: ids of two families name different noises. Lines without a
    family are ``full`` (the only one before the option existed)."""
    if not path.exists():
        return
    with open(path) as f:
        seen = {r.get("family", "full") for r in map(json.loads, f)}
    if seen - {family}:
        raise SystemExit(f"{path} holds {sorted(seen)} noises, not {family}: use another --output_dir")


def measure(args) -> int:
    import torch

    from deep_noise_search import install_fixed_noise, make_noise, uninstall_fixed_noise
    from vla_core.envs import libero_env_config, make_libero_env, parse_index_ranges
    from vla_core.evaluation import run_episode
    from vla_core.policy import load_base_policy, policy_control_mode
    from vla_core.provenance import append_jsonl, collect, git_state

    if "robosuite_mujoco_patch" not in sys.modules:
        raise SystemExit("robosuite_mujoco_patch is not loaded: run with the repo root on PYTHONPATH (FAIL-003)")
    tasks, noise_ids = parse_index_ranges(args.tasks), parse_index_ranges(args.noise_ids)
    capture = sorted(parse_index_ranges(args.capture_steps))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "actions.jsonl"
    check_one_family(path, args.family)
    done = done_keys(path)
    control_mode = policy_control_mode(args.policy_path)
    record = collect(str(REPO_ROOT), vars(args))
    record["git_dirty_noise_reachability"] = git_state(str(REPO_ROOT), ("noise_reachability",))["git_dirty"]
    record["control_mode"] = control_mode
    append_jsonl(str(out / "provenance.jsonl"), record)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = None
    for t in tasks:
        ended = ended_steps(out / "ended.jsonl", t)
        if all(s in ended or all((t, s, j) in done for j in noise_ids) for s in capture):
            print(f"[measure] task {t}: done", flush=True)
            continue
        env_cfg = libero_env_config(t, episode_length=max(capture) + 1 + args.n_action_steps, hard_reset=True,
                                    control_mode=control_mode)
        if base is None:
            base = load_base_policy(args.policy_path, env_cfg, device=device, n_action_steps=args.n_action_steps,
                                    rename_map=args.rename_map)
        cfg = base.policy.config
        env = make_libero_env(env_cfg)
        try:
            kept: dict = {}
            sims: dict = {}
            uninstall_fixed_noise(base.policy)
            base.reset()

            def act(obs, env=env):
                if len(kept) > len(sims):                   # capture_choose has just kept this observation
                    sims[max(kept)] = sim_snapshot(env)
                return base.act(obs, env.task_description)[0]

            r = run_episode(env, args.init_state, args.seed_base + t, capture_choose(act, set(capture), kept),
                            max(capture) + 1, control_mode=control_mode)
            scaling = controller_scaling(env)
            print(f"[measure] task {t}: rollout {r}, kept steps {sorted(kept)} control={control_mode}", flush=True)
            for step in sorted(kept):
                key = snapshot_hash(sims[step])
                for j in noise_ids:
                    if (t, step, j) in done:
                        continue
                    install_fixed_noise(base.policy, make_noise(args.family, j, cfg.chunk_size, cfg.max_action_dim))
                    try:
                        actions = chunk_actions(base, kept[step], env.task_description, args.n_action_steps)
                    finally:
                        uninstall_fixed_noise(base.policy)
                    sim_restore(env, sims[step])
                    hand = hand_positions(env, actions)
                    line = {"task_id": t, "init_state": args.init_state, "step": step, "noise_id": j,
                            "control_mode": control_mode, "scaling": scaling, "obs_hash": key, "actions": actions,
                            "hand": hand}
                    if args.family != "full":             # full's lines keep the committed runs' layout
                        line["family"] = args.family
                    if j == noise_ids[0]:
                        sim_restore(env, sims[step])
                        line["restore_repeats"] = hand_positions(env, actions) == hand
                    append_jsonl(str(path), line)
                print(f"[measure] task {t} step {step} ({key}): {len(noise_ids)} noises", flush=True)
            for step in capture:
                if step not in kept and step not in ended:   # the episode ended first: recorded, not missing
                    append_jsonl(str(out / "ended.jsonl"), {"task_id": t, "step": step, "rollout": r})
        finally:
            env.close()
    return 0


def main(argv=None) -> int:
    return measure(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
