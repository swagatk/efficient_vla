#!/usr/bin/env python3
"""Residual SAC on a frozen SmolVLA base policy, on one LIBERO-10 task, and its paired evaluation.

Training: episodes start from the benchmark init states in --train_init_states (default 10-49); the residual
``delta`` in [-1, 1]^7 is added to the base policy's un-normalised action, scaled per dimension to
--residual_scale_std times that dimension's action std (or to --residual_scale everywhere; env action units,
see vla_core/residual.py). The first --warmup_episodes train only the critic; with --warmup_exploration 1 (the
default) they run the base policy plus the untrained head's exploration noise, so the critic has seen residuals
other than zero when the actor starts following its gradient. With n_action_steps > 1 the head also sees the
position of the base action in its chunk (sac_residual.py).

Diagnostics (--diagnostic base|noise): episodes on distinct training init states without learning, the base
policy alone or with the untrained head's exploration noise; see pilot 1 in week6/sac_residual_task6_pilot1/.

Seed collection (--collect_seeds, run 3; README "Run 3"): on training init states, the base alone for
--collect_base_episodes episodes per state; on each state it fails every time, --collect_offset_ids episodes with a
constant arm offset (step 19's) held as the residual's delta; the transitions of the successful offset episodes are
stored. --collect_finalize merges the collection folders into seed_manifest.json, which --seed_replay loads into the
replay buffer (protected, flagged as successes) before the first training episode.

Evaluation (--eval): the base policy and/or the trained residual on --eval_init_states (default 0-9, the
init states of baseline_performance/results_300926) x --eval_seeds, with the same environment and noise seed
for both policies on each (seed, init state), hard resets, and the deterministic residual. Results are
appended to <eval_output_dir>/per_episode_<policy>.csv; a rerun skips finished episodes. At most
--max_episodes_per_process episodes run per call (exit code 3 means "call again"); see run_sac_residual.sh.

Run from the repo root with the repo root on PYTHONPATH (loads robosuite_mujoco_patch via sitecustomize,
FAIL-003): use run_sac_residual.sh. Before the October 2026 fix this script added the residual to
normalised actions, clamped the base action to +-1 std, and discarded the benchmark init states with a
second reset; see README.md in this folder.
"""
import argparse
import json
import os
import signal
import sys
import time
import uuid
from pathlib import Path

import numpy as np

from vla_core.policy import DEFAULT_RENAME_MAP

REPO_ROOT = Path(__file__).resolve().parent.parent
EXIT_MORE_EPISODES = 3
# Episode seeds of the seed collection (run 3): run_episode seeds with seed * 1000 + init_state, which must stay below
# 2**32 for NumPy; training uses 1,000,000 + ..., diagnostics 2,000,000 + ...
COLLECT_BASE_SEED = 3_500_000
COLLECT_OFFSET_SEED = 3_600_000
COLLECT_OFFSET_ID_BASE = 100_000   # make_offset ids, apart from steps 19-20's
SEED_MANIFEST = "seed_manifest.json"
# Collection settings that fix what a stored transition means; every shard must agree, and training must match.
SEED_SETTING_KEYS = ("task_id", "policy_path", "n_action_steps", "rename_map", "residual_scale", "residual_scale_std",
                     "residual_image_size", "max_steps", "train_hard_reset", "success_bonus", "step_penalty",
                     "collect_base_episodes", "collect_offset_ids", "collect_offset_scale", "max_residual",
                     "base_n_action_steps")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task_id", type=int, default=3, help="LIBERO-10 task index")
    p.add_argument("--seed", type=int, default=0, help="Training seed (Python, NumPy, PyTorch, init-state order)")
    # Default base policy: lerobot/smolvla_libero with 10 actions per inference, 216/300 (72.0%) on LIBERO-10
    # (week6/noise_reachability_step0_kaggle/); with one action per inference it scores 57.0%
    # (week6/smolvla_libero_lerobot_eval_kaggle/), which is what pilots 1 and 2 used. It names its cameras
    # camera1/camera2. For the older HuggingFaceVLA/smolvla_libero pass --n_action_steps -1 --rename_map '{}'.
    p.add_argument("--policy_path", type=str, default="lerobot/smolvla_libero",
                   help="Frozen base policy (Hub id or local snapshot folder)")
    p.add_argument("--n_action_steps", type=int, default=10,
                   help="Override the checkpoint's n_action_steps; -1 keeps the checkpoint's value (pilots 1-2: 1)")
    p.add_argument("--rename_map", type=json.loads, default=DEFAULT_RENAME_MAP,
                   help="JSON env-key -> policy-key map; '{}' for checkpoints with LIBERO camera names")
    p.add_argument("--max_steps", type=int, default=520, help="Episode horizon")
    p.add_argument("--residual_scale_std", type=float, default=0.15,
                   help="Largest residual per action dimension as a fraction of that dimension's action std in the "
                        "base policy's training data (rotation actions are ~10x smaller than translation ones)")
    p.add_argument("--residual_scale", type=float, default=None,
                   help="Instead: the same largest residual for every dimension, in env action units (pilot 1 used 0.05)")
    p.add_argument("--warmup_episodes", type=int, default=5,
                   help="First training episodes update only the critic")
    p.add_argument("--warmup_exploration", type=int, default=1, choices=[0, 1],
                   help="1 = warm-up episodes execute the untrained head's exploration noise; 0 = a zero residual "
                        "(pilots 1-2), which gives the critic no information about dQ/d(delta)")
    p.add_argument("--exploration_rho", type=float, default=None,
                   help="Training exploration correlated in time: the head's standard-normal draw follows an AR(1) "
                        "process per step with this correlation (1 = one draw per episode, 0 = independent draws "
                        "from a seeded generator). Default: SAC's own independent draw at every step (runs 1-2)")
    p.add_argument("--residual_image_size", type=int, default=128, help="Image size seen by the residual head")
    p.add_argument("--train_init_states", type=str, default="10-49", help="Init states used for training")
    p.add_argument("--train_hard_reset", type=int, default=0,
                   help="1 = rebuild the simulator every training episode (slow; see vla_core/envs.py)")
    # Evaluation
    p.add_argument("--eval", action="store_true", help="Evaluate instead of training")
    p.add_argument("--eval_policies", type=str, default="base,residual", help="Comma-separated: base, residual")
    p.add_argument("--eval_init_states", type=str, default="0-9")
    p.add_argument("--eval_seeds", type=str, default="0,1,2")
    p.add_argument("--eval_output_dir", type=str, default=None, help="Default: <checkpoint_dir>/eval")
    p.add_argument("--max_episodes_per_process", type=int, default=10)
    # Checkpoints and logging
    p.add_argument("--checkpoint_path", type=str, default=None, help="Default: <checkpoint_dir>/latest_checkpoint.pt")
    p.add_argument("--checkpoint_dir", type=str, default=None, help="Default: checkpoints_task_<task_id>")
    p.add_argument("--checkpoint_interval", type=int, default=5, help="Save every N training episodes")
    p.add_argument("--resume_training", action="store_true")
    p.add_argument("--save_replay", type=int, default=1,
                   help="1 = save the replay buffer next to the checkpoint so a resumed run keeps its experience")
    p.add_argument("--time_limit_hours", type=float, default=None,
                   help="Start no new training episode after this many hours (for time-limited sessions)")
    p.add_argument("--wandb_run_id", type=str, default=None)
    p.add_argument("--wandb_project", type=str, default="efficient_vla_rl")
    p.add_argument("--wandb_name", type=str, default=None)
    p.add_argument("--wandb_group", type=str, default=None)
    # Base-policy check before training
    p.add_argument("--preflight_episodes", type=int, default=5)
    p.add_argument("--preflight_min_success", type=float, default=0.5)
    # SAC
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--alpha", type=float, default=0.001)
    p.add_argument("--auto_alpha", action="store_true")
    p.add_argument("--target_entropy", type=float, default=None)
    p.add_argument("--alpha_lr", type=float, default=1e-4)
    p.add_argument("--min_alpha", type=float, default=1e-5)
    p.add_argument("--max_alpha", type=float, default=0.2)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--buffer_size", type=int, default=20000,
                   help="Replay capacity (about 2 GB of RAM for 20,000 at 128 px)")
    p.add_argument("--updates_per_step", type=int, default=1)
    p.add_argument("--start_steps", type=int, default=0, help="Steps with uniformly random residuals first")
    p.add_argument("--num_episodes", type=int, default=200)
    p.add_argument("--success_replay_ratio", type=float, default=0.2,
                   help="Fraction of each minibatch drawn from transitions of successful episodes")
    p.add_argument("--action_l2_penalty_coef", type=float, default=0.01)
    # Reward
    p.add_argument("--success_bonus", type=float, default=20.0)
    p.add_argument("--step_penalty", type=float, default=0.01)
    p.add_argument("--use_dense_shaping", action="store_true",
                   help="Potential-based shaping on the gripper's distance to objects named in the instruction")
    p.add_argument("--hard_task_preset", action="store_true", help="Preset for tasks the base rarely solves")
    # Diagnostics: run episodes on training init states in the training environment, without learning
    p.add_argument("--diagnostic", choices=["base", "noise"], default=None,
                   help="base: the base policy alone; noise: base + the untrained head's exploration noise. "
                        "Writes <checkpoint_dir>/diagnostic_<mode>.csv")
    p.add_argument("--diagnostic_episodes", type=int, default=20,
                   help="Distinct training init states to run (the same ones for both modes with the same --seed)")
    # Seeded replay (run 3)
    p.add_argument("--collect_seeds", action="store_true",
                   help="Collect seed episodes on --collect_states into --checkpoint_dir instead of training")
    p.add_argument("--collect_states", type=str, default=None, help="Default: --train_init_states")
    p.add_argument("--collect_base_episodes", type=int, default=3,
                   help="Base episodes per state; a state with no success among them gets offset episodes")
    p.add_argument("--collect_offset_ids", type=int, default=20, help="Offset episodes per base-failing state")
    p.add_argument("--collect_offset_scale", type=float, default=1.0,
                   help="Offset size in units of step 19's matched per-dimension std (action_offset.ACTION_STD)")
    p.add_argument("--collect_finalize", action="store_true",
                   help="Merge the collection folders under --checkpoint_dir into seed_manifest.json")
    p.add_argument("--seed_max_per_state", type=int, default=3, help="Stored successes kept per state, lowest ids")
    p.add_argument("--seed_min_episodes", type=int, default=5, help="Gate: kept successes needed in all")
    p.add_argument("--seed_min_states", type=int, default=2, help="Gate: states the kept successes must cover")
    p.add_argument("--seed_replay", type=str, default=None,
                   help="seed_manifest.json of a collection: its transitions start the replay buffer, protected")
    p.add_argument("--use_visual_prompting", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.use_visual_prompting:
        p.error("--use_visual_prompting is no longer supported (visual prompting degraded the base policy in weeks 2-3)")
    if args.hard_task_preset:
        args.residual_scale_std = max(args.residual_scale_std, 0.25)
        args.alpha, args.auto_alpha, args.use_dense_shaping = 0.005, True, True
        args.success_replay_ratio = 0.25
        args.preflight_min_success = min(args.preflight_min_success, 0.1)
    if args.n_action_steps is not None and args.n_action_steps < 0:
        args.n_action_steps = None
    args.rename_map = args.rename_map or None
    args.checkpoint_dir = args.checkpoint_dir or f"checkpoints_task_{args.task_id}"
    args.checkpoint_path = args.checkpoint_path or os.path.join(args.checkpoint_dir, "latest_checkpoint.pt")
    args.eval_output_dir = args.eval_output_dir or os.path.join(args.checkpoint_dir, "eval")
    return args


def require_mujoco_patch():
    if "robosuite_mujoco_patch" not in sys.modules:
        raise SystemExit("robosuite_mujoco_patch is not loaded: run with the repo root on PYTHONPATH "
                         "(see run_sac_residual.sh; FAIL-003)")


class DistanceShaping:
    """Potential-based shaping, F = gamma * phi(s') - phi(s) with phi = -scale * (gripper distance to the
    nearest object named in the instruction). It changes no optimal policy (Ng et al., 1999)."""

    def __init__(self, sim_env, instruction: str, gamma: float, scale: float = 5.0):
        self.sim_env, self.gamma, self.scale = sim_env, gamma, scale
        names = instruction.lower()
        self.bodies = []
        for obj in _objects(sim_env):
            label = "".join(c for c in obj.name.lower().replace("_", " ") if not c.isdigit()).strip()
            if label and label in names:
                self.bodies.append(sim_env.sim.model.body_name2id(obj.root_body))
        if not self.bodies:
            raise ValueError(f"no object of the scene is named in the instruction {instruction!r}; "
                             "dense shaping would be zero, run without --use_dense_shaping")
        self.site = sim_env.sim.model.site_name2id("gripper0_grip_site")
        self.prev = self.potential()

    def potential(self) -> float:
        eef = self.sim_env.sim.data.site_xpos[self.site]
        return -self.scale * min(float(np.linalg.norm(eef - self.sim_env.sim.data.body_xpos[b])) for b in self.bodies)

    def step(self, terminal: bool) -> float:
        phi = 0.0 if terminal else self.potential()
        bonus = self.gamma * phi - self.prev
        self.prev = phi
        return bonus


def _objects(sim_env):
    objs = getattr(sim_env, "objects", None)
    if objs is None:
        objs = getattr(sim_env, "objects_dict", {})
    return list(objs.values()) if isinstance(objs, dict) else list(objs)


def normaliser_stats(pipeline, key):
    """(mean, std) of ``key`` from a LeRobot processor pipeline's (un)normaliser step, or None if not found."""
    for step in getattr(pipeline, "steps", []):
        stats = getattr(step, "stats", None) or {}
        if key in stats and {"mean", "std"} <= set(stats[key]):
            return (np.asarray(stats[key]["mean"], dtype=np.float32).reshape(-1),
                    np.asarray(stats[key]["std"], dtype=np.float32).reshape(-1))
    return None


def state_stats(base):
    """Mean and std of observation.state from the base policy's normaliser, or None if not found."""
    return normaliser_stats(base.preprocessor, "observation.state")


def max_residual_per_dim(args, action_std):
    """Largest residual per action dimension in env units: --residual_scale for every dimension if given,
    otherwise --residual_scale_std times the dimension's action std."""
    if args.residual_scale is not None:
        return np.full(len(action_std), args.residual_scale, dtype=np.float32)
    return (args.residual_scale_std * np.asarray(action_std, dtype=np.float32)).astype(np.float32)


def base_action_std(base):
    stats = normaliser_stats(base.postprocessor, "action")
    if stats is None:
        raise SystemExit("no action statistics in the base policy's postprocessor; pass --residual_scale instead")
    return stats[1]


def setup(args, hard_reset):
    """Environment, frozen base policy and device; shared by training and evaluation."""
    import torch

    from vla_core.envs import libero_env_config, make_libero_env
    from vla_core.policy import load_base_policy

    device = "cuda" if torch.cuda.is_available() else "cpu"
    env_cfg = libero_env_config(args.task_id, episode_length=args.max_steps, hard_reset=hard_reset)
    env = make_libero_env(env_cfg)
    base = load_base_policy(args.policy_path, env_cfg, device=device, n_action_steps=args.n_action_steps,
                            rename_map=args.rename_map)
    return env, base, device


def exploration_seed(seed: int, episode: int) -> int:
    """Seed of training episode ``episode``'s exploration draws (``--exploration_rho``): fixed by the training seed
    and the episode, so a resumed run draws what an uninterrupted one would."""
    return 3_000_000 + 10_000 * seed + episode


def make_actor(base, task, head, device, residual_scale, image_size, deterministic, record=None,
               random_delta=lambda: False, zero_delta=lambda: False, exploration=None, fixed_delta=None,
               chunk_len=None):
    """choose_action(obs) for vla_core.evaluation.run_episode. ``head=None`` runs the base policy alone.

    ``record``, if given, receives (image, state, base_action, delta, chunk_pos) for every executed step.
    ``exploration``, if given (stochastic head only), is an ``ExplorationNoise`` whose draw replaces the head's own.
    ``residual_scale`` is a scalar or one value per action dimension (env units). The chunk position is read from
    the base policy only when the head uses it (``head.cfg.chunk_len > 1``) and is 0 otherwise.
    ``fixed_delta``, if given, is executed at every step instead of the head's output (``head`` may then be None;
    ``chunk_len`` gives the positions to record): the seed collection's constant offset.
    """
    import torch

    from sac_residual import image_for_head
    from vla_core.policy import AGENTVIEW_KEY
    from vla_core.residual import apply_residual

    if fixed_delta is not None:
        fixed_delta = np.array(fixed_delta, dtype=np.float32)
        if head is None and chunk_len is None:
            raise ValueError("fixed_delta without a head needs chunk_len")
    positions = head.cfg.chunk_len if head is not None else chunk_len

    def choose(obs):
        base_action, env_obs = base.act(obs, task)
        if head is None and fixed_delta is None:
            return base_action
        image = image_for_head(env_obs[AGENTVIEW_KEY], image_size)
        state = env_obs["observation.state"].detach().float().cpu()
        chunk_pos = base.chunk_position() if positions > 1 else 0
        if fixed_delta is not None:
            delta = fixed_delta.copy()
        elif zero_delta():
            delta = np.zeros_like(base_action)
        elif random_delta():
            delta = np.random.uniform(-1.0, 1.0, size=base_action.shape).astype(np.float32)
        else:
            with torch.no_grad():
                feats = head.features(image.to(device), state.to(device), torch.from_numpy(base_action)[None].to(device),
                                      torch.tensor([chunk_pos], device=device))
                eps = None if exploration is None or deterministic else torch.from_numpy(exploration.next())[None]
                delta = head.sample(feats, deterministic=deterministic, eps=eps)[0][0].float().cpu().numpy()
        if record is not None:
            record(image[0].numpy(), state[0].numpy(), base_action, delta, chunk_pos)
        return apply_residual(base_action, delta, residual_scale)

    return choose


def next_inputs(base, task, obs, image_size, chunk_len=1):
    """Head inputs (image, state, base action, chunk position) of an observation that no action is chosen for."""
    from sac_residual import image_for_head
    from vla_core.policy import AGENTVIEW_KEY

    base_action, env_obs = base.act(obs, task)
    return (image_for_head(env_obs[AGENTVIEW_KEY], image_size)[0].numpy(),
            env_obs["observation.state"].detach().float().cpu()[0].numpy(), base_action,
            base.chunk_position() if chunk_len > 1 else 0)


class TransitionAssembler:
    """Replay transitions of one training episode, from make_actor's ``record`` and run_episode's ``on_step``.

    ``record`` sees the head inputs of each observation an action is chosen for; ``step`` the reward of the action
    just executed. A transition is complete when the next ``record`` supplies its next inputs. ``finish`` closes
    the last one: a terminal (success) transition never uses its next inputs, so its own are stored; at the time
    limit ``next_fn()`` gives the inputs of the final observation to bootstrap from.
    """

    def __init__(self, buffer):
        self.buffer, self.indices = buffer, []
        self.current = None  # (image, state, base_action, delta, chunk_pos) of the action being executed
        self.pending = None  # current + (reward, terminal), awaiting the next inputs

    def _add(self, nxt):
        image, state, base_action, delta, chunk_pos, reward, terminal = self.pending
        n_image, n_state, n_base_action, n_chunk_pos = nxt
        self.indices.append(self.buffer.add(image, state, base_action, delta, reward, n_image, n_state, n_base_action,
                                            terminal, chunk_pos=chunk_pos, next_chunk_pos=n_chunk_pos))
        self.pending = None

    def record(self, image, state, base_action, delta, chunk_pos=0):
        if self.pending is not None:
            self._add((image, state, base_action, chunk_pos))
        self.current = (image, state, base_action, delta, chunk_pos)

    def step(self, reward: float, terminal: bool):
        if self.current is None or self.pending is not None:
            raise RuntimeError("step() needs exactly one record() before it")
        self.pending = (*self.current, float(reward), bool(terminal))
        self.current = None

    def finish(self, next_fn) -> list[int]:
        if self.pending is not None:
            image, state, base_action, _, chunk_pos, _, terminal = self.pending
            self._add((image, state, base_action, chunk_pos) if terminal else next_fn())
        return self.indices


def step_reward(env_reward: float, success: bool, success_bonus: float, step_penalty: float) -> float:
    return float(env_reward) + (success_bonus if success else -step_penalty)


def head_chunk_len(base) -> int:
    """Actions the base policy executes per inference, which the head's chunk-position input must match."""
    return int(base.policy.config.n_action_steps)


# ---- seed collection and seeded replay (run 3) ------------------------------------------------------------------

def offset_delta(offset_id: int, max_residual, scale: float = 1.0) -> np.ndarray:
    """The residual delta in [-1, 1]^7 that executes offset ``offset_id`` of step 19 (``make_offset``) as far as the
    residual's cap allows: gripper component 0 (the Panda gripper reads only the sign, step 19), each arm component
    divided by the cap and clipped."""
    from noise_reachability.action_offset import make_offset

    max_residual = np.asarray(max_residual, dtype=np.float64)
    if max_residual.shape != (7,) or np.any(max_residual <= 0):
        raise ValueError(f"max_residual must be 7 positive values, got {max_residual}")
    off = make_offset(COLLECT_OFFSET_ID_BASE + int(offset_id), scale).astype(np.float64)
    off[6] = 0.0
    return np.clip(off / max_residual, -1.0, 1.0).astype(np.float32)


def qualifying_states(base_rows: dict, states, n_base: int) -> list[int]:
    """States whose ``n_base`` base episodes are all recorded and all failed; ``base_rows`` as load_episode_rows."""
    out = []
    for i in states:
        rows = [base_rows.get((COLLECT_BASE_SEED + k, i)) for k in range(n_base)]
        if all(r is not None for r in rows) and not any(int(r["success"]) for r in rows):
            out.append(int(i))
    return out


def select_seed_episodes(offset_rows: dict, max_per_state: int) -> list[tuple[int, int]]:
    """(init state, offset id) of the successful offset episodes kept: at most ``max_per_state`` per state, lowest
    ids first, sorted by state then id."""
    wins = sorted((i, s - COLLECT_OFFSET_SEED) for (s, i), r in offset_rows.items() if int(r["success"]))
    kept, per = [], {}
    for i, j in wins:
        if per.get(i, 0) < max_per_state:
            kept.append((i, j))
            per[i] = per.get(i, 0) + 1
    return kept


def seed_gate(kept, min_episodes: int, min_states: int) -> bool:
    return len(kept) >= min_episodes and len({i for i, _ in kept}) >= min_states


def seed_file(folder, init_state: int, offset_id: int) -> Path:
    return Path(folder) / "seeds" / f"state{init_state:02d}_id{offset_id:03d}.npz"


def collect_seeds(args) -> int:
    """Base episodes, then offset episodes on the base-failing states, on --collect_states; resumable (episodes in
    the CSVs are not rerun). Writes collect_base.csv, collect_offset.csv, seeds/*.npz (successes) and provenance."""
    from sac_residual import ReplayBuffer
    from vla_core.envs import parse_index_ranges
    from vla_core.evaluation import append_episode_row, load_episode_rows, run_episode
    from vla_core.provenance import append_jsonl, collect

    if args.use_dense_shaping:
        raise SystemExit("--collect_seeds stores the sparse training reward; --use_dense_shaping is not supported")
    states = parse_index_ranges(args.collect_states or args.train_init_states)
    overlap = set(states) & set(parse_index_ranges(args.eval_init_states))
    if overlap:
        raise SystemExit(f"collection and evaluation init states overlap: {sorted(overlap)}")
    out = Path(args.checkpoint_dir)
    out.mkdir(parents=True, exist_ok=True)
    base_csv, offset_csv = out / "collect_base.csv", out / "collect_offset.csv"
    env, base, device = setup(args, hard_reset=bool(args.train_hard_reset))
    task = env.task_description
    max_residual = max_residual_per_dim(args, base_action_std(base))
    chunk_len = head_chunk_len(base)
    append_jsonl(str(out / "provenance.jsonl"), collect(str(REPO_ROOT), {
        **vars(args), "collect_states_list": states, "max_residual": max_residual.tolist(),
        "base_n_action_steps": chunk_len}))
    started = time.monotonic()

    def out_of_time():
        return args.time_limit_hours is not None and time.monotonic() - started > 3600 * args.time_limit_hours

    try:
        for i in states:
            done = load_episode_rows(base_csv)
            for k in range(args.collect_base_episodes):
                if (COLLECT_BASE_SEED + k, i) in done:
                    continue
                if out_of_time():
                    return EXIT_MORE_EPISODES
                base.reset()
                r = run_episode(env, i, COLLECT_BASE_SEED + k, make_actor(base, task, None, device, 0.0, 0, True),
                                args.max_steps)
                append_episode_row(base_csv, {"task_id": args.task_id, "seed": COLLECT_BASE_SEED + k, "init_state": i,
                                              "success": int(r["success"]), "steps": r["steps"]})
                print(f"[collect] base init {i} k {k}: success={int(r['success'])} steps={r['steps']}", flush=True)
            if i not in qualifying_states(load_episode_rows(base_csv), [i], args.collect_base_episodes):
                continue
            done = load_episode_rows(offset_csv)
            for j in range(args.collect_offset_ids):
                if (COLLECT_OFFSET_SEED + j, i) in done:
                    continue
                if out_of_time():
                    return EXIT_MORE_EPISODES
                delta = offset_delta(j, max_residual, args.collect_offset_scale)
                buf = ReplayBuffer(args.max_steps + 1, args.residual_image_size)
                transitions, last = TransitionAssembler(buf), {}

                def on_step(obs, action, reward, next_obs, terminated, info):
                    success = bool(info.get("is_success", False))
                    transitions.step(step_reward(reward, success, args.success_bonus, args.step_penalty), success)
                    last["next_obs"] = next_obs

                base.reset()
                choose = make_actor(base, task, None, device, max_residual, args.residual_image_size, False,
                                    record=transitions.record, fixed_delta=delta, chunk_len=chunk_len)
                r = run_episode(env, i, COLLECT_OFFSET_SEED + j, choose, args.max_steps, on_step=on_step)
                indices = transitions.finish(lambda: next_inputs(base, task, last["next_obs"], args.residual_image_size,
                                                                 chunk_len))
                if r["success"]:  # the file first: a row without its file would be read as stored
                    buf.mark_success(indices)
                    path = seed_file(out, i, j)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    buf.save(str(path))
                append_episode_row(offset_csv, {"task_id": args.task_id, "seed": COLLECT_OFFSET_SEED + j,
                                                "init_state": i, "success": int(r["success"]), "steps": r["steps"]})
                print(f"[collect] offset init {i} id {j}: success={int(r['success'])} steps={r['steps']}", flush=True)
    finally:
        env.close()
    return 0


def _sha256(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def finalize_seeds(args) -> int:
    """Merge every collection folder under --checkpoint_dir into seed_manifest.json: per-state counts, the kept
    successes with their files' sha256 and transition counts, and the gate. The states are those each folder's
    provenance says it was asked to collect; every base and offset episode due on them must be recorded."""
    from sac_residual import ReplayBuffer
    from vla_core.evaluation import load_episode_rows

    root = Path(args.checkpoint_dir)
    planned, settings = {}, []
    for prov in root.rglob("provenance.jsonl"):
        for line in prov.read_text().splitlines():
            rec = json.loads(line).get("settings", {})
            if rec.get("collect_states_list") is not None:
                planned.setdefault(prov.parent, set()).update(int(i) for i in rec["collect_states_list"])
                settings.append({k: rec.get(k) for k in SEED_SETTING_KEYS})
    if not planned:
        raise SystemExit(f"no collection under {root}")
    if any(x != settings[0] for x in settings):
        diff = sorted({k for x in settings for k in SEED_SETTING_KEYS if x[k] != settings[0][k]})
        raise SystemExit(f"collection folders were run with different settings: {diff}")
    settings = settings[0]
    for k in ("task_id", "collect_base_episodes", "collect_offset_ids"):
        if settings[k] != getattr(args, k):
            raise SystemExit(f"the collection ran with {k}={settings[k]!r}, finalize was given {getattr(args, k)!r}")
    folders = sorted(planned)
    shared = [i for a in folders for b in folders if a < b for i in planned[a] & planned[b]]
    if shared:
        raise SystemExit(f"states collected in more than one folder: {sorted(set(shared))}")
    base_rows, offset_rows, where = {}, {}, {}
    for f in folders:
        for rows, name in ((base_rows, "collect_base.csv"), (offset_rows, "collect_offset.csv")):
            new = load_episode_rows(f / name)
            dup = set(new) & set(rows)
            if dup:
                raise SystemExit(f"episodes recorded twice ({name}): {sorted(dup)[:3]}")
            rows.update(new)
            if name == "collect_offset.csv":
                where.update({key: f for key in new})
    states = sorted(set().union(*planned.values()))
    stray = sorted(({i for _, i in base_rows} | {i for _, i in offset_rows}) - set(states))
    no_base = [i for i in states if any((COLLECT_BASE_SEED + k, i) not in base_rows
                                        for k in range(args.collect_base_episodes))]
    qualifying = qualifying_states(base_rows, states, args.collect_base_episodes)
    incomplete = [i for i in qualifying if {s - COLLECT_OFFSET_SEED for (s, si) in offset_rows if si == i}
                  != set(range(args.collect_offset_ids))]
    unqualified = sorted({i for _, i in offset_rows} - set(qualifying))
    if stray or no_base or incomplete or unqualified:
        raise SystemExit(f"collection incomplete or inconsistent: episodes on unplanned states {stray}, base episodes "
                         f"missing on {no_base}, offset episodes missing on {incomplete}, run on states that do not "
                         f"qualify {unqualified}")
    kept = select_seed_episodes(offset_rows, args.seed_max_per_state)
    episodes = []
    for i, j in kept:
        path = seed_file(where[(COLLECT_OFFSET_SEED + j, i)], i, j)
        tr = ReplayBuffer.read_transitions(path)
        if not tr["terminal"][-1, 0] or not tr["from_success"].all():
            raise SystemExit(f"{path} is not a successful episode")
        episodes.append({"init_state": i, "offset_id": j, "file": str(path.relative_to(root)),
                         "sha256": _sha256(path), "transitions": int(len(tr["reward"])),
                         # arm components of the offset beyond the residual's cap, executed clipped to it
                         "clipped_arm_dims": int((np.abs(tr["delta"][0, :6]) >= 1.0).sum())})
    per_state = {str(i): {"base": sum(int(base_rows[(COLLECT_BASE_SEED + k, i)]["success"])
                                      for k in range(args.collect_base_episodes)
                                      if (COLLECT_BASE_SEED + k, i) in base_rows),
                          "offset": sum(int(r["success"]) for (s, si), r in offset_rows.items() if si == i),
                          "offset_episodes": sum(1 for (_, si) in offset_rows if si == i)} for i in states}
    manifest = {"task_id": args.task_id, "settings": settings, "states": states, "qualifying_states": qualifying,
                "collect_base_episodes": args.collect_base_episodes, "collect_offset_ids": args.collect_offset_ids,
                "seed_max_per_state": args.seed_max_per_state, "per_state": per_state, "episodes": episodes,
                "transitions": sum(e["transitions"] for e in episodes),
                "gate": {"min_episodes": args.seed_min_episodes, "min_states": args.seed_min_states,
                         "passed": seed_gate(kept, args.seed_min_episodes, args.seed_min_states)}}
    (root / SEED_MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
    n_base = sum(v["base"] for v in per_state.values())
    print(f"[collect] base {n_base}/{len(base_rows)} on {len(states)} states; {len(qualifying)} states fail every "
          f"base episode: {qualifying}; offsets {sum(v['offset'] for v in per_state.values())}/{len(offset_rows)}; "
          f"kept {len(kept)} episodes on {len({i for i, _ in kept})} states, {manifest['transitions']} transitions; "
          f"gate {'passed' if manifest['gate']['passed'] else 'NOT passed'}")
    return 0


def load_seed_replay(path, eval_states) -> tuple[dict, dict]:
    """(transitions of every kept episode concatenated, summary for run_config) from a seed manifest; refuses a
    manifest whose gate failed, a changed file, or seed states among the evaluation states."""
    from sac_residual import ReplayBuffer

    path = Path(path)
    m = json.loads(path.read_text())
    if not m["gate"]["passed"]:
        raise SystemExit(f"{path}: the collection did not pass its gate; there is no seeded run")
    if not m["episodes"]:
        raise SystemExit(f"{path}: no seed episodes")
    leak = {e["init_state"] for e in m["episodes"]} & set(eval_states)
    if leak:
        raise SystemExit(f"{path}: seed episodes on evaluation init states {sorted(leak)}")
    parts = []
    for e in m["episodes"]:
        f = path.parent / e["file"]
        if _sha256(f) != e["sha256"]:
            raise SystemExit(f"{f} differs from the manifest")
        parts.append(ReplayBuffer.read_transitions(f))
    arrays = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    summary = {"manifest_sha256": _sha256(path), "episodes": len(parts), "transitions": int(len(arrays["reward"])),
               "states": sorted({e["init_state"] for e in m["episodes"]}), "settings": m["settings"]}
    return arrays, summary


def check_seed_settings(settings: dict, args, max_residual, chunk_len: int) -> None:
    """Refuse training whose settings give the seed transitions another meaning than at collection: another task,
    base policy, chunk length, image size, cap or reward."""
    wrong = [k for k in ("task_id", "policy_path", "n_action_steps", "rename_map", "residual_image_size",
                         "success_bonus", "step_penalty") if settings.get(k) != getattr(args, k)]
    if settings.get("base_n_action_steps") != chunk_len:
        wrong.append("base_n_action_steps")
    cap = settings.get("max_residual")
    if cap is None or not np.array_equal(np.asarray(cap, np.float32), np.asarray(max_residual, np.float32)):
        wrong.append("max_residual")
    if wrong:
        raise SystemExit(f"the seed replay was collected with other settings: {wrong}")


def evaluate(args) -> int:
    import torch

    sys.path.insert(0, str(REPO_ROOT / "baseline_performance"))
    from sac_residual import head_from_checkpoint
    from vla_core.envs import parse_index_ranges
    from vla_core.evaluation import append_episode_row, load_episode_rows, run_episode

    policies = [p.strip() for p in args.eval_policies.split(",") if p.strip()]
    if not policies or set(policies) - {"base", "residual"}:
        raise SystemExit(f"--eval_policies must name base and/or residual, got {args.eval_policies!r}")
    seeds, states = parse_index_ranges(args.eval_seeds), parse_index_ranges(args.eval_init_states)
    out = Path(args.eval_output_dir)
    out.mkdir(parents=True, exist_ok=True)
    done = {p: load_episode_rows(out / f"per_episode_{p}.csv") for p in policies}
    jobs = [(p, s, i) for s in seeds for i in states for p in policies if (s, i) not in done[p]]
    print(f"[eval] {len(jobs)} episodes to run in {out}", flush=True)

    if jobs:
        from vla_core.provenance import append_jsonl, collect
        ckpt = None
        if "residual" in policies:
            ckpt = torch.load(args.checkpoint_path, map_location="cpu", weights_only=False)
            check_same_base(ckpt["run_config"], args)
        env, base, device = setup(args, hard_reset=True)
        head = head_from_checkpoint(ckpt["learner"], device) if ckpt else None
        rc = ckpt["run_config"] if ckpt else {}
        scale = np.asarray(rc.get("max_residual", rc.get("residual_scale")), dtype=np.float32) if ckpt else None
        image_size = ckpt["learner"]["head_config"]["image_size"] if ckpt else None
        if head is not None and head.cfg.chunk_len not in (1, head_chunk_len(base)):
            raise SystemExit(f"head was trained for chunks of {head.cfg.chunk_len}, base runs {head_chunk_len(base)}")
        append_jsonl(str(out / "provenance.jsonl"), {
            **collect(str(REPO_ROOT), {**vars(args), "jobs_this_process": min(len(jobs), args.max_episodes_per_process),
                                        "base_n_action_steps": head_chunk_len(base)}),
            "checkpoint": {"path": args.checkpoint_path, "run_config": ckpt["run_config"],
                           "format": ckpt["learner"]["format"], "episode": ckpt["episode"]} if ckpt else None})
        try:
            for p, s, i in jobs[: args.max_episodes_per_process]:
                base.reset()
                choose = make_actor(base, env.task_description, head if p == "residual" else None, device,
                                    scale, image_size, deterministic=True)
                r = run_episode(env, i, s, choose, args.max_steps)
                append_episode_row(out / f"per_episode_{p}.csv", {"task_id": args.task_id, "seed": s, "init_state": i,
                                                                 "success": int(r["success"]), "steps": r["steps"]})
                print(f"[eval] {p} seed {s} init {i}: success={int(r['success'])} steps={r['steps']}", flush=True)
        finally:
            env.close()
        if len(jobs) > args.max_episodes_per_process:
            return EXIT_MORE_EPISODES

    done = {p: load_episode_rows(out / f"per_episode_{p}.csv") for p in policies}
    for p in policies:
        rows = [done[p][(s, i)] for s in seeds for i in states]
        n = sum(int(r["success"]) for r in rows)
        print(f"[eval] {p}: {n}/{len(rows)} = {100 * n / len(rows):.1f}%")
    if set(policies) == {"base", "residual"}:
        from compare_per_state import compare, format_report

        def eps(p):
            return {(args.task_id, s, i): int(done[p][(s, i)]["success"]) for s in seeds for i in states}

        report = format_report(compare(eps("base"), eps("residual")), "base", "residual")
        (out / "comparison_base_vs_residual.txt").write_text(report)
        print(report)
    return 0


def check_same_base(run_config, args):
    for key in ("policy_path", "n_action_steps", "rename_map", "task_id"):
        if run_config.get(key) != getattr(args, key):
            raise SystemExit(f"checkpoint was trained with {key}={run_config.get(key)!r}, evaluation has "
                             f"{getattr(args, key)!r}")


def train(args) -> int:
    import torch
    import wandb

    from sac_residual import ExplorationNoise, HeadConfig, ReplayBuffer, SACConfig, SACLearner, SACResidualHead
    from vla_core.envs import parse_index_ranges, task_sim
    from vla_core.evaluation import run_episode, seed_everything
    from vla_core.provenance import append_jsonl, collect

    seed_everything(args.seed)
    train_states = parse_index_ranges(args.train_init_states)
    overlap = set(train_states) & set(parse_index_ranges(args.eval_init_states))
    if overlap:
        raise SystemExit(f"training and evaluation init states overlap: {sorted(overlap)}")
    if args.exploration_rho is not None and not 0.0 <= args.exploration_rho <= 1.0:
        raise SystemExit(f"--exploration_rho must be in [0, 1], got {args.exploration_rho}")
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    run_config = {k: getattr(args, k) for k in ("task_id", "seed", "policy_path", "n_action_steps", "rename_map",
                                                "residual_scale", "residual_scale_std", "warmup_episodes",
                                                "warmup_exploration", "max_steps", "train_init_states",
                                                "exploration_rho")}
    seed_arrays, run_config["seed_replay"] = None, None
    if args.seed_replay:
        seed_arrays, run_config["seed_replay"] = load_seed_replay(args.seed_replay,
                                                                 parse_index_ranges(args.eval_init_states))
        print(f"[train] seed replay: {run_config['seed_replay']}")

    env, base, device = setup(args, hard_reset=bool(args.train_hard_reset))
    task = env.task_description
    max_residual = max_residual_per_dim(args, base_action_std(base))
    run_config["max_residual"] = max_residual.tolist()
    if run_config["seed_replay"] is not None:
        check_seed_settings(run_config["seed_replay"]["settings"], args, max_residual, head_chunk_len(base))
    print("[train] largest residual per action dimension (env units):", np.round(max_residual, 4).tolist())
    stats = state_stats(base)
    if stats is None:
        print("[warn] no observation.state statistics in the base preprocessor; the head sees raw state")
    chunk_len = head_chunk_len(base)
    run_config["chunk_len"] = chunk_len
    head = SACResidualHead(HeadConfig(image_size=args.residual_image_size, chunk_len=chunk_len),
                           *(stats or (None, None))).to(device)
    learner = SACLearner(head, SACConfig(gamma=args.gamma, tau=args.tau, alpha=args.alpha, auto_alpha=args.auto_alpha,
                                         target_entropy=args.target_entropy, min_alpha=args.min_alpha,
                                         max_alpha=args.max_alpha, action_l2_penalty_coef=args.action_l2_penalty_coef),
                         lr=args.learning_rate, alpha_lr=args.alpha_lr)
    n_seed = 0 if seed_arrays is None else len(seed_arrays["reward"])
    buffer = ReplayBuffer(args.buffer_size + n_seed, args.residual_image_size, seed=args.seed)  # online room unchanged
    replay_path = os.path.join(args.checkpoint_dir, "replay_buffer.npz")
    start_episode, global_step, history, run_id = 0, 0, [], args.wandb_run_id

    if args.resume_training and os.path.exists(args.checkpoint_path):
        ckpt = torch.load(args.checkpoint_path, map_location=device, weights_only=False)
        check_same_base(ckpt["run_config"], args)
        if ckpt["run_config"].get("exploration_rho") != args.exploration_rho:
            raise SystemExit(f"checkpoint was trained with exploration_rho={ckpt['run_config'].get('exploration_rho')!r}, "
                             f"this run has {args.exploration_rho!r}")
        if ckpt["run_config"].get("seed_replay") != run_config["seed_replay"]:
            raise SystemExit("checkpoint was trained with another --seed_replay than this run")
        if ckpt["learner"]["head_config"].get("chunk_len", 1) != chunk_len:
            raise SystemExit("checkpoint head has another chunk length than this run")
        learner.load_state_dict(ckpt["learner"])
        start_episode, global_step = ckpt["episode"] + 1, ckpt["global_step"]
        history, run_id = list(ckpt["success_history"]), run_id or ckpt.get("wandb_run_id")
        if os.path.exists(replay_path):
            buffer.load(replay_path)
        print(f"[train] resumed at episode {start_episode}, replay buffer {len(buffer)} transitions")
    else:
        rng = np.random.default_rng(args.seed)
        wins = 0
        for k in range(args.preflight_episodes):
            base.reset()
            r = run_episode(env, int(rng.choice(train_states)), 1_000_000 + k, make_actor(
                base, task, None, device, 0.0, 0, True), args.max_steps)
            wins += int(r["success"])
        rate = wins / max(1, args.preflight_episodes)
        print(f"[preflight] base success {wins}/{args.preflight_episodes} on training init states")
        if args.preflight_episodes and rate < args.preflight_min_success:
            raise SystemExit(f"preflight: base success {rate:.2f} < {args.preflight_min_success}; "
                             "the rollout stack or the task choice is wrong")
    if seed_arrays is not None:
        if len(buffer) == 0:  # a new run, or a resumed one that kept no replay (--save_replay 0)
            buffer.load_protected({k: v for k, v in seed_arrays.items() if k != "from_success"})
        elif buffer.protected != n_seed or not all(np.array_equal(getattr(buffer, k)[:n_seed], seed_arrays[k])
                                                   for k in ("delta", "reward", "terminal", "state", "base_action")):
            raise SystemExit(f"the resumed replay's protected rows ({buffer.protected}) are not the seed replay's "
                             f"{n_seed} transitions")
        print(f"[train] replay starts with {n_seed} protected seed transitions; {buffer.n_success()} flagged successes")
        del seed_arrays  # the buffer holds them now; a second copy would cost ~0.1 MB per transition for the run

    append_jsonl(os.path.join(args.checkpoint_dir, "provenance.jsonl"), collect(str(REPO_ROOT), vars(args)))
    wandb.init(project=args.wandb_project, name=args.wandb_name or f"sac_residual_task{args.task_id}_seed{args.seed}",
               group=args.wandb_group or f"task_{args.task_id}", id=run_id or uuid.uuid4().hex[:8],
               resume="allow", config={**vars(args), "head_config": vars(head.cfg)})
    run_id = wandb.run.id

    stop = []

    def on_signal(sig, frame):
        if stop:  # second signal: exit now, without saving
            raise KeyboardInterrupt
        print("[signal] finishing the current episode, then saving; send again to exit now", flush=True)
        stop.append(True)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    def save(episode):
        if args.save_replay:
            buffer.save(replay_path)
        torch.save({"learner": learner.state_dict(), "run_config": run_config, "episode": episode,
                    "global_step": global_step, "success_history": history, "wandb_run_id": run_id},
                   args.checkpoint_path)

    # The init states depend on the training seed only, so a run resumed at start_episode draws the same init
    # state per episode as one that ran without a break (runs paired episode by episode need this).
    rng = np.random.default_rng(args.seed * 7919)
    for _ in range(start_episode):
        rng.choice(train_states)
    done = start_episode - 1  # last episode run to the end: a stop before an episode must not count it
    started, timed_out = time.monotonic(), False
    for episode in range(start_episode, args.num_episodes):
        if stop:
            break
        if args.time_limit_hours is not None and time.monotonic() - started > 3600 * args.time_limit_hours:
            print(f"[train] time limit of {args.time_limit_hours} h reached; stopping before episode {episode + 1}")
            timed_out = True
            break
        init_state = int(rng.choice(train_states))
        losses, shaping, deltas = [], [], []
        warmup = episode < args.warmup_episodes
        transitions = TransitionAssembler(buffer)
        last = {}

        def record(image, state, base_action, delta, chunk_pos):
            transitions.record(image, state, base_action, delta, chunk_pos)
            deltas.append(np.asarray(delta, dtype=np.float32))

        def on_reset(obs):
            if args.use_dense_shaping:
                shaping.append(DistanceShaping(task_sim(env), task, args.gamma))

        def on_step(obs, action, reward, next_obs, terminated, info):
            nonlocal global_step
            success = bool(info.get("is_success", False))
            r = step_reward(reward, success, args.success_bonus, args.step_penalty)
            if shaping:
                r += shaping[0].step(terminal=success)
            transitions.step(r, success)
            last["next_obs"] = next_obs
            global_step += 1
            if len(buffer) > args.batch_size and global_step > args.start_steps:
                for _ in range(args.updates_per_step):
                    losses.append(learner.update(buffer.sample(args.batch_size, args.success_replay_ratio, device),
                                                 update_actor=not warmup))

        base.reset()
        exploration = None if args.exploration_rho is None else ExplorationNoise(
            head.cfg.action_dim, args.exploration_rho, exploration_seed(args.seed, episode))
        choose = make_actor(base, task, head, device, max_residual, args.residual_image_size,
                            deterministic=False, record=record, random_delta=lambda: global_step < args.start_steps,
                            zero_delta=lambda: warmup and not args.warmup_exploration, exploration=exploration)
        result = run_episode(env, init_state, 1_000_000 + args.seed * 10_000 + episode, choose, args.max_steps,
                             on_step=on_step, on_reset=on_reset)
        indices = transitions.finish(lambda: next_inputs(base, task, last["next_obs"], args.residual_image_size,
                                                         chunk_len))
        if result["success"]:
            buffer.mark_success(indices)
        history.append(int(result["success"]))
        log = {"episode": episode, "init_state": init_state, "success": int(result["success"]), "steps": result["steps"],
               "success_mean20": float(np.mean(history[-20:])), "success_buffer_size": buffer.n_success()}
        log["warmup"] = int(warmup)
        if losses:
            for k in sorted({k for l in losses for k in l}):
                log[k] = float(np.mean([l[k] for l in losses if k in l]))
        if deltas:  # how far the residual moves each dimension, and how often tanh is saturated
            d = np.abs(np.stack(deltas))
            log.update({f"delta_abs_mean_{i}": float(v) for i, v in enumerate(d.mean(axis=0))})
            log["delta_saturated_frac"] = float((d > 0.95).mean())
        wandb.log(log)
        print(f"[train] ep {episode + 1}/{args.num_episodes} init {init_state}: success={log['success']} "
              f"steps={log['steps']} mean20={log['success_mean20']:.2f}" + (" (warm-up)" if warmup else "")
              + (f" |delta| {np.round(np.abs(np.stack(deltas)).mean(axis=0), 2).tolist()}" if deltas else ""), flush=True)
        done = episode
        if (episode + 1) % max(1, args.checkpoint_interval) == 0:
            save(done)
    save(done)
    env.close()
    wandb.finish(exit_code=130 if stop else 0)
    if stop:
        return 130
    return EXIT_MORE_EPISODES if timed_out else 0


def diagnose(args) -> int:
    """Episodes on distinct training init states in the training environment, without learning: the base policy
    alone, or with the untrained head's exploration noise at the configured residual size."""
    from sac_residual import HeadConfig, SACResidualHead
    from vla_core.envs import parse_index_ranges
    from vla_core.evaluation import append_episode_row, load_episode_rows, run_episode

    states = parse_index_ranges(args.train_init_states)
    chosen = [int(i) for i in np.random.default_rng(args.seed).permutation(states)[: args.diagnostic_episodes]]
    out = Path(args.checkpoint_dir) / f"diagnostic_{args.diagnostic}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = load_episode_rows(out)
    from vla_core.provenance import append_jsonl, collect

    env, base, device = setup(args, hard_reset=bool(args.train_hard_reset))
    head, scale = None, None
    if args.diagnostic == "noise":
        scale = max_residual_per_dim(args, base_action_std(base))
        print("[diagnostic] largest residual per action dimension (env units):", np.round(scale, 4).tolist())
        head = SACResidualHead(HeadConfig(image_size=args.residual_image_size, pretrained_vision=False,
                                          chunk_len=head_chunk_len(base))).to(device)
    append_jsonl(str(out.parent / "provenance.jsonl"), collect(str(REPO_ROOT), {
        **vars(args), "diagnostic_init_states": chosen, "base_n_action_steps": head_chunk_len(base),
        "max_residual": None if scale is None else scale.tolist()}))
    try:
        for i in chosen:
            if (args.seed, i) in done:
                continue
            base.reset()
            choose = make_actor(base, env.task_description, head, device, scale, args.residual_image_size,
                                deterministic=False)
            r = run_episode(env, i, 2_000_000 + args.seed, choose, args.max_steps)
            append_episode_row(out, {"task_id": args.task_id, "seed": args.seed, "init_state": i,
                                     "success": int(r["success"]), "steps": r["steps"]})
            print(f"[diagnostic] {args.diagnostic} init {i}: success={int(r['success'])} steps={r['steps']}", flush=True)
    finally:
        env.close()
    rows = load_episode_rows(out)
    n = sum(int(r["success"]) for r in rows.values())
    print(f"[diagnostic] {args.diagnostic}: {n}/{len(rows)} successes ({out})")
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    require_mujoco_patch()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if args.eval:
        return evaluate(args)
    if args.collect_finalize:
        return finalize_seeds(args)
    if args.collect_seeds:
        return collect_seeds(args)
    if args.diagnostic:
        return diagnose(args)
    try:
        from linux_inhibit import LinuxInhibit
    except ImportError:
        return train(args)
    with LinuxInhibit(reason="SAC residual training"):
        return train(args)


if __name__ == "__main__":
    sys.exit(main())
