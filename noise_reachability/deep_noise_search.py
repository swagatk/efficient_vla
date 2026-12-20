#!/usr/bin/env python3
"""Step 5a: how deep is a systematic init state? (README.md, step 5a; also runs the throughput pilot.)

One work unit is one noise family on one init state of one task. Families:

- ``sampled``: the base policy, a fresh noise at every inference (step 1's sampling, more seeds);
- ``full``: one fixed noise of shape (chunk_size, max_action_dim), used at every inference of the episode;
- ``repeat``: one fixed vector of size max_action_dim, repeated along the chunk (the form of arXiv:2610.13943),
  used at every inference of the episode;
- ``ar_repeat`` (``--rho``), ``scaled`` (``--sigma``), ``zero``: noise processes over the inferences, for the mechanism
  ablation M1 (noise_processes.py); result files are named by ``noise_processes.family_label`` (e.g.
  ``per_episode_ar_repeat_rho0.5_state3.csv``).

``noise_id`` k gives episode seed 1000 + k (``seed`` column of the results) in every family, so the families are
comparable, and fixed noises come from a generator of their own, the same on every machine. A fixed noise makes an
episode deterministic: the environment seed changes nothing after the init state is set (``check_step5a.py``). So
a hit is confirmed by perturbing the noise: with ``--jitter_seeds`` one fixed noise (``--noise_ids`` names one) runs
once per jitter seed with Gaussian jitter of std JITTER_STD added in the family's form; ``seed`` is then the jitter
seed.

Results go to ``<output_dir>/per_episode_<family>_state<i>.csv``, or ``confirm_<family>_n<id>_state<i>.csv``; a
rerun skips finished episodes. With ``--record_dir`` each episode is also saved in self_filtered_bc's episode format
(``<record_dir>/episodes/<name>.npz``, see ``record_name``) for training on it (step 10); recording only copies what
the policy saw and did, so it does not change the episode. With ``--lora_dir`` the search runs a LoRA-adapted policy
(self_filtered_bc's adapter, attached as its evaluation attaches it; step 12's round-2 explorer) instead of the base.
With ``--feature_dir`` (step 17) each episode also stores SmolVLA's prefix features at its first inference
(``first_features.py``) as ``<feature_dir>/features_state<i>_id<k>.json``, written before the episode's row, so a row
always has its features; the recorder hands every call to the noise wrapper unchanged.
With ``--action_offset_scale c`` (step 19) every executed action of an episode gets the id's constant offset
(``action_offset.py``) added, and result files are named with ``_offset<c>`` after the family (e.g.
``per_episode_sampled_offset1_state8.csv``); c = 0 adds nothing (the harness checks it reproduces committed episodes).
With ``--offset_rho r`` as well (step 20) the offset changes at every inference, an AR(1) process with correlation r
per inference (``action_offset.OffsetProcess``; r = 1 is the constant offset), and files are named
``..._offset<c>_rho<r>...``.
With ``--perturb_scale f --perturb_seeds ...`` (Stage 2 S3) each fixed noise of ``--noise_ids`` runs once on each
perturbed scene: the benchmark init state with Gaussian noise of f times the benchmark's own spread added to the
dimensions that vary across the task's init states (``vla_core.envs.perturbed_init_state``; seeded by task, state and
perturbation seed). Each noise gets its own file, ``perturb_<family>_f<f>_n<id>_state<i>.csv``, whose ``seed`` column is
the perturbation seed.
At most --max_episodes_per_process run per call (exit code 3: call again).
Run from the repo root with the repo root on PYTHONPATH (FAIL-003).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

EXIT_MORE_EPISODES = 3
FAMILIES = ("sampled", "full", "repeat")
EPISODE_SEED_BASE = 1000
NOISE_SEED_BASE = {"full": 10_000_000, "repeat": 20_000_000}
JITTER_SEED_BASE = 30_000_000
JITTER_STD = 0.3


def _draw(family: str, seed: int, chunk_size: int, max_action_dim: int):
    import torch

    g = torch.Generator(device="cpu").manual_seed(seed)
    if family == "full":
        return torch.randn(1, chunk_size, max_action_dim, generator=g, dtype=torch.float32)
    return torch.randn(1, 1, max_action_dim, generator=g, dtype=torch.float32).expand(1, chunk_size, -1).clone()


def make_noise(family: str, noise_id: int, chunk_size: int, max_action_dim: int, jitter_seed: int | None = None):
    """The fixed noise of ``family`` number ``noise_id``, shape (1, chunk_size, max_action_dim), float32 on CPU,
    with jitter of JITTER_STD in the family's own form when ``jitter_seed`` is given."""
    if family not in NOISE_SEED_BASE:
        raise ValueError(f"{family!r} has no fixed noise")
    z = _draw(family, NOISE_SEED_BASE[family] + noise_id, chunk_size, max_action_dim)
    if jitter_seed is not None:
        z = z + JITTER_STD * _draw(family, JITTER_SEED_BASE + jitter_seed, chunk_size, max_action_dim)
    return z


def install_fixed_noise(policy, noise) -> None:
    """Make every inference of ``policy`` start from ``noise``, by wrapping that instance's ``sample_actions``."""
    model = policy.model
    if "sample_actions" in vars(model):
        raise RuntimeError("a sampler wrapper is already installed on this policy")
    shape = (1, model.config.chunk_size, model.config.max_action_dim)
    if tuple(noise.shape) != shape:
        raise ValueError(f"noise has shape {tuple(noise.shape)}, expected {shape}")
    original = model.sample_actions  # the bound class method

    def sample_actions(*args, noise=None, **kwargs):
        from sampler_call import batch_and_device

        if noise is not None:
            raise ValueError("the fixed noise wrapper supplies the noise")
        batch, device = batch_and_device(args)
        if batch != 1:
            raise ValueError(f"fixed noise expects one observation per call, got batch {batch}")
        return original(*args, noise=fixed.to(device), **kwargs)

    fixed = noise
    model.sample_actions = sample_actions


def uninstall_fixed_noise(policy) -> None:
    vars(policy.model).pop("sample_actions", None)


def check_family_args(args) -> None:
    """--rho / --sigma belong to the noise processes only; jitter only to the fixed families."""
    from noise_processes import PROCESS_FAMILIES, check_params

    check_params(args.family, args.rho, args.sigma)
    if args.family in PROCESS_FAMILIES and args.jitter_seeds:
        raise ValueError("--jitter_seeds perturbs one fixed noise, not a noise process")
    scale = getattr(args, "action_offset_scale", None)
    if scale is not None:
        from action_offset import check_scale

        check_scale(scale)
        if args.family not in ("sampled", "repeat"):
            raise ValueError("--action_offset_scale goes with --family sampled (the control) or repeat (the harness)")
        if args.jitter_seeds or args.feature_dir or args.lora_dir:
            raise ValueError("--action_offset_scale runs a search of the base: no jitter, features or adapter")
        if args.record_dir and getattr(args, "offset_rho", None) is not None:
            raise ValueError("--record_dir records constant offsets only (Stage 2 S4), not --offset_rho")
    perturb = getattr(args, "perturb_scale", None)
    if (perturb is None) != (getattr(args, "perturb_seeds", None) is None):
        raise ValueError("--perturb_scale and --perturb_seeds go together")
    if perturb is not None:
        if not perturb > 0:
            raise ValueError("--perturb_scale must be > 0 (an unperturbed run needs no flag)")
        if not str(args.perturb_seeds).strip():
            raise ValueError("--perturb_seeds is empty: name the scenes' perturbation seeds")
        if args.family not in NOISE_SEED_BASE:
            raise ValueError("--perturb_scale perturbs the scene of fixed noises: --family full or repeat")
        if args.jitter_seeds or args.record_dir or args.feature_dir or args.lora_dir or scale is not None:
            raise ValueError("--perturb_scale runs a plain search of the base: no jitter, recording, features, adapter "
                             "or offset")
    rho = getattr(args, "offset_rho", None)
    if rho is not None:
        from action_offset import check_rho

        check_rho(rho)
        if scale is None or args.family != "sampled":
            raise ValueError("--offset_rho goes with --action_offset_scale and --family sampled")


def install_family(policy, args, noise_id: int, episode_seed: int, jitter: bool) -> None:
    """Install the family's noise for one episode (nothing for sampled)."""
    from noise_processes import PROCESS_FAMILIES, NoiseProcess, install_noise_process

    cfg = policy.config
    if args.family in PROCESS_FAMILIES:
        install_noise_process(policy, NoiseProcess(args.family, noise_id, cfg.chunk_size, cfg.max_action_dim,
                                                   rho=args.rho, sigma=args.sigma))
    elif args.family != "sampled":
        install_fixed_noise(policy, make_noise(args.family, noise_id, cfg.chunk_size, cfg.max_action_dim,
                                               episode_seed if jitter else None))


def plan_jobs(family, noise_ids, jitter_seeds, done) -> list[tuple[int, int]]:
    """(noise_id, episode seed) pairs still to run; ``done`` holds finished episode seeds."""
    if jitter_seeds:
        if len(noise_ids) != 1 or family not in NOISE_SEED_BASE:
            raise ValueError("--jitter_seeds perturbs one fixed noise")
        jobs = [(noise_ids[0], s) for s in jitter_seeds]
    else:
        jobs = [(k, EPISODE_SEED_BASE + k) for k in noise_ids]
    return [(k, s) for k, s in jobs if s not in done]


def result_file(out: Path, family: str, state: int, noise_ids, jitter_seeds) -> Path:
    if jitter_seeds:
        return out / f"confirm_{family}_n{noise_ids[0]}_state{state}.csv"
    return out / f"per_episode_{family}_state{state}.csv"


def perturb_label(scale: float) -> str:
    return f"f{scale:g}"


def perturb_file(out: Path, family: str, scale: float, noise_id: int, state: int) -> Path:
    return out / f"perturb_{family}_{perturb_label(scale)}_n{noise_id}_state{state}.csv"


def perturb_jobs(noise_ids, perturb_seeds, done: dict) -> list[tuple[int, int]]:
    """(noise_id, perturbation seed) pairs still to run, ids in the given order, each crossed with every seed;
    ``done`` maps a noise id to its finished perturbation seeds."""
    return [(k, p) for k in noise_ids for p in perturb_seeds if p not in done.get(k, set())]


def record_name(family: str, noise_id: int, jitter_seed: int | None, state: int, episode_seed: int) -> str:
    """File name of one recorded episode: unique per (family, noise, jitter, state, episode seed)."""
    jitter = "" if jitter_seed is None else f"_j{jitter_seed}"
    return f"{family}_n{noise_id}{jitter}_init{state:02d}_seed{episode_seed}.npz"


def record_meta(args, task: str, noise_id: int, jitter_seed: int | None, episode_seed: int, result: dict) -> dict:
    """What self_filtered_bc needs to train on and check an episode, plus the noise that produced it."""
    return {"task_id": args.task_id, "task": task, "seed": episode_seed, "init_state": args.init_state,
            "success": bool(result["success"]), "steps": result["steps"], "policy_path": args.policy_path,
            "n_action_steps": args.n_action_steps, "rename_map": args.rename_map, "source": "noise_search",
            "noise_family": args.family, "noise_id": noise_id, "jitter_seed": jitter_seed, "lora_dir": args.lora_dir,
            "noise_rho": getattr(args, "rho", None), "noise_sigma": getattr(args, "sigma", None),
            "action_offset_scale": getattr(args, "action_offset_scale", None)}


def episode_choose(base, task: str, args, noise_id: int, recorder=None):
    """``choose(obs) -> executed action`` for one episode: the policy's action, plus the id's constant offset with
    --action_offset_scale (or its AR(1) offset process with --offset_rho, installed in the policy). With ``recorder``,
    every executed action, offset included, is recorded with its observation (Stage 2 S4 trains on what ran)."""
    def act(obs):
        action, env_obs = base.act(obs, task)
        act.env_obs = env_obs
        return action

    choose = act
    if getattr(args, "offset_rho", None) is not None:
        from action_offset import OffsetProcess, install_offset_process, with_offset_process

        process = OffsetProcess(noise_id, args.action_offset_scale, args.offset_rho)
        install_offset_process(base.policy, process)
        choose = with_offset_process(choose, process)
    elif getattr(args, "action_offset_scale", None) is not None:
        from action_offset import make_offset, with_offset

        choose = with_offset(choose, make_offset(noise_id, args.action_offset_scale))
    if recorder is None:
        return choose

    def recorded(obs):
        action = choose(obs)
        recorder.add(act.env_obs, action)
        return action
    return recorded


def keep_recording(args, result: dict) -> bool:
    """Whether a recorded episode is saved: all of them, or with --record_successes_only only the successes."""
    return bool(result["success"]) or not args.record_successes_only


def attach_adapter(base, args) -> None:
    """Attach ``args.lora_dir`` to the base policy in place, exactly as self_filtered_bc's evaluation does (it checks
    that the adapter was trained with this policy, n_action_steps, rename map and task); nothing without it."""
    if not args.lora_dir:
        return
    sys.path.insert(0, str(REPO_ROOT / "self_filtered_bc"))
    from self_filtered_bc import attach_lora

    attach_lora(base, args.lora_dir, args)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    from vla_core.policy import DEFAULT_RENAME_MAP

    p.add_argument("--task_id", type=int, default=0)
    from noise_processes import PROCESS_FAMILIES

    p.add_argument("--family", choices=FAMILIES + PROCESS_FAMILIES, required=True)
    p.add_argument("--rho", type=float, default=None, help="ar_repeat: correlation of consecutive inferences' noise")
    p.add_argument("--sigma", type=float, default=None, help="scaled: scale of a fresh noise at every inference")
    p.add_argument("--init_state", type=int, required=True)
    p.add_argument("--noise_ids", required=True, help="e.g. 0-69")
    p.add_argument("--jitter_seeds", default=None, help="perturb one fixed noise with these jitter seeds")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--policy_path", default="lerobot/smolvla_libero")
    p.add_argument("--n_action_steps", type=int, default=10)
    p.add_argument("--rename_map", type=json.loads, default=DEFAULT_RENAME_MAP)
    p.add_argument("--max_steps", type=int, default=520)
    p.add_argument("--max_episodes_per_process", type=int, default=10)
    p.add_argument("--record_dir", default=None, help="also save every episode for training (step 10)")
    p.add_argument("--frame_stride", type=int, default=2, help="with --record_dir: images every N steps")
    p.add_argument("--record_successes_only", type=int, default=0,
                   help="with --record_dir: save only successful episodes (training keeps only those; saves disk)")
    p.add_argument("--lora_dir", default=None, help="search with this self_filtered_bc LoRA adapter attached (step 12)")
    p.add_argument("--feature_dir", default=None, help="also store each episode's first-inference prefix features (step 17)")
    p.add_argument("--action_offset_scale", type=float, default=None,
                   help="add the id's constant action offset at this scale to every executed action (step 19)")
    p.add_argument("--perturb_scale", type=float, default=None,
                   help="run each fixed noise on perturbed scenes: noise of this many benchmark stds (Stage 2 S3)")
    p.add_argument("--perturb_seeds", default=None, help="with --perturb_scale: the scenes' perturbation seeds")
    p.add_argument("--offset_rho", type=float, default=None,
                   help="with --action_offset_scale: the offset follows an AR(1) process over inferences with this "
                        "correlation (step 20; 1 = constant, 0 = redrawn at every inference)")
    args = p.parse_args(argv)
    try:
        check_family_args(args)
    except ValueError as e:
        p.error(str(e))
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    from noise_processes import family_label
    import torch

    from vla_core.envs import libero_env_config, make_libero_env, parse_index_ranges
    from vla_core.evaluation import append_episode_row, load_episode_rows, run_episode
    from vla_core.policy import load_base_policy, policy_control_mode
    from vla_core.provenance import append_jsonl, collect, git_state

    noise_ids = parse_index_ranges(args.noise_ids)
    jitter_seeds = parse_index_ranges(args.jitter_seeds) if args.jitter_seeds else None
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    label = family_label(args.family, args.rho, args.sigma)
    if args.action_offset_scale is not None:
        from action_offset import offset_label

        label += offset_label(args.action_offset_scale)
        if args.offset_rho is not None:
            from action_offset import rho_label

            label += rho_label(args.offset_rho)
    state = args.init_state
    perturb_seeds = parse_index_ranges(args.perturb_seeds) if args.perturb_seeds else None
    if perturb_seeds:
        files = {k: perturb_file(out, label, args.perturb_scale, k, state) for k in noise_ids}
        jobs = perturb_jobs(noise_ids, perturb_seeds,
                            {k: {s for s, _ in load_episode_rows(f)} for k, f in files.items()})
        path = out / f"perturb_{label}_{perturb_label(args.perturb_scale)}_state{state}"
    else:
        path = result_file(out, label, args.init_state, noise_ids, jitter_seeds)
        done = {s for s, _ in load_episode_rows(path)}
        jobs = plan_jobs(args.family, noise_ids, jitter_seeds, done)
    print(f"[search] {path.name}: {len(jobs)} episodes to run", flush=True)
    if not jobs:
        return 0
    if "robosuite_mujoco_patch" not in sys.modules:
        raise SystemExit("robosuite_mujoco_patch is not loaded: run with the repo root on PYTHONPATH (FAIL-003)")
    record = collect(str(REPO_ROOT), vars(args))
    record["git_dirty_noise_reachability"] = git_state(str(REPO_ROOT), ("noise_reachability",))["git_dirty"]
    control_mode = policy_control_mode(args.policy_path)  # absolute for X-VLA, else relative
    record["control_mode"] = control_mode
    if args.action_offset_scale is not None:
        import action_offset

        record["action_offset_std"] = (None if action_offset.ACTION_STD is None
                                       else [float(x) for x in action_offset.ACTION_STD])
    if args.record_dir:   # the recorder lives in self_filtered_bc/
        record["git_dirty_sfbc"] = git_state(str(REPO_ROOT), ("self_filtered_bc",))["git_dirty"]
    append_jsonl(str(out / "provenance.jsonl"), record)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    env_cfg = libero_env_config(args.task_id, episode_length=args.max_steps, hard_reset=True, control_mode=control_mode)
    env = make_libero_env(env_cfg)
    base = load_base_policy(args.policy_path, env_cfg, device=device, n_action_steps=args.n_action_steps,
                            rename_map=args.rename_map)
    attach_adapter(base, args)
    if args.record_dir:
        sys.path.insert(0, str(REPO_ROOT / "self_filtered_bc"))
        from rollout_data import EpisodeRecorder, save_episode
    try:
        for k, s in jobs[: args.max_episodes_per_process]:
            uninstall_fixed_noise(base.policy)
            install_family(base.policy, args, k, s, bool(jitter_seeds))
            if args.feature_dir:
                from first_features import install_first_features
                store: dict = {}
                install_first_features(base.policy, store)
            base.reset()
            t0 = time.time()
            if perturb_seeds:
                from vla_core.envs import override_init_state, perturbed_init_state

                override_init_state(env, state, perturbed_init_state(env._benchmark_init_states if hasattr(
                    env, "_benchmark_init_states") else env._init_states, args.task_id, state, args.perturb_scale, s))
            recorder = EpisodeRecorder(args.frame_stride) if args.record_dir else None
            r = run_episode(env, state, s, episode_choose(base, env.task_description, args, k, recorder),
                            args.max_steps, control_mode=control_mode)
            if recorder is not None:
                jitter = s if jitter_seeds else None
                if keep_recording(args, r):
                    save_episode(Path(args.record_dir) / "episodes" / record_name(label, k, jitter, state, s),
                                 recorder, record_meta(args, env.task_description, k, jitter, s, r))
            if args.feature_dir:
                from first_features import feature_file, write_features
                write_features(feature_file(args.feature_dir, state, k), store,
                               {"task_id": args.task_id, "init_state": state, "noise_id": k, "seed": s,
                                "success": int(r["success"]), "steps": r["steps"]})
            append_episode_row(files[k] if perturb_seeds else path,
                               {"task_id": args.task_id, "seed": s, "init_state": state,
                                "success": int(r["success"]), "steps": r["steps"]})
            print(f"[search] {label} noise {k} seed {s} init {state}: success={int(r['success'])} "
                  f"steps={r['steps']} time={time.time() - t0:.1f}s", flush=True)
    finally:
        uninstall_fixed_noise(base.policy)
        from vla_core.envs import restore_init_states

        restore_init_states(env)
        env.close()
    return EXIT_MORE_EPISODES if len(jobs) > args.max_episodes_per_process else 0


if __name__ == "__main__":
    sys.exit(main())
