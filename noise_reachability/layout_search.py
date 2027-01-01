"""SmolVLA episodes from generated starting layouts, recorded for training (README, "Broad distillation pilot").

One process runs one stage of one task on the given layouts (``make_layouts.py``): ``first`` and ``ordinary`` one `sampled`
episode per layout, ``retry`` up to 7 more, ``constant`` up to 24 constant noises (`repeat`), each layout until its first
success, ``ordinary`` until ``--target`` layouts are solved. ``trained`` runs one episode per layout, with ``--lora_dir``
for an adapter. Which episode comes next is ``analyze_broad_pilot.walk`` over the rows written so far, so an interrupted
stage continues where it stopped and the analysis can follow the same rule. Only successes are recorded. Exit code 3: more
episodes remain for a fresh process.

    python noise_reachability/layout_search.py --stage first --task_id 0 --layouts 0-29 --layout_file <npz> --output_dir <dir>
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(Path(__file__).resolve().parent)]
import analyze_broad_pilot as design  # noqa: E402

EXIT_MORE_EPISODES = 3


def parse_args(argv=None):
    from vla_core.envs import parse_index_ranges
    from vla_core.policy import DEFAULT_RENAME_MAP

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=design.STAGES + ("trained",), required=True)
    p.add_argument("--task_id", type=int, required=True)
    p.add_argument("--layouts", required=True, help="e.g. 0-29 or 3,7,12")
    p.add_argument("--layout_file", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--target", type=int, default=None, help="ordinary: stop at this many solved layouts")
    p.add_argument("--record", type=int, default=1, help="save successful episodes to <output_dir>/record/episodes")
    p.add_argument("--frame_stride", type=int, default=design.FRAME_STRIDE)
    p.add_argument("--lora_dir", default=None)
    p.add_argument("--policy_path", default="lerobot/smolvla_libero")
    p.add_argument("--n_action_steps", type=int, default=design.N_ACTION_STEPS)
    p.add_argument("--rename_map", type=json.loads, default=DEFAULT_RENAME_MAP)
    p.add_argument("--max_steps", type=int, default=design.MAX_STEPS)
    p.add_argument("--max_episodes_per_process", type=int, default=10)
    a = p.parse_args(argv)
    if (a.stage == "ordinary") != (a.target is not None):
        p.error("--target goes with --stage ordinary, and only with it")
    if a.lora_dir and a.stage != "trained":
        p.error("the collection runs the base policy: no --lora_dir")
    if a.stage == "trained" and a.record:
        p.error("--stage trained is an evaluation: --record 0")
    a.layout_ids = sorted(parse_index_ranges(a.layouts))
    return a


def load_layouts(path, task_id: int):
    """The states of a make_layouts.py file, refusing another task's."""
    import numpy as np

    with np.load(path) as z:
        states, meta = z["states"], json.loads(str(z["meta"]))
    if meta["task_id"] != task_id:
        raise SystemExit(f"{path} holds layouts of task {meta['task_id']}, not {task_id}")
    return states


def episode_meta(args, task: str, layout: int, noise: int | None, seed: int, result: dict) -> dict:
    """What self_filtered_bc needs to train on an episode and to check it, and where it came from."""
    return {"task_id": args.task_id, "task": task, "seed": seed, "init_state": layout, "success": bool(result["success"]),
            "steps": result["steps"], "policy_path": args.policy_path, "n_action_steps": args.n_action_steps,
            "rename_map": args.rename_map, "source": "layout_search", "stage": args.stage,
            "noise_family": "sampled" if noise is None else "repeat", "noise_id": noise}


def run(args, env, base, rows: dict, path: Path) -> bool:
    """Up to ``--max_episodes_per_process`` episodes of the stage, appended to ``path``; True if the stage is done."""
    from deep_noise_search import attach_adapter, install_fixed_noise, make_noise, uninstall_fixed_noise
    from vla_core.evaluation import append_episode_row, run_episode

    if args.record:
        sys.path.insert(0, str(REPO_ROOT / "self_filtered_bc"))
        from rollout_data import EpisodeRecorder, save_episode
    attach_adapter(base, args)
    cfg = base.policy.config
    for n in range(args.max_episodes_per_process + 1):
        job = design.walk(args.stage, args.task_id, args.layout_ids, rows, args.target)["next"]
        if job is None or n == args.max_episodes_per_process:
            return job is None
        layout, noise, seed = job
        t0 = time.time()
        uninstall_fixed_noise(base.policy)
        if noise is not None:
            install_fixed_noise(base.policy, make_noise("repeat", noise, cfg.chunk_size, cfg.max_action_dim))
        base.reset()
        recorder = EpisodeRecorder(args.frame_stride) if args.record else None

        def act(obs):
            action, env_obs = base.act(obs, env.task_description)
            if recorder is not None:
                recorder.add(env_obs, action)
            return action
        try:
            r = run_episode(env, layout, seed, act, args.max_steps)
        finally:
            uninstall_fixed_noise(base.policy)
        if recorder is not None and r["success"]:            # before the row: a row without its recording would be lost
            save_episode(Path(args.output_dir) / "record" / "episodes" / design.record_name(layout, noise, seed), recorder,
                         episode_meta(args, env.task_description, layout, noise, seed, r))
        append_episode_row(path, {"task_id": args.task_id, "seed": seed, "init_state": layout,
                                  "success": int(r["success"]), "steps": r["steps"]})
        rows[seed, layout] = int(r["success"])
        print(f"[layouts] {args.stage} task {args.task_id} layout {layout} noise {noise} seed {seed}: "
              f"success={int(r['success'])} steps={r['steps']} time={time.time() - t0:.1f}s", flush=True)
    raise AssertionError("unreachable")


def main(argv=None) -> int:
    args = parse_args(argv)
    out = Path(args.output_dir)
    path = out / "per_episode.csv"
    rows = design.read_episodes(path, args.task_id)
    if design.walk(args.stage, args.task_id, args.layout_ids, rows, args.target)["next"] is None:
        print(f"[layouts] {path}: done, {len(rows)} episodes", flush=True)
        return 0
    if "robosuite_mujoco_patch" not in sys.modules:
        raise SystemExit("robosuite_mujoco_patch is not loaded: run with the repo root on PYTHONPATH (FAIL-003)")
    import torch

    from vla_core.envs import libero_env_config, make_libero_env, restore_init_states, use_init_states
    from vla_core.policy import load_base_policy
    from vla_core.provenance import append_jsonl, collect, git_state

    states = load_layouts(args.layout_file, args.task_id)
    if args.layout_ids[-1] >= len(states):
        raise SystemExit(f"layout {args.layout_ids[-1]} asked for, the file has {len(states)}")
    out.mkdir(parents=True, exist_ok=True)
    record = collect(str(REPO_ROOT), {k: v for k, v in vars(args).items() if k != "layout_ids"})
    record["git_dirty_noise_reachability"] = git_state(str(REPO_ROOT), ("noise_reachability",))["git_dirty"]
    record["git_dirty_sfbc"] = git_state(str(REPO_ROOT), ("self_filtered_bc",))["git_dirty"]
    record["layout_sha256"] = hashlib.sha256(Path(args.layout_file).read_bytes()).hexdigest()
    append_jsonl(str(out / "provenance.jsonl"), record)
    env_cfg = libero_env_config(args.task_id, episode_length=args.max_steps, hard_reset=True)
    env = make_libero_env(env_cfg)
    try:
        use_init_states(env, states)
        base = load_base_policy(args.policy_path, env_cfg, device="cuda" if torch.cuda.is_available() else "cpu",
                                n_action_steps=args.n_action_steps, rename_map=args.rename_map)
        done = run(args, env, base, rows, path)
    finally:
        restore_init_states(env)
        env.close()
    return 0 if done else EXIT_MORE_EPISODES


if __name__ == "__main__":
    sys.exit(main())
