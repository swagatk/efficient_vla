#!/usr/bin/env python3
"""Switched-off check of residual SAC on the real SmolVLA and LIBERO (README "Status", 2026-12-04).

Three short episodes from the same init state and episode seed (three resets, FAIL-004), through
``train_online_sac.make_actor`` exactly as training and evaluation call it:

1. the base policy alone (``head=None``), the reference;
2. a freshly initialised head with the chunk-position input, deterministic (as evaluated): every executed action
   equals episode 1's bit for bit, and the recorded chunk positions are 0 exactly at the steps where SmolVLA ran
   an inference (counted on ``_get_action_chunk``) and count up to n_action_steps - 1 in between;
3. the same head stochastic (the noisy warm-up of ``--warmup_exploration 1``): the base actions underneath are
   episode 1's until the trajectories part, every residual stays within the per-dimension cap, and the residual
   is not zero.

With ``--mode offset`` (run 3's seed collection, README "Run 3") the three episodes are instead:

1. the base policy alone, the reference;
2. ``make_actor`` with a zero ``fixed_delta`` (offset scale 0) and no head: every executed action equals episode 1's
   (after the action-bound clip) bit for bit, the same outcome;
3. offset ``--offset_id`` as the collection runs it (``offset_delta``): the recorded delta is the same at every step,
   gripper 0, and every executed action is the base action underneath plus ``cap * delta`` (up to the action-bound
   clip); the base actions underneath equal episode 1's for the first chunk.

Exit code 1 if a check fails. Run from the repo root with the repo root on PYTHONPATH (FAIL-003).
"""
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argv=None) -> int:
    import numpy as np
    import torch

    import train_online_sac as t
    from sac_residual import HeadConfig, SACResidualHead
    from vla_core.evaluation import run_episode
    from vla_core.policy import DEFAULT_RENAME_MAP
    from vla_core.provenance import collect

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task_id", type=int, default=6)
    p.add_argument("--init_state", type=int, default=0)
    p.add_argument("--seed", type=int, default=0, help="episode seed passed to run_episode")
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--policy_path", default="lerobot/smolvla_libero")
    p.add_argument("--n_action_steps", type=int, default=10)
    p.add_argument("--rename_map", type=json.loads, default=DEFAULT_RENAME_MAP)
    p.add_argument("--residual_scale_std", type=float, default=0.15)
    p.add_argument("--residual_image_size", type=int, default=128)
    p.add_argument("--pretrained_vision", type=int, default=1, help="ImageNet ResNet-18 as in training")
    p.add_argument("--out", default=None, help="also write the checks and provenance as JSON")
    p.add_argument("--mode", choices=["residual", "offset"], default="residual")
    p.add_argument("--offset_id", type=int, default=0, help="--mode offset: the offset of episode 3")
    args = p.parse_args(argv)
    t.require_mujoco_patch()

    targs = t.parse_args(["--task_id", str(args.task_id), "--policy_path", args.policy_path, "--n_action_steps",
                          str(args.n_action_steps), "--rename_map", json.dumps(args.rename_map),
                          "--max_steps", str(args.steps)])
    env, base, device = t.setup(targs, hard_reset=True)
    task = env.task_description
    chunk_len = t.head_chunk_len(base)
    scale = t.max_residual_per_dim(argparse.Namespace(residual_scale=None, residual_scale_std=args.residual_scale_std),
                                   t.base_action_std(base))
    torch.manual_seed(0)
    head = SACResidualHead(HeadConfig(image_size=args.residual_image_size, chunk_len=chunk_len,
                                      pretrained_vision=bool(args.pretrained_vision)),
                           *(t.state_stats(base) or (None, None))).to(device).eval()
    results, failures = {}, []

    def check(name, ok, detail=""):
        print(f"[check] {'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)
        results[name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            failures.append(name)

    inference_steps, step = [], [0]
    original = base.policy._get_action_chunk

    def counting(*a, **k):
        inference_steps.append(step[0])
        return original(*a, **k)

    base.policy._get_action_chunk = counting

    def episode(h, deterministic, fixed_delta=None):
        executed, recs = [], []
        inference_steps.clear()
        step[0] = 0
        choose = t.make_actor(base, task, h, device, scale, args.residual_image_size, deterministic,
                              record=lambda *r: recs.append(r), fixed_delta=fixed_delta, chunk_len=chunk_len)

        def run(obs):
            a = choose(obs)
            executed.append(np.array(a, copy=True))
            step[0] += 1
            return a
        base.reset()
        r = run_episode(env, args.init_state, args.seed, run, args.steps)
        return np.array(executed), recs, list(inference_steps), r

    try:
        if args.mode == "offset":
            return_code = offset_checks(args, t, episode, check, scale, chunk_len, failures, results)
            return return_code
        ref, _, ref_inf, r1 = episode(None, True)
        print(f"[episode] base: {len(ref)} steps, success {r1['success']}, inferences at {ref_inf}", flush=True)
        det, recs, det_inf, r2 = episode(head, True)
        # apply_residual clips to the env's action bounds, which robosuite applies to every command itself; the base
        # alone (head=None) returns the policy's action unclipped. So the executed command is compared with the
        # base's after that clip, and base actions outside the bounds are counted.
        from vla_core.envs import ACTION_HIGH, ACTION_LOW
        same_shape = det.shape == ref.shape
        diff = float(np.abs(det - np.clip(ref, ACTION_LOW, ACTION_HIGH)).max()) if same_shape else float("inf")
        outside = int(((ref < ACTION_LOW) | (ref > ACTION_HIGH)).sum())
        raw = float(np.abs(det - ref).max()) if same_shape else float("inf")
        check("deterministic fresh head = base policy (clipped to the action bounds), bit for bit",
              same_shape and diff == 0.0, f"{len(det)} steps, max |diff| {diff}")
        check("any difference from the unclipped base is the clip",
              same_shape and (raw == 0.0) == (outside == 0),
              f"{outside} base action entries outside [{ACTION_LOW}, {ACTION_HIGH}], max overshoot "
              f"{float(np.maximum(ref - ACTION_HIGH, ACTION_LOW - ref).max()):.4f}, max |diff| unclipped {raw:.4f}")
        check("same outcome", r1 == r2, f"{r1} vs {r2}")
        pos = [r[4] for r in recs]
        check("chunk position 0 exactly at inference steps", [i for i, q in enumerate(pos) if q == 0] == det_inf,
              f"inferences at {det_inf}")
        check("chunk positions count 0..n-1 between inferences",
              all(q == (i - max(s for s in det_inf if s <= i)) for i, q in enumerate(pos)) and max(pos) == chunk_len - 1,
              f"chunk_len {chunk_len}, positions {pos[:12]}...")
        check("deterministic deltas are zero", all(not np.any(r[3]) for r in recs))

        noisy, nrecs, _, _ = episode(head, False)
        base_under = np.array([r[2] for r in nrecs])
        same = next((i for i in range(min(len(base_under), len(ref))) if not np.array_equal(base_under[i], ref[i])),
                    min(len(base_under), len(ref)))
        check("noisy warm-up: base actions underneath = episode 1's for the first chunk", same >= min(chunk_len, len(ref)),
              f"identical for the first {same} steps")
        deltas = np.abs(np.array([r[3] for r in nrecs]))
        exec_minus_base = np.abs(noisy - base_under)
        check("noisy warm-up: residual within the cap and non-zero",
              bool((exec_minus_base <= scale + 1e-6).all()) and float(deltas.mean()) > 0.01,
              f"mean |delta| {deltas.mean():.3f}, max |executed - base| / cap {float((exec_minus_base / scale).max()):.3f}")
    finally:
        env.close()

    print(f"[check] {'ALL OK' if not failures else 'FAILED: ' + ', '.join(failures)}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"provenance": collect(str(REPO_ROOT), vars(args)), "checks": results},
                                             indent=1) + "\n")
    return 1 if failures else 0


def offset_checks(args, t, episode, check, scale, chunk_len, failures, results) -> int:
    import numpy as np

    from vla_core.envs import ACTION_HIGH, ACTION_LOW
    from vla_core.provenance import collect

    ref, _, _, r1 = episode(None, True)
    print(f"[episode] base: {len(ref)} steps, success {r1['success']}", flush=True)
    zero, zrecs, _, r2 = episode(None, False, fixed_delta=np.zeros(7, np.float32))
    same_shape = zero.shape == ref.shape
    diff = float(np.abs(zero - np.clip(ref, ACTION_LOW, ACTION_HIGH)).max()) if same_shape else float("inf")
    check("zero fixed delta = base policy (clipped to the action bounds), bit for bit", same_shape and diff == 0.0,
          f"{len(zero)} steps, max |diff| {diff}")
    check("zero fixed delta: same outcome", r1 == r2, f"{r1} vs {r2}")
    check("zero fixed delta: recorded deltas zero, positions 0..n-1",
          all(not np.any(r[3]) for r in zrecs) and [r[4] for r in zrecs][:chunk_len] == list(range(chunk_len)))
    delta = t.offset_delta(args.offset_id, scale)
    off, orecs, _, r3 = episode(None, False, fixed_delta=delta)
    rec_d = np.array([r[3] for r in orecs])
    under = np.array([r[2] for r in orecs])
    check("offset: the same delta recorded at every step, gripper 0",
          bool((rec_d == delta).all()) and delta[6] == 0.0 and bool(np.any(delta)),
          f"delta {np.round(delta, 3).tolist()}")
    expected = np.clip(under + scale * delta, ACTION_LOW, ACTION_HIGH)
    gap = float(np.abs(off - expected).max())
    check("offset: executed = base underneath + cap * delta (action-bound clip)", gap < 1e-6, f"max |diff| {gap:.2e}")
    n = min(chunk_len, len(ref), len(under))
    check("offset: base actions underneath = episode 1's for the first chunk", np.array_equal(under[:n], ref[:n]))
    print(f"[episode] offset {args.offset_id}: {len(off)} steps, success {r3['success']}", flush=True)
    print(f"[check] {'ALL OK' if not failures else 'FAILED: ' + ', '.join(failures)}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"provenance": collect(str(REPO_ROOT), vars(args)), "checks": results},
                                             indent=1) + "\n")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
