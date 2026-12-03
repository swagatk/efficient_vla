#!/usr/bin/env python3
"""Step 20's offset process on the real SmolVLA and LIBERO (README "## Step 20"; the switched-off check).

Three short episodes from the same state and seed (three resets, FAIL-004), with ordinary sampled noise:

1. step 19's constant offset (``action_offset.with_offset``), the reference;
2. the offset process at rho = 1 through the inference hook: every executed action equals episode 1's bit for bit,
   and the process advanced once per inference;
3. the process at rho = 0: the offset (executed minus the policy's action) is o_0 = step 19's offset for the first
   inference's actions, constant within each inference's actions and different at the next, and it advanced once per
   inference.

Exit code 1 if a check fails. Run from the repo root with the repo root on PYTHONPATH (FAIL-003).
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argv=None) -> int:
    import numpy as np
    import torch

    from action_offset import OffsetProcess, install_offset_process, make_offset, with_offset, with_offset_process
    from deep_noise_search import uninstall_fixed_noise
    from vla_core.envs import libero_env_config, make_libero_env
    from vla_core.evaluation import run_episode, seed_everything
    from vla_core.policy import DEFAULT_RENAME_MAP, load_base_policy

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task_id", type=int, default=0)
    p.add_argument("--init_state", type=int, default=8)
    p.add_argument("--noise_id", type=int, default=34000)
    p.add_argument("--seed", type=int, default=35000)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--policy_path", default="lerobot/smolvla_libero")
    p.add_argument("--n_action_steps", type=int, default=10)
    p.add_argument("--rename_map", type=json.loads, default=DEFAULT_RENAME_MAP)
    p.add_argument("--out", default=None, help="also write the checks as JSON")
    args = p.parse_args(argv)
    if "robosuite_mujoco_patch" not in sys.modules:
        raise SystemExit("robosuite_mujoco_patch is not loaded: run with the repo root on PYTHONPATH (FAIL-003)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    env_cfg = libero_env_config(args.task_id, episode_length=args.steps, hard_reset=True)
    env = make_libero_env(env_cfg)
    base = load_base_policy(args.policy_path, env_cfg, device=device, n_action_steps=args.n_action_steps,
                            rename_map=args.rename_map)
    results, failures = {}, []

    def check(name, ok, detail=""):
        print(f"[check] {'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)
        results[name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            failures.append(name)

    def episode(wrap):
        """Executed and policy actions of one short episode; ``wrap(choose) -> chosen``."""
        policy_actions, executed = [], []

        def choose(obs):
            a = base.act(obs, env.task_description)[0]
            policy_actions.append(np.array(a, copy=True))
            return a
        uninstall_fixed_noise(base.policy)            # before wrap(): wrap may install the inference hook
        chosen = wrap(choose)

        def record(obs):
            a = chosen(obs)
            executed.append(np.array(a, copy=True))
            return a
        seed_everything(args.seed)
        base.reset()
        r = run_episode(env, args.init_state, args.seed, record, args.steps)
        return np.array(executed), np.array(policy_actions), r

    try:
        k = args.noise_id
        o0 = make_offset(k, 1.0)
        const, const_pol, r1 = episode(lambda ch: with_offset(ch, o0))
        n_inf = math.ceil(len(const) / args.n_action_steps)
        check("constant offset: every executed action is the policy's plus o_0",
              np.allclose(const - const_pol, o0, atol=1e-6), f"{len(const)} steps")

        p1 = OffsetProcess(k, 1.0, 1.0)

        def wrap1(ch):
            install_offset_process(base.policy, p1)
            return with_offset_process(ch, p1)
        one, _, r2 = episode(wrap1)
        uninstall_fixed_noise(base.policy)
        check("rho 1 through the inference hook = step 19's constant offset, bit for bit",
              one.shape == const.shape and np.array_equal(one, const),
              f"max |diff| {float(np.abs(one - const).max()) if one.shape == const.shape else 'shape'}")
        check("rho 1: one advance per inference", p1.inferences == n_inf, f"{p1.inferences} advances, {n_inf} inferences")
        check("rho 1: same episode outcome", (r1["success"], r1["steps"]) == (r2["success"], r2["steps"]))

        p0 = OffsetProcess(k, 1.0, 0.0)

        def wrap0(ch):
            install_offset_process(base.policy, p0)
            return with_offset_process(ch, p0)
        zero, zero_pol, _ = episode(wrap0)
        uninstall_fixed_noise(base.policy)
        off = zero - zero_pol
        n = args.n_action_steps
        blocks = [off[i:i + n] for i in range(0, len(off), n)]
        check("rho 0: one advance per inference", p0.inferences == len(blocks) == n_inf,
              f"{p0.inferences} advances, {len(blocks)} inferences")
        check("rho 0: the first inference's offset is o_0", np.allclose(blocks[0], o0, atol=1e-6))
        check("rho 0: constant within each inference's actions",
              all(np.allclose(b, b[0], atol=1e-6) for b in blocks))
        steps = [float(np.abs(blocks[j][0] - blocks[j - 1][0]).max()) for j in range(1, len(blocks))]
        check("rho 0: a new offset at every later inference", all(s > 1e-4 for s in steps),
              "max |change| per inference " + ", ".join(f"{s:.3g}" for s in steps))
    finally:
        uninstall_fixed_noise(base.policy)
        env.close()
    print("[check] all passed" if not failures else f"[check] FAILED: {failures}", flush=True)
    if args.out:
        from vla_core.provenance import collect

        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        prov = collect(str(Path(__file__).resolve().parent.parent), vars(args))
        out.write_text(json.dumps({"provenance": prov, "checks": results, "passed": not failures}, indent=1) + "\n")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
