"""Stage 2 S4 follow-up: rerun S4's evaluation episodes on 6/8 and log where each one fails.

The episodes are S4's own (self_filtered_bc.py --stage eval: same adapter, seed, state, hard reset, sampled noise, no
offset); the only addition is a read-only log of every step's arm state, action and object positions, taken after the
step. Writes per_episode_lora.csv (S4's format), episodes/seed<s>.npz and provenance.jsonl; finished episodes are
skipped, exit code 3 means "call again". The analysis (analyze_s4_state68.py) checks that the episodes are S4's.

    python noise_reachability/record_s4_state68.py --lora_dir <runs/O0/adapter> --policy_path <checkpoint> \\
        --seeds 16-23 --output_dir <out>/O0/part0
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "self_filtered_bc"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

TASK, STATE, N_ACTION_STEPS, MAX_STEPS = 6, 8, 10, 520


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lora_dir", required=True)
    p.add_argument("--policy_path", required=True)
    p.add_argument("--seeds", required=True, help="episode seeds, e.g. 16-23")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--max_episodes_per_process", type=int, default=10)
    return p.parse_args(argv)


class StepLog:
    """Arm state and action from the policy's side, object positions from the simulator, one row per step."""

    def __init__(self, env, base, task):
        self.env, self.base, self.task = env, base, task
        self.states, self.actions, self.objects, self.names = [], [], [], None

    def choose(self, obs):
        action, env_obs = self.base.act(obs, self.task)
        self.states.append(np.asarray(env_obs["observation.state"].detach().cpu(), np.float32).reshape(-1))
        self.actions.append(np.asarray(action, np.float32).reshape(-1).copy())
        return action

    def on_step(self, *_):
        from vla_core.envs import task_sim

        sim = task_sim(self.env)
        if self.names is None:
            self.names = sorted(sim.obj_body_id)
        self.objects.append([np.array(sim.sim.data.body_xpos[sim.obj_body_id[n]]) for n in self.names])

    def save(self, path, meta):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(tmp, state=np.stack(self.states), actions=np.stack(self.actions),
                            objects=np.asarray(self.objects, np.float32), names=np.array(self.names),
                            meta=np.array(json.dumps(meta)))
        os.replace(tmp, path)


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.max_episodes_per_process < 1:
        raise SystemExit("--max_episodes_per_process must be at least 1")
    import self_filtered_bc as sf
    from vla_core.envs import parse_index_ranges
    from vla_core.evaluation import append_episode_row, load_episode_rows, run_episode
    from vla_core.provenance import append_jsonl, collect, git_state

    sf.require_mujoco_patch()
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "per_episode_lora.csv"
    done = load_episode_rows(path)
    jobs = [s for s in parse_index_ranges(a.seeds) if (s, STATE) not in done]
    print(f"[record68] {len(jobs)} episodes to run", flush=True)
    if not jobs:
        return 0
    args = sf.parse_args(["--stage", "eval", "--task_id", str(TASK), "--policy_path", a.policy_path,
                          "--n_action_steps", str(N_ACTION_STEPS), "--max_steps", str(MAX_STEPS),
                          "--eval_policies", "lora", "--lora_dir", a.lora_dir])
    record = collect(str(REPO_ROOT), vars(a))
    for d in ("noise_reachability", "self_filtered_bc", "vla_core"):
        record[f"git_dirty_{d}"] = git_state(str(REPO_ROOT), (d,))["git_dirty"]
    append_jsonl(str(out / "provenance.jsonl"), record)
    env, base, _ = sf.make_env_and_base(args, hard_reset=True)
    try:
        sf.attach_lora(base, a.lora_dir, args)
        for s in jobs[:a.max_episodes_per_process]:
            base.reset()
            log = StepLog(env, base, env.task_description)
            r = run_episode(env, STATE, s, log.choose, MAX_STEPS, on_step=log.on_step)
            row = {"task_id": TASK, "seed": s, "init_state": STATE, "success": int(r["success"]), "steps": r["steps"]}
            log.save(out / "episodes" / f"seed{s}.npz", row)
            append_episode_row(path, row)
            print(f"[record68] seed {s}: success={row['success']} steps={row['steps']}", flush=True)
    finally:
        env.close()
    return sf.EXIT_MORE_EPISODES if len(jobs) > a.max_episodes_per_process else 0


if __name__ == "__main__":
    sys.exit(main())
