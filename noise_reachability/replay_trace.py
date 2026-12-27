#!/usr/bin/env python3
"""README "Diagnostic: does X-VLA repeat an episode on the L4?": P1's episodes again, with a trace of everything on the way.

The episodes are eval_noise_selection.py's `base` (same env, policy, seeds, hard resets, one process for all states, in
order); the recorder only reads. For every episode it writes to <output_dir>
  trace_state<s>.json   success, steps, and sha256 values: the scene (each MuJoCo model array) after the reset, the
                        simulator state before the first action and after every step, every action, and for every inference
                        the camera images, the model's inputs, the random state and the chunk
  trace_state<s>.npz    the simulator states, actions and chunks themselves
and to <images_dir> images_state<s>.npz, the camera images of every inference. done.json is written last: a folder without
it is an unfinished job. A job is never resumed (the position in the process matters), so a non-empty folder is refused.

--probe N: at every inference, the same inputs and random state go through the model N more times and both cameras are
rendered N times from the same simulator state; probe_state<s>.json counts the differences. The random state is put
back, but this is not P1's episode any more, so a probe's trace is not compared with the others.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_noise_selection import REPO_ROOT, require_mujoco_patch  # noqa: E402

MAX_EPISODES = 10                                # per process, as in P1 (FAIL-004)
CAMERAS = ("agentview", "robot0_eye_in_hand")


def digest(x) -> str:
    """sha256 of an array's dtype, shape and bytes, so equal means bit for bit equal."""
    x = np.ascontiguousarray(x)
    return hashlib.sha256(f"{x.dtype.str}{x.shape}".encode() + x.tobytes()).hexdigest()


def to_numpy(t) -> np.ndarray:
    import torch

    t = t.detach()
    return (t.float() if t.dtype == torch.bfloat16 else t).cpu().numpy()


def get_rng() -> list:
    import torch

    return [torch.get_rng_state()] + (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def set_rng(state: list) -> None:
    import torch

    torch.set_rng_state(state[0])
    if len(state) > 1:
        torch.cuda.set_rng_state_all(state[1:])


def scene_arrays(env) -> dict:
    """Every numeric array of the MuJoCo model the episode runs in (body, geom, camera, light, texture, ...)."""
    model = env._env.sim.model
    model = getattr(model, "_model", model)
    out = {}
    for name in dir(model):
        if name.startswith("_"):
            continue
        value = getattr(model, name)
        if isinstance(value, np.ndarray) and value.dtype.kind in "biuf":
            out[name] = value
    return out


def sim_state(env) -> np.ndarray:
    return np.asarray(env._env.sim.get_state().flatten(), dtype=np.float64).copy()


def render(env) -> list:
    return [np.asarray(env._env.sim.render(camera_name=c, width=256, height=256)).copy() for c in CAMERAS]


class Recorder:
    """Reads one episode at a time. ``install`` wraps the model's sampler, ``choose`` the policy's action."""

    def __init__(self, env, probe: int = 0):
        self.env, self.probe = env, probe
        self.obs = None

    def install(self, model) -> None:
        original = model.sample_actions

        def sample_actions(*args, **kwargs):
            before = get_rng()
            chunk = original(*args, **kwargs)
            self._inference(before, args, kwargs, chunk)
            if self.probe:
                after = get_rng()
                self._probe(before, lambda: original(*args, **kwargs), chunk)
                set_rng(after)
            return chunk

        model.sample_actions = sample_actions

    def start(self) -> None:
        self.scene, self.sim, self.actions, self.chunks, self.inferences = {}, [], [], [], []
        self.images, self.probes = {}, []

    def on_reset(self, obs) -> None:
        self.scene = {k: digest(v) for k, v in scene_arrays(self.env).items()}
        self.sim.append(sim_state(self.env))

    def choose(self, act):
        def choose_action(obs):
            self.obs = obs
            return act(obs)
        return choose_action

    def on_step(self, obs, action, reward, next_obs, terminated, info) -> None:
        self.actions.append(np.array(action))
        self.sim.append(sim_state(self.env))

    def _inference(self, before, args, kwargs, chunk) -> None:
        import torch

        images = {k: np.array(v) for k, v in self.obs["pixels"].items()}
        for k, v in images.items():
            self.images.setdefault(k, []).append(v)
        inputs = {**{str(i): v for i, v in enumerate(args)}, **kwargs}
        self.chunks.append(to_numpy(chunk))
        self.inferences.append({
            "step": len(self.actions), "images": {k: digest(v) for k, v in images.items()},
            "inputs": {k: digest(to_numpy(v)) for k, v in inputs.items() if torch.is_tensor(v)},
            "rng": [digest(q.cpu().numpy()) for q in before], "chunk": digest(self.chunks[-1])})

    def _probe(self, before, again, chunk) -> None:
        first, diffs = to_numpy(chunk), []
        for _ in range(self.probe):
            set_rng(before)
            diffs.append(float(np.abs(to_numpy(again()).astype(np.float64) - first).max()))
        frames = [render(self.env) for _ in range(self.probe + 1)]
        pixels = [max(int(np.abs(a.astype(int) - b.astype(int)).max()) for a, b in zip(frames[0], f, strict=True)) for f in frames[1:]]
        self.probes.append({"step": len(self.actions), "chunk_max_diff": diffs, "image_max_diff": pixels})

    def write(self, out: Path, images_dir: Path, head: dict) -> None:
        s = head["init_state"]
        trace = {**head, "scene": self.scene, "sim": [digest(q) for q in self.sim],
                 "action": [digest(q) for q in self.actions], "inference": self.inferences}
        np.savez_compressed(out / f"trace_state{s}.npz", sim=np.array(self.sim), action=np.array(self.actions),
                            chunk=np.array(self.chunks))
        images_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(images_dir / f"images_state{s}.npz", **{k: np.array(v) for k, v in self.images.items()})
        if self.probe:
            (out / f"probe_state{s}.json").write_text(json.dumps(self.probes) + "\n")
        (out / f"trace_state{s}.json").write_text(json.dumps(trace) + "\n")


def numeric_settings() -> dict:
    """What decides which GPU kernels run, and the machine."""
    import torch

    cpu = [q.split(":", 1)[1].strip() for q in open("/proc/cpuinfo") if q.startswith("model name")]
    smi = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True)
    return {"driver": smi.stdout.split(), "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "cudnn_benchmark": torch.backends.cudnn.benchmark, "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "allow_tf32": torch.backends.cuda.matmul.allow_tf32, "cpu": cpu[0] if cpu else None, "cpu_threads": len(cpu)}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task_id", type=int, required=True)
    p.add_argument("--init_states", required=True, help="in this order in one process, e.g. 0-5")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--images_dir", required=True, help="large; may be a local disk")
    p.add_argument("--policy_path", required=True)
    p.add_argument("--n_action_steps", type=int, default=10)
    p.add_argument("--rename_map", type=json.loads, default={})
    p.add_argument("--max_steps", type=int, default=520)
    p.add_argument("--probe", type=int, default=0)
    return p.parse_args(argv)


def prepare(args) -> tuple[list, Path]:
    """The states and the empty output folder; refuses a folder with anything in it and too many episodes."""
    from vla_core.envs import parse_index_ranges

    states, out = parse_index_ranges(args.init_states), Path(args.output_dir)
    if not 1 <= len(states) <= MAX_EPISODES:
        raise SystemExit(f"1 to {MAX_EPISODES} episodes per process, got {len(states)}")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: a job starts from its first episode, in a new folder")
    out.mkdir(parents=True, exist_ok=True)
    return states, out


def main(argv=None) -> int:
    args = parse_args(argv)
    states, out = prepare(args)
    require_mujoco_patch()
    import torch

    from vla_core.envs import libero_env_config, make_libero_env
    from vla_core.evaluation import run_episode
    from vla_core.policy import load_base_policy, policy_control_mode
    from vla_core.provenance import append_jsonl, collect

    control_mode = policy_control_mode(args.policy_path)
    record = {**collect(str(REPO_ROOT), vars(args)), "control_mode": control_mode, "numeric": numeric_settings()}
    append_jsonl(str(out / "provenance.jsonl"), record)
    env_cfg = libero_env_config(args.task_id, episode_length=args.max_steps, hard_reset=True, control_mode=control_mode)
    env = make_libero_env(env_cfg)
    base = load_base_policy(args.policy_path, env_cfg, device="cuda" if torch.cuda.is_available() else "cpu",
                            n_action_steps=args.n_action_steps, rename_map=args.rename_map)
    recorder = Recorder(env, args.probe)
    recorder.install(base.policy.model)
    try:
        for position, s in enumerate(states, 1):
            base.reset()
            recorder.start()
            t0 = time.time()
            r = run_episode(env, s, args.seed, recorder.choose(lambda obs: base.act(obs, env.task_description)[0]),
                            args.max_steps, on_step=recorder.on_step, on_reset=recorder.on_reset, control_mode=control_mode)
            recorder.write(out, Path(args.images_dir), {
                "task_id": args.task_id, "seed": args.seed, "init_state": s, "position": position,
                "success": int(r["success"]), "steps": r["steps"]})
            print(f"[trace] task {args.task_id} seed {args.seed} init {s} position {position}: success={int(r['success'])} "
                  f"steps={r['steps']} control={control_mode} time={time.time() - t0:.0f}s", flush=True)
    finally:
        env.close()
    (out / "done.json").write_text(json.dumps({"init_states": states}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
