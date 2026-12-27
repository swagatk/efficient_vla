"""noise_reachability/replay_trace.py: the recorder only reads (same actions and random numbers as without it), sees every
stage, and a probe puts the random state back. A toy simulator and sampler, no GPU."""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "noise_reachability"))
import replay_trace as rt  # noqa: E402

from vla_core.evaluation import run_episode  # noqa: E402


class Sim:
    def __init__(self, q):
        self.q = q
        self.model = types.SimpleNamespace(body_pos=np.arange(6.0).reshape(2, 3), nbody=2)

    def get_state(self):
        return types.SimpleNamespace(flatten=lambda: self.q)

    def render(self, camera_name, width, height):
        return np.full((2, 2, 3), len(camera_name), dtype=np.uint8)


class Env:
    """The state is the running sum of the actions; success once it passes 6."""
    def reset(self, seed=None):
        self._env = types.SimpleNamespace(sim=Sim(np.full(3, self.init_state_id, dtype=np.float64)))
        return self.obs(), {}

    def obs(self):
        return {"pixels": {"image": np.full((4, 4, 3), int(self._env.sim.q[0] * 7) % 255, dtype=np.uint8)}}

    def step(self, action):
        self._env.sim.q += action                       # in place: the recorder must copy
        done = bool(self._env.sim.q[0] > 6)
        return self.obs(), 0.0, done, False, {"is_success": done}


class Policy:
    """A chunk of 10 actions from the image and torch's random numbers, as a sampler policy."""
    def __init__(self, noisy_model=False):
        self.model = types.SimpleNamespace(sample_actions=self.sample)
        self.queue, self.noisy, self.calls = [], noisy_model, 0

    def sample(self, image, mask=None):
        self.calls += 1
        return image.mean() * 0.001 + 0.2 * torch.rand(1, 10, 3) + (self.calls * 1e-3 if self.noisy else 0)

    def act(self, obs):
        if not self.queue:
            self.queue = list(self.model.sample_actions(torch.tensor(obs["pixels"]["image"]).float(), mask=None)[0])
        return self.queue.pop(0).numpy()


def episode(recorder_on, probe=0, noisy=False, max_steps=520):
    env, policy = Env(), Policy(noisy)
    if not recorder_on:
        actions = []
        r = run_episode(env, 1, 5, policy.act, max_steps, on_step=lambda o, a, *_: actions.append(a.copy()))
        return r, actions, torch.get_rng_state(), None
    rec = rt.Recorder(env, probe)
    rec.install(policy.model)
    rec.start()
    r = run_episode(env, 1, 5, rec.choose(policy.act), max_steps, on_step=rec.on_step, on_reset=rec.on_reset)
    return r, rec.actions, torch.get_rng_state(), rec


@pytest.mark.parametrize("probe", [0, 3])
def test_the_recorder_changes_nothing(probe):
    r0, a0, rng0, _ = episode(False)
    r1, a1, rng1, rec = episode(True, probe)
    assert r0 == r1 and r0["success"] and 10 < r0["steps"] < 520
    assert np.array_equal(a0, a1) and torch.equal(rng0, rng1)
    assert len(rec.sim) == r1["steps"] + 1 and [q["step"] for q in rec.inferences] == list(range(0, r1["steps"], 10))
    assert len(rec.probes) == (len(rec.inferences) if probe else 0)


def test_what_is_recorded(tmp_path):
    r, actions, _, rec = episode(True)
    assert np.array_equal(rec.sim[0], np.ones(3))                        # after the reset, not a view that moved on
    assert np.allclose(rec.sim[-1], 1 + np.sum(actions, axis=0))
    assert np.array_equal(rec.chunks[1][0, 0], actions[10])
    assert set(rec.scene) == {"body_pos"} and set(rec.inferences[0]["inputs"]) == {"0"}
    rec.write(tmp_path, tmp_path / "local" / "images", {"init_state": 1, "success": 1, "steps": r["steps"]})
    t = json.loads((tmp_path / "trace_state1.json").read_text())
    z = np.load(tmp_path / "trace_state1.npz")
    assert t["sim"] == [rt.digest(q) for q in z["sim"]] and t["action"] == [rt.digest(q) for q in z["action"]]
    assert [q["chunk"] for q in t["inference"]] == [rt.digest(q) for q in z["chunk"]]
    images = np.load(tmp_path / "local" / "images" / "images_state1.npz")["image"]
    assert [q["images"]["image"] for q in t["inference"]] == [rt.digest(q) for q in images]
    assert not (tmp_path / "probe_state1.json").exists()
    probed = episode(True, probe=2)[3]
    probed.write(tmp_path, tmp_path / "local" / "images", {"init_state": 1, "success": 1, "steps": r["steps"]})
    assert json.loads((tmp_path / "probe_state1.json").read_text()) == probed.probes


def test_two_runs_give_the_same_trace_and_the_probe_sees_a_model_that_does_not_repeat():
    a, b = episode(True)[3], episode(True)[3]
    assert a.inferences == b.inferences
    clean, noisy = episode(True, probe=2)[3], episode(True, probe=2, noisy=True)[3]
    assert all(q["chunk_max_diff"] == [0, 0] and q["image_max_diff"] == [0, 0] for q in clean.probes)
    assert noisy.probes[0]["chunk_max_diff"] == pytest.approx([1e-3, 2e-3], rel=1e-3)


def test_the_probe_sees_a_camera_that_does_not_repeat():
    rec = rt.Recorder(None, probe=2)
    rec.actions = []
    rec.probes = []
    frames = iter([0, 0, 3, 0, 0, 2])                                    # 2 cameras x 3 renders; uint8 must not wrap
    rec.env = types.SimpleNamespace(_env=types.SimpleNamespace(sim=types.SimpleNamespace(
        render=lambda **k: np.full((2, 2, 3), next(frames), dtype=np.uint8))))
    rec._probe(rt.get_rng(), lambda: torch.zeros(2), torch.zeros(2))
    assert rec.probes == [{"step": 0, "chunk_max_diff": [0.0, 0.0], "image_max_diff": [3, 2]}]


def test_the_probe_takes_the_largest_difference():
    rec = rt.Recorder(None, probe=1)
    rec.actions, rec.probes, size = [], [], []
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    other = frame.copy()
    other[1, 1, 2] = 7
    frames = iter([frame, frame, frame, other])
    rec.env = types.SimpleNamespace(_env=types.SimpleNamespace(sim=types.SimpleNamespace(
        render=lambda camera_name, width, height: size.append((camera_name, width, height)) or next(frames))))
    rec._probe(rt.get_rng(), lambda: torch.tensor([0.0, 0.25]), torch.zeros(2))
    assert rec.probes == [{"step": 0, "chunk_max_diff": [0.25], "image_max_diff": [7]}]
    assert size == [(c, 256, 256) for c in rt.CAMERAS] * 2


def test_a_recorder_does_not_probe_unless_asked():
    assert rt.Recorder(None).probe == 0 and rt.parse_args(["--task_id", "2", "--init_states", "5", "--seed", "1", "--output_dir", "o",
                                                         "--images_dir", "i", "--policy_path", "p"]).probe == 0


def test_the_gpu_random_state_is_put_back_too(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", calls.append)
    cpu = torch.get_rng_state()
    rt.set_rng([cpu])
    assert calls == []
    rt.set_rng([cpu, "gpu0"])
    rt.set_rng([cpu, "gpu0", "gpu1"])
    assert calls == [["gpu0"], ["gpu0", "gpu1"]]


def test_digest_is_bitwise_and_knows_dtype_and_shape():
    x = np.zeros(4, dtype=np.float32)
    assert rt.digest(x) == rt.digest(x.copy()) == rt.digest(np.zeros(8, dtype=np.float32)[::2])
    assert len({rt.digest(v) for v in (x, x.reshape(2, 2), x.astype(np.float64), np.nextafter(x, 1), -x)}) == 5
    assert rt.to_numpy(torch.ones(2, dtype=torch.bfloat16)).dtype == np.float32
    assert rt.to_numpy(torch.ones(2, dtype=torch.int64)).dtype == np.int64


def test_prepare_refuses_a_used_folder_and_too_many_episodes(tmp_path):
    args = ["--task_id", "2", "--seed", "71002", "--images_dir", "x", "--policy_path", "p"]
    states, out = rt.prepare(rt.parse_args([*args, "--init_states", "0-5", "--output_dir", str(tmp_path / "a")]))
    assert states == [0, 1, 2, 3, 4, 5] and out.is_dir()
    assert len(rt.prepare(rt.parse_args([*args, "--init_states", "0-9", "--output_dir", str(tmp_path / "b")]))[0]) == 10
    (tmp_path / "empty").mkdir()
    assert rt.prepare(rt.parse_args([*args, "--init_states", "5", "--output_dir", str(tmp_path / "empty")]))[0] == [5]
    rt.prepare(rt.parse_args([*args, "--init_states", "5", "--output_dir", str(tmp_path / "deep" / "er")]))
    (out / "trace_state0.json").write_text("{}")
    with pytest.raises(SystemExit, match="not empty"):
        rt.prepare(rt.parse_args([*args, "--init_states", "0-5", "--output_dir", str(out)]))
    with pytest.raises(SystemExit, match="episodes per process"):
        rt.prepare(rt.parse_args([*args, "--init_states", "0-10", "--output_dir", str(tmp_path / "c")]))


def test_main_runs_p1s_episode(tmp_path, monkeypatch):
    """What main passes on: P1's settings, the seed, a policy reset before every episode, the states in order."""
    import vla_core.envs
    import vla_core.evaluation
    import vla_core.policy
    import vla_core.provenance
    calls = []
    env = types.SimpleNamespace(task_description="task", close=lambda: calls.append("close"))
    base = types.SimpleNamespace(reset=lambda: calls.append("reset"), act=lambda o, t: ((o, t), None),
                                 policy=types.SimpleNamespace(model=types.SimpleNamespace(sample_actions=None)))
    monkeypatch.setattr(rt, "require_mujoco_patch", lambda: None)
    monkeypatch.setattr(rt.Recorder, "write", lambda self, out, images, head: calls.append((str(images), head)))
    monkeypatch.setattr(vla_core.provenance, "collect", lambda root, settings: {"settings": settings})
    monkeypatch.setattr(vla_core.policy, "policy_control_mode", lambda p: "absolute")
    monkeypatch.setattr(vla_core.envs, "libero_env_config", lambda task, **k: calls.append((task, k)) or "cfg")
    monkeypatch.setattr(vla_core.envs, "make_libero_env", lambda cfg: env)
    monkeypatch.setattr(vla_core.policy, "load_base_policy", lambda path, cfg, device, **k: calls.append((path, cfg, k)) or base)

    def run_episode(e, state, seed, choose, max_steps, on_step, on_reset, control_mode):
        calls.append(("episode", e is env, state, seed, choose("obs"), max_steps, control_mode))
        return {"success": state == 1, "steps": 7}
    monkeypatch.setattr(vla_core.evaluation, "run_episode", run_episode)
    out = tmp_path / "o"
    assert rt.main(["--task_id", "2", "--init_states", "0-1", "--seed", "71002", "--output_dir", str(out), "--images_dir", "i",
                    "--policy_path", "p"]) == 0
    assert calls[:2] == [(2, {"episode_length": 520, "hard_reset": True, "control_mode": "absolute"}),
                         ("p", "cfg", {"n_action_steps": 10, "rename_map": {}})]
    head = {"task_id": 2, "seed": 71002}
    assert calls[2:] == ["reset", ("episode", True, 0, 71002, ("obs", "task"), 520, "absolute"),
                         ("i", {**head, "init_state": 0, "position": 1, "success": 0, "steps": 7}),
                         "reset", ("episode", True, 1, 71002, ("obs", "task"), 520, "absolute"),
                         ("i", {**head, "init_state": 1, "position": 2, "success": 1, "steps": 7}), "close"]
    record = json.loads((out / "provenance.jsonl").read_text())
    assert record["control_mode"] == "absolute" and {"driver", "cpu", "torch", "cudnn_benchmark"} <= set(record["numeric"])
    assert json.loads((out / "done.json").read_text()) == {"init_states": [0, 1]}
