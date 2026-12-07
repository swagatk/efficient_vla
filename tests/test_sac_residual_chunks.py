"""CPU tests for the residual-SAC fixes of 2026-12-04: the chunk-position input (checkpoint format v3), the
transition assembly taken out of train(), make_actor on a fake base policy, the noisy warm-up flag and the
provenance written by evaluate() and diagnose(). No checkpoint download, no simulator."""
import json
import sys
import types
from collections import deque
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rl_based_tuning"))

import train_online_sac as t  # noqa: E402
from sac_residual import (CHECKPOINT_FORMAT, HeadConfig, ReplayBuffer, SACConfig, SACLearner,  # noqa: E402
                          SACResidualHead, head_from_checkpoint)
from vla_core.policy import AGENTVIEW_KEY, BasePolicy  # noqa: E402
from vla_core.residual import apply_residual  # noqa: E402

SIZE = 32


def make_head(chunk_len=1, seed=0):
    torch.manual_seed(seed)
    return SACResidualHead(HeadConfig(image_size=SIZE, pretrained_vision=False, chunk_len=chunk_len))


def batch(n=8, chunk_len=1, seed=0):
    g = torch.Generator().manual_seed(seed)
    img = lambda: torch.randint(0, 256, (n, 3, SIZE, SIZE), dtype=torch.uint8, generator=g)
    vec = lambda d: torch.rand((n, d), generator=g) * 2 - 1
    pos = lambda: torch.randint(0, chunk_len, (n, 1), generator=g)
    return {"image": img(), "state": vec(8), "base_action": vec(7), "delta": vec(7).clamp(-0.99, 0.99),
            "reward": vec(1), "next_image": img(), "next_state": vec(8), "next_base_action": vec(7),
            "terminal": torch.zeros(n, 1), "chunk_pos": pos(), "next_chunk_pos": pos()}


# ---- head: chunk position --------------------------------------------------------------------------------------

def test_chunk_position_is_a_one_hot_input_and_zero_init_is_still_the_base_policy():
    head, b = make_head(chunk_len=10), batch(chunk_len=10)
    feats = head.features(b["image"], b["state"], b["base_action"], b["chunk_pos"])
    assert feats.shape == (8, 512 + 64 + 7 + 10)
    onehot = feats[:, -10:]
    assert torch.equal(onehot.argmax(dim=1), b["chunk_pos"].reshape(-1)) and torch.equal(onehot.sum(1), torch.ones(8))
    delta, _ = head.sample(feats, deterministic=True)
    assert torch.equal(delta, torch.zeros(8, 7))
    # The position changes the features, so the critic and actor can depend on it.
    other = head.features(b["image"], b["state"], b["base_action"], (b["chunk_pos"] + 1) % 10)
    assert not torch.equal(feats, other) and torch.equal(feats[:, :-10], other[:, :-10])


def test_chunk_len_one_has_the_v2_layout_and_ignores_positions():
    head, b = make_head(chunk_len=1), batch()
    assert head.features(b["image"], b["state"], b["base_action"]).shape == (8, 583)
    assert torch.equal(head.features(b["image"], b["state"], b["base_action"], torch.full((8,), 5)),
                       head.features(b["image"], b["state"], b["base_action"]))


@pytest.mark.parametrize("pos", [None, [10] * 8, [-1] * 8, [0] * 7])
def test_chunk_position_refused_when_missing_or_out_of_range(pos):
    head, b = make_head(chunk_len=10), batch(chunk_len=10)
    with pytest.raises(ValueError):
        head.features(b["image"], b["state"], b["base_action"], None if pos is None else torch.tensor(pos))


def test_chunk_position_bounds_inclusive_edges():
    head, b = make_head(chunk_len=10), batch(chunk_len=10)
    for p in (0, 9):
        assert head.features(b["image"], b["state"], b["base_action"], torch.full((8,), p))[:, -10 + p].eq(1).all()
    with pytest.raises(ValueError):
        SACResidualHead(HeadConfig(image_size=SIZE, pretrained_vision=False, chunk_len=0))


def test_chunk_position_refused_when_only_some_rows_are_out_of_range():
    head, b = make_head(chunk_len=10), batch(n=2, chunk_len=10)
    for pos in ([-1, 0], [0, 10]):
        with pytest.raises(ValueError):
            head.features(b["image"], b["state"], b["base_action"], torch.tensor(pos))


def test_update_with_chunk_positions_trains_the_position_weights():
    head = make_head(chunk_len=4)
    learner = SACLearner(head, SACConfig())
    w0 = head.q1[0].weight[:, 583:587].clone()  # q1's input columns of the one-hot (before the delta columns)
    a0 = head.actor_net[0].weight[:, -4:].clone()
    out = learner.update(batch(chunk_len=4))
    assert np.isfinite(out["critic_loss"]) and "actor_loss" in out
    assert not torch.equal(w0, head.q1[0].weight[:, 583:587])
    # The zero-initialised mean and log-std layers pass no gradient back to actor_net on the first step (that zero
    # init is what makes the untrained head the base policy); from the second step on they do.
    assert torch.equal(a0, head.actor_net[0].weight[:, -4:])
    learner.update(batch(chunk_len=4, seed=1))
    assert not torch.equal(a0, head.actor_net[0].weight[:, -4:])


def test_update_refuses_a_batch_without_positions_for_a_chunked_head():
    b = batch(chunk_len=4)
    del b["chunk_pos"], b["next_chunk_pos"]
    with pytest.raises(ValueError):
        SACLearner(make_head(chunk_len=4), SACConfig()).update(b)


def test_checkpoint_v3_round_trip_and_v2_still_loads():
    head = make_head(chunk_len=10)
    learner = SACLearner(head, SACConfig())
    learner.update(batch(chunk_len=10))
    sd = learner.state_dict()
    assert sd["format"] == CHECKPOINT_FORMAT == "sac_residual_env_units_v3" and sd["head_config"]["chunk_len"] == 10
    loaded, b = head_from_checkpoint(sd), batch(chunk_len=10)
    f = lambda h: h.sample(h.features(b["image"], b["state"], b["base_action"], b["chunk_pos"]), deterministic=True)[0]
    assert torch.equal(f(head.eval()), f(loaded))
    # A v2 checkpoint (no chunk_len in its head config) has the layout of chunk_len 1 and loads unchanged.
    old = SACLearner(make_head(chunk_len=1), SACConfig()).state_dict()
    old["format"] = "sac_residual_env_units_v2"
    old["head_config"].pop("chunk_len")
    assert head_from_checkpoint(old).cfg.chunk_len == 1
    SACLearner(make_head(chunk_len=1), SACConfig()).load_state_dict(old)
    old["head_config"]["chunk_len"] = 10
    with pytest.raises(ValueError):
        head_from_checkpoint(old)
    old["format"] = "sac_residual_env_units_v1"
    with pytest.raises(ValueError):
        head_from_checkpoint(old)


# ---- replay buffer ---------------------------------------------------------------------------------------------

def _add(buf, k, pos, npos):
    img = np.full((3, SIZE, SIZE), k, dtype=np.uint8)
    return buf.add(img, np.full(8, k), np.full(7, k), np.zeros(7), float(k), img, np.full(8, k), np.full(7, k), False,
                   chunk_pos=pos, next_chunk_pos=npos)


def test_replay_buffer_keeps_chunk_positions_with_their_rows(tmp_path):
    buf = ReplayBuffer(capacity=16, image_size=SIZE)
    for k in range(10):
        _add(buf, k, k % 10, (k + 1) % 10)
    s = buf.sample(64)
    k = s["reward"].reshape(-1).long()
    assert torch.equal(s["chunk_pos"].reshape(-1), k % 10)
    assert torch.equal(s["next_chunk_pos"].reshape(-1), (k + 1) % 10)
    path = tmp_path / "replay.npz"
    buf.save(path)
    again = ReplayBuffer(capacity=16, image_size=SIZE)
    again.load(path)
    assert np.array_equal(again.chunk_pos[:10], buf.chunk_pos[:10])
    assert np.array_equal(again.next_chunk_pos[:10], buf.next_chunk_pos[:10])


def test_replay_buffer_loads_a_buffer_saved_before_chunk_positions(tmp_path):
    buf = ReplayBuffer(capacity=8, image_size=SIZE)
    for k in range(3):
        _add(buf, k, 0, 0)
    path = tmp_path / "old.npz"
    buf.save(path)
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files if k not in ("chunk_pos", "next_chunk_pos")}
    np.savez(path, **arrays)
    again = ReplayBuffer(capacity=8, image_size=SIZE)
    again.chunk_pos[:] = 7  # must be overwritten
    again.load(path)
    assert len(again) == 3 and (again.chunk_pos[:3] == 0).all() and (again.next_chunk_pos[:3] == 0).all()
    del arrays["reward"]
    np.savez(path, **arrays)
    with pytest.raises(ValueError):
        ReplayBuffer(capacity=8, image_size=SIZE).load(path)


def test_replay_buffer_add_without_positions_stores_zero():
    buf = ReplayBuffer(capacity=4, image_size=SIZE)
    buf.chunk_pos[:], buf.next_chunk_pos[:] = 5, 5
    z = np.zeros(7, np.float32)
    i = buf.add(np.zeros((3, SIZE, SIZE), np.uint8), np.zeros(8, np.float32), z, z, 0.0,
                np.zeros((3, SIZE, SIZE), np.uint8), np.zeros(8, np.float32), z, False)
    assert buf.chunk_pos[i, 0] == 0 and buf.next_chunk_pos[i, 0] == 0


# ---- the base policy's chunk position --------------------------------------------------------------------------

class FakeSmolVLA:
    """The queue logic of lerobot's SmolVLAPolicy.select_action: refill n_action_steps actions when empty."""

    def __init__(self, n):
        self.config = types.SimpleNamespace(n_action_steps=n)
        self.inferences = 0
        self.reset()

    def reset(self):
        self._queues = {"action": deque(maxlen=self.config.n_action_steps)}

    def select_action(self):
        q = self._queues["action"]
        if len(q) == 0:
            self.inferences += 1
            q.extend(np.full(7, 0.01 * (self.inferences * 100 + j), dtype=np.float32)
                     for j in range(self.config.n_action_steps))
        return q.popleft()


class FakeBase:
    """BasePolicy's interface on FakeSmolVLA; chunk_position is BasePolicy's own method."""

    chunk_position = BasePolicy.chunk_position

    def __init__(self, n=10):
        self.policy = FakeSmolVLA(n)
        self.preprocessor = types.SimpleNamespace(steps=[])
        self.postprocessor = types.SimpleNamespace(steps=[types.SimpleNamespace(
            stats={"action": {"mean": [0.0] * 7, "std": [0.4] * 7}})])

    def reset(self):
        self.policy.reset()

    def act(self, obs, task):
        a = self.policy.select_action()
        g = torch.Generator().manual_seed(int(obs["t"]))
        env_obs = {AGENTVIEW_KEY: torch.rand((1, 3, SIZE, SIZE), generator=g),
                   "observation.state": torch.rand((1, 8), generator=g)}
        return a.copy(), env_obs


def test_base_chunk_position_counts_through_each_chunk():
    base = FakeBase(n=10)
    positions = []
    for step in range(25):
        base.act({"t": step}, "task")
        positions.append(base.chunk_position())
    assert positions == [i % 10 for i in range(25)] and base.policy.inferences == 3
    base.reset()
    base.act({"t": 0}, "task")
    assert base.chunk_position() == 0
    one = FakeBase(n=1)
    for step in range(3):
        one.act({"t": step}, "task")
        assert one.chunk_position() == 0


def test_base_chunk_position_refuses_a_full_queue():
    # A full queue (n actions left) means no action was taken from it since the refill: not a position.
    base = FakeBase(n=10)
    base.policy._queues["action"].extend(np.zeros(7, dtype=np.float32) for _ in range(10))
    with pytest.raises(RuntimeError):
        base.chunk_position()


def test_head_chunk_len_reads_the_base_config():
    assert t.head_chunk_len(FakeBase(n=10)) == 10 and t.head_chunk_len(FakeBase(n=1)) == 1


# ---- make_actor ------------------------------------------------------------------------------------------------

def test_make_actor_without_head_is_the_base_policy():
    base, ref = FakeBase(), FakeBase()
    choose = t.make_actor(base, "task", None, "cpu", 0.0, 0, True)
    for step in range(12):
        assert np.array_equal(choose({"t": step}), ref.act({"t": step}, "task")[0])


@pytest.mark.parametrize("chunk_len", [1, 10])
def test_make_actor_zero_init_head_deterministic_is_bit_identical_to_the_base(chunk_len):
    base, ref, head = FakeBase(10), FakeBase(10), make_head(chunk_len=chunk_len).eval()
    scale = np.full(7, 0.05, dtype=np.float32)
    seen = []
    choose = t.make_actor(base, "task", head, "cpu", scale, SIZE, deterministic=True, record=lambda *a: seen.append(a))
    for step in range(12):
        a = choose({"t": step})
        assert np.array_equal(a, apply_residual(ref.act({"t": step}, "task")[0], np.zeros(7), scale))
    assert [r[4] for r in seen] == ([i % 10 for i in range(12)] if chunk_len > 1 else [0] * 12)
    assert all(np.array_equal(r[3], np.zeros(7)) for r in seen)


def test_make_actor_reads_the_position_for_chunks_of_two():
    seen = []
    choose = t.make_actor(FakeBase(2), "task", make_head(chunk_len=2).eval(), "cpu", 0.05, SIZE, True,
                          record=lambda *a: seen.append(a[4]))
    for step in range(5):
        choose({"t": step})
    assert seen == [0, 1, 0, 1, 0]


def test_make_actor_start_steps_noise_is_uniform_on_the_whole_range():
    deltas = []
    np.random.seed(0)
    choose = t.make_actor(FakeBase(), "task", make_head(chunk_len=10), "cpu", 0.05, SIZE, False,
                          record=lambda *a: deltas.append(a[3]), random_delta=lambda: True)
    for step in range(60):
        choose({"t": step})
    d = np.stack(deltas)
    assert d.min() >= -1.0 and d.max() <= 1.0 and d.min() < -0.9 and d.max() > 0.9 and abs(d.mean()) < 0.1


def test_make_actor_warmup_modes():
    head, scale = make_head(chunk_len=10), np.full(7, 0.05, dtype=np.float32)
    zero, noisy = [], []
    torch.manual_seed(0)
    c0 = t.make_actor(FakeBase(), "task", head, "cpu", scale, SIZE, deterministic=False,
                      record=lambda *a: zero.append(a[3]), zero_delta=lambda: True)
    c1 = t.make_actor(FakeBase(), "task", head, "cpu", scale, SIZE, deterministic=False,
                      record=lambda *a: noisy.append(a[3]))
    for step in range(5):
        c0({"t": step})
        c1({"t": step})
    assert all(not d.any() for d in zero)
    d = np.abs(np.stack(noisy))
    assert (d > 0).all() and (d < 1).all() and d.mean() > 0.05  # init_log_std -1: std about 0.37 before tanh


def test_warmup_exploration_flag():
    assert t.parse_args([]).warmup_exploration == 1
    assert t.parse_args(["--warmup_exploration", "0"]).warmup_exploration == 0
    with pytest.raises(SystemExit):
        t.parse_args(["--warmup_exploration", "2"])


# ---- transition assembly ---------------------------------------------------------------------------------------

def _inputs(k, pos):
    return (np.full((3, SIZE, SIZE), k, dtype=np.uint8), np.full(8, k, dtype=np.float32),
            np.full(7, k, dtype=np.float32), np.full(7, k / 100, dtype=np.float32), pos)


def _episode(rewards, terminal_last, next_fn):
    buf = ReplayBuffer(capacity=32, image_size=SIZE)
    ta = t.TransitionAssembler(buf)
    for k, r in enumerate(rewards):
        ta.record(*_inputs(k, k % 10))
        ta.step(r, terminal_last and k == len(rewards) - 1)
    return buf, ta.finish(next_fn)


def test_transitions_link_each_step_to_the_next_inputs_time_limit():
    calls = []

    def next_fn():
        calls.append(1)
        img, state, base, _, pos = _inputs(99, 7)
        return img, state, base, pos

    buf, idx = _episode([0.1, 0.2, 0.3], False, next_fn)
    assert idx == [0, 1, 2] and len(buf) == 3 and calls == [1]
    for k in range(3):
        assert buf.image[k].flat[0] == k and buf.delta[k][0] == np.float32(k / 100) and buf.reward[k, 0] == np.float32(
            (k + 1) / 10)
        assert buf.chunk_pos[k, 0] == k and buf.terminal[k, 0] == 0
    assert [buf.next_image[k].flat[0] for k in range(3)] == [1, 2, 99]
    assert [buf.next_state[k][0] for k in range(3)] == [1, 2, 99]
    assert [buf.next_base_action[k][0] for k in range(3)] == [1, 2, 99]
    assert [buf.next_chunk_pos[k, 0] for k in range(3)] == [1, 2, 7]


def test_terminal_transition_needs_no_next_observation():
    buf, idx = _episode([0.0, 20.0], True, lambda: pytest.fail("terminal must not bootstrap"))
    assert idx == [0, 1] and buf.terminal[1, 0] == 1 and buf.terminal[0, 0] == 0
    assert buf.next_image[1].flat[0] == 1 and buf.next_chunk_pos[1, 0] == 1


def test_transition_assembler_refuses_a_step_without_record():
    ta = t.TransitionAssembler(ReplayBuffer(capacity=4, image_size=SIZE))
    with pytest.raises(RuntimeError):
        ta.step(0.0, False)
    ta.record(*_inputs(0, 0))
    ta.step(0.0, False)
    with pytest.raises(RuntimeError):
        ta.step(0.0, False)
    assert t.TransitionAssembler(ReplayBuffer(capacity=4, image_size=SIZE)).finish(lambda: None) == []


def test_step_reward():
    assert t.step_reward(1.0, True, 20.0, 0.01) == 21.0
    assert t.step_reward(0.0, False, 20.0, 0.01) == -0.01


def test_next_inputs_reads_the_position_only_for_a_chunked_head():
    base = FakeBase(10)
    for step in range(3):
        base.act({"t": step}, "task")
    assert t.next_inputs(base, "task", {"t": 3}, SIZE)[3] == 0        # default chunk_len 1: not read
    assert t.next_inputs(base, "task", {"t": 4}, SIZE, 1)[3] == 0     # a chunk_len-1 head on a 10-step base
    assert t.next_inputs(base, "task", {"t": 5}, SIZE, 10)[3] == 5
    two = FakeBase(2)
    two.act({"t": 0}, "task")
    assert t.next_inputs(two, "task", {"t": 1}, SIZE, 2)[3] == 1


def test_record_without_a_position_stores_zero():
    buf = ReplayBuffer(capacity=4, image_size=SIZE)
    buf.chunk_pos[:], buf.next_chunk_pos[:] = 5, 5
    ta = t.TransitionAssembler(buf)
    ta.record(*_inputs(0, 0)[:4])
    ta.step(0.0, False)
    ta.record(*_inputs(1, 0)[:4])
    assert ta.finish(lambda: None) == [0] and buf.chunk_pos[0, 0] == 0 and buf.next_chunk_pos[0, 0] == 0


def test_transitions_through_run_episode_with_the_real_actor():
    """make_actor + TransitionAssembler + run_episode as train() wires them, on a fake env and base."""
    from test_vla_core_rl import FakeLiberoEnv
    from vla_core.evaluation import run_episode

    base, head = FakeBase(10), make_head(chunk_len=10)
    buf = ReplayBuffer(capacity=64, image_size=SIZE)
    ta, last = t.TransitionAssembler(buf), {}

    def on_step(obs, action, reward, next_obs, terminated, info):
        ta.step(t.step_reward(reward, info["is_success"], 20.0, 0.01), info["is_success"])
        last["next_obs"] = next_obs

    choose = t.make_actor(base, "task", head, "cpu", np.full(7, 0.05, np.float32), SIZE, False, record=ta.record)
    r = run_episode(FakeLiberoEnv(), 3, 0, choose, 13, on_step=on_step)
    idx = ta.finish(lambda: t.next_inputs(base, "task", last["next_obs"], SIZE, 10))
    assert r == {"success": False, "steps": 13} and idx == list(range(13))
    assert buf.chunk_pos[:13, 0].tolist() == [i % 10 for i in range(13)]
    assert buf.next_chunk_pos[:13, 0].tolist() == [(i + 1) % 10 for i in range(13)]
    # next state of step k is the state of step k + 1 (the fake base derives it from obs["t"])
    assert np.array_equal(buf.next_state[:12], buf.state[1:13])
    r = run_episode(FakeLiberoEnv(succeed_at=4), 3, 0, t.make_actor(base, "task", head, "cpu", 0.05, SIZE, False,
                                                                   record=(ta := t.TransitionAssembler(buf)).record),
                    13, on_step=on_step)
    assert r["success"] and len(ta.finish(lambda: pytest.fail("terminal"))) == 4
    assert buf.reward[buf.terminal[:, 0] == 1].tolist() == [[21.0]]


# ---- provenance of evaluate() and diagnose() -------------------------------------------------------------------

class FakeEnv:
    task_description = "put the thing in the place"

    def __init__(self):
        from test_vla_core_rl import FakeLiberoEnv
        self.inner = FakeLiberoEnv()
        self.closed = False

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def reset(self, seed=None):
        self.inner.init_state_id = self.init_state_id
        return self.inner.reset(seed=seed)

    def step(self, action):
        return self.inner.step(action)

    def close(self):
        self.closed = True


def _fake_setup(monkeypatch):
    envs = []

    def setup(args, hard_reset):
        envs.append(FakeEnv())
        envs[-1].hard_reset = hard_reset
        return envs[-1], FakeBase(10), "cpu"

    monkeypatch.setattr(t, "setup", setup)
    return envs


def test_evaluate_writes_provenance(tmp_path, monkeypatch):
    envs = _fake_setup(monkeypatch)
    out = tmp_path / "new" / "eval"  # parent folders are created
    args = t.parse_args(["--eval", "--eval_policies", "base", "--eval_init_states", "0-1", "--eval_seeds", "0",
                         "--max_steps", "3", "--eval_output_dir", str(out), "--checkpoint_dir", str(tmp_path)])
    assert t.evaluate(args) == 0 and envs[0].closed and envs[0].hard_reset is True
    recs = [json.loads(line) for line in (out / "provenance.jsonl").read_text().splitlines()]
    # The fields are recorded; their values depend on where the tests run (a copy without .git gives None).
    assert len(recs) == 1 and {"git_commit", "git_dirty", "packages", "gpus"} <= set(recs[0])
    assert recs[0]["settings"]["eval_policies"] == "base" and recs[0]["settings"]["base_n_action_steps"] == 10
    assert recs[0]["settings"]["jobs_this_process"] == 2
    assert recs[0]["checkpoint"] is None
    assert t.evaluate(args) == 0  # nothing left to run: no new record
    assert len((out / "provenance.jsonl").read_text().splitlines()) == 1


def test_evaluate_records_the_checkpoint_and_refuses_another_chunk_length(tmp_path, monkeypatch):
    _fake_setup(monkeypatch)
    learner = SACLearner(make_head(chunk_len=10), SACConfig())
    run_config = {"task_id": 3, "policy_path": "lerobot/smolvla_libero", "n_action_steps": 10,
                  "rename_map": t.DEFAULT_RENAME_MAP, "max_residual": [0.05] * 7}
    ckpt = tmp_path / "ck.pt"
    torch.save({"learner": learner.state_dict(), "run_config": run_config, "episode": 4}, ckpt)
    out = tmp_path / "eval"
    argv = ["--eval", "--eval_init_states", "0", "--eval_seeds", "0", "--max_steps", "3", "--eval_output_dir",
            str(out), "--checkpoint_path", str(ckpt)]
    assert t.evaluate(t.parse_args(argv)) == 0
    rec = json.loads((out / "provenance.jsonl").read_text().splitlines()[0])
    assert rec["checkpoint"]["format"] == "sac_residual_env_units_v3" and rec["checkpoint"]["episode"] == 4
    assert rec["checkpoint"]["run_config"]["n_action_steps"] == 10
    learner = SACLearner(make_head(chunk_len=5), SACConfig())
    torch.save({"learner": learner.state_dict(), "run_config": run_config, "episode": 4}, ckpt)
    with pytest.raises(SystemExit):
        t.evaluate(t.parse_args(argv[:-3] + [str(tmp_path / "eval2"), "--checkpoint_path", str(ckpt)]))


def test_diagnose_writes_provenance(tmp_path, monkeypatch):
    _fake_setup(monkeypatch)
    args = t.parse_args(["--diagnostic", "noise", "--diagnostic_episodes", "2", "--max_steps", "3",
                         "--residual_image_size", str(SIZE), "--checkpoint_dir", str(tmp_path)])
    assert t.diagnose(args) == 0
    rec = json.loads((tmp_path / "provenance.jsonl").read_text().splitlines()[0])
    assert rec["settings"]["diagnostic"] == "noise" and len(rec["settings"]["diagnostic_init_states"]) == 2
    assert np.allclose(rec["settings"]["max_residual"], 0.15 * 0.4)
    assert (tmp_path / "diagnostic_noise.csv").exists()


def _checkpoint(tmp_path, chunk_len, actor_bias=0.0):
    head = make_head(chunk_len=chunk_len)
    with torch.no_grad():
        head.actor_mean.bias.fill_(actor_bias)
    run_config = {"task_id": 3, "policy_path": "lerobot/smolvla_libero", "n_action_steps": 10,
                  "rename_map": t.DEFAULT_RENAME_MAP, "max_residual": [0.05] * 7}
    ckpt = tmp_path / f"ck{chunk_len}.pt"
    torch.save({"learner": SACLearner(head, SACConfig()).state_dict(), "run_config": run_config, "episode": 4}, ckpt)
    return ckpt


def _spy_make_actor(monkeypatch):
    calls, real = [], t.make_actor

    def spy(base, task, head, device, scale, image_size, deterministic, **kw):
        calls.append({"head": head is not None, "deterministic": deterministic})
        return real(base, task, head, device, scale, image_size, deterministic, **kw)

    monkeypatch.setattr(t, "make_actor", spy)
    return calls


def test_evaluate_gives_the_head_only_to_the_residual_arm_deterministically(tmp_path, monkeypatch):
    _fake_setup(monkeypatch)
    calls = _spy_make_actor(monkeypatch)
    ckpt = _checkpoint(tmp_path, 10, actor_bias=0.5)
    out = tmp_path / "eval"
    args = t.parse_args(["--eval", "--eval_init_states", "0", "--eval_seeds", "0", "--max_steps", "3",
                         "--eval_output_dir", str(out), "--checkpoint_path", str(ckpt),
                         "--max_episodes_per_process", "2"])
    # Two jobs and two allowed per process: all done in this call, and the comparison is written.
    assert t.evaluate(args) == 0 and (out / "comparison_base_vs_residual.txt").exists()
    assert calls == [{"head": False, "deterministic": True}, {"head": True, "deterministic": True}]


def test_evaluate_accepts_a_head_without_chunk_positions_on_a_chunked_base(tmp_path, monkeypatch):
    _fake_setup(monkeypatch)
    args = t.parse_args(["--eval", "--eval_init_states", "0", "--eval_seeds", "0", "--max_steps", "3",
                         "--eval_output_dir", str(tmp_path / "eval"), "--checkpoint_path",
                         str(_checkpoint(tmp_path, 1))])
    assert t.evaluate(args) == 0


def test_evaluate_records_this_call_s_share_of_the_jobs(tmp_path, monkeypatch):
    _fake_setup(monkeypatch)
    out = tmp_path / "eval"
    args = t.parse_args(["--eval", "--eval_policies", "base", "--eval_init_states", "0-2", "--eval_seeds", "0",
                         "--max_steps", "3", "--eval_output_dir", str(out), "--max_episodes_per_process", "2"])
    assert t.evaluate(args) == t.EXIT_MORE_EPISODES
    rec = json.loads((out / "provenance.jsonl").read_text().splitlines()[0])
    assert rec["settings"]["jobs_this_process"] == 2


def test_diagnose_noise_is_stochastic_on_its_own_episode_seeds(tmp_path, monkeypatch):
    from vla_core.evaluation import episode_seed

    envs = _fake_setup(monkeypatch)
    calls = _spy_make_actor(monkeypatch)
    ckdir = tmp_path / "new" / "ck"  # parent folders are created
    args = t.parse_args(["--diagnostic", "noise", "--diagnostic_episodes", "2", "--max_steps", "3", "--seed", "5",
                         "--residual_image_size", str(SIZE), "--checkpoint_dir", str(ckdir)])
    assert t.diagnose(args) == 0
    assert calls == [{"head": True, "deterministic": False}] * 2
    chosen = json.loads((ckdir / "provenance.jsonl").read_text().splitlines()[0])["settings"]["diagnostic_init_states"]
    assert envs[0].inner.resets == [(i, episode_seed(2_000_000 + 5, i)) for i in chosen]


# ---- training across sessions -----------------------------------------------------------------------------------

def _train_args(tmp_path, *extra):
    return t.parse_args(["--num_episodes", "3", "--max_steps", "3", "--preflight_episodes", "0", "--batch_size", "4",
                         "--buffer_size", "50", "--residual_image_size", str(SIZE), "--checkpoint_dir",
                         str(tmp_path), "--resume_training", *extra])


def test_train_stopped_at_the_time_limit_resumes_without_skipping_an_episode(tmp_path, monkeypatch):
    """A session that stops at --time_limit_hours must record the last episode it ran, so the next session
    starts with the first episode it did not run (it used to record the episode it stopped before)."""
    import functools
    import signal

    import sac_residual
    import vla_core.evaluation as ev
    monkeypatch.setattr(signal, "signal", lambda s, h: None)  # train() would replace pytest's handlers
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setattr(sac_residual, "HeadConfig", functools.partial(HeadConfig, pretrained_vision=False))
    _fake_setup(monkeypatch)
    now, seen, real = [0.0], [], ev.run_episode

    def spy(env, init_state, seed, *a, **k):
        seen.append(seed)
        out = real(env, init_state, seed, *a, **k)
        now[0] += 7200.0  # each episode takes two hours on this clock
        return out
    monkeypatch.setattr(ev, "run_episode", spy)
    monkeypatch.setattr(t.time, "monotonic", lambda: now[0])

    # Session 1: the one-hour limit is passed after the first episode.
    assert t.train(_train_args(tmp_path, "--time_limit_hours", "1")) == t.EXIT_MORE_EPISODES
    ck = torch.load(tmp_path / "latest_checkpoint.pt", weights_only=False)
    assert ck["episode"] == 0 and len(ck["success_history"]) == 1

    # Session 2: no limit; runs episodes 1 and 2.
    assert t.train(_train_args(tmp_path)) == 0
    ck = torch.load(tmp_path / "latest_checkpoint.pt", weights_only=False)
    assert ck["episode"] == 2 and len(ck["success_history"]) == 3
    assert seen == [1_000_000 + e for e in range(3)]  # episode seeds 0, 1, 2: none skipped, none repeated


def test_train_resumed_draws_the_same_init_state_per_episode_as_an_unbroken_run(tmp_path, monkeypatch):
    """Runs compared episode by episode (run 2 against run 1) need each episode's init state to depend only on
    the training seed and the episode, not on where a session resumed (it used to be reseeded with the resume
    episode)."""
    import functools
    import signal

    import sac_residual
    import vla_core.evaluation as ev
    monkeypatch.setattr(signal, "signal", lambda s, h: None)
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setattr(sac_residual, "HeadConfig", functools.partial(HeadConfig, pretrained_vision=False))
    _fake_setup(monkeypatch)
    now, seen, real = [0.0], [], ev.run_episode

    def spy(env, init_state, seed, *a, **k):
        seen.append((init_state, seed))
        out = real(env, init_state, seed, *a, **k)
        now[0] += 7200.0
        return out
    monkeypatch.setattr(ev, "run_episode", spy)
    monkeypatch.setattr(t.time, "monotonic", lambda: now[0])

    one = tmp_path / "unbroken"
    assert t.train(_train_args(one, "--seed", "2")) == 0
    unbroken, seen[:] = list(seen), []
    two = tmp_path / "resumed"
    assert t.train(_train_args(two, "--seed", "2", "--time_limit_hours", "1")) == t.EXIT_MORE_EPISODES
    assert t.train(_train_args(two, "--seed", "2")) == 0
    assert seen == unbroken and len(unbroken) == 3
    rng = np.random.default_rng(2 * 7919)  # the formula run 1 used (it never resumed)
    from vla_core.envs import parse_index_ranges
    states = parse_index_ranges(t.parse_args([]).train_init_states)
    assert [s for s, _ in unbroken] == [int(rng.choice(states)) for _ in range(3)]


# ---- persistent exploration (--exploration_rho, run 2) ----------------------------------------------------------

def test_sample_with_a_given_draw_is_what_rsample_does_with_that_draw():
    head, b = make_head(chunk_len=10, seed=3), batch(chunk_len=10)
    with torch.no_grad():  # a non-zero actor, so mean and std depend on the input
        for m in (head.actor_mean, head.actor_log_std):
            m.weight.normal_(0, 0.05)
    feats = head.features(b["image"], b["state"], b["base_action"], b["chunk_pos"])
    torch.manual_seed(11)
    d_own, lp_own = head.sample(feats)
    torch.manual_seed(11)
    eps = torch.randn(8, 7)  # Normal.rsample draws loc + scale * standard normal from the global generator
    d_eps, lp_eps = head.sample(feats, eps=eps)
    assert torch.allclose(d_own, d_eps, atol=1e-6) and torch.allclose(lp_own, lp_eps, atol=1e-5)
    h = head.actor_net(feats)
    x = head.actor_mean(h) + head.actor_log_std(h).clamp(-20, 2).exp() * eps
    assert torch.allclose(d_eps, torch.tanh(x), atol=1e-6)
    assert not torch.allclose(head.sample(feats, eps=-eps)[0], d_eps)
    # Deterministic ignores the draw; a draw of the wrong shape is refused.
    assert torch.equal(head.sample(feats, deterministic=True, eps=eps)[0], head.sample(feats, deterministic=True)[0])
    with pytest.raises(ValueError):
        head.sample(feats, eps=torch.randn(1, 7))


def test_exploration_noise_rho_one_holds_one_draw_and_rho_zero_redraws():
    from sac_residual import ExplorationNoise
    held = ExplorationNoise(7, 1.0, seed=5)
    draws = [held.next() for _ in range(20)]
    assert all(np.array_equal(d, draws[0]) for d in draws) and draws[0].dtype == np.float32
    fresh = ExplorationNoise(7, 0.0, seed=5)
    f = [fresh.next() for _ in range(20)]
    assert np.array_equal(f[0], draws[0])  # same seed, same initial draw
    assert all(not np.array_equal(f[i], f[i + 1]) for i in range(19))
    # The same seed repeats the sequence; another seed does not.
    again = ExplorationNoise(7, 0.0, seed=5)
    assert all(np.array_equal(a, again.next()) for a in f)
    assert not np.array_equal(ExplorationNoise(7, 1.0, seed=6).next(), draws[0])
    for rho in (-0.1, 1.1):
        with pytest.raises(ValueError):
            ExplorationNoise(7, rho, seed=0)


@pytest.mark.parametrize("rho", [0.0, 0.5, 0.9])
def test_exploration_noise_is_standard_normal_with_lag_one_correlation_rho(rho):
    from sac_residual import ExplorationNoise
    x = np.stack([np.stack([p.next() for _ in range(5)]) for p in (ExplorationNoise(7, rho, seed=s)
                                                                    for s in range(4000))])  # (runs, steps, dim)
    assert abs(x.mean()) < 0.02 and abs(x[:, 4].std() - 1.0) < 0.03  # every step N(0, 1), the last one too
    lag1 = np.mean([np.corrcoef(x[:, k, :].ravel(), x[:, k + 1, :].ravel())[0, 1] for k in range(4)])
    assert abs(lag1 - rho) < 0.03
    lag2 = np.corrcoef(x[:, 0, :].ravel(), x[:, 2, :].ravel())[0, 1]
    assert abs(lag2 - rho ** 2) < 0.03


def test_make_actor_uses_the_exploration_draw_only_when_stochastic():
    from sac_residual import ExplorationNoise
    head, scale = make_head(chunk_len=10), np.full(7, 0.05, dtype=np.float32)
    held, own = [], []
    c_held = t.make_actor(FakeBase(), "task", head, "cpu", scale, SIZE, deterministic=False,
                          record=lambda *a: held.append(a[3]), exploration=ExplorationNoise(7, 1.0, seed=2))
    c_own = t.make_actor(FakeBase(), "task", head, "cpu", scale, SIZE, deterministic=False,
                         record=lambda *a: own.append(a[3]))
    for step in range(6):
        c_held({"t": step})
        c_own({"t": step})
    # The zero-initialised actor has a constant mean and std, so a held draw gives one residual for the episode.
    eps = ExplorationNoise(7, 1.0, seed=2).next()
    assert all(np.allclose(d, np.tanh(np.exp(-1.0) * eps), atol=1e-6) for d in held)
    assert not all(np.array_equal(d, own[0]) for d in own)
    det = []
    c_det = t.make_actor(FakeBase(), "task", head, "cpu", scale, SIZE, deterministic=True,
                         record=lambda *a: det.append(a[3]), exploration=ExplorationNoise(7, 1.0, seed=2))
    c_det({"t": 0})
    assert not det[0].any()


def _spy_train_deltas(monkeypatch):
    """Patches for train() on the fake env and base; returns the executed deltas of each episode."""
    import functools
    import signal

    import sac_residual
    monkeypatch.setattr(signal, "signal", lambda s, h: None)
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setattr(sac_residual, "HeadConfig", functools.partial(HeadConfig, pretrained_vision=False))
    _fake_setup(monkeypatch)
    episodes, real = [], t.make_actor

    def spy(*a, record=None, **k):
        episodes.append([])
        return real(*a, record=lambda *r: (episodes[-1].append(np.array(r[3])), record(*r)), **k)
    monkeypatch.setattr(t, "make_actor", spy)
    return episodes


def test_train_with_rho_one_holds_the_draw_within_an_episode_and_resumes_the_same_draws(tmp_path, monkeypatch):
    episodes = _spy_train_deltas(monkeypatch)
    # Warm-up episodes: the zero-initialised actor, so each episode's residual is tanh(std * eps) with its own eps.
    assert t.train(_train_args(tmp_path, "--exploration_rho", "1", "--num_episodes", "2")) == 0
    assert t.train(_train_args(tmp_path, "--exploration_rho", "1")) == 0  # resumes: episode 2
    from sac_residual import ExplorationNoise
    assert len(episodes) == 3 and all(len(e) == 3 for e in episodes)
    for e, deltas in enumerate(episodes):
        eps = ExplorationNoise(7, 1.0, t.exploration_seed(0, e)).next()
        assert all(np.allclose(d, np.tanh(np.exp(-1.0) * eps), atol=1e-6) for d in deltas), e
    assert not np.allclose(episodes[0][0], episodes[1][0])
    ck = torch.load(tmp_path / "latest_checkpoint.pt", weights_only=False)
    assert ck["run_config"]["exploration_rho"] == 1.0 and ck["episode"] == 2
    # A resume with another setting is refused, and so is a value outside [0, 1].
    with pytest.raises(SystemExit):
        t.train(_train_args(tmp_path, "--num_episodes", "4"))
    with pytest.raises(SystemExit):
        t.train(_train_args(tmp_path / "other", "--exploration_rho", "1.5"))


def test_train_default_exploration_redraws_every_step(tmp_path, monkeypatch):
    episodes = _spy_train_deltas(monkeypatch)
    assert t.train(_train_args(tmp_path, "--num_episodes", "1")) == 0
    d = episodes[0]
    assert len(d) == 3 and not np.allclose(d[0], d[1]) and not np.allclose(d[1], d[2])
    assert torch.load(tmp_path / "latest_checkpoint.pt", weights_only=False)["run_config"]["exploration_rho"] is None


def test_exploration_seed_known_values():
    # The seed scheme is part of the run's record (README, run 2): 3,000,000 + 10,000 x training seed + episode.
    assert [t.exploration_seed(s, e) for s, e in ((0, 0), (1, 2), (2, 99))] == [3_000_000, 3_010_002, 3_020_099]
