"""CPU tests for run 3 (rl_based_tuning/README.md "Run 3"): the protected part of the replay buffer, the offset
held as the residual's delta, the seed collection and its manifest, and train() starting from the seeded replay.
No checkpoint download, no simulator: fake env and base policy from test_sac_residual_chunks."""
import functools
import json
import signal
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rl_based_tuning"))

import train_online_sac as t  # noqa: E402
from sac_residual import HeadConfig, ReplayBuffer  # noqa: E402
from test_sac_residual_chunks import SIZE, FakeBase  # noqa: E402
from vla_core.evaluation import episode_seed  # noqa: E402
from vla_core.residual import apply_residual  # noqa: E402


# ---- protected rows of the replay buffer -------------------------------------------------------------------------

def _arrays(n, start=0):
    k = np.arange(start, start + n)
    return {"image": (k[:, None, None, None] % 251 * np.ones((1, 3, 4, 4))).astype(np.uint8),
            "next_image": ((k[:, None, None, None] + 1) % 251 * np.ones((1, 3, 4, 4))).astype(np.uint8),
            "state": np.repeat(k[:, None], 8, 1).astype(np.float32),
            "next_state": np.repeat(k[:, None] + 1, 8, 1).astype(np.float32),
            "base_action": np.repeat(k[:, None], 7, 1).astype(np.float32) * 0.01,
            "next_base_action": np.repeat(k[:, None] + 1, 7, 1).astype(np.float32) * 0.01,
            "delta": np.full((n, 7), 0.5, np.float32), "reward": k[:, None].astype(np.float32),
            "terminal": (k[:, None] == start + n - 1).astype(np.float32),
            "chunk_pos": (k[:, None] % 10).astype(np.int64), "next_chunk_pos": ((k[:, None] + 1) % 10).astype(np.int64)}


def _add(buf, k):
    a = {key: v[0] for key, v in _arrays(1, start=1000 + k).items()}
    return buf.add(a["image"], a["state"], a["base_action"], a["delta"], a["reward"][0], a["next_image"],
                   a["next_state"], a["next_base_action"], a["terminal"][0], int(a["chunk_pos"][0]),
                   int(a["next_chunk_pos"][0]))


def _rows(buf, lo, hi):
    return {k: getattr(buf, k)[lo:hi].copy() for k in ReplayBuffer.ARRAYS}


def test_protected_rows_are_never_overwritten_and_count_as_successes():
    buf = ReplayBuffer(10, image_size=4)
    assert buf.load_protected(_arrays(4)) == 4
    assert (buf.protected, buf.size, buf.pos, buf.n_success()) == (4, 4, 4, 4)
    before = _rows(buf, 0, 4)
    written = [_add(buf, k) for k in range(15)]  # 6 free rows, so the ring wraps twice
    assert written == [4, 5, 6, 7, 8, 9] * 2 + [4, 5, 6]
    assert all(np.array_equal(before[k], getattr(buf, k)[:4]) for k in ReplayBuffer.ARRAYS)
    assert buf.size == 10 and buf.n_success() == 4  # new rows are not flagged until mark_success
    assert buf.reward[4:7, 0].tolist() == [1012.0, 1013.0, 1014.0]  # the newest rows replaced the oldest


def test_a_buffer_without_protected_rows_wraps_to_row_zero_as_before():
    buf = ReplayBuffer(3, image_size=4)
    assert [_add(buf, k) for k in range(5)] == [0, 1, 2, 0, 1] and buf.protected == 0


def test_load_protected_refusals():
    buf = ReplayBuffer(5, image_size=4)
    with pytest.raises(ValueError):
        buf.load_protected(_arrays(5))  # no room left for online transitions
    bad = _arrays(2)
    bad["reward"] = bad["reward"][:1]
    with pytest.raises(ValueError):
        buf.load_protected(bad)
    bad = _arrays(2)
    bad["delta"] = bad["delta"][:1]  # one array other than reward (whose length is n) differs
    with pytest.raises(ValueError):
        buf.load_protected(bad)
    with pytest.raises(ValueError):
        buf.load_protected({k: v for k, v in _arrays(2).items() if k != "delta"})
    _add(buf, 0)
    with pytest.raises(ValueError):
        buf.load_protected(_arrays(2))  # not empty


def test_protected_rows_survive_save_and_load(tmp_path):
    buf = ReplayBuffer(8, image_size=4, seed=3)
    buf.load_protected(_arrays(3))
    for k in range(7):
        _add(buf, k)
    buf.save(tmp_path / "r.npz")
    back = ReplayBuffer(8, image_size=4)
    back.load(tmp_path / "r.npz")
    assert (back.protected, back.pos, back.size) == (buf.protected, buf.pos, buf.size)
    assert all(np.array_equal(getattr(back, k), getattr(buf, k)) for k in ReplayBuffer.ARRAYS)
    protected = _rows(back, 0, 3)
    for k in range(10):
        assert _add(back, 100 + k) >= 3
    assert all(np.array_equal(protected[k], getattr(back, k)[:3]) for k in ReplayBuffer.ARRAYS)
    # Loaded into a larger buffer: appends after the saved rows; into a full one of the saved size: after the
    # protected rows.
    big = ReplayBuffer(12, image_size=4)
    big.load(tmp_path / "r.npz")
    assert (big.protected, big.pos) == (3, 8)


def test_loading_into_a_buffer_the_size_of_the_saved_rows_wraps_after_the_protected_ones(tmp_path):
    buf = ReplayBuffer(8, image_size=4)
    buf.load_protected(_arrays(3))
    for k in range(3):
        _add(buf, k)
    buf.save(tmp_path / "r.npz")  # 6 rows in a buffer of 8
    full = ReplayBuffer(6, image_size=4)
    full.load(tmp_path / "r.npz")
    assert (full.protected, full.size, full.pos) == (3, 6, 3) and _add(full, 50) == 3


def test_loading_refuses_a_buffer_with_no_room_beside_its_protected_rows(tmp_path):
    buf = ReplayBuffer(8, image_size=4)
    buf.load_protected(_arrays(4))
    buf.save(tmp_path / "r.npz")
    with pytest.raises(ValueError, match="protects 4 rows"):
        ReplayBuffer(4, image_size=4).load(tmp_path / "r.npz")
    ReplayBuffer(5, image_size=4).load(tmp_path / "r.npz")  # one free row is enough


def test_a_buffer_saved_before_protected_rows_loads_with_none(tmp_path):
    buf = ReplayBuffer(4, image_size=4)
    for k in range(4):
        _add(buf, k)
    buf.save(tmp_path / "r.npz")
    with np.load(tmp_path / "r.npz") as z:
        old = {k: z[k] for k in z.files if k != "protected"}
    np.savez(tmp_path / "old.npz", **old)
    back = ReplayBuffer(4, image_size=4)
    back.load(tmp_path / "old.npz")
    assert back.protected == 0 and back.pos == 0 and _add(back, 9) == 0


def test_read_transitions_returns_the_saved_rows(tmp_path):
    buf = ReplayBuffer(6, image_size=4)
    buf.load_protected(_arrays(2))
    _add(buf, 0)
    buf.save(tmp_path / "r.npz")
    tr = ReplayBuffer.read_transitions(tmp_path / "r.npz")
    assert set(tr) == set(ReplayBuffer.ARRAYS)
    assert all(np.array_equal(tr[k], getattr(buf, k)[:3]) for k in ReplayBuffer.ARRAYS)


# ---- the offset as the residual's delta -------------------------------------------------------------------------

CAP = np.array([0.0503, 0.0568, 0.0667, 0.0059, 0.0095, 0.0117, 0.1498])  # run 1's cap (train log, env units)


def test_offset_delta_is_step19s_offset_over_the_cap_with_no_gripper():
    from noise_reachability.action_offset import make_offset
    for j in range(30):
        d = t.offset_delta(j, CAP)
        off = make_offset(t.COLLECT_OFFSET_ID_BASE + j, 1.0).astype(np.float64)
        assert d.dtype == np.float32 and d.shape == (7,) and d[6] == 0.0
        assert np.all(np.abs(d) <= 1.0)
        inside = np.abs(off[:6]) <= CAP[:6]
        assert np.allclose(d[:6][inside], (off[:6] / CAP[:6])[inside], atol=1e-6)
        assert np.all(d[:6][~inside] == np.sign(off[:6][~inside]))
        # Executed through apply_residual it adds the offset itself on every arm dimension inside the cap.
        executed = apply_residual(np.zeros(7, np.float32), d, CAP.astype(np.float32))
        assert np.allclose(executed[:6][inside], off[:6][inside], atol=1e-6)
    assert np.array_equal(t.offset_delta(4, CAP), t.offset_delta(4, CAP))
    assert not np.array_equal(t.offset_delta(4, CAP), t.offset_delta(5, CAP))
    assert not np.any(t.offset_delta(4, CAP, scale=0.0))
    assert np.allclose(t.offset_delta(4, CAP, scale=0.5)[:6],
                       np.clip(make_offset(t.COLLECT_OFFSET_ID_BASE + 4, 0.5)[:6] / CAP[:6], -1, 1), atol=1e-6)
    with pytest.raises(ValueError):
        t.offset_delta(0, CAP[:6])
    with pytest.raises(ValueError):
        t.offset_delta(0, np.r_[CAP[:6], 0.0])


def test_most_matched_offsets_fit_the_cap():
    """README "Run 3": step 19's matched sizes are 0.33-0.8 of the cap on the arm dimensions, so most components
    are executed unclipped."""
    from noise_reachability.action_offset import ACTION_STD
    ratio = np.asarray(ACTION_STD[:6]) / CAP[:6]
    assert ratio.min() > 0.3 and ratio.max() < 0.81
    clipped = np.mean([np.abs(t.offset_delta(j, CAP)[:6]) == 1.0 for j in range(2000)])
    assert clipped < 0.15


# ---- selection and gate -----------------------------------------------------------------------------------------

def _row(success):
    return {"success": str(int(success))}


def test_qualifying_states_need_every_base_episode_recorded_and_failed():
    B = t.COLLECT_BASE_SEED
    rows = {(B + k, 10): _row(0) for k in range(3)}
    rows.update({(B + k, 11): _row(k == 2) for k in range(3)})
    rows.update({(B + k, 12): _row(0) for k in range(2)})  # one episode missing
    assert t.qualifying_states(rows, [10, 11, 12, 13], 3) == [10]
    assert t.qualifying_states(rows, [10, 12], 2) == [10, 12]


def test_select_seed_episodes_keeps_the_lowest_ids_per_state():
    O = t.COLLECT_OFFSET_SEED
    rows = {(O + j, 20): _row(j in (7, 2, 15, 9)) for j in range(20)}
    rows.update({(O + j, 11): _row(j == 19) for j in range(20)})
    rows.update({(O + j, 30): _row(0) for j in range(20)})
    assert t.select_seed_episodes(rows, 3) == [(11, 19), (20, 2), (20, 7), (20, 9)]
    assert t.select_seed_episodes(rows, 1) == [(11, 19), (20, 2)]


def test_seed_gate():
    assert t.seed_gate([(1, 0), (1, 1), (1, 2), (2, 0), (2, 5)], 5, 2)
    assert not t.seed_gate([(1, 0), (1, 1), (1, 2), (1, 3), (1, 4)], 5, 2)  # one state only
    assert not t.seed_gate([(1, 0), (1, 1), (2, 2), (2, 3)], 5, 2)  # too few


# ---- the fixed delta through make_actor -------------------------------------------------------------------------

def test_make_actor_fixed_delta_executes_and_records_the_same_delta_each_step():
    from test_vla_core_rl import FakeLiberoEnv
    from vla_core.evaluation import run_episode

    base, ref, cap = FakeBase(10), FakeBase(10), CAP.astype(np.float32)
    delta, seen, executed = t.offset_delta(3, CAP), [], []
    choose = t.make_actor(base, "task", None, "cpu", cap, SIZE, False, fixed_delta=delta, chunk_len=10,
                          record=lambda *a: seen.append(a))
    run_episode(FakeLiberoEnv(), 12, 0, lambda obs: executed.append(choose(obs)) or executed[-1], 13)
    for k, a in enumerate(executed):
        b, _ = ref.act({"t": k}, "task")
        assert np.array_equal(a, apply_residual(b, delta, cap))
    assert len(seen) == 13 and all(np.array_equal(s[3], delta) for s in seen)
    assert [s[4] for s in seen] == [k % 10 for k in range(13)]
    with pytest.raises(ValueError):
        t.make_actor(base, "task", None, "cpu", cap, SIZE, False, fixed_delta=delta)


def test_make_actor_without_head_or_fixed_delta_is_still_the_base_policy():
    base, ref = FakeBase(10), FakeBase(10)
    choose = t.make_actor(base, "task", None, "cpu", 0.0, 0, True)
    for k in range(12):
        assert np.array_equal(choose({"t": k}), ref.act({"t": k}, "task")[0])


# ---- collection, manifest and seeded training ---------------------------------------------------------------------

class CollectEnv:
    """Succeeds at step 4 when ``wins(init_state, episode seed)``; records every reset (init state, seed)."""

    task_description = "put the thing in the place"

    def __init__(self, wins):
        self.wins, self.resets, self.closed, self.init_state_id = wins, [], False, 0

    def reset(self, seed=None):
        self.resets.append((self.init_state_id, seed))
        self.t, self.ok = 0, self.wins(self.init_state_id, seed // 1000)
        return {"t": 0}, {}

    def step(self, action):
        self.t += 1
        success = self.ok and self.t >= 4
        return {"t": self.t}, float(success), success, False, {"is_success": success}

    def close(self):
        self.closed = True


def default_wins(i, s):
    """Base always wins on 10 and 11 and never elsewhere; offsets win on 12 for ids 1, 3, 4, 8 and on 13 for id 5."""
    if s < t.COLLECT_OFFSET_SEED:
        return i in (10, 11)
    j = s - t.COLLECT_OFFSET_SEED
    return (i == 12 and j in (1, 3, 4, 8)) or (i == 13 and j == 5)


def _setup(monkeypatch, wins=default_wins):
    envs = []

    def setup(args, hard_reset):
        envs.append(CollectEnv(wins))
        envs[-1].hard_reset = hard_reset
        return envs[-1], FakeBase(10), "cpu"

    monkeypatch.setattr(t, "setup", setup)
    return envs


def _collect_args(folder, *extra):
    return t.parse_args(["--collect_seeds", "--collect_states", "10-14", "--collect_offset_ids", "10", "--max_steps",
                         "6", "--residual_image_size", str(SIZE), "--checkpoint_dir", str(folder), *extra])


def test_collect_runs_offsets_only_on_states_the_base_always_fails(tmp_path, monkeypatch):
    envs = _setup(monkeypatch)
    assert t.collect_seeds(_collect_args(tmp_path)) == 0
    env = envs[0]
    assert env.closed and env.hard_reset is False  # soft resets, as training
    base = [(i, s) for i, s in env.resets if s // 1000 < t.COLLECT_OFFSET_SEED]
    offs = [(i, s) for i, s in env.resets if s // 1000 >= t.COLLECT_OFFSET_SEED]
    assert base == [(i, episode_seed(t.COLLECT_BASE_SEED + k, i)) for i in range(10, 15) for k in range(3)]
    assert offs == [(i, episode_seed(t.COLLECT_OFFSET_SEED + j, i)) for i in (12, 13, 14) for j in range(10)]
    files = sorted(p.name for p in (tmp_path / "seeds").iterdir())
    assert files == ["state12_id001.npz", "state12_id003.npz", "state12_id004.npz", "state12_id008.npz",
                     "state13_id005.npz"]
    tr = ReplayBuffer.read_transitions(tmp_path / "seeds" / "state12_id003.npz")
    assert len(tr["reward"]) == 4 and tr["terminal"][:, 0].tolist() == [0, 0, 0, 1]
    assert tr["from_success"].all() and np.allclose(tr["reward"][:, 0], [-0.01, -0.01, -0.01, 21.0])
    cap = t.max_residual_per_dim(t.parse_args([]), [0.4] * 7)  # FakeBase's action std 0.4, float32 as collected
    assert np.array_equal(tr["delta"], np.repeat(t.offset_delta(3, cap)[None], 4, 0))
    assert tr["chunk_pos"][:, 0].tolist() == [0, 1, 2, 3]
    assert np.array_equal(tr["next_state"][:3], tr["state"][1:])
    rec = json.loads((tmp_path / "provenance.jsonl").read_text().splitlines()[0])
    assert rec["settings"]["collect_states_list"] == [10, 11, 12, 13, 14]
    assert np.allclose(rec["settings"]["max_residual"], cap)
    # A rerun finds everything recorded and runs nothing.
    assert t.collect_seeds(_collect_args(tmp_path)) == 0 and envs[1].resets == []


def test_collect_stops_at_the_time_limit_and_resumes_where_it_stopped(tmp_path, monkeypatch):
    envs = _setup(monkeypatch)
    now = [0.0]
    monkeypatch.setattr(t.time, "monotonic", lambda: now[0])
    real = t.make_actor

    def slow(*a, **k):  # every episode takes an hour on this clock
        now[0] += 3600.0
        return real(*a, **k)
    monkeypatch.setattr(t, "make_actor", slow)
    assert t.collect_seeds(_collect_args(tmp_path, "--time_limit_hours", "4.5")) == t.EXIT_MORE_EPISODES
    assert len(envs[0].resets) == 5 and envs[0].closed
    now[0] = 0.0
    assert t.collect_seeds(_collect_args(tmp_path)) == 0
    assert len(envs[1].resets) == 15 + 30 - 5


@pytest.mark.parametrize("hours, episodes", [(5.0, 6), (4.9999, 5)])
def test_collect_time_limit_boundary(tmp_path, monkeypatch, hours, episodes):
    """No new episode once more than the limit has passed: after five one-hour episodes, exactly 5 h have passed, so
    a 5 h limit allows a sixth and a limit just below 5 h does not. The clock does not start at 0."""
    envs = _setup(monkeypatch)
    now = [1000.0]
    monkeypatch.setattr(t.time, "monotonic", lambda: now[0])
    import vla_core.evaluation as ev
    real = ev.run_episode

    def slow(*a, **k):
        out = real(*a, **k)
        now[0] += 3600.0
        return out
    monkeypatch.setattr(ev, "run_episode", slow)
    assert t.collect_seeds(_collect_args(tmp_path, "--time_limit_hours", str(hours))) == t.EXIT_MORE_EPISODES
    assert len(envs[0].resets) == episodes


def test_collect_stores_a_success_on_the_last_step(tmp_path, monkeypatch):
    """A success at step max_steps fills the episode's buffer completely; nothing may wrap."""
    envs = []

    class LastStep(CollectEnv):
        def step(self, action):
            self.t += 1
            success = self.ok and self.t >= 6
            return {"t": self.t}, float(success), success, False, {"is_success": success}

    def setup(args, hard_reset):
        envs.append(LastStep(lambda i, s: s >= t.COLLECT_OFFSET_SEED and s - t.COLLECT_OFFSET_SEED == 0))
        return envs[-1], FakeBase(10), "cpu"
    monkeypatch.setattr(t, "setup", setup)
    assert t.collect_seeds(_collect_args(tmp_path, "--collect_states", "12", "--collect_offset_ids", "1")) == 0
    tr = ReplayBuffer.read_transitions(tmp_path / "seeds" / "state12_id000.npz")
    assert len(tr["reward"]) == 6 and tr["chunk_pos"][:, 0].tolist() == [0, 1, 2, 3, 4, 5]
    assert tr["terminal"][:, 0].tolist() == [0, 0, 0, 0, 0, 1]


def test_collect_refuses_evaluation_states_and_dense_shaping(tmp_path, monkeypatch):
    _setup(monkeypatch)
    with pytest.raises(SystemExit):
        t.collect_seeds(_collect_args(tmp_path, "--collect_states", "8-12"))
    with pytest.raises(SystemExit):
        t.collect_seeds(_collect_args(tmp_path, "--use_dense_shaping"))


def _collect_in_shards(root, monkeypatch, wins=default_wins):
    _setup(monkeypatch, wins)
    for k, states in enumerate(("10-11", "12", "13-14")):
        assert t.collect_seeds(_collect_args(root / f"shard_{k}", "--collect_states", states)) == 0


def test_finalize_merges_shards_into_a_manifest_and_applies_the_cap_and_gate(tmp_path, monkeypatch):
    _collect_in_shards(tmp_path, monkeypatch)
    args = t.parse_args(["--collect_finalize", "--collect_offset_ids", "10", "--checkpoint_dir", str(tmp_path)])
    assert t.finalize_seeds(args) == 0
    m = json.loads((tmp_path / t.SEED_MANIFEST).read_text())
    assert m["states"] == [10, 11, 12, 13, 14] and m["qualifying_states"] == [12, 13, 14]
    assert m["per_state"]["10"] == {"base": 3, "offset": 0, "offset_episodes": 0}
    assert m["per_state"]["12"] == {"base": 0, "offset": 4, "offset_episodes": 10}
    assert [(e["init_state"], e["offset_id"]) for e in m["episodes"]] == [(12, 1), (12, 3), (12, 4), (13, 5)]
    assert m["episodes"][0]["file"] == "shard_1/seeds/state12_id001.npz"
    assert m["transitions"] == 16 and m["gate"] == {"min_episodes": 5, "min_states": 2, "passed": False}
    args = t.parse_args(["--collect_finalize", "--collect_offset_ids", "10", "--seed_min_episodes", "4",
                         "--checkpoint_dir", str(tmp_path)])
    t.finalize_seeds(args)
    assert json.loads((tmp_path / t.SEED_MANIFEST).read_text())["gate"]["passed"]


@pytest.mark.parametrize("field", ["from_success", "terminal"])
def test_finalize_refuses_a_stored_file_that_is_not_a_whole_success(tmp_path, monkeypatch, field):
    _collect_in_shards(tmp_path, monkeypatch)
    f = tmp_path / "shard_1" / "seeds" / "state12_id003.npz"
    with np.load(f) as z:
        d = {k: z[k].copy() for k in z.files}
    d[field][0 if field == "from_success" else -1] = 0
    np.savez(f, **d)
    args = t.parse_args(["--collect_finalize", "--collect_offset_ids", "10", "--checkpoint_dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="not a successful episode"):
        t.finalize_seeds(args)


def test_finalize_refuses_an_incomplete_collection(tmp_path, monkeypatch):
    _collect_in_shards(tmp_path, monkeypatch)
    args = t.parse_args(["--collect_finalize", "--collect_offset_ids", "11", "--checkpoint_dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        t.finalize_seeds(args)


def test_finalize_refuses_missing_base_episodes(tmp_path, monkeypatch):
    _collect_in_shards(tmp_path, monkeypatch)
    csv = tmp_path / "shard_0" / "collect_base.csv"
    csv.write_text("".join(csv.read_text().splitlines(keepends=True)[:-1]))  # drop state 11's last base episode
    args = t.parse_args(["--collect_finalize", "--collect_offset_ids", "10", "--checkpoint_dir", str(tmp_path)])
    with pytest.raises(SystemExit, match=r"base episodes missing on \[11\]"):
        t.finalize_seeds(args)


def test_finalize_refuses_episodes_on_states_not_planned(tmp_path, monkeypatch):
    _collect_in_shards(tmp_path, monkeypatch)
    with open(tmp_path / "shard_1" / "collect_offset.csv", "a") as f:
        f.write(f"6,{t.COLLECT_OFFSET_SEED + 3},30,1,4\n")
    args = t.parse_args(["--collect_finalize", "--collect_offset_ids", "10", "--checkpoint_dir", str(tmp_path)])
    with pytest.raises(SystemExit, match=r"unplanned states \[30\]"):
        t.finalize_seeds(args)


def test_finalize_refuses_a_state_collected_twice(tmp_path, monkeypatch):
    _collect_in_shards(tmp_path, monkeypatch)
    assert t.collect_seeds(_collect_args(tmp_path / "shard_9", "--collect_states", "12")) == 0
    args = t.parse_args(["--collect_finalize", "--collect_offset_ids", "10", "--checkpoint_dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="more than one folder"):
        t.finalize_seeds(args)


def test_collect_and_finalize_without_base_episodes(tmp_path, monkeypatch):
    """--collect_base_episodes 0 (the local smoke run): every state qualifies and no collect_base.csv exists."""
    _setup(monkeypatch)
    assert t.collect_seeds(_collect_args(tmp_path / "s", "--collect_states", "12-13", "--collect_base_episodes",
                                         "0")) == 0
    args = t.parse_args(["--collect_finalize", "--collect_offset_ids", "10", "--collect_base_episodes", "0",
                         "--seed_min_episodes", "1", "--checkpoint_dir", str(tmp_path)])
    assert t.finalize_seeds(args) == 0
    m = json.loads((tmp_path / t.SEED_MANIFEST).read_text())
    assert m["qualifying_states"] == [12, 13] and len(m["episodes"]) == 4 and m["gate"]["passed"]


def _manifest(tmp_path, monkeypatch, min_episodes="4"):
    root = tmp_path / "collect"
    _collect_in_shards(root, monkeypatch)
    t.finalize_seeds(t.parse_args(["--collect_finalize", "--collect_offset_ids", "10", "--seed_min_episodes",
                                   min_episodes, "--checkpoint_dir", str(root)]))
    return root / t.SEED_MANIFEST


def test_load_seed_replay_concatenates_the_kept_episodes_and_checks_them(tmp_path, monkeypatch):
    path = _manifest(tmp_path, monkeypatch)
    arrays, summary = t.load_seed_replay(path, range(10))
    assert len(arrays["reward"]) == 16 and summary["episodes"] == 4 and summary["transitions"] == 16
    assert summary["states"] == [12, 13] and arrays["terminal"][:, 0].sum() == 4
    with pytest.raises(SystemExit):
        t.load_seed_replay(path, [13])  # seed states among the evaluation states
    f = path.parent / json.loads(path.read_text())["episodes"][1]["file"]
    f.write_bytes(f.read_bytes() + b"x")
    with pytest.raises(SystemExit):
        t.load_seed_replay(path, range(10))


def test_load_seed_replay_refuses_a_failed_gate(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        t.load_seed_replay(_manifest(tmp_path, monkeypatch, min_episodes="5"), range(10))


def test_load_seed_replay_refuses_a_manifest_without_episodes(tmp_path, monkeypatch):
    path = _manifest(tmp_path, monkeypatch)
    m = json.loads(path.read_text())
    m["episodes"], m["gate"]["passed"] = [], True
    path.write_text(json.dumps(m))
    with pytest.raises(SystemExit, match="no seed episodes"):
        t.load_seed_replay(path, range(10))


def _train_args(folder, *extra):
    return t.parse_args(["--num_episodes", "3", "--max_steps", "3", "--preflight_episodes", "0", "--batch_size", "4",
                         "--buffer_size", "50", "--residual_image_size", str(SIZE), "--checkpoint_dir",
                         str(folder), "--resume_training", *extra])


def _patch_train(monkeypatch):
    import sac_residual
    monkeypatch.setattr(signal, "signal", lambda s, h: None)
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setattr(sac_residual, "HeadConfig", functools.partial(HeadConfig, pretrained_vision=False))


def test_train_starts_from_the_seeded_replay_and_keeps_it(tmp_path, monkeypatch):
    path = _manifest(tmp_path, monkeypatch)
    seeds, _ = t.load_seed_replay(path, range(10))
    _patch_train(monkeypatch)
    _setup(monkeypatch, wins=lambda i, s: False)
    sampled = []
    real_sample = ReplayBuffer.sample

    def spy(self, *a, **k):
        sampled.append((len(self), self.n_success()))
        return real_sample(self, *a, **k)
    monkeypatch.setattr(ReplayBuffer, "sample", spy)
    run = tmp_path / "run"
    assert t.train(_train_args(run, "--seed_replay", str(path), "--num_episodes", "2")) == 0
    # The first update comes at the first step, before its transition is stored: the seeds alone, all flagged.
    assert sampled[0] == (16, 16) and sampled[-1] == (16 + 5, 16)
    buf = ReplayBuffer(50 + 16, SIZE)
    buf.load(run / "replay_buffer.npz")
    assert buf.capacity == 66 and buf.protected == 16 and buf.size == 16 + 6
    assert all(np.array_equal(getattr(buf, k)[:16], seeds[k]) for k in seeds)
    ck = torch.load(run / "latest_checkpoint.pt", weights_only=False)
    assert ck["run_config"]["seed_replay"]["transitions"] == 16
    # Resumed: the seeds are not loaded twice.
    assert t.train(_train_args(run, "--seed_replay", str(path))) == 0
    buf = ReplayBuffer(66, SIZE)
    buf.load(run / "replay_buffer.npz")
    assert buf.protected == 16 and buf.size == 16 + 9
    # Resumed with another seed setting, or none: refused.
    with pytest.raises(SystemExit):
        t.train(_train_args(run, "--num_episodes", "4"))


def test_train_without_seed_replay_records_none(tmp_path, monkeypatch):
    _patch_train(monkeypatch)
    _setup(monkeypatch, wins=lambda i, s: False)
    assert t.train(_train_args(tmp_path, "--num_episodes", "1")) == 0
    ck = torch.load(tmp_path / "latest_checkpoint.pt", weights_only=False)
    assert ck["run_config"]["seed_replay"] is None


# ---- provenance: residual-RL and offset code count for the dirty flag ----------------------------------------------

@pytest.mark.parametrize("folder", ["rl_based_tuning", "noise_reachability"])
def test_a_changed_file_in_rl_or_offset_code_marks_the_run_dirty(tmp_path, folder):
    """Run 3 depends on rl_based_tuning/ and noise_reachability/action_offset.py; runs from a tree with changes there
    used to be recorded clean (vla_core.provenance.DEFAULT_TRACKED_PATHS lacked both)."""
    import subprocess

    from vla_core.provenance import git_state

    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True)
    git("init", "-q")
    (tmp_path / folder).mkdir()
    f = tmp_path / folder / "code.py"
    f.write_text("x = 1\n")
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "c")
    assert git_state(str(tmp_path))["git_dirty"] is False
    f.write_text("x = 2\n")
    assert git_state(str(tmp_path))["git_dirty"] is True


# ---- review of 1ea1f0a: settings, ids, clipped components, resumed content ----------------------------------------

def test_manifest_records_the_collection_settings_and_clipped_components(tmp_path, monkeypatch):
    path = _manifest(tmp_path, monkeypatch)
    m = json.loads(path.read_text())
    assert m["settings"]["task_id"] == 3 and m["settings"]["base_n_action_steps"] == 10
    assert np.allclose(m["settings"]["max_residual"], 0.06) and m["settings"]["residual_image_size"] == SIZE
    cap = t.max_residual_per_dim(t.parse_args([]), [0.4] * 7)
    for e in m["episodes"]:
        assert e["clipped_arm_dims"] == int((np.abs(t.offset_delta(e["offset_id"], cap)[:6]) == 1.0).sum())


def test_finalize_refuses_shards_run_with_other_settings(tmp_path, monkeypatch):
    _setup(monkeypatch)
    assert t.collect_seeds(_collect_args(tmp_path / "a", "--collect_states", "10-11")) == 0
    assert t.collect_seeds(_collect_args(tmp_path / "b", "--collect_states", "12",
                                         "--residual_scale_std", "0.2")) == 0
    args = t.parse_args(["--collect_finalize", "--collect_offset_ids", "10", "--checkpoint_dir", str(tmp_path)])
    with pytest.raises(SystemExit, match=r"different settings: \[.max_residual., .residual_scale_std.\]$"):
        t.finalize_seeds(args)


def test_finalize_refuses_offset_ids_other_than_0_to_n_minus_1(tmp_path, monkeypatch):
    _collect_in_shards(tmp_path, monkeypatch)
    f = tmp_path / "shard_1" / "collect_offset.csv"
    f.write_text(f.read_text().replace(f",{t.COLLECT_OFFSET_SEED + 9},12,", f",{t.COLLECT_OFFSET_SEED + 10},12,"))
    args = t.parse_args(["--collect_finalize", "--collect_offset_ids", "10", "--checkpoint_dir", str(tmp_path)])
    with pytest.raises(SystemExit, match=r"offset episodes missing on \[12\]"):
        t.finalize_seeds(args)


@pytest.mark.parametrize("flag, value", [("--residual_scale_std", "0.2"), ("--success_bonus", "10"),
                                         ("--task_id", "4")])
def test_train_refuses_a_seed_replay_collected_with_other_settings(tmp_path, monkeypatch, flag, value):
    path = _manifest(tmp_path, monkeypatch)
    _patch_train(monkeypatch)
    _setup(monkeypatch, wins=lambda i, s: False)
    with pytest.raises(SystemExit, match="other settings"):
        t.train(_train_args(tmp_path / "run", "--seed_replay", str(path), flag, value))


def test_check_seed_settings_accepts_the_collection_settings():
    args = t.parse_args([])
    cap = t.max_residual_per_dim(args, [0.4] * 7)
    settings = {k: getattr(args, k, None) for k in t.SEED_SETTING_KEYS}
    settings.update(max_residual=cap.tolist(), base_n_action_steps=10)
    t.check_seed_settings(settings, args, cap, 10)
    with pytest.raises(SystemExit, match="base_n_action_steps"):
        t.check_seed_settings(settings, args, cap, 5)


def test_train_refuses_a_resumed_replay_whose_protected_rows_changed(tmp_path, monkeypatch):
    path = _manifest(tmp_path, monkeypatch)
    _patch_train(monkeypatch)
    _setup(monkeypatch, wins=lambda i, s: False)
    run = tmp_path / "run"
    assert t.train(_train_args(run, "--seed_replay", str(path), "--num_episodes", "1")) == 0
    f = run / "replay_buffer.npz"
    with np.load(f) as z:
        d = {k: z[k].copy() for k in z.files}
    d["delta"][3] += 0.5
    np.savez(f, **d)
    with pytest.raises(SystemExit, match="protected rows"):
        t.train(_train_args(run, "--seed_replay", str(path)))
