"""measure_noise_sensitivity.py and analyze_noise_sensitivity.py (README "X-VLA: how much does the noise move the
actions?"): the metric by hand, robosuite's scaling, the reading at its edges, refusals, and the episode program's
helpers on fakes (CPU only)."""
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_noise_sensitivity as a  # noqa: E402
import measure_noise_sensitivity as m  # noqa: E402

OSC = {"input_min": [-1.0] * 6, "input_max": [1.0] * 6, "output_min": [-0.05] * 3 + [-0.5] * 3,
       "output_max": [0.05] * 3 + [0.5] * 3}


# ---- the metric by hand -------------------------------------------------------------------------------------------

def test_scale_is_robosuites_scale_action():
    from robosuite.controllers.base_controller import Controller

    c = SimpleNamespace(action_scale=None, **{k: np.array(v) for k, v in OSC.items()})
    rng = np.random.default_rng(0)
    for _ in range(20):
        v = rng.uniform(-1.5, 1.5, 6)
        assert np.allclose(a.scale(list(v), OSC), Controller.scale_action(c, v), atol=1e-15)
    odd = {"input_min": [0.0] * 6, "input_max": [2.0] * 6, "output_min": [1.0] * 6, "output_max": [3.0] * 6}
    c = SimpleNamespace(action_scale=None, **{k: np.array(v) for k, v in odd.items()})
    assert np.allclose(a.scale([0.5, 3, -1, 1, 2, 0], odd), Controller.scale_action(c, np.array([0.5, 3, -1, 1, 2, 0])))


def test_commanded_positions_by_hand():
    acts = [[1.0, 0.0, -0.5, 0, 0, 0, 1], [0.5, 2.0, 0.0, 0, 0, 0, 1]]
    # relative: 1 -> 0.05 m; 2 is clipped to 1
    assert np.allclose(a.commanded(acts, "relative", OSC), [[0.05, 0.0, -0.025], [0.075, 0.05, -0.025]])
    assert a.commanded(acts, "absolute", OSC) == [[1.0, 0.0, -0.5], [0.5, 2.0, 0.0]]
    with pytest.raises(ValueError, match="control mode"):
        a.commanded(acts, "delta", OSC)


def test_spread_by_hand():
    # x: 0, 2 (sample var 2); y: 0, 0; z: 1, 3 (2) -> sqrt(mean(2, 0, 2)) = sqrt(4/3)
    assert math.isclose(a.spread([[0, 0, 1], [2, 0, 3]]), math.sqrt(4 / 3))
    with pytest.raises(ValueError, match="two noises"):
        a.spread([[0, 0, 0]])


def chunk(offset_m, grip=1.0, n=10):
    """Absolute targets offset by ``offset_m`` in x."""
    return [[0.4 + offset_m, 0.1, 0.9, 3.0, 0.0, 0.0, grip] for _ in range(n)]


def obs(lines, hash_="h0"):
    """a.observation on ``lines`` completed as measure_noise_sensitivity.py writes them: hand positions (default: the
    commanded ones), one state hash, the restore check on the first line."""
    for i, r in enumerate(lines):
        r.setdefault("hand", a.commanded(r["actions"], r["control_mode"], r["scaling"]))
        r.setdefault("obs_hash", hash_)
        if i == 0:
            r.setdefault("restore_repeats", True)
    return a.observation(lines)


def test_observation_spreads_in_mm():
    lines = [{"control_mode": "absolute", "scaling": OSC, "actions": chunk(0.001 * (j % 2))} for j in range(32)]
    o = obs(lines)
    # x alternates 0 / 1 mm over 32 noises: sample variance 16*16/(32*31) mm^2 ... in metres
    var_x = statistics_var([0.001 * (j % 2) for j in range(32)])
    assert math.isclose(o["s_mm"], 1000 * math.sqrt(var_x / 3), rel_tol=1e-12)
    assert o["s_max_mm"] == pytest.approx(o["s_mm"]) and o["gripper_disagree"] is False
    lines[5]["actions"] = chunk(0.0, grip=-1.0)
    assert obs(lines)["gripper_disagree"] is True


def statistics_var(xs):
    mu = sum(xs) / len(xs)
    return sum((x - mu) ** 2 for x in xs) / (len(xs) - 1)


def test_relative_spread_grows_over_the_chunk():
    lines = [{"control_mode": "relative", "scaling": OSC,
              "actions": [[0.1 * (j % 2), 0, 0, 0, 0, 0, -1]] * 10} for j in range(32)]
    o = obs(lines)
    one = 1000 * math.sqrt(statistics_var([0.005 * (j % 2) for j in range(32)]) / 3)
    assert math.isclose(o["s_mm"], 10 * one, rel_tol=1e-9) and math.isclose(o["s_max_mm"], 10 * one, rel_tol=1e-9)


def test_observation_refusals():
    lines = [{"control_mode": "absolute", "scaling": OSC, "actions": chunk(0)} for _ in range(4)]
    lines[1]["control_mode"] = "relative"
    with pytest.raises(ValueError, match="control modes"):
        obs(lines)
    lines = [{"control_mode": "absolute", "scaling": OSC, "actions": chunk(0, n=9)} for _ in range(4)]
    with pytest.raises(ValueError, match="actions per chunk"):
        obs(lines)


# ---- a fake run ---------------------------------------------------------------------------------------------------

def prov(name, **kw):
    snapshot, mode, rename = a.POLICIES[name]
    r = {"git_commit": "c" * 40, "git_dirty": False, "git_dirty_noise_reachability": False, "gpus": ["NVIDIA L4"],
         "packages": {"lerobot": {"version": "0.6.2", "commit": "b6ec0060779550c0a157ae34feb89e0cf86012a8"}},
         "control_mode": mode,
         "settings": {"policy_path": f"/root/.cache/huggingface/hub/{snapshot}", "rename_map": rename,
                      "n_action_steps": 10, "tasks": "0-9", "init_state": 0, "seed_base": 71000,
                      "capture_steps": "0,50,150", "noise_ids": "0-31"}}
    r.update(kw)
    return r


def write_policy(root, name, mm, ended=(), skip=(), extra=None, prov_kw=None):
    """Every observation: x of noise j is mm/1000 * (j % 2) metres (absolute) or the equivalent relative delta."""
    d = Path(root, name)
    d.mkdir(parents=True, exist_ok=True)
    mode = a.POLICIES[name][1]
    (d / "provenance.jsonl").write_text(json.dumps(prov(name, **(prov_kw or {}))) + "\n")
    with open(d / "actions.jsonl", "w") as f:
        for t in range(10):
            for s in (0, 50, 150):
                if (t, s) in ended or (t, s) in skip:
                    continue
                for j in range(32):
                    x = mm / 1000 * (j % 2)
                    acts = chunk(x) if mode == "absolute" else [[x / 0.05 / 10, 0, 0, 0, 0, 0, 1]] * 10
                    line = {"task_id": t, "init_state": 0, "step": s, "noise_id": j, "control_mode": mode,
                            "scaling": OSC, "obs_hash": f"{t}/{s}", "actions": acts,
                            "hand": a.commanded(acts, mode, OSC)}
                    if j == 0:
                        line["restore_repeats"] = True
                    f.write(json.dumps(line) + "\n")
        for line in extra or []:
            f.write(json.dumps(line) + "\n")
    with open(d / "ended.jsonl", "w") as f:
        for t, s in ended:
            f.write(json.dumps({"task_id": t, "step": s, "rollout": {"success": True, "steps": 40}}) + "\n")
    return d


def s_of(mm):
    """s for write_policy's alternating pattern of amplitude mm."""
    return 1000 * math.sqrt(statistics_var([mm / 1000 * (j % 2) for j in range(32)]) / 3)


def run(tmp_path, x_mm, p_mm, s_mm, **kw):
    write_policy(tmp_path, "xvla", x_mm, **kw)
    write_policy(tmp_path, "pi05", p_mm)
    write_policy(tmp_path, "smolvla", s_mm)
    return a.analyse(tmp_path)


def test_known_spreads_and_report(tmp_path):
    r = run(tmp_path, 0.6, 20.0, 30.0, ended=((3, 150), (4, 50), (4, 150)))
    x, p = r["summary"]["xvla"], r["summary"]["pi05"]
    assert x["observations"] == 27 and p["observations"] == 30
    assert math.isclose(x["median_mm"], s_of(0.6)) and math.isclose(p["median_mm"], s_of(20.0), rel_tol=1e-9)
    assert r["reading"].startswith("X-VLA nearly noise-insensitive")
    text = a.format_report(r)
    assert "X-VLA: 27 observations" in text and "READING: X-VLA nearly noise-insensitive" in text


# edges: s_of is linear in mm, so ratios of mm are ratios of s
@pytest.mark.parametrize("x_mm, p_mm, s_mm, start", [
    (0.6, 20.0, 30.0, "X-VLA nearly noise-insensitive"),
    (0.6, 5.0, 30.0, "in between"),                      # median 0.6 >= 0.1 x 5 (the smaller reference)
    (0.49, 5.0, 30.0, "X-VLA nearly noise-insensitive"),  # 0.49 < 0.5
    (10.0, 20.0, 30.0, "X-VLA noise-sensitive"),          # 10 >= 0.5 x 20
    (9.9, 20.0, 30.0, "in between"),
    (0.06, 0.05, 30.0, "not read"),                       # pi0.5 under 0.1 mm of s
    (0.06, 30.0, 0.05, "not read"),
    (0.03, 0.4, 30.0, "X-VLA nearly noise-insensitive"),  # a reference of 0.4 mm is read now
])
def test_reading_edges(tmp_path, x_mm, p_mm, s_mm, start):
    assert run(tmp_path, x_mm, p_mm, s_mm)["reading"].startswith(start)


def test_insensitive_needs_the_maximum_under_1mm():
    sm = {"xvla": {"median_mm": 0.1, "max_mm": 1.0}, "pi05": {"median_mm": 20.0}, "smolvla": {"median_mm": 20.0}}
    assert a.reading(sm).startswith("in between")
    sm["xvla"]["max_mm"] = 0.999
    assert a.reading(sm).startswith("X-VLA nearly noise-insensitive")


def test_reading_thresholds_are_inclusive_where_stated():
    sm = {"xvla": {"median_mm": 10.0, "max_mm": 50.0}, "pi05": {"median_mm": 20.0}, "smolvla": {"median_mm": 0.1}}
    assert a.reading(sm).startswith("X-VLA noise-sensitive")        # >= 0.5 x pi0.5
    sm["smolvla"]["median_mm"] = 0.0999
    assert a.reading(sm).startswith("not read")                      # under 0.1 mm
    sm = {"xvla": {"median_mm": 0.2, "max_mm": 0.5}, "pi05": {"median_mm": 2.0}, "smolvla": {"median_mm": 3.0}}
    assert a.reading(sm).startswith("in between")                    # 0.2 is not < 0.1 x 2


def test_refusals(tmp_path):
    write_policy(tmp_path, "pi05", 20.0)
    write_policy(tmp_path, "smolvla", 20.0)
    write_policy(tmp_path, "xvla", 0.6, skip=((2, 50),))
    with pytest.raises(ValueError, match=r"\(2, 50\) missing"):
        a.analyse(tmp_path)
    write_policy(tmp_path, "xvla", 0.6, extra=[{"task_id": 0, "init_state": 0, "step": 0, "noise_id": 3,
                                                "control_mode": "absolute", "scaling": OSC, "actions": chunk(0)}])
    with pytest.raises(ValueError, match="noise 3 twice"):
        a.analyse(tmp_path)
    write_policy(tmp_path, "xvla", 0.6, extra=[{"task_id": 0, "init_state": 0, "step": 60, "noise_id": 3,
                                                "control_mode": "absolute", "scaling": OSC, "actions": chunk(0)}])
    with pytest.raises(ValueError, match="unexpected line"):
        a.analyse(tmp_path)
    write_policy(tmp_path, "xvla", 0.6, extra=[{"task_id": 0, "init_state": 0, "step": 0, "noise_id": 3,
                                                "control_mode": "relative", "scaling": OSC, "actions": chunk(0)}])
    with pytest.raises(ValueError, match="control mode relative"):
        a.analyse(tmp_path)


def test_a_partial_observation_is_refused(tmp_path):
    write_policy(tmp_path, "pi05", 20.0)
    write_policy(tmp_path, "smolvla", 20.0)
    d = write_policy(tmp_path, "xvla", 0.6)
    lines = (d / "actions.jsonl").read_text().splitlines()
    (d / "actions.jsonl").write_text("\n".join(lines[1:]) + "\n")          # noise 0 of (0, 0) gone
    with pytest.raises(ValueError, match="31 of 32 noises"):
        a.analyse(tmp_path)


def test_measured_and_ended_is_refused(tmp_path):
    write_policy(tmp_path, "pi05", 20.0)
    write_policy(tmp_path, "smolvla", 20.0)
    d = write_policy(tmp_path, "xvla", 0.6)
    (d / "ended.jsonl").write_text(json.dumps({"task_id": 1, "step": 50, "rollout": {}}) + "\n")
    with pytest.raises(ValueError, match="both measured"):
        a.analyse(tmp_path)


def test_no_step0_of_task0_is_refused(tmp_path):
    write_policy(tmp_path, "pi05", 20.0)
    write_policy(tmp_path, "smolvla", 20.0)
    write_policy(tmp_path, "xvla", 0.6, ended=((0, 0),))
    with pytest.raises(ValueError, match="no step-0"):
        a.analyse(tmp_path)


@pytest.mark.parametrize("kw, match", [
    ({"control_mode": "relative"}, "control_mode"),
    ({"gpus": ["Tesla T4"]}, "GPUs"),
    ({"gpus": ["NVIDIA L4", "Tesla T4"]}, "GPUs"),
    ({"git_dirty": True}, "dirty"),
    ({"git_dirty_noise_reachability": True}, "dirty"),
    ({"git_dirty_sfbc": True}, "dirty"),
    ({"packages": {"lerobot": {"commit": "0123456"}}}, "lerobot"),
    ({"git_commit": "d" * 40}, "commits"),
])
def test_provenance_refusals(tmp_path, kw, match):
    write_policy(tmp_path, "pi05", 20.0)
    write_policy(tmp_path, "smolvla", 20.0)
    write_policy(tmp_path, "xvla", 0.6, prov_kw=kw)
    with pytest.raises(ValueError, match=match):
        a.analyse(tmp_path)


@pytest.mark.parametrize("field, value", [("policy_path", "/x/models--lerobot--xvla-libero/snapshots/" + "0" * 40),
                                          ("rename_map", {"a": "b"}), ("n_action_steps", 30), ("init_state", 1),
                                          ("seed_base", 1000), ("tasks", "0-4"), ("noise_ids", "0-15"),
                                          ("capture_steps", "0,50")])
def test_settings_refusals(tmp_path, field, value):
    write_policy(tmp_path, "pi05", 20.0)
    write_policy(tmp_path, "smolvla", 20.0)
    r = prov("xvla")
    r["settings"][field] = value
    d = write_policy(tmp_path, "xvla", 0.6)
    (d / "provenance.jsonl").write_text(json.dumps(r) + "\n")
    with pytest.raises(ValueError):
        a.analyse(tmp_path)


def test_missing_provenance_is_refused(tmp_path):
    write_policy(tmp_path, "pi05", 20.0)
    write_policy(tmp_path, "smolvla", 20.0)
    d = write_policy(tmp_path, "xvla", 0.6)
    (d / "provenance.jsonl").unlink()
    with pytest.raises(ValueError, match="no provenance"):
        a.analyse(tmp_path)


def test_main_writes_report_and_json(tmp_path, capsys):
    write_policy(tmp_path, "xvla", 0.6)
    write_policy(tmp_path, "pi05", 20.0)
    write_policy(tmp_path, "smolvla", 30.0)
    out = tmp_path / "rep.txt"
    assert a.main(["--root", str(tmp_path), "--out", str(out)]) == 0
    assert out.read_text().startswith("Noise sensitivity")
    assert json.loads(Path(str(out) + ".json").read_text())["summary"]["xvla"]["observations"] == 30


# ---- the episode program's helpers --------------------------------------------------------------------------------

def test_capture_keeps_copies_at_the_asked_steps():
    kept = {}
    seen = []
    choose = m.capture_choose(lambda obs: seen.append(obs["i"]) or 0, {0, 2}, kept)
    for i in range(4):
        obs = {"i": i, "arr": np.array([i])}
        choose(obs)
        obs["arr"][0] = 99                       # a later change must not reach the kept copy
    assert sorted(kept) == [0, 2] and kept[0]["i"] == 0 and kept[2]["arr"][0] == 2 and seen == [0, 1, 2, 3]


def test_chunk_actions_resets_and_takes_n_actions():
    calls = []

    class FakeBase:
        def reset(self):
            calls.append("reset")

        def act(self, obs, task):
            calls.append(task)
            return np.arange(7, dtype=np.float32) + len(calls), obs

    out = m.chunk_actions(FakeBase(), {"o": 1}, "t", 10)
    assert calls[0] == "reset" and calls[1:] == ["t"] * 10 and len(out) == 10 and len(out[0]) == 7
    assert all(isinstance(v, float) for v in out[0])


def test_controller_scaling_reads_the_simulators_controller():
    c = SimpleNamespace(input_min=-1, input_max=1, output_min=np.array([-0.05] * 3 + [-0.5] * 3),
                        output_max=np.array([0.05] * 3 + [0.5] * 3))
    env = SimpleNamespace(_env=SimpleNamespace(robots=[SimpleNamespace(controller=c)]))
    assert m.controller_scaling(env) == OSC


def test_done_keys(tmp_path):
    p = tmp_path / "actions.jsonl"
    assert m.done_keys(p) == set()
    p.write_text(json.dumps({"task_id": 1, "step": 50, "noise_id": 3}) + "\n")
    assert m.done_keys(p) == {(1, 50, 3)}


def test_defaults_are_the_protocols():
    args = m.parse_args(["--policy_path", "p", "--output_dir", "o"])
    assert (args.n_action_steps, args.tasks, args.init_state, args.seed_base, args.capture_steps, args.noise_ids) == (
        10, "0-9", 0, 71000, "0,50,150", "0-31")


# ---- more known answers (mutation check) --------------------------------------------------------------------------

def test_spread_inside_the_chunk_and_at_its_end():
    # only the 4th target differs between noises: s (end of chunk) is 0, the maximum over the chunk is not
    lines = []
    for j in range(32):
        acts = chunk(0.0)
        acts[3] = chunk(0.002 * (j % 2))[0]
        lines.append({"control_mode": "absolute", "scaling": OSC, "actions": acts})
    o = obs(lines)
    assert o["s_mm"] == 0.0 and math.isclose(o["s_max_mm"], s_of(2.0), rel_tol=1e-9)
    # only the 9th differs: s is still 0 (the 10th is the end)
    lines[0]["actions"][3] = chunk(0.0)[0]
    for j, ln in enumerate(lines):
        ln["actions"][3] = chunk(0.0)[0]
        ln["actions"][8] = chunk(0.002 * (j % 2))[0]
    assert obs(lines)["s_mm"] == 0.0


def test_gripper_disagreement_at_one_step_and_at_zero():
    lines = [{"control_mode": "absolute", "scaling": OSC, "actions": chunk(0.0, grip=1.0)} for _ in range(32)]
    lines[7]["actions"][4] = lines[7]["actions"][4][:6] + [-1.0]       # one noise, one step
    assert obs(lines)["gripper_disagree"] is True
    lines = [{"control_mode": "relative", "scaling": OSC, "actions": [[0] * 6 + [-0.2]] * 10} for _ in range(32)]
    lines[3]["actions"] = [[0] * 6 + [0.0]] * 10                         # 0 is not a close command (robosuite: > 0)
    assert obs(lines)["gripper_disagree"] is False
    lines[3]["actions"] = [[0] * 6 + [0.01]] * 10
    assert obs(lines)["gripper_disagree"] is True


def test_summary_min_max_and_step0(tmp_path):
    obs = {(0, 0): {"s_mm": 1.0, "s_max_mm": 2.0, "cmd_mm": 0.1, "gripper_disagree": True},
           (1, 0): {"s_mm": 3.0, "s_max_mm": 3.0, "cmd_mm": 0.3, "gripper_disagree": False},
           (1, 50): {"s_mm": 10.0, "s_max_mm": 12.0, "cmd_mm": 0.2, "gripper_disagree": True}}
    s = a.summary(obs)
    assert (s["min_mm"], s["max_mm"], s["median_mm"], s["step0_median_mm"]) == (1.0, 10.0, 3.0, 2.0)
    assert (s["median_s_max_mm"], s["median_cmd_mm"], s["gripper_disagree"], s["observations"]) == (3.0, 0.2, 2, 3)


def test_reference_median_of_exactly_the_floor_is_read():
    assert a.MIN_REFERENCE_MM == 0.1
    sm = {"xvla": {"median_mm": 10.0, "max_mm": 50.0}, "pi05": {"median_mm": 0.1}, "smolvla": {"median_mm": 5.0}}
    assert a.reading(sm).startswith("X-VLA noise-sensitive")
    sm["pi05"]["median_mm"] = 0.0999
    assert a.reading(sm).startswith("not read")


# ---- measured hand positions (amended metric) ---------------------------------------------------------------------

def test_the_spread_is_the_hands_not_the_commanded():
    # relative: the commanded sum differs by 5 mm between noises, the hand by 1 mm (robosuite drops the unreached part)
    lines = []
    for j in range(32):
        acts = [[0.01 * (j % 2), 0, 0, 0, 0, 0, -1]] * 10                     # 0.5 mm a step commanded
        hand = [[0.4 + 0.0001 * (k + 1) * (j % 2), 0.1, 0.9] for k in range(10)]  # 0.1 mm a step reached
        lines.append({"control_mode": "relative", "scaling": OSC, "actions": acts, "hand": hand})
    o = obs(lines)
    assert math.isclose(o["s_mm"], s_of(1.0), rel_tol=1e-9) and math.isclose(o["cmd_mm"], s_of(5.0), rel_tol=1e-9)
    assert math.isclose(o["s_max_mm"], s_of(1.0), rel_tol=1e-9)


def test_hand_refusals():
    def lines():
        return [{"control_mode": "absolute", "scaling": OSC, "actions": chunk(0.001 * (j % 2))} for j in range(32)]
    x = lines()
    x[4]["obs_hash"] = "other"
    with pytest.raises(ValueError, match="2 different kept states"):
        obs(x)
    x = lines()
    x[0]["restore_repeats"] = False
    with pytest.raises(ValueError, match="did not repeat"):
        obs(x)
    x = lines()
    obs(x)
    del x[0]["restore_repeats"]
    with pytest.raises(ValueError, match="did not repeat"):
        a.observation(x)
    x = lines()
    x[3]["restore_repeats"] = True                                   # two checks: refused (the program writes one)
    with pytest.raises(ValueError, match="did not repeat"):
        obs(x)
    x = lines()
    x[2]["hand"] = a.commanded(x[2]["actions"], "absolute", OSC)[:9]
    with pytest.raises(ValueError, match="hand positions per chunk"):
        obs(x)


# ---- the restored simulator (amended metric) ----------------------------------------------------------------------

def test_ended_steps(tmp_path):
    p = tmp_path / "ended.jsonl"
    assert m.ended_steps(p, 4) == set()
    p.write_text("".join(json.dumps({"task_id": t, "step": s, "rollout": {}}) + "\n"
                         for t, s in ((4, 150), (4, 150), (4, 50), (5, 150))))
    assert m.ended_steps(p, 4) == {50, 150} and m.ended_steps(p, 5) == {150} and m.ended_steps(p, 0) == set()


def test_snapshot_hash_follows_state_and_grippers():
    w = np.ones(3)
    snap = {"state": np.arange(5.0), "warmstart": w, "grippers": [np.array([0.1, -0.1])]}
    same = {"state": np.arange(5.0), "warmstart": w.copy(), "grippers": [np.array([0.1, -0.1])], "timestep": 9}
    assert m.snapshot_hash(snap) == m.snapshot_hash(same)
    assert m.snapshot_hash(snap) != m.snapshot_hash(dict(snap, state=np.arange(5.0) + 1e-12))
    assert m.snapshot_hash(snap) != m.snapshot_hash(dict(snap, warmstart=w + 1e-12))
    assert m.snapshot_hash(snap) != m.snapshot_hash(dict(snap, grippers=[np.array([0.2, -0.1])]))


def test_hand_positions_steps_and_reads_the_updated_controller():
    steps = []

    class Ctrl:
        ee_pos = np.zeros(3)

        def update(self, force=False):
            assert force
            self.ee_pos = np.array([len(steps), 0.0, 0.5])

    env = SimpleNamespace(_env=SimpleNamespace(robots=[SimpleNamespace(controller=Ctrl())]))
    env.step = lambda act: steps.append(act)
    out = m.hand_positions(env, [[0.1] * 7, [0.2] * 7, [0.3] * 7])
    assert out == [[1.0, 0.0, 0.5], [2.0, 0.0, 0.5], [3.0, 0.0, 0.5]]
    assert [s.dtype for s in steps] == [np.float32] * 3 and steps[2][0] == np.float32(0.3)


def _restore_check(mode):
    """One reset (FAIL-004): 15 random steps, snapshot, 10 steps; restore and the same 10 steps repeat bit for bit;
    other actions do not; the snapshot's hash is unchanged by the excursions."""
    from vla_core.envs import libero_env_config, make_libero_env

    env = make_libero_env(libero_env_config(0, episode_length=100, control_mode=mode))
    try:
        env.reset(seed=0)
        rng = np.random.default_rng(0)
        base = np.array([0.4, 0.0, 1.0, 3.1, 0.0, 0.0]) if mode == "absolute" else np.zeros(6)

        def acts(n, scale):
            return [np.concatenate([base + scale * rng.uniform(-1, 1, 6), [rng.choice([-1.0, 1.0])]]) for _ in range(n)]

        for x in acts(15, 0.3):
            env.step(x.astype(np.float32))
        snap = m.sim_snapshot(env)
        key = m.snapshot_hash(snap)
        chunk_a, chunk_b = acts(10, 0.3), acts(10, 0.3)
        first = m.hand_positions(env, chunk_a)
        m.sim_restore(env, snap)
        assert m.hand_positions(env, chunk_a) == first
        m.sim_restore(env, snap)
        assert m.hand_positions(env, chunk_b) != first
        m.sim_restore(env, snap)
        assert m.snapshot_hash(m.sim_snapshot(env)) == key and env._env.env.timestep == snap["timestep"]
    finally:
        env.close()
    print("restore ok")


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["relative", "absolute"])
def test_restore_repeats_a_real_libero_simulator(mode):
    """_restore_check in a child process with headless EGL, CPU torch and the repo root on PYTHONPATH (FAIL-003)."""
    import os
    import subprocess

    repo = Path(__file__).resolve().parents[1]
    env = dict(os.environ, MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", PYTHONPATH=str(repo), CUDA_VISIBLE_DEVICES="",
               MUJOCO_EGL_DEVICE_ID=os.environ.get("MUJOCO_EGL_DEVICE_ID", "0"))
    code = f"import sys; sys.path.insert(0, {str(repo / 'tests')!r}); import test_noise_sensitivity as t; t._restore_check({mode!r})"
    r = subprocess.run([sys.executable, "-c", code], cwd=repo, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and "restore ok" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]
