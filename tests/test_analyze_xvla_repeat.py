"""noise_reachability/analyze_xvla_repeat.py on synthetic runs: grouping, the first difference, the counts, the three
readings and the refusals."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "noise_reachability"))
import analyze_xvla_repeat as r  # noqa: E402

REF = r.reference()


def trace(task, state, position, success, steps):
    return {"task_id": task, "seed": 71000 + task, "init_state": state, "position": position, "success": success, "steps": steps,
            "scene": {"body_pos": "b", "geom_pos": "g"}, "sim": [f"s{i}" for i in range(steps + 1)],
            "action": [f"a{i}" for i in range(steps)],
            "inference": [{"step": i, "images": {"image": "i", "image2": "j"}, "inputs": {"0": "x", "4": "y"},
                           "rng": ["r", "c"], "chunk": f"c{i}"} for i in range(0, steps, 10)]}


def provenance(job, **changes):
    return {"git_commit": "f" * 40, "git_dirty": False, "gpus": [r.x.GPU], "host": "vm", "numeric": {"cpu": "c"}, "control_mode": "absolute", "settings": {
        "task_id": job["task"], "init_states": job["states"], "seed": 71000 + job["task"], "probe": job["probe"],
        "n_action_steps": 10, "max_steps": 520, "rename_map": {}, "policy_path": f"/x/{r.x.POLICY_REVISION}"}, **changes}


def write_run(root, change=lambda name, t: None):
    """Every job, with run 1's outcomes (the rerun's 1/315 for 2/5); ``change(name, trace)`` edits a trace in place."""
    for name, job in r.JOBS.items():
        d = root / "runs" / name
        d.mkdir(parents=True)
        (d / "provenance.jsonl").write_text(json.dumps(provenance(job)) + "\n")
        for position, s in enumerate(r.states_of(job), 1):
            t = trace(job["task"], s, position, *REF[(job["task"], s)][-1])
            change(name, t)
            (d / f"trace_state{s}.json").write_text(json.dumps(t))
            if job["probe"]:
                (d / f"probe_state{s}.json").write_text(json.dumps([
                    {"step": i, "chunk_max_diff": [0.0] * 5, "image_max_diff": [0] * 5} for i in range(0, t["steps"], 10)]))
        (d / "done.json").write_text("{}")
    return root


def test_the_plan():
    count = {}
    for job in r.JOBS.values():
        for s in r.states_of(job) if not job["probe"] else []:
            count[(job["task"], s)] = count.get((job["task"], s), 0) + 1
    assert count == {(t, s): {(2, 5): 12}.get((t, s), 6 if t == 2 else 2) for t in (0, 1, 2, 3, 4, 6, 7) for s in range(6)}
    assert all(1 <= len(stage) <= 2 for stage in r.STAGES) and len(r.JOBS) == sum(map(len, r.STAGES))
    assert REF[r.FOCUS] == [(0, 520), (1, 315)] and set(REF) == set(count)


def test_all_identical_is_repeatable_here(tmp_path):
    text = r.report(write_run(tmp_path))
    assert "episodes: 114 of 42 states; non-repeats: 0 of 72 repeats = 0.0% (95% 0.0% to 5.0%" in text
    assert "  its non-repeats: 0 of 11 (95% 0.0% to 28.5%)" in text
    assert "first difference: none" in text and "outcomes that differ from run 1's: 0 of 42" in text
    assert ("probe, 64 inferences of 2/5 repeated in one process: chunk differs in 0 of 320 (largest 0); "
            "images differ in 0 of 320 (largest 0 of 255)") in text       # 2 probes x 32 inferences x 5
    assert text.rstrip().endswith("READING: repeatable here: run 1's event did not come back and stays unexplained")


def test_focus_state_may_match_either_of_run_1s_outcomes_but_not_another(tmp_path):
    def outcome(success, steps):
        def change(name, t):
            if (t["task_id"], t["init_state"]) == r.FOCUS:
                t.update(trace(2, 5, t["position"], success, steps))
        return change
    assert "READING: repeatable here" in r.report(write_run(tmp_path / "a", outcome(0, 520)))
    text = r.report(write_run(tmp_path / "b", outcome(1, 307)))
    assert "READING: repeatable within this run only" in text and "2/5 [(1, 307)]" in text


def test_non_repeats_are_counted_against_the_largest_group_and_located(tmp_path):
    def change(name, t):
        key = (t["task_id"], t["init_state"])
        if name == "alone_1" and key == (2, 5):                          # the first by name, but the odd one
            t.update(trace(2, 5, 1, 0, 520))
            for i in t["inference"][3:]:
                i["chunk"] += "x"
        if name == "task4_2" and key == (4, 1):
            t["inference"][2]["images"]["image2"] = "z"
    root = write_run(tmp_path, change)
    for name, moved in (("alone_1", 0.5), ("alone_2", 0.0)):
        chunk = np.ones((52, 1, 30, 20), dtype=np.float32)
        chunk[3, 0, 1, 2] += moved
        np.savez(root / "runs" / name / "trace_state5.npz", chunk=chunk)
    for name, value in (("task4_1", 9), ("task4_2", 250)):
        (tmp_path / "img" / name).mkdir(parents=True)
        image = np.zeros((40, 4, 4, 3), dtype=np.uint8)
        image[2, 1, 1, 0] = value                                       # one colour channel is enough
        image[2, 2, 2, :] = value // 250                                # one grey level counts
        np.savez(tmp_path / "img" / name / "images_state1.npz", image2=image)
    text = r.report(root, tmp_path / "img")
    assert "non-repeats: 2 of 72 repeats = 2.8% (95% 0.3% to 9.7%" in text and "first difference: model 1, rendering 1" in text
    assert ("2/5 alone_1 against alone_2: first difference in model at step 30; largest difference 0.5 in 1 of 600 values; "
            "success/steps 0/520 against 1/315") in text
    assert ("task 2 state 5 (run 1: failed at 520, rerun succeeded at 315): alone_1 0/520, alone_2 1/315, alone_3 1/315"
            in text)
    assert "  its non-repeats: 1 of 11 (95% 0.2% to 41.3%)" in text
    assert "4/1 task4_2 against task4_1: first difference in rendering at step 20 [image2]; image2: 2 pixels, largest difference 241 of 255" in text
    assert "outcomes that differ from run 1's: 1 of 42" in text and "READING: not repeatable" in text
    assert "size not available" in r.report(root)
    (tmp_path / "img" / "task4_2" / "images_state1.npz").unlink()         # one of the two images is gone
    assert "size not available" in r.report(root, tmp_path / "img")


def edit(path, value):
    def f(t):
        for k in path[:-1]:
            t = t[k]
        t[path[-1]] = value
    return f


@pytest.mark.parametrize("path, expected", [
    (("scene", "geom_pos"), ("scene", 0, "geom_pos")),
    (("sim", 0), ("reset", 0, "")),
    (("sim", 21), ("simulation", 21, "")),
    (("inference", 1, "images", "image"), ("rendering", 10, "image")),
    (("inference", 1, "inputs", "4"), ("preprocessing", 10, "4")),
    (("inference", 1, "rng"), ("random state", 10, "")),
    (("inference", 1, "chunk"), ("model", 10, "")),
    (("action", 10), ("action", 10, "")),
    (("action", 29), ("action", 29, "")),
    (("sim", 30), ("simulation", 30, "")),
])
def test_first_difference_names_the_stage(path, expected):
    p = trace(2, 5, 1, 1, 30)
    q = copy.deepcopy(p)
    assert r.first_difference(p, q) is None
    edit(path, ["other"])(q)
    assert r.first_difference(p, q) == expected == r.first_difference(q, p)
    for later in (("sim", 30), ("action", 29)):                          # what follows does not matter
        if expected[1] < 29:
            edit(later, "later")(q)
    assert r.first_difference(p, q) == expected


def test_order_within_one_step_and_a_different_length():
    p = trace(2, 5, 1, 1, 30)
    q = copy.deepcopy(p)
    for path in (("action", 10), ("inference", 1, "chunk"), ("inference", 1, "inputs", "0"), ("inference", 1, "images", "image"), ("sim", 10)):
        edit(path, "other")(q)
        assert r.first_difference(p, q)[0] == {"action": "action", "chunk": "model", "0": "preprocessing", "image": "rendering", 10: "simulation"}[
            path[-1] if path[0] != "action" else "action"]
    assert r.first_difference(p, trace(2, 5, 1, 1, 25)) == ("outcome", 25, "")


def test_a_probe_difference_alone_is_not_repeatable(tmp_path):
    root = write_run(tmp_path)
    path = root / "runs" / "probe_2" / "probe_state5.json"
    rows = json.loads(path.read_text())
    rows[4]["chunk_max_diff"][1] = 1e-7
    rows[5]["image_max_diff"][0] = 2
    path.write_text(json.dumps(rows))
    text = r.report(root)
    assert "chunk differs in 1 of 320 (largest 1e-07); images differ in 1 of 320 (largest 2 of 255)" in text
    assert "non-repeats: 0 of 72" in text and "READING: not repeatable" in text
    rows[0]["chunk_max_diff"].pop()
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="missing repeats"):
        r.report(root)
    path.write_text(json.dumps(rows[1:]))
    with pytest.raises(ValueError, match="incomplete"):
        r.report(root)


@pytest.mark.parametrize("chunk, image, odd, mismatched, start", [
    (0, 0, 0, [], "READING: repeatable here"), (0, 0, 0, ["x"], "READING: repeatable within"),
    (0, 0, 1, [], "READING: not"), (1, 0, 0, [], "READING: not"), (0, 1, 0, ["x"], "READING: not")])
def test_reading(chunk, image, odd, mismatched, start):
    assert r.reading(odd, {"chunk_differ": chunk, "image_differ": image}, mismatched).startswith(start)


def test_refusals(tmp_path):
    root = write_run(tmp_path)
    prov = root / "runs" / "alone_1" / "provenance.jsonl"
    good = prov.read_text()
    job = r.JOBS["alone_1"]

    def bad(match, text):
        prov.write_text(text)
        with pytest.raises(ValueError, match=match):
            r.report(root)
        prov.write_text(good)
    bad("dirty", json.dumps(provenance(job, git_dirty=True)))
    bad("GPUs", json.dumps(provenance(job, gpus=["Tesla T4"])))
    bad("control", json.dumps(provenance(job, control_mode="relative")))
    bad("commits", json.dumps(provenance(job, git_commit="0" * 40)))
    bad("2 machines", json.dumps(provenance(job, host="vm2")))
    bad("2 machines", json.dumps(provenance(job, numeric={"cpu": "d"})))
    bad("2 provenance records", good + good)
    for key, value in (("seed", 71003), ("max_steps", 800), ("n_action_steps", 30), ("probe", 5), ("init_states", "0-5"),
                       ("task_id", 3), ("rename_map", {"a": "b"}), ("policy_path", "/x/other")):
        rec = provenance(job)
        rec["settings"][key] = value
        bad("settings", json.dumps(rec))
    (root / "runs" / "_aborted_alone_1_session0").mkdir()                 # set aside by the notebook: ignored
    r.report(root)
    (root / "runs" / "extra").mkdir()
    with pytest.raises(ValueError, match="unexpected"):
        r.report(root)
    (root / "runs" / "extra").rmdir()
    path = root / "runs" / "alone_1" / "trace_state5.json"
    t = json.loads(path.read_text())
    for key, value, match in (("position", 6, "another episode"), ("init_state", 4, "another episode"),
                              ("sim", t["sim"][:-1], "incomplete"), ("action", t["action"][:-1], "incomplete"),
                              ("inference", t["inference"][:-1], "incomplete")):
        path.write_text(json.dumps({**t, key: value}))
        with pytest.raises(ValueError, match=match):
            r.report(root)
    path.write_text(json.dumps(t))
    (root / "runs" / "alone_1" / "done.json").unlink()
    with pytest.raises(ValueError, match="unfinished"):
        r.report(root)


def test_groups_and_the_command_line(tmp_path, capsys):
    a, b = trace(2, 5, 1, 1, 30), trace(2, 5, 1, 0, 30)
    assert r.groups({"c": a, "b": b, "a": a}) == [["a", "c"], ["b"]]
    assert r.groups({"b": a, "a": b}) == [["a"], ["b"]]
    write_run(tmp_path)
    assert r.main(["--root", str(tmp_path), "--out", str(tmp_path / "o.txt")]) == 0
    assert (tmp_path / "o.txt").read_text().strip() == capsys.readouterr().out.strip()
