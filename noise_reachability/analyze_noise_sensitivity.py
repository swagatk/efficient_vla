#!/usr/bin/env python3
"""How far does a different noise move the hand? README "X-VLA: how much does the noise move the actions?". Standard
library only.

    python3 -S noise_reachability/analyze_noise_sensitivity.py --root <run folder> --out noise_sensitivity_report.txt

<run folder>/<policy>/ for policy in POLICIES holds measure_noise_sensitivity.py's actions.jsonl, provenance.jsonl and
ended.jsonl. At every kept observation, per noise, the hand's measured position after k = 1..10 executed actions
(``hand``: the simulator restored to the kept state, the chunk executed). Spread s_k = sqrt(mean over x, y, z of the
sample variance across the noises), in mm; s = s_10. Reading on each policy's median and maximum s. Secondary: the
same spread of the commanded position (absolute: the target action[:3]; relative: the running sum of the deltas
scaled as robosuite's ``scale_action`` does), which overstates the motion under relative control (robosuite's OSC
re-references each delta to the measured hand position), so it is reported, not read.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_pi0_main import DIRTY_KEYS, _require  # noqa: E402

GPU = "NVIDIA L4"
LEROBOT_COMMIT = "b6ec006"
N_ACTION_STEPS = 10
TASKS = tuple(range(10))
INIT_STATE = 0
SEED_BASE = 71000
CAPTURE_STEPS = (0, 50, 150)
NOISE_IDS = tuple(range(32))
POLICIES = {   # name: (snapshot path suffix, control mode, rename map)
    "xvla": ("models--lerobot--xvla-libero/snapshots/8e6aeef01f634f5d3b5be4340328f19cc2c25a65", "absolute", {}),
    "pi05": ("models--lerobot--pi05_libero_finetuned_v044/snapshots/7152f13e34c6c115d808aea0e5d08aca74eac14b",
             "relative", {}),
    "smolvla": ("models--lerobot--smolvla_libero/snapshots/a24f1f380461b665158d52acd140152c79e8b36d", "relative",
                {"observation.images.image": "observation.images.camera1",
                 "observation.images.image2": "observation.images.camera2"}),
}
INSENSITIVE_MAX_MM = 1.0        # X-VLA's maximum s below this ...
INSENSITIVE_RATIO = 0.1         # ... and its median below this times the smaller of the others' medians
SENSITIVE_RATIO = 0.5           # X-VLA's median at least this times pi0.5's
MIN_REFERENCE_MM = 0.1          # pi0.5's and SmolVLA's medians must reach this, or the metric is not read


# ---- the metric ---------------------------------------------------------------------------------------------------

def scale(a6, scaling) -> list[float]:
    """robosuite ``Controller.scale_action`` on the 6 arm values: clip to the input range, then map to the output
    range."""
    out = []
    for i, v in enumerate(a6):
        lo_in, hi_in = scaling["input_min"][i], scaling["input_max"][i]
        lo_out, hi_out = scaling["output_min"][i], scaling["output_max"][i]
        v = min(max(v, lo_in), hi_in)
        out.append((v - (hi_in + lo_in) / 2.0) * abs(hi_out - lo_out) / abs(hi_in - lo_in) + (hi_out + lo_out) / 2.0)
    return out


def commanded(actions, control_mode: str, scaling, part=slice(0, 3)) -> list[list[float]]:
    """The commanded position (``part`` 0:3) or rotation (3:6) after each executed action of a chunk."""
    if control_mode == "absolute":
        return [list(a[part]) for a in actions]
    if control_mode != "relative":
        raise ValueError(f"control mode {control_mode!r}")
    total, out = [0.0, 0.0, 0.0], []
    for a in actions:
        d = scale(a[:6], scaling)[part]
        total = [x + y for x, y in zip(total, d)]
        out.append(list(total))
    return out


def spread(points) -> float:
    """sqrt(mean over the coordinates of the sample variance across the points)."""
    if len(points) < 2:
        raise ValueError("a spread needs at least two noises")
    return math.sqrt(statistics.fmean(statistics.variance(c) for c in zip(*points)))


def observation(lines: list[dict]) -> dict:
    """The spreads at one observation from its lines (one per noise)."""
    mode = {r["control_mode"] for r in lines}
    if len(mode) != 1:
        raise ValueError(f"control modes {mode} at one observation")
    mode = mode.pop()
    n = {len(r["actions"]) for r in lines}
    if n != {N_ACTION_STEPS}:
        raise ValueError(f"{n} actions per chunk, expected {N_ACTION_STEPS}")
    if {len(r["hand"]) for r in lines} != {N_ACTION_STEPS}:
        raise ValueError(f"hand positions per chunk: {sorted({len(r['hand']) for r in lines})}")
    hashes = {r["obs_hash"] for r in lines}
    if len(hashes) != 1:
        raise ValueError(f"{len(hashes)} different kept states at one observation (a resumed run mixed two)")
    if [r.get("restore_repeats") for r in lines if "restore_repeats" in r] != [True]:
        raise ValueError("the restored simulator did not repeat the first noise's hand positions (or no check)")
    s_k = [1000.0 * spread([r["hand"][k] for r in lines]) for k in range(N_ACTION_STEPS)]
    cmd = [commanded(r["actions"], mode, r["scaling"])[-1] for r in lines]
    grip = any(len({r["actions"][k][6] > 0 for r in lines}) > 1 for k in range(N_ACTION_STEPS))
    return {"s_mm": s_k[-1], "s_max_mm": max(s_k), "cmd_mm": 1000.0 * spread(cmd), "gripper_disagree": grip}


# ---- reading the run ----------------------------------------------------------------------------------------------

def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in open(path)] if path.exists() else []


def check_provenance(root, policies=None) -> dict:
    """One clean commit on an L4 across ``policies`` (default POLICIES), each at its snapshot, control mode and rename
    map, with the protocol's settings."""
    policies = POLICIES if policies is None else policies
    records = {}
    for name, (snapshot, mode, rename) in policies.items():
        f = Path(root, name, "provenance.jsonl")
        rs = _jsonl(f)
        _require(bool(rs), f, "no provenance records")
        for r in rs:
            stg = r["settings"]
            flags = [r[k] for k in DIRTY_KEYS if k in r]
            _require(r.get("git_dirty") is False and flags and all(v is False for v in flags), f, "a dirty tree")
            _require(bool(r.get("gpus")) and all(g == GPU for g in r["gpus"]), f, f"GPUs {r.get('gpus')}")
            _require(str(stg["policy_path"]).rstrip("/").endswith(snapshot), f, f"policy {stg['policy_path']}")
            _require(r.get("control_mode") == mode, f, f"control_mode {r.get('control_mode')}")
            _require(stg.get("rename_map") == rename, f, f"rename_map {stg.get('rename_map')}")
            _require(stg["n_action_steps"] == N_ACTION_STEPS and stg["init_state"] == INIT_STATE
                     and stg["seed_base"] == SEED_BASE and stg["tasks"] == "0-9" and stg["noise_ids"] == "0-31"
                     and stg["capture_steps"] == "0,50,150", f, "settings")
            lr = (r.get("packages") or {}).get("lerobot")
            _require(isinstance(lr, dict) and str(lr.get("commit") or "").startswith(LEROBOT_COMMIT), f, f"lerobot {lr}")
        records[name] = rs
    commits = {r.get("git_commit") for rs in records.values() for r in rs}
    if len(commits) != 1 or None in commits:
        raise ValueError(f"provenance: commits {commits}")
    return {"records": sum(len(rs) for rs in records.values()), "commit": commits.pop()}


def policy_observations(d: Path, mode: str) -> dict:
    """{(task, step): spreads} of one policy; refuses a missing, duplicated or foreign noise, and an observation that
    is neither measured nor recorded as after the episode's end."""
    by: dict = {}
    for r in _jsonl(d / "actions.jsonl"):
        key = (r["task_id"], r["step"])
        if r["task_id"] not in TASKS or r["step"] not in CAPTURE_STEPS or r["init_state"] != INIT_STATE:
            raise ValueError(f"{d}: an unexpected line {key} state {r['init_state']}")
        if r["control_mode"] != mode:
            raise ValueError(f"{d}: control mode {r['control_mode']}, expected {mode}")
        ids = by.setdefault(key, {})
        if r["noise_id"] in ids:
            raise ValueError(f"{d}: noise {r['noise_id']} twice at {key}")
        ids[r["noise_id"]] = r
    ended = {(r["task_id"], r["step"]) for r in _jsonl(d / "ended.jsonl")}
    for t in TASKS:
        for s in CAPTURE_STEPS:
            if (t, s) in by and (t, s) in ended:
                raise ValueError(f"{d}: {(t, s)} both measured and recorded as after the end")
            if (t, s) not in by and (t, s) not in ended:
                raise ValueError(f"{d}: observation {(t, s)} missing; finish the run")
    out = {}
    for key, ids in sorted(by.items()):
        if set(ids) != set(NOISE_IDS):
            raise ValueError(f"{d}: {key} has {len(ids)} of {len(NOISE_IDS)} noises")
        out[key] = observation([ids[j] for j in NOISE_IDS])
    if (0, 0) not in out:
        raise ValueError(f"{d}: no step-0 observation of task 0")
    return out


def summary(obs: dict) -> dict:
    s = [o["s_mm"] for o in obs.values()]
    return {"observations": len(obs), "median_mm": statistics.median(s), "max_mm": max(s), "min_mm": min(s),
            "median_s_max_mm": statistics.median(o["s_max_mm"] for o in obs.values()),
            "median_cmd_mm": statistics.median(o["cmd_mm"] for o in obs.values()),
            "gripper_disagree": sum(o["gripper_disagree"] for o in obs.values()),
            "step0_median_mm": statistics.median(o["s_mm"] for (t, st), o in obs.items() if st == 0)}


def reading(sm: dict) -> str:
    x, p5, sv = sm["xvla"], sm["pi05"], sm["smolvla"]
    if p5["median_mm"] < MIN_REFERENCE_MM or sv["median_mm"] < MIN_REFERENCE_MM:
        return (f"not read: pi0.5's or SmolVLA's median spread is under {MIN_REFERENCE_MM} mm, so the metric does not "
                "show the noise effect known for them")
    ref = min(p5["median_mm"], sv["median_mm"])
    if x["max_mm"] < INSENSITIVE_MAX_MM and x["median_mm"] < INSENSITIVE_RATIO * ref:
        return ("X-VLA nearly noise-insensitive: X-VLA is closed for constant-noise reachability; written up, no P1")
    if x["median_mm"] >= SENSITIVE_RATIO * p5["median_mm"]:
        return ("X-VLA noise-sensitive: P1 may run, with check_step5a's threshold set for X-VLA from this measurement "
                "in its own commit")
    return "in between: reported; the user decides"


def analyse(root) -> dict:
    prov = check_provenance(root)
    per = {name: policy_observations(Path(root, name), mode) for name, (_, mode, _) in POLICIES.items()}
    sm = {name: summary(obs) for name, obs in per.items()}
    return {"provenance": prov, "summary": sm, "reading": reading(sm),
            "observations": {name: {f"{t}/{s}": o for (t, s), o in obs.items()} for name, obs in per.items()}}


def format_report(r: dict) -> str:
    lines = ['Noise sensitivity (README "X-VLA: how much does the noise move the actions?"): measured hand position '
             "after the 10 executed actions of a chunk, spread across 32 full noises",
             f"provenance: {r['provenance']['records']} records, commit {r['provenance']['commit']}"]
    for name, label in (("xvla", "X-VLA"), ("pi05", "pi0.5"), ("smolvla", "SmolVLA")):
        s = r["summary"][name]
        lines.append(f"{label}: {s['observations']} observations; spread s median {s['median_mm']:.3g} mm (min "
                     f"{s['min_mm']:.3g}, max {s['max_mm']:.3g}); at step 0 median {s['step0_median_mm']:.3g} mm; "
                     f"max over the chunk, median {s['median_s_max_mm']:.3g} mm; commanded (not read) median "
                     f"{s['median_cmd_mm']:.3g} mm; gripper disagrees at {s['gripper_disagree']} of "
                     f"{s['observations']}")
    lines.append(f"READING: {r['reading']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    r = analyse(args.root)
    text = format_report(r)
    if args.out:
        Path(args.out).write_text(text + "\n")
        Path(args.out + ".json").write_text(json.dumps(r, indent=1, default=str) + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
