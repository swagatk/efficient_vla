#!/usr/bin/env python3
"""README "Diagnostic: does X-VLA repeat an episode on the L4?": the test's jobs, and the comparison of their traces.

    python noise_reachability/analyze_xvla_repeat.py --root <run folder> [--images <folder>] --out xvla_repeat_report.txt

<run folder>/runs/<job>/ holds replay_trace.py's files. Runs of one (task, state) are grouped by their whole trace; every
run outside the largest group is a non-repeat, and is compared with that group to find the first thing that differs.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_xvla_p1 as x  # noqa: E402
from analyze_step7 import clopper_pearson  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCE = REPO_ROOT / "week6" / "xvla_third_vla" / "repeat_reference.csv"
FOCUS = (2, 5)                                   # failed in run 1's P1, succeeded at step 315 in its rerun
STILL_TASKS = (0, 1, 4, 6, 7)                    # nothing but the noise changes between draws
PROBE_N = 5
P1_ORDER = "0-5"


def seed(task: int) -> int:
    return 71000 + task


def _job(task: int, states: str, probe: int = 0) -> dict:
    return {"task": task, "states": states, "probe": probe}


# Stages run one after the other; the jobs of a stage run at the same time (two at once is how run 1 ran).
STAGES = [
    {"alone_1": _job(2, "5")}, {"alone_2": _job(2, "5")},
    {"p1order_1": _job(2, P1_ORDER)}, {"p1order_2": _job(2, P1_ORDER)},
    {"alone_3": _job(2, "5"), "alone_4": _job(2, "5")}, {"alone_5": _job(2, "5"), "alone_6": _job(2, "5")},
    {"p1order_3": _job(2, P1_ORDER), "p1order_4": _job(2, P1_ORDER)},
    {"p1order_5": _job(2, P1_ORDER), "task3_1": _job(3, P1_ORDER)},
    {"p1order_6": _job(2, P1_ORDER), "task3_2": _job(3, P1_ORDER)},
    *[{f"task{t}_1": _job(t, P1_ORDER), f"task{t}_2": _job(t, P1_ORDER)} for t in STILL_TASKS],
    {"probe_1": _job(2, "5", PROBE_N), "probe_2": _job(2, "5", PROBE_N)},
]
JOBS = {name: job for stage in STAGES for name, job in stage.items()}


def states_of(job: dict) -> list[int]:
    lo, hi = (job["states"].split("-") * 2)[:2]
    return list(range(int(lo), int(hi) + 1))


# ---- reading the run ----------------------------------------------------------------------------------------------

def check_provenance(root) -> str:
    """One commit, clean tree, one machine with an L4, X-VLA's settings and each job's own; every job finished. The commit."""
    commits, machines = set(), {}
    found = {p.name for p in Path(root, "runs").iterdir() if not p.name.startswith("_aborted_")}
    if found != set(JOBS):
        raise ValueError(f"runs: missing {sorted(set(JOBS) - found)}, unexpected {sorted(found - set(JOBS))}")
    for name, job in JOBS.items():
        d = Path(root, "runs", name)
        if not (d / "done.json").exists():
            raise ValueError(f"{name} is unfinished")
        records = [json.loads(q) for q in (d / "provenance.jsonl").read_text().splitlines()]
        if len(records) != 1:
            raise ValueError(f"{name}: {len(records)} provenance records; a job is one process")
        r, stg = records[0], records[0]["settings"]
        want = {"task_id": job["task"], "init_states": job["states"], "seed": seed(job["task"]), "probe": job["probe"],
                "n_action_steps": 10, "max_steps": x.MAX_STEPS, "rename_map": {}}
        wrong = {k: stg.get(k) for k, v in want.items() if stg.get(k) != v}
        if wrong or x.POLICY_REVISION not in stg["policy_path"]:
            raise ValueError(f"{name}: settings {wrong or stg['policy_path']}")
        if r["git_dirty"] or r["gpus"] != [x.GPU] or r["control_mode"] != "absolute":
            raise ValueError(f"{name}: dirty {r['git_dirty']}, GPUs {r['gpus']}, control {r['control_mode']}")
        commits.add(r["git_commit"])
        machines.setdefault(json.dumps([r["host"], r["numeric"]], sort_keys=True), []).append(name)
    if len(commits) != 1:
        raise ValueError(f"commits {commits}")
    if len(machines) != 1:                       # a difference between machines would pass for one between runs
        raise ValueError(f"the jobs ran on {len(machines)} machines: {machines}")
    return commits.pop()


def load_traces(root) -> dict[tuple[int, int], dict[str, dict]]:
    """{(task, state): {job: trace}} without the probes; refuses a trace of another episode or with holes."""
    out = {}
    for name, job in JOBS.items():
        for position, s in enumerate(states_of(job), 1):
            t = json.loads(Path(root, "runs", name, f"trace_state{s}.json").read_text())
            if (t["task_id"], t["seed"], t["init_state"], t["position"]) != (job["task"], seed(job["task"]), s, position):
                raise ValueError(f"{name}: trace_state{s}.json is of another episode")
            n = t["steps"]
            if len(t["sim"]) != n + 1 or len(t["action"]) != n or [q["step"] for q in t["inference"]] != list(range(0, n, 10)):
                raise ValueError(f"{name}: trace_state{s}.json is incomplete")
            if not job["probe"]:
                out.setdefault((job["task"], s), {})[name] = t
    return out


def reference(path=REFERENCE) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """Run 1's (success, steps) of each state: P1's, and the rerun's for the focus state."""
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if int(r["seed"]) != seed(int(r["task_id"])):
                raise ValueError(f"{path}: seed {r['seed']}")
            out.setdefault((int(r["task_id"]), int(r["init_state"])), []).append((int(r["success"]), int(r["steps"])))
    return out


# ---- comparing ----------------------------------------------------------------------------------------------------

def signature(t: dict) -> str:
    return json.dumps([t[k] for k in ("scene", "sim", "action", "inference", "success", "steps")], sort_keys=True)


def groups(runs: dict[str, dict]) -> list[list[str]]:
    """Runs with identical traces together, largest group first, ties by the first name."""
    by = {}
    for name in sorted(runs):
        by.setdefault(signature(runs[name]), []).append(name)
    return sorted(by.values(), key=lambda g: (-len(g), g[0]))


def first_difference(p: dict, q: dict) -> tuple[str, int, str] | None:
    """(cause, step, detail) of the first thing that differs, in the order in which it is computed; None if nothing does.

    ``step`` counts executed actions. The cause is the stage whose output differs while all recorded before it is equal."""
    if p["scene"] != q["scene"]:
        return "scene", 0, ",".join(sorted(k for k in {*p["scene"], *q["scene"]} if p["scene"].get(k) != q["scene"].get(k)))
    infer = [{i["step"]: i for i in t["inference"]} for t in (p, q)]
    for n in range(min(len(p["sim"]), len(q["sim"]))):
        if p["sim"][n] != q["sim"][n]:
            return ("simulation" if n else "reset"), n, ""
        if n in infer[0] and n in infer[1]:
            i, j = infer[0][n], infer[1][n]
            for key, cause in (("images", "rendering"), ("inputs", "preprocessing"), ("rng", "random state"), ("chunk", "model")):
                if i[key] != j[key]:
                    names = [k for k in i[key] if i[key][k] != j[key].get(k)] if isinstance(i[key], dict) else []
                    return cause, n, ",".join(names)
        if n < min(p["steps"], q["steps"]) and p["action"][n] != q["action"][n]:
            return "action", n, ""
    if (p["success"], p["steps"]) != (q["success"], q["steps"]):
        return "outcome", min(p["steps"], q["steps"]), ""
    return None


def size_of(root, images, a: str, b: str, state: int, cause: str, step: int) -> str:
    """How large the first difference is, from the arrays (the camera images stay on the Colab machine)."""
    if cause in ("simulation", "reset", "action", "model"):
        key, i = {"model": ("chunk", step // 10), "action": ("action", step)}.get(cause, ("sim", step))
        p, q = (np.load(Path(root, "runs", r, f"trace_state{state}.npz"))[key][i].astype(np.float64) for r in (a, b))
        return f"largest difference {np.abs(p - q).max():.3g} in {int((p != q).sum())} of {p.size} values"
    if cause == "rendering":
        files = [Path(images or "", r, f"images_state{state}.npz") for r in (a, b)]
        if images is None or not all(f.exists() for f in files):
            return "size not available (no images)"
        p, q = (np.load(f) for f in files)
        out = []
        for k in p.files:
            d = np.abs(p[k][step // 10].astype(int) - q[k][step // 10].astype(int))
            out.append(f"{k}: {int((d > 0).any(-1).sum())} pixels, largest difference {d.max()} of 255")
        return "; ".join(out)
    return ""


def probes(root) -> dict:
    """Same process, same inputs, same random state: how many repeats of the model and of the cameras differ."""
    out = {"inferences": 0, "chunk_repeats": 0, "chunk_differ": 0, "chunk_max": 0.0, "image_repeats": 0, "image_differ": 0,
           "image_max": 0}
    for name, job in JOBS.items():
        for s in states_of(job) if job["probe"] else []:
            rows = json.loads(Path(root, "runs", name, f"probe_state{s}.json").read_text())
            steps = json.loads(Path(root, "runs", name, f"trace_state{s}.json").read_text())["steps"]
            if [r["step"] for r in rows] != list(range(0, steps, 10)):
                raise ValueError(f"{name}: probe_state{s}.json is incomplete")
            for r in rows:
                if len(r["chunk_max_diff"]) != job["probe"] or len(r["image_max_diff"]) != job["probe"]:
                    raise ValueError(f"{name}: probe_state{s}.json has missing repeats")
                out["inferences"] += 1
                for kind in ("chunk", "image"):
                    d = r[f"{kind}_max_diff"]
                    out[f"{kind}_repeats"] += len(d)
                    out[f"{kind}_differ"] += sum(not v == 0 for v in d)      # a NaN counts as different
                    out[f"{kind}_max"] = max(out[f"{kind}_max"], *d)
    return out


def reading(odd: int, probe: dict, mismatched: list) -> str:
    """The README's three readings."""
    if odd or probe["chunk_differ"] or probe["image_differ"]:
        return "READING: not repeatable: X-VLA does not always repeat an episode on the L4"
    if mismatched:
        return "READING: repeatable within this run only: other outcomes than run 1's under the same seeds"
    return "READING: repeatable here: run 1's event did not come back and stays unexplained"


def report(root, images=None, ref_path=REFERENCE) -> str:
    commit = check_provenance(root)
    traces, ref = load_traces(root), reference(ref_path)
    if set(ref) != set(traces):
        raise ValueError("the reference file does not cover the test's states")
    lines = [f"X-VLA repeatability on the {x.GPU}, commit {commit}", ""]
    runs = sum(len(v) for v in traces.values())
    n, odd, causes, mismatched, detail = runs - len(traces), 0, {}, [], []
    for (t, s), by in sorted(traces.items()):
        g = groups(by)
        for name in [q for other in g[1:] for q in other]:
            odd += 1
            cause, step, what = first_difference(by[g[0][0]], by[name])
            causes[cause] = causes.get(cause, 0) + 1
            size = size_of(root, images, g[0][0], name, s, cause, step)
            detail.append(f"  {t}/{s} {name} against {g[0][0]}: first difference in {cause} at step {step}"
                          + (f" [{what[:200]}]" if what else "") + (f"; {size}" if size else "")
                          + f"; success/steps {by[name]['success']}/{by[name]['steps']} against "
                            f"{by[g[0][0]]['success']}/{by[g[0][0]]['steps']}")
        got = {(q["success"], q["steps"]) for q in by.values()}
        if (t, s) != FOCUS and got != set(ref[(t, s)]) or (t, s) == FOCUS and not (len(got) == 1 and got <= set(ref[FOCUS])):
            mismatched.append(f"{t}/{s} {sorted(got)} (run 1: {ref[(t, s)]})")
    lo, hi = clopper_pearson(odd, n)
    lines += [f"episodes: {runs} of {len(traces)} states; non-repeats: {odd} of {n} repeats = {odd / n:.1%} "
              f"(95% {lo:.1%} to {hi:.1%}, repeats taken as independent)"]
    lines += ["first difference: " + (", ".join(f"{k} {v}" for k, v in sorted(causes.items())) or "none")] + detail
    focus = traces[FOCUS]
    f_odd, f_n = len(focus) - len(groups(focus)[0]), len(focus) - 1
    f_lo, f_hi = clopper_pearson(f_odd, f_n)
    lines += ["", f"task {FOCUS[0]} state {FOCUS[1]} (run 1: failed at 520, rerun succeeded at 315): " + ", ".join(
        f"{k} {v['success']}/{v['steps']}" for k, v in sorted(focus.items())),
              f"  its non-repeats: {f_odd} of {f_n} (95% {f_lo:.1%} to {f_hi:.1%})"]
    lines += [f"outcomes that differ from run 1's: {len(mismatched)} of {len(traces)} states"] + [f"  {q}" for q in mismatched]
    p = probes(root)
    lines += ["", f"probe, {p['inferences']} inferences of {FOCUS[0]}/{FOCUS[1]} repeated in one process: chunk differs in "
              f"{p['chunk_differ']} of {p['chunk_repeats']} (largest {p['chunk_max']:.3g}); images differ in "
              f"{p['image_differ']} of {p['image_repeats']} (largest {p['image_max']} of 255)"]
    return "\n".join(lines + ["", reading(odd, p, mismatched)]) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--images", help="replay_trace.py's --images_dir parent, for the size of an image difference")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    text = report(args.root, args.images)
    Path(args.out).write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
