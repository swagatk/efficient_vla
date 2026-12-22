#!/usr/bin/env python3
"""README "Diagnostic: how much does the noise move pi0's hand?": pi0's hand spread across 32 noises, measured as run 1
of "X-VLA: how much does the noise move the actions?" measured X-VLA, pi0.5 and SmolVLA, and reported beside them (run
1's committed files, sha256-checked, not rerun). Standard library only.

    python3 -S noise_reachability/analyze_noise_sensitivity_pi0.py --root <run folder> --out pi0_sensitivity_report.txt

<run folder>/pi0/ holds measure_noise_sensitivity.py's actions.jsonl, provenance.jsonl and ended.jsonl.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_noise_sensitivity as ns  # noqa: E402
from analyze_pi0_main import REPO_ROOT  # noqa: E402

PI0 = {"pi0": ("models--lerobot--pi0_libero_finetuned_v044/snapshots/45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f",
               "relative", {})}
RUN1 = REPO_ROOT / "week6" / "xvla_third_vla" / "noise_sensitivity_run1"
RUN1_SHA256 = {"xvla": "43d05998bd43605d0b999e983e10acba39e5a6fc62cd1466c774e7f001a89d04",
               "pi05": "23e002849319d8bc0f25623f40e18dce60397f582154f4bce56a7b87a01f5e41",
               "smolvla": "6d8193b1689e8f2afaafc93b8c6d44d019db11cd32f209fc8d616a661b71be90"}
LABELS = {"pi0": "pi0", "xvla": "X-VLA", "pi05": "pi0.5", "smolvla": "SmolVLA"}


def _check_sha(path: Path, want: str | None) -> None:
    if want is not None and hashlib.sha256(Path(path).read_bytes()).hexdigest() != want:
        raise ValueError(f"{path}: not the committed file")


def step0_hashes(d: Path) -> dict[int, str]:
    """{task: obs_hash} of the step-0 observations; refuses an observation with more than one hash."""
    out: dict = {}
    for r in ns._jsonl(Path(d) / "actions.jsonl"):
        if r["step"] == 0:
            if out.setdefault(r["task_id"], r["obs_hash"]) != r["obs_hash"]:
                raise ValueError(f"{d}: task {r['task_id']} step 0 has more than one state hash")
    return out


def run1(root=RUN1, sha=RUN1_SHA256) -> dict:
    """{policy: (observations, step-0 hashes)} of run 1's committed measurements."""
    out = {}
    for name, (_, mode, _) in ns.POLICIES.items():
        _check_sha(Path(root, name, "actions.jsonl"), None if sha is None else sha[name])
        out[name] = (ns.policy_observations(Path(root, name), mode), step0_hashes(Path(root, name)))
    return out


def reading(sm: dict) -> str:
    """The README's reading on pi0's median and maximum s against run 1's medians."""
    p0, p5, sv = sm["pi0"], sm["pi05"], sm["smolvla"]
    if p5["median_mm"] < ns.MIN_REFERENCE_MM or sv["median_mm"] < ns.MIN_REFERENCE_MM:
        return f"not read: pi0.5's or SmolVLA's median spread is under {ns.MIN_REFERENCE_MM} mm"
    if p0["median_mm"] >= ns.SENSITIVE_RATIO * p5["median_mm"]:
        return "pi0 noise-sensitive (median >= 0.5 x pi0.5's)"
    if p0["max_mm"] < ns.INSENSITIVE_MAX_MM and p0["median_mm"] < ns.INSENSITIVE_RATIO * min(p5["median_mm"],
                                                                                            sv["median_mm"]):
        return "pi0 nearly noise-insensitive (maximum < 1 mm, median < 0.1 x the smaller reference)"
    return "in between"


def analyse(root, run1_root=RUN1, sha=RUN1_SHA256) -> dict:
    prov = ns.check_provenance(root, policies=PI0)
    obs = ns.policy_observations(Path(root, "pi0"), PI0["pi0"][1])
    mine = step0_hashes(Path(root, "pi0"))
    ref = run1(run1_root, sha)
    theirs = ref["smolvla"][1]
    if any(h[1] != theirs for h in ref.values()):
        raise ValueError("run 1's policies disagree on the step-0 states")
    if mine != theirs:
        bad = sorted(t for t in set(mine) | set(theirs) if mine.get(t) != theirs.get(t))
        raise ValueError(f"pi0's step-0 states differ from run 1's on tasks {bad}: not the same observations")
    sm = {"pi0": ns.summary(obs)} | {name: ns.summary(o) for name, (o, _) in ref.items()}
    return {"provenance": prov, "summary": sm, "reading": reading(sm), "step0_same": len(mine),
            "observations": {f"{t}/{s}": o for (t, s), o in obs.items()}}


def format_report(r: dict) -> str:
    lines = ["pi0's noise sensitivity (README \"Diagnostic: how much does the noise move pi0's hand?\"): measured hand "
             "position after the 10 executed actions of a chunk, spread across 32 full noises; beside run 1",
             f"provenance: {r['provenance']['records']} records, commit {r['provenance']['commit']}; step-0 states equal "
             f"to run 1's on {r['step0_same']} of {len(ns.TASKS)} tasks"]
    for name in ("pi0", "xvla", "pi05", "smolvla"):
        s = r["summary"][name]
        lines.append(f"{LABELS[name]}{'' if name == 'pi0' else ' (run 1)'}: {s['observations']} observations; spread s "
                     f"median {s['median_mm']:.3g} mm (min {s['min_mm']:.3g}, max {s['max_mm']:.3g}); at step 0 median "
                     f"{s['step0_median_mm']:.3g} mm; commanded (not read) median {s['median_cmd_mm']:.3g} mm; gripper "
                     f"disagrees at {s['gripper_disagree']} of {s['observations']}")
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
