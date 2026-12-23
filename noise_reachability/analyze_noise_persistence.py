#!/usr/bin/env python3
"""README "Diagnostic: does a fixed noise move the hand the same way at every observation?": per policy, the persistent
share P of the noises' effect on the measured hand position (the part that is the same at every observation), against a
permutation null, Holm over the policies. Reads the committed noise-sensitivity measurements; no new episode. Standard
library only.

    python3 -S noise_reachability/analyze_noise_persistence.py --out persistence_report.txt [--pi0 <pi0 run folder>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_noise_sensitivity as ns  # noqa: E402
import analyze_noise_sensitivity_pi0 as ns0  # noqa: E402

N_PERM = 10_000
SEED = 0
ALPHA = 0.05
ARM = 6                                          # arm dimensions of an action (the 7th is the gripper)
FAMILY = ("xvla", "pi05", "smolvla")            # run 1's policies: Holm over these; pi0 is tested alone (README)
PI0_RUN = Path(__file__).resolve().parents[1] / "week6" / "pi0_second_vla" / "noise_sensitivity_run1"   # README: pi0, tested alone
PI0_SHA256 = "19ebef9d7245c3eeebdbd5deeea50cae07f9beb5b0e7e5c4463ea752206e499b"   # its committed actions.jsonl
STEP19_ACTION_STD = (0.0403, 0.0190, 0.0467, 0.0030, 0.0064, 0.0057)   # README step 19 (action_offset.ACTION_STD[:6])


def _check_sha(path: Path, want: str | None) -> None:
    if want is not None and hashlib.sha256(Path(path).read_bytes()).hexdigest() != want:
        raise ValueError(f"{path}: not the committed file")


def read_policy(d: Path, mode: str) -> dict:
    """{(task, step): [line of noise j for j in 0-31]}, after analyze_noise_sensitivity's checks (every observation's 32
    noises from one restored state)."""
    ns.policy_observations(Path(d), mode)        # refuses missing, duplicated or foreign noises, a bad restore
    by: dict = {}
    for r in ns._jsonl(Path(d) / "actions.jsonl"):
        by.setdefault((r["task_id"], r["step"]), {})[r["noise_id"]] = r
    return {key: [ids[j] for j in ns.NOISE_IDS] for key, ids in sorted(by.items())}


def deviations(obs: dict) -> list[list[list[float]]]:
    """d[o][j]: noise j's hand position after the last executed action minus the mean over the noises, in mm."""
    out = []
    for lines in obs.values():
        hands = [[1000.0 * v for v in r["hand"][-1]] for r in lines]
        mean = [sum(h[i] for h in hands) / len(hands) for i in range(3)]
        out.append([[h[i] - mean[i] for i in range(3)] for h in hands])
    return out


def normalise(d: list) -> tuple[list, int]:
    """e[o][j] = d[o][j] / RMS over j of |d[o][j]| (every observation the same weight); observations with no spread at
    all are left out. Returns (e, number left out)."""
    out, dropped = [], 0
    for row in d:
        rms = math.sqrt(sum(sum(x * x for x in v) for v in row) / len(row))
        if rms == 0:
            dropped += 1
            continue
        out.append([[x / rms for x in v] for v in row])
    return out, dropped


def persistent_share(d: list, perms: list[list[int]] | None = None) -> float:
    """P = sum_j |mean_o d[o][perm_o(j)]|^2 / mean_o sum_j |d[o][j]|^2 (perms: one permutation of the noises per
    observation; None = identity)."""
    n_obs, n_j = len(d), len(d[0])
    total = sum(sum(x * x for x in v) for row in d for v in row) / n_obs
    if total == 0:
        raise ValueError("no spread at all: P is undefined")
    num = 0.0
    for j in range(n_j):
        m = [0.0, 0.0, 0.0]
        for o in range(n_obs):
            v = d[o][j if perms is None else perms[o][j]]
            for i in range(3):
                m[i] += v[i] / n_obs
        num += sum(x * x for x in m)
    return num / total


def permutation_test(d: list, n_perm: int = N_PERM, seed: int = SEED) -> dict:
    """One-sided p of P against the noise labels permuted independently within each observation."""
    rng = random.Random(seed)
    obs = persistent_share(d)
    n_j = len(d[0])
    ge, null_sum = 0, 0.0
    for _ in range(n_perm):
        perms = []
        for _o in d:
            p = list(range(n_j))
            rng.shuffle(p)
            perms.append(p)
        x = persistent_share(d, perms)
        null_sum += x
        ge += x >= obs * (1 - 1e-12)             # a tie up to summation order counts against the observed share
    return {"P": obs, "p": (1 + ge) / (1 + n_perm), "null_mean": null_sum / n_perm, "n_perm": n_perm}


def mean_cosine(d: list) -> float:
    """Mean cosine between d[o][j] and d[o'][j] over observation pairs o < o' and noises j (zero vectors skipped)."""
    tot, n = 0.0, 0
    for j in range(len(d[0])):
        for o in range(len(d)):
            for q in range(o + 1, len(d)):
                a, b = d[o][j], d[q][j]
                na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
                if na and nb:
                    tot += sum(x * y for x, y in zip(a, b)) / (na * nb)
                    n += 1
    return tot / n if n else None


def action_shift(obs: dict) -> list[float]:
    """Per arm dimension: std over noises (ddof 1) of the mean over observations and executed steps of the action
    minus the mean over noises (environment units; README: like step 19's calibration, with the differences named)."""
    n_j = len(next(iter(obs.values())))
    per_j = [[0.0] * ARM for _ in range(n_j)]
    for lines in obs.values():
        k = len(lines[0]["actions"])
        means = [[sum(r["actions"][s][i] for s in range(k)) / k for i in range(ARM)] for r in lines]
        centre = [sum(m[i] for m in means) / n_j for i in range(ARM)]
        for j, m in enumerate(means):
            for i in range(ARM):
                per_j[j][i] += (m[i] - centre[i]) / len(obs)
    return [math.sqrt(sum(per_j[j][i] ** 2 for j in range(n_j)) / (n_j - 1)) for i in range(ARM)]


def holm(ps: dict) -> dict:
    """Holm-adjusted p per name (step-down, monotone, capped at 1)."""
    order = sorted(ps, key=lambda k: ps[k])
    out, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * ps[k]))
        out[k] = run
    return out


def load(pi0_root=None, run1_root=ns0.RUN1, sha=ns0.RUN1_SHA256, pi0_sha=PI0_SHA256) -> dict:
    """{policy: observations} of run 1 (sha256-checked) and, if given, pi0's run (its own checks, analyze_noise_
    sensitivity_pi0.analyse, step-0 states against run 1 included)."""
    out = {}
    for name, (_, mode, _) in ns.POLICIES.items():
        _check_sha(Path(run1_root, name, "actions.jsonl"), None if sha is None else sha[name])
        out[name] = read_policy(Path(run1_root, name), mode)
    if pi0_root is not None:
        _check_sha(Path(pi0_root, "pi0", "actions.jsonl"), pi0_sha)
        ns0.analyse(pi0_root, run1_root, sha)
        out["pi0"] = read_policy(Path(pi0_root, "pi0"), ns0.PI0["pi0"][1])
    return out


def analyse(data: dict, n_perm: int = N_PERM, seed: int = SEED) -> dict:
    per = {}
    for name, obs in data.items():
        d = deviations(obs)
        e, dropped = normalise(d)
        res = permutation_test(e, n_perm, seed)
        res.update({"observations": len(e), "left_out_no_spread": dropped, "P_spread_weighted": persistent_share(d),
                    "mean_cosine": mean_cosine(d)})
        if name == "smolvla":
            res["action_shift"] = action_shift(obs)
        per[name] = res
    adj = holm({k: v["p"] for k, v in per.items() if k in FAMILY})
    for k, v in per.items():
        v["p_holm"] = adj.get(k, v["p"])                     # outside run 1's family (pi0): tested alone
        v["reading"] = "a persistent component is shown" if v["p_holm"] < ALPHA else "not shown"
    return {"per_policy": per, "family": [k for k in FAMILY if k in per], "step19_action_std": list(STEP19_ACTION_STD),
            "alpha": ALPHA}


def format_report(r: dict) -> str:
    lines = ["Persistent part of a fixed noise's effect on the hand (README \"Diagnostic: does a fixed noise move the "
             "hand the same way at every observation?\"); hand after the 10 executed actions, 32 noises per observation"]
    labels = {"pi0": "pi0", "xvla": "X-VLA", "pi05": "pi0.5", "smolvla": "SmolVLA"}
    for name, v in r["per_policy"].items():
        adj = (f"Holm over {len(r['family'])} {v['p_holm']:.3g}" if name in r["family"] else "tested alone")
        cos = "n/a" if v["mean_cosine"] is None else f"{v['mean_cosine']:.3f}"
        lines.append(f"{labels.get(name, name)}: {v['observations']} observations"
                     + (f" ({v['left_out_no_spread']} with no spread left out)" if v["left_out_no_spread"] else "")
                     + f"; persistent share P {v['P']:.3f} (permutation null mean {v['null_mean']:.3f}); p {v['p']:.3g} "
                     f"({v['n_perm']} permutations), {adj}: {v['reading']}; spread-weighted P "
                     f"{v['P_spread_weighted']:.3f}; mean cosine across observations {cos}")
        if "action_shift" in v:
            lines.append("  commanded arm action, persistent shift (std over noises) x y z rx ry rz: "
                         + " ".join(f"{x:.4f}" for x in v["action_shift"]) + "; step 19's ACTION_STD: "
                         + " ".join(f"{x:.4f}" for x in r["step19_action_std"]))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pi0", default=None, help="pi0's noise-sensitivity run folder (holds pi0/)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    r = analyse(load(args.pi0))
    text = format_report(r)
    if args.out:
        Path(args.out).write_text(text + "\n")
        Path(args.out + ".json").write_text(json.dumps(r, indent=1) + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
