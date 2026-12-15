"""Stage 2 S4 follow-up: where do O and N fail on 6/8? (README "Stage 2 S4 follow-up")

    python noise_reachability/analyze_s4_state68.py --root <run> --out <txt>

Refuses the run unless its episodes are S4's: all 192 present, at least MIN_SAME of them with S4's exact success and step
count, one clean commit, T4s, and step 16's harness reproduced in every session (in s4_harness/, as S4's gate reads it). Then each episode's first grasp and furthest stage, by the rule fixed on 2026-12-14.
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
S4_RUN = ROOT / "week6/noise_reachability_stage2_s4_kaggle/run"
TASK, STATE = 6, 8
POLICIES = ("O0", "O1", "O2", "N0", "N1", "N2")
SEED_PARTS = ("16-23", "24-31", "32-39", "40-47")
SEEDS = tuple(range(16, 48))
MIN_SAME = 176                # 11 of 12, the harness's share, of 192
MUG, PLATE = "porcelain_mug_1", "plate_1"
MIN_CLOSED, LIFT, WINDOW, ON_PLATE = 5, 0.03, 40, 0.05   # steps, m, steps, m
STAGES = ("never lifted", "lifted, not on plate", "mug placed, pudding not", "success")


def rows_of(folder) -> dict[int, tuple[int, int]]:
    """{seed: (success, steps)} of the 6/8 rows in every per_episode_lora.csv under ``folder``."""
    out = {}
    for f in sorted(Path(folder).rglob("per_episode_lora.csv")):
        for r in csv.DictReader(open(f)):
            if (int(r["task_id"]), int(r["init_state"])) == (TASK, STATE):
                if int(r["seed"]) in out:
                    raise ValueError(f"{folder}: seed {r['seed']} twice")
                out[int(r["seed"])] = (int(r["success"]), int(r["steps"]))
    if set(out) != set(SEEDS):
        raise ValueError(f"{folder}: {len(set(out) & set(SEEDS))} of {len(SEEDS)} episodes, "
                         f"{len(set(out) - set(SEEDS))} foreign")
    return out


def closed_runs(gripper) -> list[tuple[int, int]]:
    """[start, end) of every gripper closing (action > 0) longer than MIN_CLOSED steps."""
    c = np.flatnonzero(np.diff(np.r_[0, (np.asarray(gripper) > 0).astype(int), 0]))
    return [(int(x), int(y)) for x, y in zip(c[::2], c[1::2]) if y - x > MIN_CLOSED]


def classify(actions, mug, plate, success: bool) -> dict:
    """First grasp missed: the mug is not LIFT above its first logged height within WINDOW steps of the first closing.
    Furthest stage: see STAGES; "on plate" is back down (below LIFT) within ON_PLATE of the plate after a lift."""
    runs = closed_runs(actions[:, 6])
    up = mug[:, 2] - mug[0, 2] > LIFT
    first = runs[0][0] if runs else None
    missed = first is None or not bool(up[first:first + WINDOW + 1].any())
    lift = int(np.argmax(up)) if up.any() else None
    placed = False
    if lift is not None:
        near = np.linalg.norm(mug[lift:, :2] - plate[lift:, :2], axis=1) < ON_PLATE
        placed = bool((near & ~up[lift:]).any())
    stage = STAGES[3] if success else STAGES[0] if lift is None else STAGES[2] if placed else STAGES[1]
    return {"missed": missed, "first_close": first, "lift": lift, "stage": stage}


def load_episode(root, policy: str, seed: int, row: tuple[int, int]) -> dict:
    found = list(Path(root, "record68", policy).glob(f"part*/episodes/seed{seed}.npz"))
    if len(found) != 1:
        raise ValueError(f"{policy} seed {seed}: {len(found)} logs")
    z = np.load(found[0])
    names, pos = list(z["names"]), z["objects"]
    if not len(z["actions"]) == len(pos) == row[1]:
        raise ValueError(f"{found[0]}: {len(pos)} logged steps, the table says {row[1]}")
    return classify(z["actions"], pos[:, names.index(MUG)], pos[:, names.index(PLATE)], bool(row[0]))


def check_provenance(root) -> str:
    commits = set()
    for p in POLICIES:
        for j, part in enumerate(SEED_PARTS):
            f = Path(root, "record68", p, f"part{j}", "provenance.jsonl")
            if not f.exists():
                raise ValueError(f"provenance: no record in {f.parent}")
            for line in open(f):
                r = json.loads(line)
                flags = [v for k, v in r.items() if k.startswith("git_dirty")]
                if not r.get("git_commit") or not flags or any(v is not False for v in flags):
                    raise ValueError(f"provenance: no clean commit in {f}")
                if not r.get("gpus") or not all("T4" in g for g in r["gpus"]):
                    raise ValueError(f"provenance: GPUs {r.get('gpus')} in {f}")
                if r["settings"]["seeds"] != part or not str(r["settings"]["lora_dir"]).endswith(f"runs/{p}/adapter"):
                    raise ValueError(f"provenance: settings in {f}")
                commits.add(r["git_commit"])
    if len(commits) != 1:
        raise ValueError(f"provenance: commits {commits}")
    return commits.pop()


def check_harness(root) -> dict:
    import analyze_stage2_s2 as s2

    h = s2.harness(Path(root, "s4_harness"))
    if not h["passes"]:
        raise ValueError(f"harness: {h['same']} of {h['episodes']} reproduced; the run is not read")
    return h


def analyse(root, s4_run=S4_RUN) -> dict:
    check_harness(root)
    commit = check_provenance(root)
    new = {p: rows_of(Path(root, "record68", p)) for p in POLICIES}
    old = {p: rows_of(Path(s4_run, "eval", p, f"task_{TASK}")) for p in POLICIES}
    same = sum(new[p][s] == old[p][s] for p in POLICIES for s in SEEDS)
    res = {"commit": commit, "same": same, "episodes": len(POLICIES) * len(SEEDS), "read": same >= MIN_SAME}
    if not res["read"]:
        return res
    eps = {p: {s: load_episode(root, p, s, new[p][s]) for s in SEEDS} for p in POLICIES}
    res["policies"] = {p: summary([eps[p][s] for s in SEEDS]) for p in POLICIES}
    res["arms"] = {a: summary([eps[p][s] for p in POLICIES if p[0] == a for s in SEEDS]) for a in "ON"}
    return res


def summary(eps: list[dict]) -> dict:
    fails = [e for e in eps if e["stage"] != "success"]
    miss = [e for e in eps if e["missed"]]
    return {"n": len(eps), "success": len(eps) - len(fails), "missed": len(miss),
            "fail_missed": sum(e["missed"] for e in fails), "fail_held": sum(not e["missed"] for e in fails),
            "missed_success": sum(e["stage"] == "success" for e in miss),
            "missed_lifted_later": sum(e["lift"] is not None for e in miss),
            "stages": {s: Counter(e["stage"] for e in eps)[s] for s in STAGES}}


def format_report(r: dict) -> str:
    lines = [f'Stage 2 S4 follow-up: where O and N fail on {TASK}/{STATE} (README "Stage 2 S4 follow-up")',
             f"commit {r['commit']}",
             f"reproduced: {r['same']} of {r['episodes']} episodes have S4's exact success and steps (needs {MIN_SAME})"]
    if not r["read"]:
        return "\n".join(lines + ["READING: not read, these are not S4's episodes"])
    for name, d in [*r["arms"].items(), *r["policies"].items()]:
        lines.append(f"{name}: success {d['success']}/{d['n']}; first grasp missed {d['missed']}/{d['n']}; failures with a "
                     f"missed / held first grasp {d['fail_missed']}/{d['fail_held']}; after a miss: mug lifted later "
                     f"{d['missed_lifted_later']}, success {d['missed_success']}; stages {d['stages']}")
    n = r["arms"]["N"]
    share = n["fail_missed"] / max(1, n["fail_missed"] + n["fail_held"])
    more = n["missed"] > r["arms"]["O"]["missed"]
    lines.append("READING: " + ("N's failures in S4 mostly follow a missed first grasp, and N misses more often than O"
                                if share > 0.5 and more else
                                "the missed-first-grasp account does not describe S4's T4 episodes"))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    r = analyse(a.root)
    text = format_report(r)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")
        Path(a.out + ".json").write_text(json.dumps(r, indent=1) + "\n")
    return 0 if r["read"] else 1


if __name__ == "__main__":
    sys.exit(main())
