"""Cross-check of pi0's P1 against lerobot-eval (README "Second VLA: pi0", "Cross-check of P1 against lerobot-eval").

    python -S noise_reachability/analyze_pi0_lerobot_eval.py --root <run folder> [--out report.txt]

<run folder> holds evaluate_all.py's output in ``lerobot_eval/`` (``task_<t>_seed_0/eval_info.json`` and
``provenance.jsonl``) and the notebook's ``environment_*.json``. Every (task, init state) of P1's committed run
(``week6/pi0_second_vla/main_run1``, hashes pinned below) is paired with lerobot-eval's episode from the same state
(batch size 1: episode i starts from init state i). Exact two-sided McNemar test and exact 95% interval of the paired
difference: "differs" if p < 0.05; "agrees" if p >= 0.05 and the interval lies within +-10 points; else
"inconclusive".
Reads files only: run with ``python -S``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "baseline_performance"))
import analyze_pi0_main as a  # noqa: E402
from analyze_step7 import clopper_pearson  # noqa: E402
from compare_action_steps import paired_difference_ci  # noqa: E402
from compare_per_state import mcnemar_exact  # noqa: E402
from evaluate_all import load_successes  # noqa: E402

P1_ROOT = a.REPO_ROOT / "week6" / "pi0_second_vla" / "main_run1"
P1_SHA256 = {
    0: "a3ae952c274c1640d57d059c278d9515cdfaa2237993b0f4b8d5e54734e41768",
    1: "c6a8d53218695669656bb19b356018723845a429fe03d60b02a47ced2722a0f0",
    2: "ebe89931d6ac42e4c391ebe1b49fd51bfb548437faf82fb2c5896a4ef71b2647",
    3: "cc3e4e183e6960ee2cfdbf233ce13ea8cc1c2d38360dc61a2a0d63e637396f5d",
    4: "b847bef5557748ccf746b19111021aee382346c006d72def4337bcfd22e97836",
    5: "790734a344d44a69dc05c490653b986a8bf667a1eeb1dee5cb9c6620ea03ee03",
    6: "e9e31386e2acd4d5c7351b1b4947bb73c673234c44018cde8f52271394b8bc08",
    7: "496727932cbac6bca07da558294d2c20e7e804cb95e55080c9f5f264355fc438",
    8: "41f76e1962e2b3adf2b2d4351f331e7ae48c243dbef4d2f210e1c2df20f152ba",
    9: "26526118f7b038f8fbfed8260bb3393a1ed0f37c27adc45b1f0e76e8f3570e7c",
}
TASKS = a.TASKS
STATES = a.P1_STATES
SEED = 0
ALPHA = 0.05
MARGIN = 0.10                                    # "agrees" needs the paired 95% interval within +-10 points
GPU = a.GPU
CHECKPOINT_DIR = f"models--lerobot--pi0_libero_finetuned_v044/snapshots/{a.POLICY_REVISION}"
SETTINGS = {"tasks": list(TASKS), "seeds": [SEED], "n_episodes": len(STATES), "episode_length": 520,
            "observation_size": 256, "n_action_steps": 10, "rename_map": None,
            "compile_model": "false"}   # as vla_core.policy.load_base_policy, which P1 ran through


def le_dir(root) -> Path:
    return Path(root, "lerobot_eval")


def p1_packages(p1_root=P1_ROOT) -> dict:
    """The one package set (lerobot commit, torch, mujoco, robosuite) of P1's provenance records."""
    sets = {json.dumps(json.loads(line)["packages"], sort_keys=True) for t in TASKS
            for line in open(Path(p1_root, "p1", f"task_{t}", "provenance.jsonl")) if line.strip()}
    if len(sets) != 1:
        raise ValueError(f"P1 ran with {len(sets)} package sets")
    return json.loads(sets.pop())


def check_provenance(root, packages=None) -> dict:
    """One clean commit, the protocol's settings, the pinned checkpoint, P1's packages, an L4 only; refuses anything else."""
    packages = p1_packages() if packages is None else packages
    f = le_dir(root) / "provenance.jsonl"
    if not f.exists():
        raise ValueError(f"provenance: {f} is missing")
    recs = [json.loads(line) for line in open(f) if line.strip()]
    a._require(len(recs) > 0, f, "no records")
    commits = {r.get("git_commit") for r in recs}
    a._require(len(commits) == 1 and None not in commits, f, f"commits {commits}")
    for r in recs:
        dirty = [k for k in r if k == "git_dirty" or k.startswith("git_dirty_")]
        a._require("git_dirty" in r and not any(r[k] for k in dirty), f, "a dirty tree")
        stg = r.get("settings", {})
        for k, v in SETTINGS.items():
            a._require(stg.get(k) == v, f, f"{k} = {stg.get(k)!r}, not {v!r}")
        a._require(str(stg.get("policy_path", "")).endswith(CHECKPOINT_DIR), f,
                   f"policy_path {stg.get('policy_path')!r}, not the pinned checkpoint")
        a._require(r.get("gpus") == [GPU], f, f"GPUs {r.get('gpus')}, not [{GPU!r}]")
        a._require(r.get("packages") == packages, f, f"packages {r.get('packages')}, not P1's {packages}")
    envs = sorted(Path(root).glob("environment_*.json"))
    a._require(len(envs) > 0, root, "no environment_*.json")
    for e in envs:
        gpus = json.loads(e.read_text())["gpus"]
        a._require(len(gpus) == 1 and gpus[0][0] == GPU, e, f"GPUs {gpus}")
    return {"records": len(recs), "commit": commits.pop()}


def le_rows(root) -> dict[tuple[int, int], int]:
    """{(task, state): success} of lerobot-eval's 300 episodes; refuses a missing or partial task."""
    out = {}
    for t in TASKS:
        s = load_successes(le_dir(root), t, SEED)
        if s is None:
            raise ValueError(f"lerobot-eval task {t} has not finished; run the notebook again")
        if len(s) != len(STATES):
            raise ValueError(f"lerobot-eval task {t}: {len(s)} episodes, not {len(STATES)}")
        info = json.loads((le_dir(root) / f"task_{t}_seed_{SEED}" / "eval_info.json").read_text())
        if [p.get("task_id") for p in info["per_task"]] != [t]:
            raise ValueError(f"lerobot-eval task {t}: eval_info.json holds tasks {[p.get('task_id') for p in info['per_task']]}")
        out.update({(t, i): int(x) for i, x in zip(STATES, s)})
    return out


def p1_rows(p1_root=P1_ROOT, sha=P1_SHA256) -> dict[tuple[int, int], int]:
    for t in TASKS:
        h = hashlib.sha256(a.p1_file(p1_root, t).read_bytes()).hexdigest()
        if h != sha[t]:
            raise ValueError(f"{a.p1_file(p1_root, t)} is not the committed P1 file")
    return a.p1_rows(p1_root)


def compare(p1: dict, le: dict) -> dict:
    if set(p1) != set(le):
        raise ValueError("P1 and lerobot-eval cover different (task, state) pairs")
    n = len(p1)
    p1_only = sum(1 for k in p1 if p1[k] and not le[k])
    le_only = sum(1 for k in p1 if le[k] and not p1[k])
    k_p1, k_le = sum(p1.values()), sum(le.values())
    p = mcnemar_exact(p1_only, le_only)
    lo, hi = paired_difference_ci(p1_only, le_only, n)
    reading = "differs" if p < ALPHA else ("agrees" if -MARGIN <= lo and hi <= MARGIN else "inconclusive")
    return {
        "episodes": n, "p1": k_p1, "lerobot_eval": k_le,
        "p1_interval": list(clopper_pearson(k_p1, n)), "lerobot_eval_interval": list(clopper_pearson(k_le, n)),
        "both": sum(1 for k in p1 if p1[k] and le[k]), "neither": sum(1 for k in p1 if not p1[k] and not le[k]),
        "p1_only": p1_only, "lerobot_eval_only": le_only,
        "difference": (k_le - k_p1) / n, "difference_interval": [lo, hi],
        "mcnemar_p": p, "reading": reading,
        "per_task": {t: [sum(p1[(t, s)] for s in STATES), sum(le[(t, s)] for s in STATES)] for t in TASKS},
    }


def analyse(root, p1_root=P1_ROOT, sha=P1_SHA256) -> dict:
    prov = check_provenance(root, p1_packages(p1_root))
    r = compare(p1_rows(p1_root, sha), le_rows(root))
    r["provenance"] = prov
    return r


READINGS = {
    "agrees": "READING: agrees (p >= 0.05, paired 95% interval within +-10 points): P1's rate stands as the "
              "checkpoint's rate in this setting",
    "differs": "READING: differs (p < 0.05): no pi0 rate is reported until the cause is found",
    "inconclusive": "READING: inconclusive (p >= 0.05, but the paired 95% interval reaches beyond +-10 points): "
                    "no difference detected, none excluded; P1's rate is reported only with this caveat",
}


def format_report(r: dict) -> str:
    n = r["episodes"]
    pct = lambda k: f"{k} of {n} ({100 * k / n:.1f}%"  # noqa: E731
    ci = lambda iv: f"exact 95% {100 * iv[0]:.1f}-{100 * iv[1]:.1f}%)"  # noqa: E731
    d = r["difference_interval"]
    lines = [
        'pi0 P1 against lerobot-eval (README "Cross-check of P1 against lerobot-eval")',
        f"provenance: {r['provenance']['records']} records, commit {r['provenance']['commit']}",
        f"P1 (this harness): {pct(r['p1'])}, {ci(r['p1_interval'])}",
        f"lerobot-eval: {pct(r['lerobot_eval'])}, {ci(r['lerobot_eval_interval'])}",
        f"paired by (task, state): both {r['both']}, P1 only {r['p1_only']}, lerobot-eval only "
        f"{r['lerobot_eval_only']}, neither {r['neither']}",
        f"difference lerobot-eval - P1: {100 * r['difference']:+.1f} points (exact 95% {100 * d[0]:+.1f} to "
        f"{100 * d[1]:+.1f}); exact McNemar p = {r['mcnemar_p']:.4f}",
        "per task (P1, lerobot-eval) of 30: " + ", ".join(f"{t}: {v[0]}/{v[1]}" for t, v in r["per_task"].items()),
        READINGS[r["reading"]],
    ]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", help="also write the report here, and its numbers to <out>.json")
    args = ap.parse_args(argv)
    r = analyse(args.root)
    text = format_report(r)
    print(text, end="")
    if args.out:
        Path(args.out).write_text(text)
        Path(args.out + ".json").write_text(json.dumps(r, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
