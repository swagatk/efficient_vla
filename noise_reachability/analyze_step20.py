#!/usr/bin/env python3
"""Step 20 analysis (must the arm offset persist? README "## Step 20"): the rule, the run's harness and its report.
Standard library only.

    python3 -S noise_reachability/analyze_step20.py --root <run folder> --gate harness [--out harness.json]  # exit 1 stops
    python3 -S noise_reachability/analyze_step20.py --root <run folder> --out step20_report.txt [--table table.csv]

<run folder> holds
  harness/session<k>/task<t>_state<s>/   step 18's two committed `repeat` episodes of each state, rerun with
                                         ``--action_offset_scale 0`` at the start of every session k (as step 19);
  task_<t>/<condition>/state<s>_block<b>/  the base with sampled noise plus the id's arm offset at scale 1: constant
                                         (``sampled_offset1``) or following an AR(1) process over inferences
                                         (``sampled_offset1_rho0``, ``sampled_offset1_rho0.5``).

- *Gate*: ``sampled_offset1`` has at least MIN_CONSTANT successes.
- *Test*: ``sampled_offset1`` above ``sampled_offset1_rho0``, the exact stratified one-sided test over the kept states
  (``stratified_tests.exact_stratified_greater``), at ALPHA.
- *Reading*: see ``reading`` and the README. ``sampled_offset1_rho0.5`` is reported, not tested.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_step18 as s18  # noqa: E402
import analyze_step19 as s19  # noqa: E402
import stratified_tests as st  # noqa: E402
from analyze_step5a import read_rows  # noqa: E402
from analyze_step7 import clopper_pearson  # noqa: E402
from analyze_step12 import _rows  # noqa: E402
from analyze_step15 import ids_spec  # noqa: E402
from analyze_step16 import check_provenance  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
W6 = REPO_ROOT / "week6"
EPISODE_SEED_BASE = 1000
STATES = s18.STATES                          # step 18's eight resistant states, in its order
ID_BASE, ID_STRIDE = 34000, 200              # fresh: step 19 used 30000 + 200 i + j, j < 100
BLOCK = 10
N_IDS = 50                                   # per state and condition
CONSTANT, REDRAWN, DRIFTING = "sampled_offset1", "sampled_offset1_rho0", "sampled_offset1_rho0.5"
RHO = {CONSTANT: None, REDRAWN: 0.0, DRIFTING: 0.5}  # --offset_rho of each condition (None: step 19's constant path)
CONDITIONS = (CONSTANT, REDRAWN, DRIFTING)  # also the run order: the reported condition last
TESTED = (CONSTANT, REDRAWN)
SCALE = 1.0
MIN_CONSTANT = 10
ALPHA = 0.05
KEEP = s18.KEEP
STEP19_REPORT = W6 / "noise_reachability_step19_kaggle" / "run" / "step19_report.txt.json"
STEP19_SHA256 = "c75a79de77418da6bab6875d7e2926ce992fb7f75dafd5a164df3826406db6de"


# ---- the rule -----------------------------------------------------------------------------------------------------

def reading(read: bool, passes: bool, interval) -> str:
    if not read:
        return "not read"
    if passes:
        return ("the offset must persist: a constant arm offset succeeds more often than one redrawn at every "
                "inference, as for the noise (step 18); the claim is about perturbations that stay correlated over "
                "the episode")
    lo, hi = interval
    if lo > KEEP:
        return (f"not shown that the offset must persist: a redrawn offset keeps at least half the constant "
                f"offset's rate (ratio 95% {lo:.2f}-{hi:.2f}); the claim weakens to added action variation found by "
                f"search")
    return f"not shown that the offset must persist (ratio of redrawn to constant 95% {lo:.2f}-{hi:.2f})"


def rule(strata: dict) -> dict:
    """strata: {"t/s": {condition: (successes, episodes)}} over the kept states, for the tested conditions."""
    keys = list(strata)
    x_c = sum(strata[k][CONSTANT][0] for k in keys)
    if x_c < MIN_CONSTANT:
        return {"read": False, "reading": f"not read: {CONSTANT} has {x_c} successes (< {MIN_CONSTANT})"}
    for k in keys:
        if strata[k][CONSTANT][1] != strata[k][REDRAWN][1]:
            raise ValueError(f"{k}: unequal episode counts {strata[k][CONSTANT]} {strata[k][REDRAWN]}")
    rows = [strata[k][CONSTANT] + strata[k][REDRAWN] for k in keys]
    p = st.exact_stratified_greater(rows)
    x_r = sum(strata[k][REDRAWN][0] for k in keys)
    interval = s18.ratio_interval(x_r, x_c)
    passes = p < ALPHA
    return {"read": True, "p": p, "passes": passes, "constant": x_c, "redrawn": x_r,
            "ratio_interval": list(interval), "reading": reading(True, passes, interval)}


# ---- ids and folders ----------------------------------------------------------------------------------------------

def condition_ids(task: int, state: int) -> list[int]:
    """All three conditions run the same ids: id k has the same first offset and episode seed in each."""
    i = STATES.index((task, state))
    return [ID_BASE + ID_STRIDE * i + j for j in range(N_IDS)]


def blocks(task: int, state: int) -> list[list[int]]:
    ids = condition_ids(task, state)
    return [ids[b:b + BLOCK] for b in range(0, len(ids), BLOCK)]


def block_dir(root, task: int, state: int, label: str, b: int) -> Path:
    return Path(root, f"task_{task}", label, f"state{state}_block{b}")


def block_file(root, task: int, state: int, label: str, b: int) -> Path:
    return block_dir(root, task, state, label, b) / f"per_episode_{label}_state{state}.csv"


def flags(label: str) -> str:
    """deep_noise_search flags of a condition (the notebook builds its commands from this)."""
    f = f"--family sampled --action_offset_scale {SCALE:g}"
    return f if RHO[label] is None else f"{f} --offset_rho {RHO[label]:g}"


# ---- provenance ---------------------------------------------------------------------------------------------------

def check_settings(root, f: Path, r: dict, action_std=None) -> None:
    """The protocol's settings for the folder ``f`` is in; the harness folders are step 19's."""
    if action_std is None:
        import action_offset
        action_std = action_offset.ACTION_STD
    rel = f.parent.relative_to(Path(root)).parts
    if rel and rel[0] == "harness":
        s19.check_settings(root, f, r, action_std)
        s19._require(r["settings"].get("offset_rho") is None, f, "harness with --offset_rho")
        return
    stg = r["settings"]
    s19._plain(f, stg)
    s19._require(r.get("action_offset_std") is not None and action_std is not None
                 and [round(x, 9) for x in r["action_offset_std"]] == [round(float(x), 9) for x in action_std], f,
                 f"action_offset_std {r.get('action_offset_std')}")
    tasks = {f"task_{t}": t for t in {t for t, _ in STATES}}
    folders = {f"state{s}_block{b}": (s, b) for t, s in STATES for b in range(len(blocks(t, s)))}
    if len(rel) == 3 and rel[0] in tasks and rel[1] in RHO and rel[2] in folders:
        t, label = tasks[rel[0]], rel[1]
        s, b = folders[rel[2]]
        s19._require(stg.get("family") == "sampled" and stg.get("action_offset_scale") == SCALE
                     and stg.get("offset_rho") == RHO[label], f,
                     f"family {stg.get('family')} scale {stg.get('action_offset_scale')} rho {stg.get('offset_rho')}")
        s19._require(stg["task_id"] == t and stg["init_state"] == s and (t, s) in STATES, f,
                     f"task {stg['task_id']} state {stg['init_state']}")
        bl = blocks(t, s)
        s19._require(0 <= b < len(bl) and stg["noise_ids"] == ids_spec(bl[b]), f, f"block {b} ids {stg['noise_ids']}")
        return
    raise ValueError(f"provenance: an unexpected folder {f.parent}")


def gate(root) -> dict:
    check_provenance(root, check_settings)
    return s19.harness(root)


# ---- the episodes -------------------------------------------------------------------------------------------------

def block_rows(root, task: int, state: int, label: str, b: int) -> dict[int, tuple[int, int]] | None:
    """The block's episodes, or None if its file is missing; a file with missing or foreign rows is an error."""
    path = block_file(root, task, state, label, b)
    if not path.exists():
        return None
    ids = blocks(task, state)[b]
    rows = _rows(path)
    read_rows(path)
    if any(stt != state for _, stt in rows):
        raise ValueError(f"{path}: rows of another state")
    got = {seed - EPISODE_SEED_BASE: v for (seed, _), v in rows.items()}
    if set(got) != set(ids):
        raise ValueError(f"{label} {task}/{state} block {b}: {len(set(got) & set(ids))} of {len(ids)} episodes and "
                         f"{len(set(got) - set(ids))} others; finish the run")
    return got


def episodes(root, kept, label: str) -> dict[tuple[int, int, int], tuple[int, int]] | None:
    """Every episode of ``label`` on the kept states, or None if any block has not run. For the reported condition a
    block cut short (a session stopped at its deadline mid-block) also gives None, so the rule is still read; for the
    tested conditions it is an error."""
    out = {}
    for t, s in kept:
        for b in range(len(blocks(t, s))):
            try:
                got = block_rows(root, t, s, label, b)
            except ValueError as e:
                if label in TESTED or "finish the run" not in str(e):
                    raise
                return None
            if got is None:
                return None
            out.update({(t, s, k): v for k, v in got.items()})
    return out


def state_counts(eps: dict, t: int, s: int) -> tuple[int, int]:
    ys = [eps[(t, s, k)][0] for k in condition_ids(t, s)]
    return sum(ys), len(ys)


def step19_constant(path=STEP19_REPORT) -> dict:
    """Step 19's sampled_offset1 per state (other ids, same code path; sha256-checked), for the replication report."""
    import hashlib

    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != STEP19_SHA256:
        raise ValueError(f"{path}: not step 19's committed report")
    return {k: tuple(v["sampled_offset1"]) for k, v in json.loads(data)["per_state"].items()}


def analyse(root, old=None, step19=None) -> tuple[dict, dict | None]:
    prov = check_provenance(root, check_settings)
    h = s19.harness(root, old)
    out = {"provenance": prov, "harness": h}
    if not h["passes"]:
        out["reading"] = (f"not read: a later session did not reproduce {h['later_differ']}" if h["later_differ"] else
                          f"not read: the harness reproduced {len(h['kept'])} of {len(STATES)} states")
        return out, None
    kept = [tuple(k) for k in h["kept"]]
    eps = {c: episodes(root, kept, c) for c in CONDITIONS}
    missing = [c for c in TESTED if eps[c] is None]
    if missing:
        raise ValueError(f"{missing}: not every block has run; finish the run")
    labels = [f"{t}/{s}" for t, s in kept]
    per = {lab: {c: state_counts(eps[c], t, s) for c in CONDITIONS if eps[c] is not None}
           for lab, (t, s) in zip(labels, kept)}
    res = rule({lab: {c: per[lab][c] for c in TESTED} for lab in labels})
    pooled = {c: [sum(per[lab][c][i] for lab in labels) for i in (0, 1)] for c in CONDITIONS if eps[c] is not None}
    out.update({"kept": [list(k) for k in kept], "episodes": sum(len(e) for e in eps.values() if e is not None),
                "pooled": pooled, "rule": res, "reading": res["reading"],
                "per_state": {lab: {c: list(v) for c, v in d.items()} for lab, d in per.items()}})
    rep = {"intervals": {c: list(clopper_pearson(*v)) for c, v in pooled.items()},
           "pooled_fisher_p": st.fisher_greater(*pooled[CONSTANT], *pooled[REDRAWN])}
    if eps[DRIFTING] is None:
        rep["drifting"] = "not complete: reported only when every block has run"
    else:
        rows = [tuple(per[lab][CONSTANT]) + tuple(per[lab][DRIFTING]) for lab in labels]
        rep["drifting"] = {"stratified_p_constant_above": st.exact_stratified_greater(rows),
                           "ratio_interval": list(s18.ratio_interval(pooled[DRIFTING][0], pooled[CONSTANT][0]))}
    s19c = step19_constant() if step19 is None else step19
    a19 = [sum(s19c[lab][i] for lab in labels) for i in (0, 1)]
    rep["step19_constant"] = {"pooled": a19, "interval": list(clopper_pearson(*a19)),
                              "p_two_sided": min(1.0, 2 * min(st.fisher_greater(*pooled[CONSTANT], *a19),
                                                              st.fisher_greater(*a19, *pooled[CONSTANT])))}
    out["reported"] = rep
    return out, eps


def _rate(y, n):
    return f"{y}/{n} ({100 * y / n:.1f}%)" if n else f"{y}/{n}"


def format_report(r: dict) -> str:
    h = r["harness"]
    lines = [f"step 20: must the arm offset persist? commit {r['provenance']['commit']}",
             f"harness: {len(h['kept'])} of {len(STATES)} states reproduce both committed episodes with offset 0 "
             f"({'ok' if h['passes'] else 'STOPPED'}); sessions {len(h['sessions'])}"]
    differ = [k for k, v in h["states"].items() if not v["same"]]
    if differ:
        lines.append(f"  dropped (did not reproduce): {differ}")
    if h["later_differ"]:
        lines.append(f"  a later session did not reproduce a kept state (stack changed): {h['later_differ']}")
    if "rule" not in r:
        lines.append(f"reading: {r['reading']}")
        return "\n".join(lines) + "\n"
    res = r["rule"]
    lines.append("pooled: " + ", ".join(f"{c} {_rate(*v)}" for c, v in r["pooled"].items()))
    if res["read"]:
        lo, hi = res["ratio_interval"]
        lines.append(f"test: {CONSTANT} above {REDRAWN}, exact stratified one-sided p {res['p']:.3g} "
                     f"({'passes' if res['passes'] else 'fails'} at {ALPHA}); ratio redrawn/constant 95% "
                     f"{lo:.2f}-{hi:.2f}")
    lines.append(f"reading: {r['reading']}")
    rep = r["reported"]
    lines.append("reported, not part of the rule:")
    lines.append(f"  pooled one-sided Fisher p (constant above redrawn) {rep['pooled_fisher_p']:.3g}")
    d = rep["drifting"]
    if isinstance(d, str):
        lines.append(f"  {DRIFTING}: {d}")
    else:
        lo, hi = d["ratio_interval"]
        lines.append(f"  {DRIFTING}: stratified p (constant above) {d['stratified_p_constant_above']:.3g}; ratio to "
                     f"constant 95% {lo:.2f}-{hi:.2f}")
    s = rep["step19_constant"]
    lines.append(f"  step 19's {CONSTANT} on the kept states (other ids) {_rate(*s['pooled'])}; two-sided Fisher p "
                 f"against this run's {s['p_two_sided']:.3g}")
    for k, row in r["per_state"].items():
        lines.append(f"  {k}: " + ", ".join(f"{c} {v[0]}/{v[1]}" for c, v in row.items()))
    return "\n".join(lines) + "\n"


def write_table(eps: dict, out) -> None:
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "task_id", "init_state", "noise_id", "success", "steps"])
        for c in CONDITIONS:
            if eps.get(c) is None:
                continue
            for (t, s, k), (y, steps) in sorted(eps[c].items()):
                w.writerow([c, t, s, k, y, steps])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--gate", choices=["harness"])
    ap.add_argument("--out")
    ap.add_argument("--table")
    a = ap.parse_args(argv)
    if a.gate:
        h = gate(a.root)
        print(f"gate harness {'passed' if h['passes'] else 'FAILED'}: {len(h['kept'])} of {len(STATES)} states "
              f"reproduce in session 0; kept {h['kept']}; sessions {len(h['sessions'])}"
              + (f"; a later session differs: {h['later_differ']}" if h["later_differ"] else ""))
        if a.out:
            Path(a.out).write_text(json.dumps(h, indent=1) + "\n")
        return 0 if h["passes"] else 1
    r, eps = analyse(a.root)
    text = format_report(r)
    print(text, end="")
    if a.out:
        Path(a.out).write_text(text)
        Path(a.out + ".json").write_text(json.dumps(r, indent=1) + "\n")
    if a.table and eps is not None:
        write_table(eps, a.table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
