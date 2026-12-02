#!/usr/bin/env python3
"""Step 19 analysis (action-space control, README "## Step 19"): the decision rule, the run's harness and its report.
Standard library only.

    python3 -S noise_reachability/analyze_step19.py --root <run folder> --gate harness [--out harness.json]  # exit 1 stops
    python3 -S noise_reachability/analyze_step19.py --root <run folder> --out step19_report.txt [--table table.csv]

<run folder> holds
  harness/session<k>/task<t>_state<s>/   step 18's two committed `repeat` episodes of each state, rerun with
                                         ``--action_offset_scale 0`` at the start of every session k;
  task_<t>/<condition>/state<s>_block<b>/  the base with sampled noise plus the id's constant action offset at the
                                         condition's scale, on ids block b of the state, every state the harness kept.

- *Reference*: step 18's committed `repeat` counts on the same states (100 fresh ids each, same Kaggle T4 stack; the
  report file is sha256-checked). Constant action offsets are compared with constant noise on equal episode counts.
- *Tests*: per scale, `repeat` above the offset condition, one-sided Fisher exact, Holm over the two at 0.05.
- *Keeps half*: step 18's rate-ratio interval (analyze_step18.ratio_interval); lower end above KEEP (0.5).
- *Reading*: see ``overall_reading`` and the README.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_step18 as s18  # noqa: E402
from analyze_step5a import read_rows  # noqa: E402
from analyze_step7 import clopper_pearson, fisher_greater  # noqa: E402
from analyze_step8 import holm  # noqa: E402
from analyze_step10 import mcnemar_greater  # noqa: E402
from analyze_step12 import _rows  # noqa: E402
from analyze_step15 import ids_spec  # noqa: E402
from analyze_step16 import check_provenance  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
W6 = REPO_ROOT / "week6"
EPISODE_SEED_BASE = 1000
STATES = s18.STATES                          # step 18's eight resistant states, in its order
ID_BASE, ID_STRIDE = 30000, 200              # fresh: step 18 used 20000-21599; calibration 90000-90015
BLOCK = 10
N_IDS = 100                                  # per state and condition, as step 18's tested conditions
SCALES = {"sampled_offset1": 1.0, "sampled_offset2": 2.0}   # label: offset scale (action_offset.ACTION_STD units)
CONDITIONS = tuple(SCALES)
HARNESS_LABEL = "repeat_offset0"
HARNESS_FLAGS = "--family repeat --action_offset_scale 0"
MIN_HARNESS_STATES = s18.MIN_HARNESS_STATES
STEP18_REPORT = W6 / "noise_reachability_step18_kaggle" / "run" / "step18_report.txt.json"
STEP18_SHA256 = "3bbe95d59c7e868e67dc84ecf14b52c2b47944bac9ab626acef3cf6d6e977ae0"
KEEP = s18.KEEP
MIN_REFERENCE = s18.MIN_REFERENCE


# ---- reference ----------------------------------------------------------------------------------------------------

def step18_reference(path=STEP18_REPORT) -> dict:
    """{"t/s": (repeat successes, episodes)} and sampling's, from step 18's committed report (sha256-checked)."""
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != STEP18_SHA256:
        raise ValueError(f"{path}: not step 18's committed report")
    r = json.loads(data)
    per = r["per_state"]
    if sorted(per) != sorted(f"{t}/{s}" for t, s in STATES):
        raise ValueError(f"step 18's states {sorted(per)}")
    return {k: (v["repeat"]["successes"], v["repeat"]["episodes"]) for k, v in per.items()}


def reference_counts(ref: dict, kept) -> tuple[int, int]:
    y = sum(ref[f"{t}/{s}"][0] for t, s in kept)
    n = sum(ref[f"{t}/{s}"][1] for t, s in kept)
    return y, n


# ---- the rule -----------------------------------------------------------------------------------------------------

def scale_reading(below: bool, keeps_half: bool) -> str:
    return s18.condition_reading(below, keeps_half).replace("constant noise", "constant noise (step 18)")


def overall_reading(conds: dict) -> str:
    """conds: {label: {"below": bool, "keeps_half": bool}} for the tested scales (README step 19, "Reading")."""
    matched = [c for c, v in conds.items() if v["keeps_half"] and not v["below"]]
    below = [c for c, v in conds.items() if v["below"]]
    if matched:
        return (f"not noise-specific: a constant action offset found by search ({', '.join(matched)}) keeps at least "
                f"half of constant noise's rate, so the paper's claim narrows to a persistent perturbation found by search")
    if len(below) == len(conds):
        if any(v["keeps_half"] for v in conds.values()):
            return ("noise helps more: constant action offsets succeed less often than constant noise at both scales, "
                    "though one keeps more than half its rate")
        return ("noise-specific: constant action offsets of matched size succeed less often than constant noise at "
                "both scales")
    if below:
        return f"partly noise-specific: below constant noise at {', '.join(below)} only; the other scale is not resolved"
    return "not resolved: neither scale is shown below constant noise nor shown to keep half its rate"


def rule(x_ref: int, n_ref: int, pooled: dict) -> dict:
    """pooled: {label: (successes, episodes)} over the kept states, with episodes equal to the reference's."""
    if x_ref < MIN_REFERENCE:
        return {"read": False, "reading": f"not read: the reference has {x_ref} successes (< {MIN_REFERENCE})"}
    for c in CONDITIONS:
        if pooled[c][1] != n_ref:
            raise ValueError(f"{c}: {pooled[c][1]} episodes against the reference's {n_ref}")
    ps = {c: fisher_greater(x_ref, pooled[c][0], n_ref) for c in CONDITIONS}
    below = holm(ps)
    conds = {}
    for c in CONDITIONS:
        lo, hi = s18.ratio_interval(pooled[c][0], x_ref)
        conds[c] = {"successes": pooled[c][0], "ratio_interval": (lo, hi), "keeps_half": lo > KEEP,
                    "below": below[c], "reading": scale_reading(below[c], lo > KEEP)}
    return {"read": True, "p": ps, "conditions": conds, "reading": overall_reading(conds)}


# ---- ids and folders ----------------------------------------------------------------------------------------------

def condition_ids(task: int, state: int) -> list[int]:
    """Both scales run the same ids, so id k has the same offset direction and episode seed at each scale."""
    i = STATES.index((task, state))
    return [ID_BASE + ID_STRIDE * i + j for j in range(N_IDS)]


def blocks(task: int, state: int) -> list[list[int]]:
    ids = condition_ids(task, state)
    return [ids[b:b + BLOCK] for b in range(0, len(ids), BLOCK)]


def block_dir(root, task: int, state: int, label: str, b: int) -> Path:
    return Path(root, f"task_{task}", label, f"state{state}_block{b}")


def block_file(root, task: int, state: int, label: str, b: int) -> Path:
    return block_dir(root, task, state, label, b) / f"per_episode_{label}_state{state}.csv"


def harness_dir(root, session: int, task: int, state: int) -> Path:
    return Path(root, "harness", f"session{session}", f"task{task}_state{state}")


def harness_file(root, session: int, task: int, state: int) -> Path:
    return harness_dir(root, session, task, state) / f"per_episode_{HARNESS_LABEL}_state{state}.csv"


# ---- provenance ---------------------------------------------------------------------------------------------------

def _require(cond: bool, f, what: str) -> None:
    if not cond:
        raise ValueError(f"provenance: {what} in {f}")


def _plain(f, st) -> None:
    _require(all(st.get(k) is None for k in ("jitter_seeds", "record_dir", "lora_dir", "feature_dir", "rho", "sigma")),
             f, "not a plain search of the base")


def check_settings(root, f: Path, r: dict, action_std=None) -> None:
    """The protocol's settings for the folder ``f`` is in, and the offset std of action_offset.py in every record."""
    if action_std is None:
        import action_offset
        action_std = action_offset.ACTION_STD
    st = r["settings"]
    rel = f.parent.relative_to(Path(root)).parts
    _plain(f, st)
    _require(r.get("action_offset_std") is not None and action_std is not None
             and [round(x, 9) for x in r["action_offset_std"]] == [round(float(x), 9) for x in action_std], f,
             f"action_offset_std {r.get('action_offset_std')}")
    names = {f"task{t}_state{s}": (t, s) for t, s in STATES}
    if len(rel) == 3 and rel[0] == "harness" and rel[1].removeprefix("session").isdigit() and rel[2] in names:
        t, s = names[rel[2]]
        _require(st.get("family") == "repeat" and st.get("action_offset_scale") == 0.0, f,
                 f"harness family {st.get('family')} scale {st.get('action_offset_scale')}")
        _require(st["task_id"] == t and st["init_state"] == s, f, f"task {st['task_id']} state {st['init_state']}")
        _require(st["noise_ids"] == ids_spec(s18.harness_ids(t, s)), f, f"harness ids {st['noise_ids']}")
        return
    tasks = {f"task_{t}": t for t in {t for t, _ in STATES}}
    folders = {f"state{s}_block{b}": (s, b) for t, s in STATES for b in range(len(blocks(t, s)))}
    if len(rel) == 3 and rel[0] in tasks and rel[1] in SCALES and rel[2] in folders:
        t, label = tasks[rel[0]], rel[1]
        s, b = folders[rel[2]]
        _require(st.get("family") == "sampled" and st.get("action_offset_scale") == SCALES[label], f,
                 f"family {st.get('family')} scale {st.get('action_offset_scale')}")
        _require(st["task_id"] == t and st["init_state"] == s and (t, s) in STATES, f,
                 f"task {st['task_id']} state {st['init_state']}")
        bl = blocks(t, s)
        _require(0 <= b < len(bl) and st["noise_ids"] == ids_spec(bl[b]), f, f"block {b} ids {st['noise_ids']}")
        return
    raise ValueError(f"provenance: an unexpected folder {f.parent}")


# ---- harness ------------------------------------------------------------------------------------------------------

def session_harness(root, session: int, old: dict) -> dict:
    per = {}
    for t, s in STATES:
        path = harness_file(root, session, t, s)
        new = {seed - EPISODE_SEED_BASE: v for (seed, st), v in (_rows(path) if path.exists() else {}).items()
               if st == s}
        if set(new) != set(old[(t, s)]):
            raise ValueError(f"harness session {session} {t}/{s}: has ids {sorted(new)}, expected "
                             f"{sorted(old[(t, s)])}; finish the run")
        per[f"{t}/{s}"] = {"same": all(new[k] == old[(t, s)][k] for k in new),
                           "run": {str(k): list(v) for k, v in sorted(new.items())},
                           "committed": {str(k): list(v) for k, v in sorted(old[(t, s)].items())}}
    return per


def sessions(root) -> list[int]:
    d = Path(root, "harness")
    found = sorted(int(p.name.removeprefix("session")) for p in d.glob("session*")) if d.exists() else []
    if found != list(range(len(found))):
        raise ValueError(f"harness sessions {found}: expected 0-{len(found) - 1}")
    return found


def harness(root, old=None) -> dict:
    """As step 18: states whose two committed episodes reproduce exactly in session 0 are kept; every later session
    must reproduce every kept state again."""
    old = s18.committed_harness() if old is None else old
    found = sessions(root)
    if not found:
        raise ValueError("harness: no session has run; finish the run")
    per = [session_harness(root, k, old) for k in found]
    kept = [[t, s] for t, s in STATES if per[0][f"{t}/{s}"]["same"]]
    later = [f"session {k}: {t}/{s}" for k in found[1:] for t, s in kept if not per[k][f"{t}/{s}"]["same"]]
    return {"states": per[0], "sessions": per, "kept": kept, "later_differ": later,
            "passes": len(kept) >= MIN_HARNESS_STATES and not later}


def gate(root) -> dict:
    check_provenance(root, check_settings)
    return harness(root)


# ---- the episodes -------------------------------------------------------------------------------------------------

def block_rows(root, task: int, state: int, label: str, b: int) -> dict[int, tuple[int, int]]:
    path = block_file(root, task, state, label, b)
    ids = blocks(task, state)[b]
    rows = _rows(path) if path.exists() else {}
    if path.exists():
        read_rows(path)
    if any(st != state for _, st in rows):
        raise ValueError(f"{path}: rows of another state")
    got = {seed - EPISODE_SEED_BASE: v for (seed, _), v in rows.items()}
    if set(got) != set(ids):
        raise ValueError(f"{label} {task}/{state} block {b}: {len(set(got) & set(ids))} of {len(ids)} episodes and "
                         f"{len(set(got) - set(ids))} others; finish the run")
    return got


def episodes(root, kept) -> dict[tuple[str, int, int, int], tuple[int, int]]:
    out = {}
    for t, s in kept:
        for label in CONDITIONS:
            for b in range(len(blocks(t, s))):
                for k, v in block_rows(root, t, s, label, b).items():
                    out[(label, t, s, k)] = v
    return out


def counts(eps: dict, label: str, kept) -> tuple[int, int]:
    y = n = 0
    for t, s in kept:
        for k in condition_ids(t, s):
            y += eps[(label, t, s, k)][0]
            n += 1
    return y, n


def analyse(root, ref=None, old=None) -> tuple[dict, dict | None]:
    prov = check_provenance(root, check_settings)
    h = harness(root, old)
    out = {"provenance": prov, "harness": h}
    if not h["passes"]:
        out["reading"] = (f"not read: a later session did not reproduce {h['later_differ']}" if h["later_differ"] else
                          f"not read: the harness reproduced {len(h['kept'])} of {len(STATES)} states")
        return out, None
    kept = [tuple(k) for k in h["kept"]]
    ref = step18_reference() if ref is None else ref
    x_ref, n_ref = reference_counts(ref, kept)
    eps = episodes(root, kept)
    pooled = {c: counts(eps, c, kept) for c in CONDITIONS}
    res = rule(x_ref, n_ref, pooled)
    out.update({"kept": [list(k) for k in kept], "episodes": len(eps), "reference": [x_ref, n_ref],
                "pooled": {c: list(v) for c, v in pooled.items()}, "rule": res, "reading": res["reading"]})
    out["per_state"] = {f"{t}/{s}": {"repeat_step18": list(ref[f"{t}/{s}"]),
                                     **{c: list(counts(eps, c, [(t, s)])) for c in CONDITIONS}} for t, s in kept}
    keys = [(t, s, k) for t, s in kept for k in condition_ids(t, s)]
    a = sum(1 for t, s, k in keys if eps[("sampled_offset2", t, s, k)][0] and not eps[("sampled_offset1", t, s, k)][0])
    b = sum(1 for t, s, k in keys if eps[("sampled_offset1", t, s, k)][0] and not eps[("sampled_offset2", t, s, k)][0])
    out["reported"] = {"intervals": {c: list(clopper_pearson(*pooled[c])) for c in CONDITIONS},
                       "reference_interval": list(clopper_pearson(x_ref, n_ref)),
                       "scale2_vs_scale1": {"scale2_only": a, "scale1_only": b,
                                            "p_two_sided": min(1.0, 2 * min(mcnemar_greater(a, b), mcnemar_greater(b, a)))}}
    return out, eps


def _rate(y, n):
    return f"{y}/{n} ({100 * y / n:.1f}%)" if n else f"{y}/{n}"


def format_report(r: dict) -> str:
    h = r["harness"]
    lines = [f"step 19: constant action offsets against constant noise, commit {r['provenance']['commit']}",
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
    lines.append(f"reference, step 18 repeat on the kept states: {_rate(*r['reference'])}")
    lines.append("pooled: " + ", ".join(f"{c} {_rate(*r['pooled'][c])}" for c in CONDITIONS))
    if res["read"]:
        for c in CONDITIONS:
            v = res["conditions"][c]
            lo, hi = v["ratio_interval"]
            lines.append(f"  {c}: one-sided Fisher p {res['p'][c]:.3g} ({'below' if v['below'] else 'not below'}); "
                         f"rate ratio to repeat 95% {lo:.2f}-{hi:.2f}: {v['reading']}")
    lines.append(f"reading: {r['reading']}")
    lines.append("reported, not part of the rule:")
    for k, row in r["per_state"].items():
        lines.append(f"  {k}: repeat (step 18) {row['repeat_step18'][0]}/{row['repeat_step18'][1]}, "
                     + ", ".join(f"{c} {row[c][0]}/{row[c][1]}" for c in CONDITIONS))
    m = r["reported"]["scale2_vs_scale1"]
    lines.append(f"  same ids, scale 2 only {m['scale2_only']}, scale 1 only {m['scale1_only']}, two-sided McNemar p "
                 f"{m['p_two_sided']:.3g}")
    return "\n".join(lines) + "\n"


def write_table(eps: dict, out) -> None:
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "task_id", "init_state", "noise_id", "success", "steps"])
        for (c, t, s, k), (y, steps) in sorted(eps.items()):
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
