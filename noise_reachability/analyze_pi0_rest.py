#!/usr/bin/env python3
"""README "Second VLA: pi0, the rest of the screen": pi0's P2 screen and P3 on the 113 failed states of P1 run 1 that
run 1 did not screen (its cap was 40). pi0's rules exactly (analyze_pi0_main's screen ids, scene rule, selection, P3
ids, harness and test), on positions 40-152 of pi0's screen order without the cap. Standard library only.

    python3 -S noise_reachability/analyze_pi0_rest.py --root <run folder> --gate harness   # exit 1 stops the run
    python3 -S noise_reachability/analyze_pi0_rest.py --root <run folder> --gate screen --out screen.json
    python3 -S noise_reachability/analyze_pi0_rest.py --root <run folder> --gate second --out second.json
    python3 -S noise_reachability/analyze_pi0_rest.py --root <run folder> --gate select --out selection.json
    python3 -S noise_reachability/analyze_pi0_rest.py --root <run folder> --out pi0_rest_report.txt [--table table.csv]

<run folder> holds pi0 run 1's layout without p1/ (harness/session<k>/{sampled,repeat,base}/, p2/task_<t>/screen1|2/
state<s>/, p2/task_<t>/scene/, p3/...). P1 is not in the run folder: its outcomes come from
week6/pi0_second_vla/main_run1/p1 (sha256-checked), and run 1's screen counts from its committed report.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_pi0_main as a  # noqa: E402
from analyze_step7 import clopper_pearson  # noqa: E402
from analyze_step8 import round_robin  # noqa: E402
from analyze_step15 import ids_spec  # noqa: E402

RUN1 = a.REPO_ROOT / "week6" / "pi0_second_vla" / "main_run1"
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
RUN1_REPORT_SHA256 = "3dcb86e36404b8300c24b8e65abd99f71ce7cad6cb89078c97c7dc635859c894"
DONE_BEFORE = a.MAX_SCREEN                       # run 1 screened the first 40 positions of the order
MAX_SECOND = 40                                  # states given the second part (at 0 of 8), in screen order


def _check_sha(path: Path, want: str | None) -> None:
    if want is not None and hashlib.sha256(Path(path).read_bytes()).hexdigest() != want:
        raise ValueError(f"{path}: not the committed file")


def p1_rows(p1_root=RUN1, sha=P1_SHA256) -> dict[tuple[int, int], int]:
    """{(task, state): success} of pi0's P1 run 1 (sha256-checked unless ``sha`` is None)."""
    for t in a.TASKS:
        _check_sha(a.p1_file(p1_root, t), None if sha is None else sha[t])
    return a.p1_rows(p1_root)


def full_order(p1_root=RUN1, sha=P1_SHA256) -> list[tuple[int, int]]:
    """pi0's screen order without its cap: every failed P1 state, in rounds over the tasks, lowest state first. The
    ids of a state are analyze_pi0_main.screen_ids on its position here."""
    failed: dict = {}
    for (t, s), y in sorted(p1_rows(p1_root, sha).items()):
        if y == 0:
            failed.setdefault(t, []).append(s)
    return round_robin(failed)


def rest(order: list) -> list[tuple[int, int]]:
    """The states this run screens: the positions run 1 did not reach."""
    return order[DONE_BEFORE:]


def zero_of_8(root, order: list) -> list[tuple[int, int]]:
    """Every one of this run's states at 0 of 8, in screen order (no cap); refuses an unfinished first part."""
    out = []
    for t, s in rest(order):
        h = a.screen_hits(root, order, t, s, 1)
        if h is None:
            raise ValueError(f"screen1 {t}/{s} has not run; finish the run")
        if h == 0:
            out.append((t, s))
    return out


def second_states(root, order: list) -> list[tuple[int, int]]:
    """The states given the second part: the first MAX_SECOND at 0 of 8, in screen order."""
    return zero_of_8(root, order)[:MAX_SECOND]


def eligible(root, order: list) -> list[tuple[int, int]]:
    """This run's states at 0 of 32, in selection order (rounds over tasks, lowest state first)."""
    by_task: dict = {}
    for t, s in second_states(root, order):
        h = a.screen_hits(root, order, t, s, 2)
        if h is None:
            raise ValueError(f"screen2 {t}/{s} has not run; finish the run")
        if h == 0:
            by_task.setdefault(t, []).append(s)
    return round_robin(by_task)


def selection(root, order: list) -> tuple[list[tuple[int, int]], tuple[int, int] | None]:
    """(selected states, next state whose scene check is needed or None): analyze_pi0_main.selection's rule."""
    chosen = []
    for key in eligible(root, order):
        if len(chosen) == a.MAX_SELECTED:
            break
        same = a.scene_of(root, *key)
        if same is None:
            return chosen, key
        if same:
            chosen.append(key)
    return chosen, None


def run1_screen(path=RUN1 / "pi0_report.txt.json", sha=RUN1_REPORT_SHA256) -> dict:
    """Run 1's screen from its committed report: states screened, at 0 of 8 (its cap of 20 was not reached), eligible."""
    _check_sha(path, sha)
    r = json.loads(Path(path).read_text())
    if len(r["second"]) >= a.MAX_SECOND:          # then its list would not be every state at 0 of 8
        raise ValueError(f"run 1's second part reached its cap of {a.MAX_SECOND}: its count at 0 of 8 is not known")
    return {"screened": r["screened"], "second": len(r["second"]), "eligible": len(r["eligible"])}


def check_settings(root, f: Path, r: dict) -> None:
    """pi0's settings per folder, but P1 is committed, not rerun: a p1/ folder is refused."""
    if Path(f).parent.relative_to(Path(root)).parts[:1] == ("p1",):
        raise ValueError(f"provenance: a P1 folder {f.parent} (P1 is not rerun)")
    a.check_settings(root, f, r)


def check_provenance(root) -> dict:
    return a.check_provenance(root, check=check_settings)


def analyse(root, p1_root=RUN1, sha=P1_SHA256, run1_report=RUN1 / "pi0_report.txt.json",
            run1_sha=RUN1_REPORT_SHA256, p0_dir=a.P0_DIR) -> tuple[dict, dict]:
    out: dict = {"provenance": check_provenance(root), "harness": a.harness(root, p0_dir)}
    h = out["harness"]
    if not h["passes"]:
        out["reading"] = f"not read: the harness reproduced {h['same']} of {h['episodes']}"
        return out, {}
    order = full_order(p1_root, sha)
    chosen, pending = selection(root, order)
    if pending is not None:
        raise ValueError(f"the scene check of {pending} is missing; finish the run")
    zero, second, elig = zero_of_8(root, order), second_states(root, order), eligible(root, order)
    r1 = run1_screen(run1_report, run1_sha)
    n, n_all = len(rest(order)), len(rest(order)) + r1["screened"]
    out.update({"screened": n, "zero_of_8": [list(k) for k in zero], "second": [list(k) for k in second],
                "eligible": [list(k) for k in elig],
                "selected": [list(k) for k in chosen], "run1": r1,
                "at_0_of_8": {"this_run": [len(zero), n], "interval": list(clopper_pearson(len(zero), n)),
                              "with_run1": [len(zero) + r1["second"], n_all],
                              "with_run1_interval": list(clopper_pearson(len(zero) + r1["second"], n_all))},
                "at_0_of_32": {"this_run": [len(elig), n], "interval": list(clopper_pearson(len(elig), n)),
                               "not_asked": len(zero) - len(second),   # at 0 of 8 past the cap: eligibility unknown
                               "with_run1": [len(elig) + r1["eligible"], n_all],
                               "with_run1_interval": list(clopper_pearson(len(elig) + r1["eligible"], n_all))}})
    if len(chosen) < a.MIN_SELECTED:                 # P3 does not run: nothing to read
        out.update({"per_state": {}, "rule": a.rule({f"{t}/{s}": None for t, s in chosen})})
        out["reading"] = out["rule"]["reading"]
        return out, {}
    per, eps = {}, {}
    for e, (t, s) in enumerate(chosen):
        lab = f"{t}/{s}"
        per[lab] = {}
        for arm in a.ARMS:
            rows = a.arm_rows(root, t, s, arm, a.arm_ids(e))
            if rows is None:
                raise ValueError(f"{arm} on {lab}: not every block has run; finish the run")
            per[lab][arm] = (sum(v[0] for v in rows.values()), len(rows))
            eps.update({(arm, t, s, k): v for k, v in rows.items()})
    res = a.rule(per)
    out.update({"per_state": {lab: {arm: list(v) for arm, v in d.items()} for lab, d in per.items()},
                "rule": res, "reading": res["reading"]})
    return out, eps


def _pct(lo_hi) -> str:
    return f"{100 * lo_hi[0]:.1f}-{100 * lo_hi[1]:.1f}%"


def format_report(r: dict) -> str:
    h = r["harness"]
    lines = ['pi0, the rest of the screen (README "Second VLA: pi0, the rest of the screen"): repeat against sampled on '
             "states where pi0 fails 32 of 32",
             f"provenance: {r['provenance']['records']} records, commit {r['provenance']['commit']}",
             f"harness (P0's {h['episodes']} episodes repeated, per session): {h['same']}; set aside: "
             f"{h['aborted'] or 'none'}"]
    if "selected" in r:
        e8, e32, r1 = r["at_0_of_8"], r["at_0_of_32"], r["run1"]
        lines.append(f"screen: {r['screened']} states (positions {DONE_BEFORE}-{DONE_BEFORE + r['screened'] - 1}); "
                     f"at 0 of {a.FIRST_N}: {e8['this_run'][0]}/{e8['this_run'][1]} ({_pct(e8['interval'])}); "
                     f"eligible (0 of {a.FIRST_N + a.SECOND_N}): {e32['this_run'][0]}/{e32['this_run'][1]} "
                     f"({_pct(e32['interval'])})")
        lines.append(f"with run 1's {r1['screened']}: at 0 of {a.FIRST_N} {e8['with_run1'][0]}/{e8['with_run1'][1]} "
                     f"({_pct(e8['with_run1_interval'])}); eligible {e32['with_run1'][0]}/{e32['with_run1'][1]} "
                     f"({_pct(e32['with_run1_interval'])})")
        if e32["not_asked"]:
            k, w, u = e32["this_run"][0], e32["with_run1"][0], e32["not_asked"]
            lines.append(f"eligible counts are lower bounds: {u} states at 0 of {a.FIRST_N} were past the cap of "
                         f"{MAX_SECOND} and not asked; eligible {k}-{k + u} of {e32['this_run'][1]} in this run, "
                         f"{w}-{w + u} of {e32['with_run1'][1]} with run 1")
        capped = len(r["zero_of_8"]) - len(r["second"])
        lines.append("at 0 of 8: " + (", ".join(f"{t}/{s}" for t, s in r["zero_of_8"]) or "none")
                     + (f" (the last {capped} not given the second part: cap {MAX_SECOND})" if capped else "") + "; eligible: "
                     + (", ".join(f"{t}/{s}" for t, s in r["eligible"]) or "none") + "; selected after the scene "
                     "check: " + (", ".join(f"{t}/{s}" for t, s in r["selected"]) or "none"))
        for lab, d in r["per_state"].items():
            lines.append(f"  {lab}: " + ", ".join(f"{arm} {v[0]}/{v[1]}" for arm, v in d.items()))
    res = r.get("rule", {})
    if res.get("read"):
        lines.append("pooled: " + ", ".join(f"{arm} {v[0]}/{v[1]}" for arm, v in res["pooled"].items())
                     + "; exact 95%: " + ", ".join(f"{arm} {_pct(iv)}" for arm, iv in res["intervals"].items()))
        lines.append(f"P3 repeat above sampled: exact stratified one-sided p = {res['p']:.3g} -> "
                     f"{'passes' if res['passes'] else 'fails'} (at {a.ALPHA})")
        lines.append("leave one state out, p: " + ", ".join(f"{k} {v:.3g}" for k, v in res["leave_one_out"].items()))
        lines.append("coverage (states with a success): " + ", ".join(f"{arm} {v}" for arm, v in res["coverage"].items())
                     + f"; Mantel-Haenszel odds ratio {res['mantel_haenszel_or']:.2f}")
    lines.append(f"READING: {r['reading']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--gate", choices=("harness", "screen", "second", "select"), default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--table", default=None)
    args = ap.parse_args(argv)
    if args.gate == "harness":
        check_provenance(args.root)
        h = a.harness(args.root)
        if args.out:
            Path(args.out).write_text(json.dumps(h) + "\n")
        print(json.dumps(h))
        return 0 if h["passes"] else 1
    if args.gate is not None:
        check_provenance(args.root)   # a bad record stops the run here, not at the end
        order = full_order()
        if args.gate == "screen":
            res = {"screen": [list(k) for k in rest(order)],
                   "screen1": {f"{t}/{s}": ids_spec(a.screen_ids(order, t, s, 1)) for t, s in rest(order)},
                   "screen2": {f"{t}/{s}": ids_spec(a.screen_ids(order, t, s, 2)) for t, s in rest(order)}}
        elif args.gate == "second":
            res = {"second": [list(k) for k in second_states(args.root, order)]}
        else:
            chosen, pending = selection(args.root, order)
            res = {"eligible": [list(k) for k in eligible(args.root, order)], "selected": [list(k) for k in chosen],
                   "pending_scene": list(pending) if pending else None,
                   "blocks": {f"{t}/{s}": [ids_spec(bl) for bl in a.blocks(a.arm_ids(e))]
                              for e, (t, s) in enumerate(chosen)}}
        text = json.dumps(res)
        if args.out:
            Path(args.out).write_text(text + "\n")
        print(text)
        return 0
    r, eps = analyse(args.root)
    text = format_report(r)
    if args.out:
        Path(args.out).write_text(text + "\n")
        Path(args.out + ".json").write_text(json.dumps(r, indent=1, default=str) + "\n")
    if args.table and eps:
        with open(args.table, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["arm", "task_id", "init_state", "noise_id", "success", "steps"])
            for (arm, t, s, k), (y, n) in sorted(eps.items()):
                w.writerow([arm, t, s, k, y, n])
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
