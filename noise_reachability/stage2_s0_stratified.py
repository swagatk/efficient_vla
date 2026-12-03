"""Stage 2 S0: stratified re-analysis of the pooled tests of steps 8, 11, 18 and 19 (README "## Stage 2 S0").

No new episodes. Reads the committed report JSONs, recomputes each registered pooled one-sided Fisher p (and stops if
it does not reproduce the committed value), then adds the exact stratified test over states
(``stratified_tests.exact_stratified_greater``), the Mantel-Haenszel odds ratio, each state's share of group 1's
successes, and the stratified p with each state left out. Everything here is reported, not a new decision rule: the
registered readings stand.

    python -S noise_reachability/stage2_s0_stratified.py --out week6/stage2_s0/stratified
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stratified_tests as st  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
REPORTS = {
    "E8": "week6/noise_reachability_step8_kaggle/run/step8_report.txt.json",
    "E11": "week6/noise_reachability_step11_kaggle/run/step11_report.txt.json",
    "E18": "week6/noise_reachability_step18_kaggle/run/step18_report.txt.json",
    "E19": "week6/noise_reachability_step19_kaggle/run/step19_report.txt.json",
}
REL_TOL = 1e-9


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_state(repo: Path) -> dict:
    """The commit this ran at and whether noise_reachability/ had uncommitted changes (None if git is unavailable)."""
    import subprocess

    def git(*a):
        r = subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    status = git("status", "--porcelain", "noise_reachability")
    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty_noise_reachability": None if status is None else bool(status)}


def comparisons(reports: dict) -> list[dict]:
    """Each registered pooled test as strata (group 1 = the family the test says is higher) and its committed p."""
    out = []
    e8 = reports["E8"]
    for test in ("test 1", "test 2"):
        rows = [s for s in e8["states"] if s["group"] == test]
        out.append({"experiment": "E8", "test": test, "group1": "repeat", "group2": "sampled",
                    "labels": [f"{s['task']}/{s['state']}" for s in rows],
                    "strata": [(s["repeat"], s["episodes"], s["sampled"], s["episodes"]) for s in rows],
                    "registered_p": e8["tests"][test]["p"]})
    e11 = reports["E11"]
    by_state = {(s["task"], s["state"]): s for s in e11["states"]}
    for test in ("test A", "test B"):
        keys = [tuple(k) for k in e11[test]["states"]]
        rows = [by_state[k] for k in keys]
        out.append({"experiment": "E11", "test": test, "group1": "repeat", "group2": "sampled",
                    "labels": [f"{t}/{s}" for t, s in keys],
                    "strata": [(r["repeat"], r["episodes"], r["sampled"], r["episodes"]) for r in rows],
                    "registered_p": e11[test]["p"]})
    e18 = reports["E18"]
    labels = list(e18["per_state"])
    for cond, p in e18["rule"]["p"].items():
        strata = []
        for lab in labels:
            r, c = e18["per_state"][lab]["repeat"], e18["per_state"][lab][cond]
            strata.append((r["successes"], r["episodes"], c["successes"], c["episodes"]))
        out.append({"experiment": "E18", "test": f"repeat above {cond}", "group1": "repeat", "group2": cond,
                    "labels": labels, "strata": strata, "registered_p": p})
    e19 = reports["E19"]
    labels = list(e19["per_state"])
    for cond, p in e19["rule"]["p"].items():
        strata = [tuple(e19["per_state"][lab]["repeat_step18"]) + tuple(e19["per_state"][lab][cond])
                  for lab in labels]
        out.append({"experiment": "E19", "test": f"repeat (step 18) above {cond}", "group1": "repeat (step 18)",
                    "group2": cond, "labels": labels, "strata": strata, "registered_p": p})
    return out


def analyse(c: dict) -> dict:
    strata, labels = st.check_strata(c["strata"]), c["labels"]
    a1, n1, a2, n2 = st.pooled(strata)
    p_pooled = st.fisher_greater(a1, n1, a2, n2)
    if not math.isclose(p_pooled, c["registered_p"], rel_tol=REL_TOL):
        raise ValueError(f"{c['experiment']} {c['test']}: pooled p {p_pooled!r} does not reproduce the committed "
                         f"{c['registered_p']!r}; the strata are not the registered test's")
    loo = st.leave_one_out(strata, labels) if len(strata) > 1 else {}
    worst = max(loo.items(), key=lambda kv: kv[1]) if loo else None
    share_lab, share = st.largest_share(strata, labels)
    return {**{k: c[k] for k in ("experiment", "test", "group1", "group2")},
            "per_state": {lab: list(s) for lab, s in zip(labels, strata)},
            "pooled": [a1, n1, a2, n2], "registered_p": c["registered_p"], "pooled_p": p_pooled,
            "stratified_p": st.exact_stratified_greater(strata), "mh_odds_ratio": st.mantel_haenszel_or(strata),
            "largest_share": {"state": share_lab, "share": share},
            "leave_one_out": loo, "leave_one_out_max": list(worst) if worst else None,
            "favouring": st.favouring(strata)}


def fmt_p(p: float) -> str:
    return f"{p:.3g}"


def format_report(results: list[dict], sources: dict) -> str:
    lines = ["Stage 2 S0: stratified re-analysis of the registered pooled tests (reported, not a new rule)", "",
             "Sources (sha256):"]
    lines += [f"  {exp} {path} {h}" for exp, (path, h) in sources.items()]
    lines += ["", "Every pooled p below reproduces the committed registered p (relative tolerance 1e-9).", ""]
    for r in results:
        a1, n1, a2, n2 = r["pooled"]
        lines.append(f"{r['experiment']} {r['test']}: {r['group1']} {a1}/{n1} against {r['group2']} {a2}/{n2}")
        lines.append(f"  pooled Fisher p {fmt_p(r['pooled_p'])} (registered); exact stratified p "
                     f"{fmt_p(r['stratified_p'])}; Mantel-Haenszel OR {r['mh_odds_ratio']:.3g}")
        sh = r["largest_share"]
        f = r["favouring"]
        lines.append(f"  largest share of {r['group1']}'s successes: {sh['state']} {sh['share']:.0%}; states with "
                     f"{r['group1']} above / equal / below: {f['above']} / {f['equal']} / {f['below']}")
        if r["leave_one_out_max"]:
            lab, p = r["leave_one_out_max"]
            lines.append(f"  stratified p leaving out each state: largest {fmt_p(p)} (without {lab}); "
                         + ", ".join(f"{k} {fmt_p(v)}" for k, v in r["leave_one_out"].items()))
        lines.append("  per state (" + r["group1"] + " a/n, " + r["group2"] + " a/n): "
                     + ", ".join(f"{k} {s[0]}/{s[1]} {s[2]}/{s[3]}" for k, s in r["per_state"].items()))
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", type=Path, default=REPO)
    ap.add_argument("--out", type=Path, required=True, help="output stem: writes <out>.txt and <out>.json")
    args = ap.parse_args(argv)
    reports, sources = {}, {}
    for exp, rel in REPORTS.items():
        path = args.repo / rel
        reports[exp] = json.loads(path.read_text())
        sources[exp] = (rel, sha256(path))
    results = [analyse(c) for c in comparisons(reports)]
    text = format_report(results, sources)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{args.out}.txt").write_text(text + "\n")
    Path(f"{args.out}.json").write_text(json.dumps({"provenance": git_state(args.repo), "sources": sources,
                                                    "results": results}, indent=1) + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
