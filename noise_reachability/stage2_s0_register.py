"""Stage 2 S0: register of the pre-registered protocols of steps 0-20 (README "Stage 2 S0").

No new episodes. For each step's run folder under week6/ (Kaggle or Colab; local smoke folders are not runs), reads
every provenance record: the commits the episodes ran at, whether any tree was dirty, the first and last episode
dates. Then, from git, takes noise_reachability/README.md at the first commit the step's episodes ran at, cuts the
step's section ("## Step <n>:" up to the next "## "), and records its sha256, whether it states a hypothesis and a
rule, and the commit and date when the section first appeared. The record shows that each protocol was committed in
the very tree that produced its episodes; it does not show that no wording changed between the design and the run
(the README's own "changed after" notes say where it did).

    python -S noise_reachability/stage2_s0_register.py --out week6/stage2_s0/register
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
README = "noise_reachability/README.md"
RUN_DIR = re.compile(r"^noise_reachability_step(\d+[ab]?)_(kaggle|colab)$")


def utc(stamp: str | None) -> str | None:
    """ISO time with any offset -> UTC, "YYYY-MM-DDTHH:MM:SSZ" (git prints the author's local offset)."""
    if not stamp:
        return None
    return datetime.fromisoformat(stamp).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def step_key(step: str) -> tuple[int, str]:
    m = re.match(r"(\d+)(.*)", step)
    return int(m.group(1)), m.group(2)


def section_of(step: str) -> str:
    """README section id for a run folder's step: 5a and 5b share "Step 5"; 3b has its own."""
    return "5" if step in ("5a", "5b") else step


def git(repo: Path, *args) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


def cut_section(text: str, sid: str) -> str | None:
    m = re.search(rf"^## Step {re.escape(sid)}:.*?(?=^## |\Z)", text, flags=re.M | re.S)
    return m.group(0) if m else None


def provenance(folder: Path) -> dict:
    commits, dates, dirty, n = set(), [], False, 0
    for f in sorted(folder.rglob("provenance*.jsonl")):
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            n += 1
            if r.get("git_commit"):
                commits.add(r["git_commit"])
            if r.get("date"):
                dates.append(utc(r["date"]))
            dirty |= bool(r.get("git_dirty")) or any(v for k, v in r.items() if k.startswith("git_dirty_") and v)
    return {"records": n, "commits": sorted(commits), "first_date": min(dates) if dates else None,
            "last_date": max(dates) if dates else None, "any_dirty": dirty}


def first_commit_with(repo: Path, needle: str) -> tuple[str, str] | None:
    out = git(repo, "log", "--reverse", "--format=%H %aI", "-S", needle, "--", README).split("\n")[0].strip()
    if not out:
        return None
    c, d = out.split(" ", 1)
    return c, utc(d)


def earliest(repo: Path, commits: list[str]) -> tuple[str, str] | None:
    dated = []
    for c in commits:
        try:
            dated.append((utc(git(repo, "show", "-s", "--format=%aI", c).strip()), c))
        except subprocess.CalledProcessError:
            continue
    return min(dated)[::-1] if dated else None


def register(repo: Path) -> list[dict]:
    rows = []
    folders = [(RUN_DIR.match(f.name), f) for f in (repo / "week6").iterdir()]
    for m, folder in sorted(((m, f) for m, f in folders if m), key=lambda x: step_key(x[0].group(1))):
        step, sid = m.group(1), section_of(m.group(1))
        prov = provenance(folder)
        rec = {"step": step, "folder": f"week6/{folder.name}", **prov, "section": f"## Step {sid}:"}
        first = first_commit_with(repo, f"## Step {sid}:")
        rec["section_first_commit"], rec["section_first_date"] = first if first else (None, None)
        run0 = earliest(repo, prov["commits"])
        rec["run_commit"], rec["run_commit_date"] = run0 if run0 else (None, None)
        rec["commit_before_first_episode"] = (bool(run0) and prov["first_date"] is not None
                                              and run0[1] <= prov["first_date"])
        if run0:
            text = git(repo, "show", f"{run0[0]}:{README}")
            sec = cut_section(text, sid)
            rec["section_in_run_commit"] = sec is not None
            if sec is not None:
                rec["section_sha256"] = hashlib.sha256(sec.encode()).hexdigest()
                rec["states_hypothesis"] = bool(re.search(r"Hypothes[ie]s", sec))
                rec["states_rule"] = bool(re.search(r"\*\*(Rules?|Reading|Decision|Tests?)\b|Rule \(|Consequences", sec))
                rec["has_result_already"] = "**Result" in sec
        rows.append(rec)
    return rows


def format_report(rows: list[dict]) -> str:
    lines = ["Register of pre-registered protocols (noise_reachability/README.md), from the run folders' provenance and git.",
             "Columns: step | first episode (UTC) | run commit (earliest of the run's commits) and its date | section",
             "first committed | section in the run commit: sha256 (first 16) | hypothesis / rule / a result already in it |",
             "commit before the first episode | any dirty tree | provenance records. Times in UTC.", ""]
    for r in rows:
        sec = (f"{r['section_sha256'][:16]} H{'+' if r.get('states_hypothesis') else '-'} "
               f"R{'+' if r.get('states_rule') else '-'} Res{'+' if r.get('has_result_already') else '-'}"
               if r.get("section_in_run_commit") else "NOT IN RUN COMMIT")
        lines.append(f"step {r['step']:3s} | {(r['first_date'] or '-')[:16]} | "
                     f"{(r['run_commit'] or '-')[:7]} {(r['run_commit_date'] or '-')[:16]} | "
                     f"{(r['section_first_commit'] or '-')[:7]} {(r['section_first_date'] or '-')[:10]} | {sec} | "
                     f"before {'yes' if r['commit_before_first_episode'] else 'NO'} | "
                     f"dirty {'YES' if r['any_dirty'] else 'no'} | {r['records']}")
    bad = [r["step"] for r in rows if not r["commit_before_first_episode"] or r["any_dirty"]
           or not r.get("section_in_run_commit")]
    lines += ["", f"{len(rows)} run folders; problems: {', '.join(bad) if bad else 'none'}"]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", type=Path, default=REPO)
    ap.add_argument("--out", type=Path, required=True, help="output stem: writes <out>.txt and <out>.json")
    args = ap.parse_args(argv)
    rows = register(args.repo)
    text = format_report(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{args.out}.txt").write_text(text + "\n")
    head = git(args.repo, "rev-parse", "HEAD").strip()
    Path(f"{args.out}.json").write_text(json.dumps({"repo_head": head, "rows": rows}, indent=1) + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
