"""The paper's figures from committed result files.

fig_step1_map: step 1's successes of 16 seeds per initial state (tasks 0, 4, 6, 7, 8 x states 0-9).
fig_step8_states: per resistant state of step 8, sampled and repeat success with the exact 95% intervals its report
computed; n per point is in the label.
fig_step9_states: per held-out state of step 9, earlier hit noises against fresh noises (both repeat), with the exact 95%
intervals its report computed.
fig_summary: the central result on resistant states, pooled per experiment: the base with sampled noise, the base with a
constant (`repeat`) noise (E5a, E8 test 2, E11 test A), and E10's adapters with sampled noise, one point per training
seed (trained and held-out states; the seeds share their episodes, so they are not pooled).

    python noise_reachability/paper_figures.py --out <dir>      # writes each as .pdf and .png

Text is set by LaTeX in Times (``text.usetex``), so the PDFs embed Type 1 fonts only, as the RSS call requires;
matplotlib's own fonts are embedded as Type 3. ``--no_usetex`` draws without a LaTeX installation (Type 3 fonts).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STEP8 = ROOT / "week6/noise_reachability_step8_kaggle/run/step8_report.txt.json"
STEP1 = ROOT / "week6/noise_reachability_step1_kaggle/step1_reachability.txt.json"
STEP9 = ROOT / "week6/noise_reachability_step9_kaggle/run/step9_report.txt.json"
STEP5A = ROOT / "week6/noise_reachability_step5a_colab/run/step5a_report.txt.json"
STEP10 = ROOT / "week6/noise_reachability_step10_kaggle/run/step10_report.txt.json"
STEP11 = ROOT / "week6/noise_reachability_step11_kaggle/run/step11_report.txt.json"
# fig_summary's series: key, legend, colour (categorical slots 1, 2, 3), marker.
SUMMARY_SERIES = (("sampled", "sampled noise", "#2a78d6", "o"), ("constant", "constant noise (search)", "#eb6834", "s"),
                  ("adapter", "distilled adapter, sampled", "#1baf7a", "D"))
STEP9_SERIES = (("library", "earlier hits", "#1baf7a", "D"), ("random", "fresh ids", "#eb6834", "s"))
SERIES = (("sampled", "#2a78d6", "o"), ("repeat", "#eb6834", "s"))   # categorical slots 1, 2; shape as second cue


def style(usetex: bool = True, spines: bool = True) -> dict:
    """rcParams for every figure: 8 pt serif; with usetex, LaTeX's Times (mathptmx), as in the paper's body text."""
    out = {"font.family": "serif", "font.size": 8}
    if usetex:
        out.update({"text.usetex": True, "font.serif": ["Times"], "text.latex.preamble": r"\usepackage{mathptmx}"})
    if spines:
        out.update({"axes.spines.top": False, "axes.spines.right": False})
    return out


def success_label(usetex: bool) -> str:
    return r"success (\%)" if usetex else "success (%)"          # % starts a comment in LaTeX


def points(report: dict) -> list[dict]:
    """One row per state in the report's order: label, n, and per family (rate, low, high) as fractions."""
    out = []
    for s in report["states"]:
        row = {"label": f"{s['task']}/{s['state']}\nn={s['episodes']}", "n": s["episodes"]}
        for fam, _, _ in SERIES:
            row[fam] = (s[fam] / s["episodes"], *s[f"{fam}_interval"])
        out.append(row)
    return out


def step9_points(report: dict) -> list[dict]:
    """One row per held-out state: label and, per arm, (rate, low, high) as fractions."""
    out = []
    for s in report["states"]:
        row = {"label": f"{s['task']}/{s['state']}"}
        for arm, _, _, _ in STEP9_SERIES:
            n = s[f"{arm}_episodes"]
            row[arm] = (s[arm] / n, *s[f"{arm}_interval"])
            row[f"{arm}_n"] = n
        out.append(row)
    return out


def draw_step9(rows: list[dict], out_dir: Path, usetex: bool = True) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update(style(usetex))
    fig, ax = plt.subplots(figsize=(3.4, 1.8))
    for j, (arm, name, color, marker) in enumerate(STEP9_SERIES):
        xs = [i + (j - 0.5) * 0.28 for i in range(len(rows))]
        rate = [100 * r[arm][0] for r in rows]
        lo = [100 * (r[arm][0] - r[arm][1]) for r in rows]
        hi = [100 * (r[arm][2] - r[arm][0]) for r in rows]
        ax.errorbar(xs, rate, yerr=[lo, hi], fmt=marker, color=color, ms=3.5, lw=1.2, capsize=2, label=name)
    ax.set_xticks(range(len(rows)), [r["label"] for r in rows])
    ax.set_ylabel(success_label(usetex))
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#e0e0e0", lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout(pad=0.3)
    return save(fig, out_dir, "fig_step9_states")


def state_grid(step1: dict) -> tuple[list[int], list[list[int]]]:
    """Tasks in order and, per task, successes of n seeds for states 0-9."""
    tasks = sorted({int(k.split(",")[0]) for k in step1["counts"]})
    return tasks, [[step1["counts"][f"{t},{s}"] for s in range(10)] for t in tasks]


def draw_map(step1: dict, out_dir: Path, usetex: bool = True) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    n = step1["n_seeds"]
    tasks, grid = state_grid(step1)
    plt.rcParams.update(style(usetex, spines=False))
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cde2fb", "#6da7ec", "#2a78d6", "#104281"])
    fig, ax = plt.subplots(figsize=(3.4, 1.55))
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=n, aspect="auto")
    for i, row in enumerate(grid):
        for j, c in enumerate(row):
            zero = c == 0
            ax.text(j, i, (r"\textbf{0}" if usetex else "0") if zero else str(c), ha="center", va="center", fontsize=7,
                    color="#b3261e" if zero else ("white" if c > 0.6 * n else "#222222"),
                    fontweight="bold" if zero else "normal")
    ax.set_xticks(range(10), [str(s) for s in range(10)])
    ax.set_yticks(range(len(tasks)), [f"task {t}" for t in tasks])
    ax.set_xlabel("initial state")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout(pad=0.3)
    return save(fig, out_dir, "fig_step1_map")


def exact_interval(k: int, n: int) -> tuple[float, float]:
    """Clopper-Pearson 95% interval, as the analyses compute it (analyze_step7)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from analyze_step7 import clopper_pearson
    return tuple(clopper_pearson(k, n))


def summary_points(r5a: dict, r8: dict, r11: dict, r10: dict) -> list[dict]:
    """One group per experiment: label and, per series, a list of (k, n) (several for the adapter: one per seed)."""
    fam = lambda f: sum(v["per_family"][f] for v in r5a["states"].values())
    # each state's episodes are split equally over the families it ran (70 ids each in step 5a)
    assert all(v["episodes"] % len(v["per_family"]) == 0 for v in r5a["states"].values())
    n5a = sum(v["episodes"] // len(v["per_family"]) for v in r5a["states"].values())
    p8, a11 = r8["pooled"], r11["test A"]
    groups = [
        {"label": f"task 0\n(E5a, {len(r5a['states'])})", "sampled": [(fam("sampled"), n5a)],
         "constant": [(fam("repeat"), n5a)]},
        {"label": f"screened\n(E8, {sum(s['group'] == 'test 2' for s in r8['states'])})",
         "sampled": [(p8["sampled"], p8["episodes"])], "constant": [(p8["repeat"], p8["episodes"])]},
        {"label": f"replication\n(E11, {len(a11['states'])})", "sampled": [(a11["sampled"], a11["episodes"])],
         "constant": [(a11["repeat"], a11["episodes"])]},
    ]
    for role, name in (("trained", "trained"), ("held out", "held out")):
        rows = [s for s in r10["states"] if s["role"] == role]
        n = sum(s["episodes"] for s in rows)
        groups.append({"label": f"{name}\n(E10, {len(rows)})", "sampled": [(sum(s["base"][0] for s in rows), n)],
                       "adapter": [(sum(s[f"N{i}"][0] for s in rows), n) for i in range(3)]})
    return groups


def draw_summary(groups: list[dict], out_dir: Path, usetex: bool = True) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update(style(usetex))
    fig, ax = plt.subplots(figsize=(3.4, 1.5))
    offsets = {"sampled": -0.22, "constant": 0.0, "adapter": 0.0}
    for key, name, color, marker in SUMMARY_SERIES:
        xs, ys, lo, hi = [], [], [], []
        for i, g in enumerate(groups):
            pts = g.get(key, [])
            for j, (k, n) in enumerate(pts):
                r = k / n
                a, b = exact_interval(k, n)
                xs.append(i + offsets[key] + (j - (len(pts) - 1) / 2) * 0.13 + (0.1 if key == "adapter" else 0))
                ys.append(100 * r); lo.append(100 * (r - a)); hi.append(100 * (b - r))
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt=marker, color=color, ms=3.2, lw=1.0, capsize=1.5, label=name)
    ax.set_xticks(range(len(groups)), [g["label"] for g in groups])
    ax.set_ylabel(success_label(usetex))
    ax.set_ylim(bottom=0)
    ax.axvline(2.5, color="#bbbbbb", lw=0.6)
    ax.grid(axis="y", color="#e0e0e0", lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", fontsize=7, handletextpad=0.2)
    fig.tight_layout(pad=0.3)
    return save(fig, out_dir, "fig_summary")


def save(fig, out_dir: Path, name: str) -> list[Path]:
    import matplotlib.pyplot as plt
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.pdf", out_dir / f"{name}.png"]
    for p in paths:
        fig.savefig(p, dpi=200)
    plt.close(fig)
    return paths


def draw(rows: list[dict], out_dir: Path, usetex: bool = True) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update(style(usetex))
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    for j, (fam, color, marker) in enumerate(SERIES):
        xs = [i + (j - 0.5) * 0.28 for i in range(len(rows))]
        rate = [100 * r[fam][0] for r in rows]
        lo = [100 * (r[fam][0] - r[fam][1]) for r in rows]
        hi = [100 * (r[fam][2] - r[fam][0]) for r in rows]
        ax.errorbar(xs, rate, yerr=[lo, hi], fmt=marker, color=color, ms=4, lw=1.2, capsize=2, label=fam)
    ax.set_xticks(range(len(rows)), [r["label"] for r in rows])
    ax.set_ylabel(success_label(usetex))
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#e0e0e0", lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(pad=0.3)
    return save(fig, out_dir, "fig_step8_states")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--no_usetex", action="store_true", help="matplotlib's fonts (Type 3) instead of LaTeX's Times")
    a = ap.parse_args(argv)
    tex = not a.no_usetex
    rows = points(json.loads(STEP8.read_text()))
    paths = draw(rows, Path(a.out), tex) + draw_map(json.loads(STEP1.read_text()), Path(a.out), tex)
    paths += draw_step9(step9_points(json.loads(STEP9.read_text())), Path(a.out), tex)
    load = lambda f: json.loads(f.read_text())
    paths += draw_summary(summary_points(load(STEP5A), load(STEP8), load(STEP11), load(STEP10)), Path(a.out), tex)
    for p in paths:
        print("wrote", p)


if __name__ == "__main__":
    main()
