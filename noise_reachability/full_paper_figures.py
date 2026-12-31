"""Figures of the full (four-VLA) paper, from the data full_paper_tables.py recounts and checks.

fig_noise_spread: spread of the hand position across 32 noises, one point per observation (30 per VLA), log scale.
fig_diagnostic: median spread against the share of failed states at 0 of 32 sampled draws, with exact 95% intervals.

    python noise_reachability/full_paper_figures.py --out <dir>      # writes each as .pdf and .png

Text as in paper_figures.py: LaTeX's Times (Type 1 fonts); ``--no_usetex`` draws without a LaTeX installation.
"""
import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import full_paper_tables as tables  # noqa: E402
from paper_figures import save, style  # noqa: E402
from paper_tables import exact_interval  # noqa: E402

BLUE, INK, GRID = "#2a78d6", "#222222", "#e0e0e0"
TICKS = (0.01, 0.1, 1, 10)
TEX_NAMES = {"pi0": r"$\pi_0$", "pi0.5": r"$\pi_{0.5}$"}


def display(name: str) -> str:
    return TEX_NAMES.get(name, name)


def spread_rows(data) -> list[dict]:
    """One row per VLA, least to most sensitive: name, the 30 spreads in mm, their median."""
    rows = [{"name": d["name"], "mm": d["spreads_mm"], "median": statistics.median(d["spreads_mm"])} for d in data.values()]
    return sorted(rows, key=lambda r: r["median"])


def diagnostic_points(data) -> list[dict]:
    """One point per VLA: median spread and (states at 0 of 32, failed states, low, high)."""
    out = []
    for d in data.values():
        c = d["census"]
        k, n = sum(c["at_0_of_32"]), sum(c["failed"])
        out.append({"name": d["name"], "mm": d["sensitivity"]["median_mm"], "share": (k, n, *exact_interval(k, n))})
    return out


def pyplot(usetex):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update(style(usetex))
    return plt


def log_mm_axis(ax, label):
    ax.set_xscale("log")
    ax.set_xlim(0.012, 25)
    ax.set_xticks([t for t in TICKS if t > 0.012], [f"{t:g}" for t in TICKS if t > 0.012])
    ax.set_xlabel(label)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def draw_spread(rows, out_dir: Path, usetex: bool = True) -> list[Path]:
    plt = pyplot(usetex)
    fig, ax = plt.subplots(figsize=(3.4, 1.6))
    for y, r in enumerate(rows):
        # the vertical offset only separates points: a fixed pattern over the sorted values
        ys = [y + 0.09 * (i % 5 - 2) for i in range(len(r["mm"]))]
        ax.scatter(sorted(r["mm"]), ys, s=9, color=BLUE, alpha=0.55, linewidths=0)
        ax.plot([r["median"]] * 2, [y - 0.33, y + 0.33], color=INK, lw=1.4)
    ax.set_yticks(range(len(rows)), [display(r["name"]) for r in rows])
    ax.set_ylim(-0.55, len(rows) - 0.45)
    ax.tick_params(axis="y", length=0)
    log_mm_axis(ax, "spread of the hand across 32 noises (mm per axis)")
    fig.tight_layout(pad=0.3)
    return save(fig, out_dir, "fig_noise_spread")


def draw_diagnostic(points, out_dir: Path, usetex: bool = True) -> list[Path]:
    plt = pyplot(usetex)
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    percent = r"\%" if usetex else "%"
    sides = {"pi0.5": ("right", -5), "SmolVLA": ("left", 5), "pi0": ("left", 5), "X-VLA": ("left", 5)}      # pi0.5 and SmolVLA nearly share x
    for p in points:
        k, n, lo, hi = p["share"]
        rate = 100 * k / n
        ax.errorbar([p["mm"]], [rate], yerr=[[rate - 100 * lo], [100 * hi - rate]], fmt="o", color=BLUE, ms=4.5, lw=1.3,
                    capsize=2.5, clip_on=False)
        side, dx = sides[p["name"]]
        ax.annotate(f"{display(p['name'])}\n{k} of {n}", (p["mm"], 100 * hi), xytext=(dx, 0), textcoords="offset points",
                    ha=side, va="top", color=INK, fontsize=7)
    ax.set_ylim(0, 36)
    ax.set_ylabel(f"failed states at 0 of 32 ({percent})")
    log_mm_axis(ax, "median spread of the hand (mm per axis)")
    ax.grid(axis="y", color=GRID, lw=0.5)
    fig.tight_layout(pad=0.3)
    return save(fig, out_dir, "fig_diagnostic")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--no_usetex", action="store_true", help="matplotlib's fonts (Type 3) instead of LaTeX's Times")
    a = ap.parse_args(argv)
    data = tables.load_all()
    for p in (draw_spread(spread_rows(data), Path(a.out), not a.no_usetex)
              + draw_diagnostic(diagnostic_points(data), Path(a.out), not a.no_usetex)):
        print("wrote", p)


if __name__ == "__main__":
    main()
