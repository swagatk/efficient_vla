"""full_paper_figures.py: the plotted values are the checked results, and what is drawn is what was computed."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "noise_reachability"))
import full_paper_figures as ff  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return ff.tables.load_all(ROOT)


def test_spread_rows(data):
    rows = ff.spread_rows(data)
    assert [r["name"] for r in rows] == ["X-VLA", "pi0.5", "SmolVLA", "pi0"]
    assert [round(r["median"], 3) for r in rows] == [0.033, 0.974, 1.13, 6.778]
    assert all(len(r["mm"]) == 30 for r in rows)
    assert (round(min(rows[0]["mm"]), 4), round(max(rows[0]["mm"]), 3), round(max(rows[3]["mm"]), 2)) == (0.0185, 1.135, 14.35)


def test_diagnostic_points(data):
    p = {x["name"]: x for x in ff.diagnostic_points(data)}
    assert [round(v, 3) for v in p["X-VLA"]["share"]] == [4, 30, 0.038, 0.307]
    assert [round(v, 3) for v in p["SmolVLA"]["share"]] == [23, 102, 0.149, 0.319]
    assert [round(v, 3) for v in p["pi0"]["share"]] == [5, 153, 0.011, 0.075]
    assert [round(v, 3) for v in p["pi0.5"]["share"]] == [0, 15, 0, 0.218]
    assert round(p["pi0"]["mm"], 2) == 6.78


@pytest.fixture
def axes(monkeypatch, tmp_path):
    """Draw without LaTeX and keep the axes; nothing may lie outside them."""
    kept = []
    monkeypatch.setattr(ff, "save", lambda fig, out, name: kept.append((name, fig.axes[0])) or [])

    def draw(f, x):
        f(x, tmp_path, usetex=False)
        return kept[-1]
    yield draw
    import matplotlib.pyplot as plt
    plt.close("all")


def test_the_spread_figure_draws_every_observation(data, axes):
    rows = ff.spread_rows(data)
    name, ax = axes(ff.draw_spread, rows)
    assert name == "fig_noise_spread" and ax.get_xscale() == "log"
    lo, hi = ax.get_xlim()
    for y, (r, points, line) in enumerate(zip(rows, ax.collections, ax.lines, strict=True)):
        xy = points.get_offsets()
        assert sorted(xy[:, 0]) == pytest.approx(sorted(r["mm"])) and lo < min(r["mm"]) and max(r["mm"]) < hi
        assert all(abs(v - y) < 0.3 for v in xy[:, 1])
        assert list(line.get_xdata()) == [r["median"]] * 2 and sum(line.get_ydata()) == pytest.approx(2 * y)
    assert [t.get_text() for t in ax.get_yticklabels()] == ["X-VLA", r"$\pi_{0.5}$", "SmolVLA", r"$\pi_0$"]


def test_the_diagnostic_figure_draws_rates_and_intervals(data, axes):
    points = ff.diagnostic_points(data)
    name, ax = axes(ff.draw_diagnostic, points)
    assert name == "fig_diagnostic" and ax.get_xscale() == "log"
    assert len(ax.containers) == len(points) == 4
    for p, bar in zip(points, ax.containers, strict=True):
        k, n, lo, hi = p["share"]
        (x,), (y,) = bar.lines[0].get_data()
        assert (x, y) == (p["mm"], pytest.approx(100 * k / n))
        (_, a), (_, b) = bar.lines[2][0].get_segments()[0]
        assert (a, b) == (pytest.approx(100 * lo), pytest.approx(100 * hi))
        assert ax.get_ylim()[0] <= a and b < ax.get_ylim()[1]
    texts = [t.get_text() for t in ax.texts]
    assert texts == ["SmolVLA\n23 of 102", "$\\pi_0$\n5 of 153", "$\\pi_{0.5}$\n0 of 15", "X-VLA\n4 of 30"]


def test_main_writes_both_figures(tmp_path):
    ff.main(["--out", str(tmp_path), "--no_usetex"])
    assert {f.name for f in tmp_path.iterdir()} == {f"{n}.{e}" for n in ("fig_noise_spread", "fig_diagnostic")
                                                    for e in ("pdf", "png")}
    assert all(f.stat().st_size > 1000 for f in tmp_path.iterdir())
