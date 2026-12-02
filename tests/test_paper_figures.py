"""paper_figures.py: the plotted values are the committed results (no plotting is run here)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "noise_reachability"))
import paper_figures as pf  # noqa: E402


def test_step8_points_are_the_report_rates_and_intervals():
    rows = pf.points(json.loads(pf.STEP8.read_text()))
    assert [r["label"] for r in rows] == ["6/8\nn=300", "0/11\nn=150", "4/11\nn=150", "6/12\nn=150", "7/33\nn=150"]
    assert rows[0]["repeat"][0] == pytest.approx(10 / 300) and rows[0]["sampled"][0] == pytest.approx(2 / 300)
    assert rows[4]["repeat"][0] == pytest.approx(25 / 150) and rows[4]["sampled"][0] == 0.0
    for r in rows:
        for fam in ("sampled", "repeat"):
            rate, lo, hi = r[fam]
            assert lo <= rate <= hi


def test_step1_grid_is_the_reachability_counts():
    tasks, grid = pf.state_grid(json.loads(pf.STEP1.read_text()))
    assert tasks == [0, 4, 6, 7, 8]
    zeros = sorted((t, s) for t, row in zip(tasks, grid) for s, c in enumerate(row) if c == 0)
    assert zeros == [(0, 2), (0, 5), (0, 6), (0, 7), (0, 8), (4, 2), (6, 8), (8, 4)]
    assert [sum(row) for row in grid] == [41, 79, 97, 90, 70]


def test_step9_points_are_the_report_rates():
    rows = pf.step9_points(json.loads(pf.STEP9.read_text()))
    assert [r["label"] for r in rows] == ["0/14", "0/27", "4/18", "4/26", "6/14", "6/20", "7/38", "7/47"]
    assert rows[0]["library"][0] == pytest.approx(8 / 20) and rows[0]["random"][0] == pytest.approx(4 / 50)
    assert rows[6]["library"][0] == 0.0 and rows[6]["random"][0] == pytest.approx(7 / 50)
    assert [r["library_n"] for r in rows] == [20, 20, 6, 6, 20, 20, 25, 25]


def test_style_sets_latex_times_unless_turned_off():
    on, off = pf.style(), pf.style(usetex=False, spines=False)
    assert on["text.usetex"] and on["font.serif"] == ["Times"] and "mathptmx" in on["text.latex.preamble"]
    assert "text.usetex" not in off and "axes.spines.top" not in off and off["font.size"] == on["font.size"] == 8
    assert pf.success_label(True) == r"success (\%)" and pf.success_label(False) == "success (%)"


def test_summary_points_are_the_reported_counts():
    load = lambda f: json.loads(f.read_text())
    g = pf.summary_points(load(pf.STEP5A), load(pf.STEP8), load(pf.STEP11), load(pf.STEP10))
    assert [x["label"] for x in g] == ["task 0\n(E5a, 5)", "screened\n(E8, 4)", "replication\n(E11, 8)",
                                       "trained\n(E10, 9)", "held out\n(E10, 6)"]
    assert g[0]["sampled"] == [(0, 350)] and g[0]["constant"] == [(20, 350)]
    assert g[1]["sampled"] == [(1, 600)] and g[1]["constant"] == [(38, 600)]
    assert g[2]["sampled"] == [(3, 400)] and g[2]["constant"] == [(23, 400)]
    assert g[3]["sampled"] == [(1, 192)] and g[3]["adapter"] == [(77, 192), (71, 192), (83, 192)]
    assert g[4]["sampled"] == [(1, 160)] and g[4]["adapter"] == [(23, 160), (14, 160), (14, 160)]
    assert "constant" not in g[3] and "adapter" not in g[0]


def test_exact_interval_contains_the_rate():
    lo, hi = pf.exact_interval(0, 350)
    assert lo == 0.0 and 0.0 < hi < 0.011
    lo, hi = pf.exact_interval(38, 600)
    assert lo < 38 / 600 < hi
