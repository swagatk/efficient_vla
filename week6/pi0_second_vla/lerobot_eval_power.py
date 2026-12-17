"""Power of the exact two-sided McNemar test of the pi0 lerobot-eval cross-check (README), an estimate.

nd discordant pairs out of 300; a true difference of d points shifts the discordant split to 0.5 + 3d / (2 nd).
Run: python -S week6/pi0_second_vla/lerobot_eval_power.py
"""
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "baseline_performance"))
from compare_per_state import mcnemar_exact  # noqa: E402

for nd in (100, 150):
    for d in (8, 10, 12, 14):
        q = 0.5 + d / 100 * 300 / (2 * nd)
        p = sum(comb(nd, b) * q ** b * (1 - q) ** (nd - b) for b in range(nd + 1) if mcnemar_exact(nd - b, b) < 0.05)
        print(f"{nd} discordant pairs, difference {d} points: power {p:.2f}")
