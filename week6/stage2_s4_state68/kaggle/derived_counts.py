"""Counts derived from run_v1/s4_state68_report.txt.json for the write-up (held first grasp = not missed).

    python -I week6/stage2_s4_state68/kaggle/derived_counts.py > week6/stage2_s4_state68/kaggle/derived_counts.txt
"""
import json
from pathlib import Path

r = json.loads((Path(__file__).parent / "run_v1" / "s4_state68_report.txt.json").read_text())
assert r["read"] and r["same"] == 192
for arm in ("O", "N"):
    a = r["arms"][arm]
    held = a["n"] - a["missed"]
    held_success = a["success"] - a["missed_success"]
    assert held_success == held - a["fail_held"]
    print(f"{arm}: N's failures with a missed first grasp {a['fail_missed']} of {a['n'] - a['success']} failures; "
          f"first grasp held {held} of {a['n']}, of which succeeded {held_success}; after a miss: mug lifted later "
          f"{a['missed_lifted_later']} of {a['missed']}, succeeded {a['missed_success']} of {a['missed']}"
          .replace("N's ", ""))
