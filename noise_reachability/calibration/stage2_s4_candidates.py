"""Stage 2 S4 design input (no episodes): the committed successes each arm may train on, per state and source, and the
matched count if every replay succeeds (analyze_stage2_s4.candidates and match).

    python noise_reachability/calibration/stage2_s4_candidates.py --out week6/stage2_s4/candidates.txt
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze_stage2_s4 as s4  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    c = s4.candidates()
    m = s4.match(c)
    lines = ["Stage 2 S4 candidates (committed successes on the 8 states; analyze_stage2_s4.candidates)"]
    for arm in ("O", "N"):
        per = Counter(f"{t}/{s}" for t, s, *_ in c[arm])
        src = Counter(e[4].split("/")[0].replace("noise_reachability_", "") for e in c[arm])
        lines.append(f"{arm}: {len(c[arm])}; per state {dict((f'{t}/{s}', per[f'{t}/{s}']) for t, s in s4.STATES)}; "
                     f"per source {dict(sorted(src.items()))}"
                     + (f"; per offset scale {dict(sorted(Counter(e[3] for e in c[arm]).items()))}" if arm == "O" else ""))
    per = Counter(f"{t}/{s}" for t, s, *_ in m["O"])
    lines.append(f"matched per arm if every replay succeeds: {len(m['O'])}; per state "
                 f"{dict((f'{t}/{s}', per[f'{t}/{s}']) for t, s in s4.STATES)}")
    x, n = s4.base_rate()
    lines.append(f"base, sampled noise, on the 8 states (committed): {x}/{n}")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
