"""Power of the Stage 2 S2 draft rule (README.md, "Stage 2 S2", draft): exact over the arms' binomial counts, pooled
over states (per-state differences ignored, so the stratified test is approximated by the pooled one; slightly
optimistic). An estimate, not a result.

Arms run on the same S states with B episodes per state each (N = S * B per arm). Rates on states that resist
sampling, from existing data (labelled estimates): `repeat` (fresh constant noises) 5.5%, step 16's 44/800 on the 16
resistant states of 0-29 (`stage2_s2_ticket_rate.py`; steps 8 and 11 gave 6.3% and 5.8%); `sampled` 0.4% (steps 8 and
11 pooled, 4/1000) and 1% as a pessimistic case. The ticket and the offset at theta * the `repeat` rate.

- P(T1): one-sided Fisher p of `repeat` above `sampled` under 0.025 (Holm's first level);
- ticket: P(ratio upper end < 2) = the interval excludes "ticket at least twice `repeat`";
  P(ratio lower end > 1) = ticket shown above `repeat`;
- offset: P(keeps half) = ratio lower end above 0.5 (analyze_step18.ratio_interval).

    python3 -S noise_reachability/calibration/stage2_s2_power.py
"""
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analyze_step18 as s18  # noqa: E402
import stratified_tests as st  # noqa: E402

P_REPEAT = 0.055
P_SAMPLED = (0.004, 0.01)
THETAS_TICKET = (1.0, 1.3, 2.0)
THETAS_OFFSET = (0.5, 1.0)
DESIGNS = ((8, 25), (10, 25), (12, 25), (10, 40))   # (states, episodes per state per arm)
TAIL = 1e-12


def pmf_table(n, p):
    out = []
    for x in range(n + 1):
        w = comb(n, x) * p ** x * (1 - p) ** (n - x)
        if w > TAIL:
            out.append((x, w))
    return out


def p_t1(n, p_r, p_s, alpha=0.025):
    return sum(wr * ws for xr, wr in pmf_table(n, p_r) for xs, ws in pmf_table(n, p_s)
               if st.fisher_greater(xr, n, xs, n) < alpha)


def ratio_probs(n, p_ref, theta):
    """(P(upper < 2), P(lower > 1), P(lower > 0.5)) for rate(arm) / rate(ref), equal counts n."""
    up2 = lo1 = lo_half = 0.0
    for xr, wr in pmf_table(n, p_ref):
        for xa, wa in pmf_table(n, theta * p_ref):
            lo, hi = s18.ratio_interval(xa, xr)
            w = wr * wa
            up2 += w * (hi < 2)
            lo1 += w * (lo > 1)
            lo_half += w * (lo > s18.KEEP)
    return up2, lo1, lo_half


def main():
    print(f"repeat {100 * P_REPEAT:.1f}%; pooled exact binomials; an estimate.")
    for s, b in DESIGNS:
        n = s * b
        print(f"\n{s} states x {b} episodes = {n} per arm ({4 * n} episodes in 4 arms)")
        for p_s in P_SAMPLED:
            print(f"  T1 repeat > sampled ({100 * p_s:.1f}%): P(pass at 0.025) {p_t1(n, P_REPEAT, p_s):.3f}")
        for t in THETAS_TICKET:
            up2, lo1, _ = ratio_probs(n, P_REPEAT, t)
            print(f"  ticket at {t:.1f} x repeat: P(ratio upper < 2) {up2:.3f}, P(ratio lower > 1) {lo1:.3f}")
        for t in THETAS_OFFSET:
            _, _, half = ratio_probs(n, P_REPEAT, t)
            print(f"  offset at {t:.1f} x repeat: P(keeps half) {half:.3f}")


if __name__ == "__main__":
    main()
