"""Exact stratified two-group tests over initial states (Stage 2 plan S0; README "## Stage 2 S0").

Steps 8, 11, 18 and 19 pool their episodes over states and run one Fisher exact test. When one state carries most of
the successes (step 8's 7/33 has 25 of `repeat`'s 38 in test 2), a pooled test can be read as a result about that
state. This module gives, for strata (one per state) of two groups:

- ``exact_stratified_greater``: the exact conditional test of a common odds ratio of 1 against group 1 being higher,
  i.e. the exact one-sided Cochran-Mantel-Haenszel test. Conditional on every stratum's margins, the sum over strata of
  group 1's successes has the convolution of the strata's hypergeometric distributions; the p-value is its upper tail
  at the observed sum. Computed with integers, so exact.
- ``mantel_haenszel_or``: the Mantel-Haenszel common odds ratio (group 1 against group 2).
- ``fisher_greater``: the pooled one-sided Fisher test with unequal group sizes (the registered tests' form).
- ``leave_one_out``: the stratified p with each stratum left out in turn.

Pure Python (math.comb only) so it runs under ``python -S``, as the step analyses do.
"""
from __future__ import annotations

from math import comb, inf


def check_strata(strata) -> list[tuple[int, int, int, int]]:
    """Strata as (a1, n1, a2, n2): successes and episodes of group 1, then of group 2."""
    out = []
    for s in strata:
        a1, n1, a2, n2 = (int(x) for x in s)
        if any(x != y for x, y in zip((a1, n1, a2, n2), s)):
            raise ValueError(f"stratum {s!r}: counts must be integers")
        if not (0 <= a1 <= n1 and 0 <= a2 <= n2 and n1 + n2 > 0):
            raise ValueError(f"stratum {s!r}: need 0 <= a <= n in each group")
        out.append((a1, n1, a2, n2))
    if not out:
        raise ValueError("no strata")
    return out


def _weights(a1, n1, a2, n2) -> tuple[int, list[int], int]:
    """Group 1's possible successes given the stratum's margins: (lowest value, integer weights, total weight)."""
    m = a1 + a2
    lo, hi = max(0, m - n2), min(n1, m)
    w = [comb(n1, k) * comb(n2, m - k) for k in range(lo, hi + 1)]
    return lo, w, comb(n1 + n2, m)


def exact_stratified_greater(strata) -> float:
    """One-sided exact conditional p that group 1's odds of success exceed group 2's, common over strata."""
    strata = check_strata(strata)
    dist, offset, total = [1], 0, 1      # integer weights of S = sum of group-1 successes, from S = offset upward
    for a1, n1, a2, n2 in strata:
        lo, w, t = _weights(a1, n1, a2, n2)
        new = [0] * (len(dist) + len(w) - 1)
        for i, x in enumerate(dist):
            if x:
                for j, y in enumerate(w):
                    new[i + j] += x * y
        dist, offset, total = new, offset + lo, total * t
    observed = sum(s[0] for s in strata)
    tail = sum(dist[observed - offset:])
    return tail / total


def fisher_greater(a1: int, n1: int, a2: int, n2: int) -> float:
    """Pooled one-sided Fisher p that group 1 is the higher (one stratum of the stratified test)."""
    return exact_stratified_greater([(a1, n1, a2, n2)])


def pooled(strata) -> tuple[int, int, int, int]:
    strata = check_strata(strata)
    return tuple(sum(s[i] for s in strata) for i in range(4))


def mantel_haenszel_or(strata) -> float:
    """Mantel-Haenszel common odds ratio of group 1 against group 2 (inf if group 2 never succeeds where it can)."""
    num = den = 0.0
    for a1, n1, a2, n2 in check_strata(strata):
        n = n1 + n2
        num += a1 * (n2 - a2) / n
        den += a2 * (n1 - a1) / n
    if den == 0:
        return inf if num > 0 else float("nan")
    return num / den


def leave_one_out(strata, labels) -> dict:
    """Stratified p with each stratum left out; strata whose removal leaves nothing are skipped."""
    strata = check_strata(strata)
    if len(labels) != len(strata):
        raise ValueError("one label per stratum")
    out = {}
    for i, lab in enumerate(labels):
        rest = strata[:i] + strata[i + 1:]
        if rest:
            out[lab] = exact_stratified_greater(rest)
    return out


def largest_share(strata, labels) -> tuple[str, float]:
    """The stratum with most of group 1's successes, and its share of them (0 if group 1 has none)."""
    strata = check_strata(strata)
    total = sum(s[0] for s in strata)
    i = max(range(len(strata)), key=lambda j: strata[j][0])
    return labels[i], (strata[i][0] / total if total else 0.0)


def favouring(strata) -> dict:
    """How many strata have group 1's rate above, equal to and below group 2's (descriptive)."""
    up = eq = down = 0
    for a1, n1, a2, n2 in check_strata(strata):
        d = a1 * n2 - a2 * n1
        up, eq, down = up + (d > 0), eq + (d == 0), down + (d < 0)
    return {"above": up, "equal": eq, "below": down}
