"""Split the variance of single-episode success into task, reproducible state-within-task and execution parts.

Balanced nested random-effects model, method of moments (the standard one-way nested ANOVA estimators):
Y_tsr = mu + T_t + S_ts + E_tsr, with T tasks, n states per task and k runs per state; Y is 0/1.

- execution: sigma2_E = mean over cells of the unbiased within-cell variance, k / (k - 1) * m (1 - m);
- state within task: sigma2_S = (mean over tasks of the unbiased variance of the task's cell means) - sigma2_E / k;
- task: sigma2_T = (unbiased variance of the task means) - (sigma2_S + sigma2_E / k) / n.

A negative moment estimate is truncated at 0 for the shares (the raw value is kept). Shares are each part over the sum
of the three (truncated) parts. Keller et al. (arXiv 2610.29730, Sec. 3.3 and 4.4) describe the same three-way split in
words, "corrected for the sampling variance of three-execution means", without giving their estimator, so this is our
estimator for their quantity, not a reproduction of their computation.
"""
from __future__ import annotations

import random
from statistics import mean


def cells_from_rows(rows) -> dict:
    """{(task, state): [0/1 outcomes]} from rows with task_id, init_state, success."""
    out: dict = {}
    for r in rows:
        out.setdefault((int(r["task_id"]), int(r["init_state"])), []).append(int(r["success"]))
    return out


def check_balanced(cells: dict) -> tuple[list, int, int]:
    """(tasks, states per task, runs per state); refuses an unbalanced or degenerate design."""
    tasks = sorted({t for t, _ in cells})
    per_task = {t: sorted(s for tt, s in cells if tt == t) for t in tasks}
    n_states = {len(v) for v in per_task.values()}
    runs = {len(v) for v in cells.values()}
    if len(n_states) != 1 or len(runs) != 1:
        raise ValueError(f"unbalanced design: states per task {sorted(n_states)}, runs per state {sorted(runs)}")
    n, k = n_states.pop(), runs.pop()
    if len(tasks) < 2 or n < 2 or k < 2:
        raise ValueError(f"need at least 2 tasks, 2 states per task and 2 runs per state (got {len(tasks)}, {n}, {k})")
    return tasks, n, k


def _var(xs) -> float:
    m = mean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def decompose(cells: dict) -> dict:
    tasks, n, k = check_balanced(cells)
    m = {c: mean(v) for c, v in cells.items()}
    sigma2_e = mean(k / (k - 1) * p * (1 - p) for p in m.values())
    task_means = {t: mean(m[c] for c in m if c[0] == t) for t in tasks}
    within = mean(_var([m[c] for c in m if c[0] == t]) for t in tasks)
    sigma2_s = within - sigma2_e / k
    sigma2_t = _var(list(task_means.values())) - (sigma2_s + sigma2_e / k) / n
    parts = {"task": sigma2_t, "state": sigma2_s, "execution": sigma2_e}
    pos = {key: max(v, 0.0) for key, v in parts.items()}
    total = sum(pos.values())
    all_y = [y for v in cells.values() for y in v]
    p = mean(all_y)
    return {"tasks": tasks, "states_per_task": n, "runs_per_state": k, "episodes": len(all_y),
            "success_rate": p, "raw": parts,
            "shares": {key: (v / total if total > 0 else float("nan")) for key, v in pos.items()},
            "bernoulli_variance": p * (1 - p)}


def bootstrap(cells: dict, reps: int = 2000, seed: int = 0, level: float = 0.95) -> dict:
    """Percentile intervals of the shares: tasks resampled, then states within each drawn task, each state keeping
    its own runs. Runs are not resampled: drawing k runs with replacement shrinks the within-state variance by
    (k - 1) / k (a third at k = 3), which would bias the execution share down."""
    tasks, n, k = check_balanced(cells)
    by_task = {t: [cells[c] for c in sorted(cells) if c[0] == t] for t in tasks}
    rng = random.Random(seed)
    draws = {"task": [], "state": [], "execution": []}
    for _ in range(reps):
        new = {}
        for i in range(len(tasks)):
            t = rng.choice(tasks)
            for j in range(n):
                new[(i, j)] = list(rng.choice(by_task[t]))
        shares = decompose(new)["shares"]
        for key in draws:
            draws[key].append(shares[key])
    return {key: percentile_interval(xs, level) for key, xs in draws.items()}


def percentile_interval(xs, level: float = 0.95) -> tuple[float, float]:
    """(lower, upper) percentile interval: the values at positions floor(q * (m - 1)) of the m sorted non-NaN draws,
    q = (1 - level) / 2 and 1 - (1 - level) / 2. A draw with all parts zero has no shares (NaN) and is left out."""
    xs = sorted(x for x in xs if x == x)
    if not xs:
        return float("nan"), float("nan")
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    m = len(xs) - 1  # positions rounded to 9 digits first, so (1 - 0.8) / 2 * 100 = 9.99999... gives 10, not 9
    return xs[int(round(lo_q * m, 9))], xs[int(round(hi_q * m, 9))]
