"""Stage 2 S2 design input (no new episodes): how often step 16's ids succeed on the states of 0-29 that resist
sampling, taken in random order and in per-task "ticket" order.

The ticket order of a state ranks its task's 50 ids by their success rate on the task's *other* map states (leave the
state out, ties by id), as a per-task ticket chosen without the state would. Resistant states are those with no
sampled success on at least 16 episodes before step 16: step 1's systematic states (0 of 16) and step 8's eligible
states (0 of 32) among states 0-29 of tasks 0, 4, 6 and 7. Output: per state and pooled, the success rate of all 50
ids and of the first B ids in ticket order, for B in BUDGETS. Exploratory: it informs the S2 power calculation only.

    python noise_reachability/calibration/stage2_s2_ticket_rate.py \
        --table week6/noise_reachability_step16_kaggle/run/step16_table_parts5.csv --out <file>
"""
import argparse
import csv
import json
from collections import defaultdict

RESISTANT = {  # (task, state): source
    **{(0, s): "step1 0/16" for s in (2, 5, 6, 7, 8)}, (4, 2): "step1 0/16", (6, 8): "step1 0/16",
    **{k: "step8 0/32" for k in ((0, 11), (4, 11), (6, 12), (0, 14), (4, 18), (6, 14), (0, 27), (4, 26), (6, 20))},
}
BUDGETS = (5, 10, 16, 25, 50)


def load(path):
    out = defaultdict(dict)  # (task, state) -> {id: success}
    for r in csv.DictReader(open(path)):
        out[(int(r["task_id"]), int(r["init_state"]))][int(r["noise_id"])] = int(r["success"])
    return out


def ticket_order(table, task, state):
    """The task's ids ranked by success rate on its other map states, best first (ties by id)."""
    wins, n = defaultdict(int), defaultdict(int)
    for (t, s), row in table.items():
        if t == task and s != state:
            for k, y in row.items():
                wins[k] += y
                n[k] += 1
    return sorted(table[(task, state)], key=lambda k: (-wins[k] / n[k], k))


def summarise(table, budgets=BUDGETS):
    rows, pooled = [], {b: [0, 0] for b in budgets}
    for key in sorted(RESISTANT):
        if key not in table:
            continue
        order = ticket_order(table, *key)
        if len(order) != 50:
            raise SystemExit(f"{key}: {len(order)} ids, expected 50")
        rec = {"task": key[0], "state": key[1], "source": RESISTANT[key],
               "all50": sum(table[key].values())}
        for b in budgets:
            hits = sum(table[key][k] for k in order[:b])
            rec[f"ticket_top{b}"] = hits
            pooled[b][0] += hits
            pooled[b][1] += b
        rows.append(rec)
    return rows, pooled


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--table", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rows, pooled = summarise(load(a.table))
    lines = [f"resistant states found in the map: {len(rows)} of {len(RESISTANT)}",
             "task/state source: successes of all 50 ids | of the first B ids in ticket order (B = "
             + ", ".join(map(str, BUDGETS)) + ")"]
    for r in rows:
        lines.append(f"{r['task']}/{r['state']} ({r['source']}): {r['all50']}/50 | "
                     + ", ".join(f"{r[f'ticket_top{b}']}/{b}" for b in BUDGETS))
    n_all = sum(r["all50"] for r in rows)
    lines.append(f"pooled, random order (all 50 ids): {n_all}/{50 * len(rows)} = {n_all / (50 * len(rows)):.3f}")
    for b, (h, n) in pooled.items():
        lines.append(f"pooled, ticket order, first {b}: {h}/{n} = {h / n:.3f}")
    text = "\n".join(lines) + "\n"
    open(a.out, "w").write(text)
    json.dump({"rows": rows, "pooled": {str(b): v for b, v in pooled.items()}}, open(a.out + ".json", "w"), indent=1)
    print(text, end="")


if __name__ == "__main__":
    main()
