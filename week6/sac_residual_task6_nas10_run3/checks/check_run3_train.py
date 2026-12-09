"""Independent check of run 3 v2 (train): provenance, checkpoint history vs log, protected seed rows intact,
H2 / H4 recomputed against run 1's committed logs, collect folder unchanged from v1."""
import hashlib, json, re, subprocess, sys
from pathlib import Path
import numpy as np, torch
from scipy.stats import binomtest, fisher_exact
sys.path.insert(0, "rl_based_tuning")
from train_online_sac import load_seed_replay
O = Path(sys.argv[1]); ok = True
def bad(m):
    global ok; ok = False; print("FAIL", m)
def eps(log):
    d = {}
    for l in open(log):
        m = re.match(r"\[train\] ep (\d+)/\d+ init (\d+): success=(\d)", l)
        if m: d[int(m[1])] = (int(m[2]), int(m[3]))
    return d
seed_arrays, summ = load_seed_replay(O / "collect_run3/seed_manifest.json", range(10))
print("manifest", summ["manifest_sha256"][:12], summ["transitions"])
# collect folder identical to v1 archive
v1 = Path.home() / "archive/efficient_vla/sac-residual-nas10-run3-v1-collect/sac_residual_task6/collect_run3"
for f in v1.rglob("*"):
    if f.is_file():
        g = O / "collect_run3" / f.relative_to(v1)
        if not g.is_file() or g.read_bytes() != f.read_bytes(): bad(f"collect differs {f}")
pairs = []; tot3 = tot1 = 0
for s in range(3):
    d = O / f"nas10_run3/seed_{s}"
    for l in open(d / "provenance.jsonl"):
        r = json.loads(l)
        if r["git_commit"] != "9c5a146cd14ee69f2584c659c1303b2c84ad132a" or r["git_dirty"]: bad(f"prov {s}")
        if r["settings"]["seed_replay"] is None or r["settings"]["seed"] != s or r["settings"]["exploration_rho"] is not None: bad(f"settings {s}")
    ck = torch.load(d / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    hist = list(ck["success_history"])
    mine = eps(O / f"logs/train_nas10_run3_seed{s}.log")
    ref = eps(f"week6/sac_residual_task6_nas10_run1/train/logs/train_nas10_run1_seed{s}.log")
    if sorted(mine) != list(range(1, 101)) or sorted(ref) != list(range(1, 101)): bad(f"episodes {s}")
    if [mine[e][1] for e in range(1, 101)] != [int(x) for x in hist]: bad(f"log vs checkpoint {s}")
    if any(mine[e][0] != ref[e][0] for e in mine): bad(f"init states differ {s}")
    k = sum(hist[5:]); p = fisher_exact([[k, 95 - k], [21, 19]], alternative="less").pvalue
    print(f"seed {s}: total {sum(hist)}/100, eps 6-100 {k}/95 (run1 {sum(ref[e][1] for e in range(6,101))}/95), H2 Fisher p {p:.4f}")
    pairs += [(mine[e][1], ref[e][1]) for e in range(6, 101)]
    # replay: protected rows are exactly the seed transitions
    rb = np.load(d / "replay_buffer.npz")
    if int(rb["protected"]) != 6255: bad(f"protected {s} {rb['protected']}")
    for key in ("image", "state", "delta", "reward", "terminal", "base_action"):
        if not np.array_equal(rb[key][:6255], seed_arrays[key]): bad(f"seed rows changed {s} {key}")
    if not rb["from_success"][:6255].all(): bad(f"flags {s}")
    print(f"   replay size {int(rb['size'])}, capacity {int(rb['capacity'])}, pos {int(rb['pos'])}, protected {int(rb['protected'])}")
both = sum(a and b for a, b in pairs); o3 = sum(a and not b for a, b in pairs); o1 = sum(b and not a for a, b in pairs)
p = binomtest(o3, o3 + o1, 0.5, alternative="greater").pvalue
print(f"H4: {len(pairs)} pairs: run3 {both+o3}, run1 {both+o1}; only run3 {o3}, only run1 {o1}; one-sided McNemar p {p:.4f}")
# per-seed H4 (README addition)
for s in range(3):
    pp = pairs[s*95:(s+1)*95]; a = sum(x and not y for x, y in pp); b = sum(y and not x for x, y in pp)
    print(f"   seed {s}: only run3 {a}, only run1 {b}, p {binomtest(a, a+b, 0.5, alternative='greater').pvalue:.3f}")
print("ALL OK" if ok else "PROBLEMS")
