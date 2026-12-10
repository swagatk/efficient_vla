"""noise_reachability/stage2_s0_variance.py: loading refuses duplicates and gaps; the committed data reproduce."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "noise_reachability"))
import stage2_s0_variance as s0v  # noqa: E402

HEADER = "task_id,seed,init_state,success\n"


def fake_repo(tmp_path, rows_by_source):
    for name, rel in s0v.SOURCES.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(HEADER + "".join(rows_by_source.get(name, [])))
    return tmp_path


def test_duplicate_episode_across_sources_is_refused(tmp_path):
    repo = fake_repo(tmp_path, {"step0": ["0,1,2,1\n"], "step1": ["0,1,2,0\n"]})
    with pytest.raises(SystemExit, match="duplicated"):
        s0v.load(repo)


def test_missing_episode_is_refused():
    episodes = {(0, seed, s): 1 for seed in range(3) for s in range(10)}
    del episodes[(0, 2, 7)]
    with pytest.raises(SystemExit, match="missing episode task 0 seed 2 state 7"):
        s0v.design_cells(episodes, (0,), range(3))


def test_design_cells_orders_runs_by_seed():
    episodes = {(0, seed, s): int(seed == 1) for seed in range(3) for s in range(10)}
    cells = s0v.design_cells(episodes, (0,), range(3))
    assert cells[(0, 4)] == [0, 1, 0] and len(cells) == 10


def test_committed_data_give_the_reported_weak5_split():
    episodes, _ = s0v.load(s0v.REPO)
    d = s0v.vd.decompose(s0v.design_cells(episodes, *s0v.DESIGNS["weak5_k16"][:2]))
    assert d["episodes"] == 800 and round(d["success_rate"], 4) == round(377 / 800, 4)   # step 1's 377/800
    assert sum(d["raw"].values()) == pytest.approx(d["bernoulli_variance"], abs=0.01)
