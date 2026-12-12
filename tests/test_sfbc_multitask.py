"""self_filtered_bc --task_ids (Stage 2 S4): one adapter trained on several tasks' episodes. Off by default (the
single-task checks are unchanged); training accepts only the listed tasks; evaluation accepts the adapter only on them."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "self_filtered_bc"))
import self_filtered_bc as sfbc  # noqa: E402

COMMON = ["--policy_path", "pp", "--output_dir", "o"]


def meta(task, source="noise_search", policy="pp"):
    return {"task_id": task, "policy_path": policy, "source": source}


def test_default_is_single_task():
    a = sfbc.parse_args(["--stage", "train", "--task_id", "6"] + COMMON)
    assert a.task_ids == "" and sfbc.trained_tasks(a) == {6}
    sfbc.check_episode_metas([meta(6)], a)
    with pytest.raises(SystemExit, match="task_id=4"):
        sfbc.check_episode_metas([meta(6), meta(4)], a)


def test_multi_task_accepts_listed_tasks_only():
    a = sfbc.parse_args(["--stage", "train", "--task_id", "0", "--task_ids", "7,0, 4,6"] + COMMON)
    assert a.task_ids == "0,4,6,7" and sfbc.trained_tasks(a) == {0, 4, 6, 7}
    sfbc.check_episode_metas([meta(0), meta(4), meta(6), meta(7)], a)
    with pytest.raises(SystemExit, match="task_id=8"):
        sfbc.check_episode_metas([meta(0), meta(8)], a)
    with pytest.raises(SystemExit, match="policy_path"):
        sfbc.check_episode_metas([meta(4, policy="other")], a)


@pytest.mark.parametrize("extra", [
    ["--stage", "train", "--task_id", "5", "--task_ids", "0,4"],                       # must include --task_id
    ["--stage", "train", "--task_id", "0", "--task_ids", "0,4", "--val_init_states", "45-49"],
    ["--stage", "train", "--task_id", "0", "--task_ids", "0,4", "--val_demo_every", "5"],
])
def test_refused(extra):
    with pytest.raises(SystemExit):
        sfbc.parse_args(extra + COMMON)


def adapter(tmp_path, **cfg):
    d = tmp_path / "adapter"
    d.mkdir()
    base = {k: getattr(eval_args(0), k) for k in sfbc.BASE_KEYS}      # trained with task 0, else as evaluated
    (d / "run_config.json").write_text(json.dumps(base | cfg))
    return d


class _Model:
    class vlm_with_expert:
        lm_expert = None

    def to(self, device):
        return self


class _Base:
    def __init__(self):
        self.policy = type("P", (), {"model": _Model(), "config": type("C", (), {"device": "cpu"})(),
                                     "eval": lambda self: None})()


def eval_args(task):
    return sfbc.parse_args(["--stage", "eval", "--task_id", str(task), "--n_action_steps", "10"] + COMMON)


def test_evaluation_accepts_a_multi_task_adapter_on_its_tasks_only(tmp_path, monkeypatch):
    import vla_core.lora as lora
    monkeypatch.setattr(lora, "load_lora", lambda module, d: "loaded")
    monkeypatch.setattr(lora, "load_heads", lambda model, d: False)
    d = adapter(tmp_path, task_ids=[0, 4, 6, 7])
    for t in (0, 4, 6, 7):
        b = _Base()
        sfbc.attach_lora(b, d, eval_args(t))
        assert b.policy.model.vlm_with_expert.lm_expert == "loaded"
    with pytest.raises(SystemExit, match="trained on tasks"):
        sfbc.attach_lora(_Base(), d, eval_args(8))


def test_a_single_task_adapter_still_needs_its_task(tmp_path):
    d = adapter(tmp_path)
    with pytest.raises(SystemExit, match="task_id"):
        sfbc.attach_lora(_Base(), d, eval_args(4))
