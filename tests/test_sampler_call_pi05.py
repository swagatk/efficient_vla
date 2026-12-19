"""The sampler wrappers on pi0.5's call (sampler_call.py): pi0.5 calls ``sample_actions(images, img_masks, tokens,
masks, states=None, state_masks=None)`` by keyword, where SmolVLA and pi0 pass ``state`` by position. A fake with
pi0.5's signature checks that fixed noise, the noise processes and noise selection pass the call through with the right
noise, that the base's own noise, fixed, gives its chunk exactly (step 5a's first check), and that steering and the
feature recorder refuse it. A source check (no import of lerobot) pins the three real signatures and call sites."""
import ast
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "noise_reachability"))
import deep_noise_search as dns  # noqa: E402
import first_features as ff  # noqa: E402
import noise_processes as npr  # noqa: E402
import noise_selection as nsel  # noqa: E402
import noise_steering as nst  # noqa: E402
from sampler_call import batch_and_device  # noqa: E402

CHUNK, MAX_DIM, ACT_DIM, STEPS = 6, 5, 3, 4


class FakePi05(torch.nn.Module):
    """pi0.5's PI05Pytorch.sample_actions signature and noise draw: noise from sample_noise with the batch of the
    tokens when none is given, Euler steps through self.denoise_step(...) by keyword, the velocity depending on the
    observation (images and tokens; pi0.5 has no separate state)."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(chunk_size=CHUNK, max_action_dim=MAX_DIM)
        self.w = torch.nn.Linear(MAX_DIM, MAX_DIM)
        self.calls = []

    def sample_noise(self, shape, device):
        return torch.normal(0.0, 1.0, size=shape, device=device)

    def sample_actions(self, images, img_masks, tokens, masks, states=None, state_masks=None, noise=None,
                       num_steps=None, **kwargs):
        self.calls.append({"states": states, "state_masks": state_masks, "noise": noise, "kwargs": kwargs})
        if noise is None:
            noise = self.sample_noise((tokens.shape[0], CHUNK, MAX_DIM), tokens.device)
        obs = (images[0].mean(dim=(1, 2, 3)) + tokens.float().sum(1))[:, None, None]
        if states is not None:
            obs = obs + states.sum(dim=(1, 2))[:, None, None]
        x = noise
        for k in range(STEPS):
            t = torch.full((x.shape[0],), 1.0 - k / STEPS)
            x = x - self.denoise_step(prefix_pad_masks=masks, past_key_values=None, x_t=x, timestep=t, obs=obs) / STEPS
        return x

    def denoise_step(self, prefix_pad_masks, past_key_values, x_t, timestep, obs):
        return torch.tanh(self.w(x_t)) * timestep[:, None, None] + obs


def fake_policy():
    torch.manual_seed(0)
    model = FakePi05()
    cfg = SimpleNamespace(n_action_steps=2, chunk_size=CHUNK, max_action_dim=MAX_DIM,
                          action_feature=SimpleNamespace(shape=(ACT_DIM,)))
    return SimpleNamespace(model=model, config=cfg)


def obs(batch=1, seed=1):
    g = torch.Generator().manual_seed(seed)
    images = [torch.rand(batch, 3, 4, 4, generator=g)]
    img_masks = [torch.ones(batch, dtype=torch.bool)]
    tokens = torch.randint(0, 5, (batch, 3), generator=g)
    masks = torch.ones(batch, 3, dtype=torch.bool)
    return images, img_masks, tokens, masks


def pi05_call(policy, o, **kw):
    """How PI05Policy.predict_action_chunk calls it (modeling_pi05.py): four positional, states by keyword."""
    return policy.model.sample_actions(*o, states=kw.pop("states", None), state_masks=kw.pop("state_masks", None), **kw)


# ---------------------------------------------------------------- batch_and_device


def test_batch_and_device_from_the_state_when_passed_by_position_else_the_tokens():
    tokens, state = torch.zeros(1, 3), torch.zeros(2, 8)
    assert batch_and_device((None, None, tokens, None, state)) == (2, state.device)   # SmolVLA / pi0: the state
    assert batch_and_device((None, None, tokens, None)) == (1, tokens.device)         # pi0.5: the tokens
    assert batch_and_device((None, None, tokens, None, None)) == (1, tokens.device)   # pi0.5's states=None by position
    for n in (3, 6):
        with pytest.raises(TypeError, match="4 or 5 positional"):
            batch_and_device(tuple([tokens] * n))


# ---------------------------------------------------------------- fixed noise and noise processes


def test_fixed_noise_reaches_pi05_and_passes_states_through():
    p = fake_policy()
    z = dns.make_noise("repeat", 3, CHUNK, MAX_DIM)
    dns.install_fixed_noise(p, z)
    states, smask = torch.ones(1, 1, 8), torch.ones(1, 1, dtype=torch.bool)
    pi05_call(p, obs())
    pi05_call(p, obs(seed=2), states=states, state_masks=smask, inference_delay=0)
    a, b = p.model.calls
    assert torch.equal(a["noise"], z) and torch.equal(b["noise"], z)
    assert a["states"] is None and a["state_masks"] is None
    assert b["states"] is states and b["state_masks"] is smask and b["kwargs"] == {"inference_delay": 0}
    dns.uninstall_fixed_noise(p)
    assert "sample_actions" not in vars(p.model)


def test_the_base_own_noise_fixed_gives_its_chunk_exactly_on_pi05():
    """check_step5a's first check on the fake: the noise the base draws for a seed, installed as fixed noise, gives
    the base's chunk bit for bit."""
    p, o = fake_policy(), obs()
    torch.manual_seed(11)
    base = pi05_call(p, o)
    torch.manual_seed(11)
    drawn = p.model.sample_noise((1, CHUNK, MAX_DIM), torch.device("cpu"))
    dns.install_fixed_noise(p, drawn)
    torch.manual_seed(99)
    same = pi05_call(p, o)
    assert torch.equal(same, base)
    other = dns.make_noise("full", 0, CHUNK, MAX_DIM)
    dns.uninstall_fixed_noise(p)
    dns.install_fixed_noise(p, other)
    with torch.no_grad():
        assert float((pi05_call(p, o) - base).abs().max()) > 1e-3


def test_fixed_noise_refusals_on_pi05():
    p = fake_policy()
    dns.install_fixed_noise(p, dns.make_noise("full", 0, CHUNK, MAX_DIM))
    with pytest.raises(ValueError, match="batch 2"):
        pi05_call(p, obs(batch=2))
    with pytest.raises(ValueError, match="supplies the noise"):
        pi05_call(p, obs(), noise=torch.zeros(1, CHUNK, MAX_DIM))
    with pytest.raises(TypeError, match="4 or 5 positional"):     # a noise by position (pi0.5: 7th) cannot slip in
        p.model.sample_actions(*obs(), None, None, torch.zeros(1, CHUNK, MAX_DIM))
    assert p.model.calls == []


def test_noise_process_feeds_its_sequence_on_pi05():
    p = fake_policy()
    npr.install_noise_process(p, npr.NoiseProcess("ar_repeat", 7, CHUNK, MAX_DIM, rho=0.5))
    for _ in range(3):
        pi05_call(p, obs())
    want = npr.NoiseProcess("ar_repeat", 7, CHUNK, MAX_DIM, rho=0.5)
    assert all(torch.equal(c["noise"], want.next()) for c in p.model.calls)
    with pytest.raises(ValueError, match="batch 2"):
        pi05_call(p, obs(batch=2))


def test_install_family_repeat_on_pi05():
    """P3's repeat arm: deep_noise_search.install_family, as run_episode calls it."""
    p = fake_policy()
    args = SimpleNamespace(family="repeat", rho=None, sigma=None)
    dns.install_family(p, args, noise_id=90012, episode_seed=91012, jitter=False)
    pi05_call(p, obs())
    assert torch.equal(p.model.calls[0]["noise"], dns.make_noise("repeat", 90012, CHUNK, MAX_DIM))
    dns.uninstall_fixed_noise(p)
    dns.install_family(p, SimpleNamespace(family="sampled", rho=None, sigma=None), 0, 1000, False)
    assert "sample_actions" not in vars(p.model)                  # sampled installs nothing


# ---------------------------------------------------------------- noise selection


def test_noise_selection_on_pi05_returns_one_of_its_samples():
    p, o = fake_policy(), obs()
    sel = nsel.install(p, 4, "medoid")
    torch.manual_seed(5)
    out = pi05_call(p, o)
    assert out.shape == (1, CHUNK, MAX_DIM) and len(sel.chosen) == 1
    call = p.model.calls[0]
    assert call["noise"].shape == (4, CHUNK, MAX_DIM) and call["states"] is None
    nsel.uninstall(p)
    i = sel.chosen[0]
    alone = p.model.sample_actions(*o, noise=call["noise"][i: i + 1])
    assert torch.allclose(out, alone, atol=1e-6)                   # the chosen row is that noise's own chunk


def test_noise_selection_repeats_pi05_states_and_refuses_unknown_tensors():
    p = fake_policy()
    nsel.install(p, 3, "medoid")
    pi05_call(p, obs(), states=torch.ones(1, 1, 8), state_masks=torch.ones(1, 1, dtype=torch.bool))
    c = p.model.calls[0]
    assert c["states"].shape == (3, 1, 8) and c["state_masks"].shape == (3, 1)
    with pytest.raises(ValueError, match="prev_chunk_left_over"):
        pi05_call(p, obs(), prev_chunk_left_over=torch.zeros(1, 2))
    with pytest.raises(ValueError, match="batch 2"):
        pi05_call(p, obs(batch=2))


# ---------------------------------------------------------------- steering and the recorder refuse pi0.5


def test_steering_and_feature_recorder_refuse_pi05():
    p = fake_policy()
    p.config.n_action_steps = 2
    nst.install(p, lambda feats, drawn: None)
    with pytest.raises(ValueError, match="pi0.5 passes none"):
        pi05_call(p, obs())
    nst.uninstall(p)
    nst.install_repeated(p, lambda feats: None)
    with pytest.raises(ValueError, match="pi0.5 passes none"):
        pi05_call(p, obs())
    nst.uninstall(p)
    dns.install_fixed_noise(p, dns.make_noise("full", 0, CHUNK, MAX_DIM))
    ff.install_first_features(p, {})
    with pytest.raises(ValueError, match="pi0.5\\s+passes none"):
        pi05_call(p, obs())
    assert p.model.calls == []


# ---------------------------------------------------------------- the real signatures (source, no import)


def _lerobot_source(rel):
    root = importlib.util.find_spec("lerobot")
    if root is None:
        pytest.skip("lerobot is not installed")
    return ast.parse(Path(root.submodule_search_locations[0], rel).read_text())


def _method(tree, cls, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    return item
    raise AssertionError(f"{cls}.{name} not found")


def _sample_actions_calls(fn):
    return [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr == "sample_actions"]


@pytest.mark.parametrize("rel, model_cls, policy_cls, caller, positional, keywords", [
    ("policies/pi05/modeling_pi05.py", "PI05Pytorch", "PI05Policy", "predict_action_chunk", 4,
     {"states", "state_masks"}),
    ("policies/pi0/modeling_pi0.py", "PI0Pytorch", "PI0Policy", "predict_action_chunk", 5, set()),
    ("policies/smolvla/modeling_smolvla.py", "VLAFlowMatching", "SmolVLAPolicy", "_get_action_chunk", 5, {"noise"}),
])
def test_real_signatures_and_call_sites(rel, model_cls, policy_cls, caller, positional, keywords):
    """What sampler_call.py assumes of the installed lerobot: noise comes after the fifth parameter, and the policy's
    chunk method passes 4 (pi0.5) or 5 (pi0, SmolVLA) arguments by position, the rest by keyword."""
    tree = _lerobot_source(rel)
    params = [a.arg for a in _method(tree, model_cls, "sample_actions").args.args]
    assert params.index("noise") > 5                               # self + 5 positional before it
    calls = _sample_actions_calls(_method(tree, policy_cls, caller))
    assert len(calls) == 1
    (call,) = calls
    assert len(call.args) == positional
    assert {k.arg for k in call.keywords if k.arg is not None} == keywords
