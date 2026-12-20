"""vla_core/xvla.py: X-VLA behind the sampler call the noise wrappers intercept, and its absolute control.

lerobot's own ``XVLAModel.generate_actions`` and ``EE6DActionSpace`` run unchanged on a small stand-in for the
Florence-2 encoder and the soft-prompted transformer (CPU, random weights), so the copy in ``vla_core.xvla`` is
compared with the real code, not with a re-implementation.
"""
import hashlib
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "noise_reachability"))

from lerobot.policies.xvla.action_hub import build_action_space  # noqa: E402
from lerobot.policies.xvla.modeling_xvla import XVLAModel, XVLAPolicy  # noqa: E402

from vla_core import xvla  # noqa: E402

CHUNK, DIM, B = 30, 20, 1


class TinyTransformer(nn.Module):
    """Depends on every input generate_actions passes, so a wrong argument changes the output."""

    def __init__(self):
        super().__init__()
        self.a = nn.Linear(DIM, DIM)
        self.p = nn.Linear(20, DIM)
        self.d = nn.Embedding(30, DIM)

    def forward(self, domain_id, action_with_noise, proprio, t, vlm_features, aux_visual_inputs=None):
        return (self.a(action_with_noise) + self.p(proprio)[:, None] + self.d(domain_id)[:, None]
                + t.view(-1, 1, 1) * vlm_features.mean(dim=1, keepdim=True)[..., :DIM])


class TinyModel(nn.Module):
    """The attributes XVLAModel.generate_actions reads, with lerobot's real ee6d action space."""

    def __init__(self, max_action_dim=DIM, chunk_size=CHUNK):
        super().__init__()
        self.config = SimpleNamespace(num_denoising_steps=10, max_action_dim=max_action_dim, chunk_size=chunk_size,
                                      dtype="float32")
        self.chunk_size = CHUNK
        self.action_space = build_action_space("ee6d")
        self.dim_action = self.action_space.dim_action
        self.transformer = TinyTransformer()
        self.vis = nn.Linear(4, 32)

    def _get_target_dtype(self):
        return torch.float32

    def forward_vlm(self, input_ids, image_input, image_mask):
        f = self.vis(image_input.flatten(2)[..., :4]) + input_ids.float().mean() * 0.01
        return {"vlm_features": f}


def inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(0, 100, (B, 7), generator=g), torch.rand(B, 3, 2, 2, generator=g),
            torch.ones(B, 3, dtype=torch.bool), torch.full((B,), 3, dtype=torch.long), torch.randn(B, 20, generator=g))


def lerobot_chunk(model, args, seed):
    torch.manual_seed(seed)
    ids, img, mask, dom, prop = args
    return XVLAModel.generate_actions(model, input_ids=ids, image_input=img, image_mask=mask, domain_id=dom,
                                      proprio=prop, steps=model.config.num_denoising_steps)


def test_the_copied_lerobot_methods_are_unchanged():
    for name, fn in (("XVLAModel.generate_actions", XVLAModel.generate_actions),
                     ("XVLAPolicy._get_action_chunk", XVLAPolicy._get_action_chunk)):
        assert hashlib.sha256(inspect.getsource(fn).encode()).hexdigest() == xvla.SOURCE_SHA256[name], (
            f"lerobot changed {name}: check vla_core/xvla.py against it, then update SOURCE_SHA256")


def test_without_noise_the_copy_draws_and_returns_what_lerobot_does():
    torch.manual_seed(1)
    model, args = TinyModel(), inputs()
    ref = lerobot_chunk(model, args, seed=123)
    torch.manual_seed(123)
    ours = xvla.sample_actions(model, *args)
    assert ref.shape == (B, CHUNK, DIM)
    assert torch.equal(ours, ref)
    # the RNG advanced by the same draw
    torch.manual_seed(123); lerobot_chunk(model, args, seed=123); a = torch.rand(1)
    torch.manual_seed(123); xvla.sample_actions(model, *args); b = torch.rand(1)
    assert torch.equal(a, b)


def inputs_batch(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(0, 100, (n, 7), generator=g), torch.rand(n, 3, 2, 2, generator=g),
            torch.ones(n, 3, dtype=torch.bool), torch.full((n,), 3, dtype=torch.long), torch.randn(n, 20, generator=g))


@pytest.mark.parametrize("n,steps", [(2, 10), (1, 1), (3, 4)])
def test_the_copy_equals_lerobot_at_other_batch_sizes_and_step_counts(n, steps):
    torch.manual_seed(1)
    model = TinyModel()
    model.config.num_denoising_steps = steps
    args = inputs_batch(n)
    ref = lerobot_chunk(model, args, seed=11)
    torch.manual_seed(11)
    assert torch.equal(xvla.sample_actions(model, *args), ref)
    torch.manual_seed(11)
    assert torch.equal(xvla.sample_actions(model, *args, steps=steps), ref)


def test_noise_selection_stops_on_xvla():
    from noise_selection import install

    policy = installed()
    policy.config = SimpleNamespace(num_denoising_steps=10, n_action_steps=10, chunk_size=CHUNK,
                                    action_feature=SimpleNamespace(shape=(7,)))
    install(policy, 4, "medoid")  # wraps only; the first inference needs model.denoise_step, which X-VLA lacks
    with pytest.raises(AttributeError, match="denoise_step"):
        policy._get_action_chunk({})


def test_the_base_noise_given_as_fixed_noise_gives_the_base_chunk_exactly():
    torch.manual_seed(1)
    model, args = TinyModel(), inputs()
    ref = lerobot_chunk(model, args, seed=7)
    torch.manual_seed(7)
    x1 = torch.randn(B, CHUNK, DIM)
    assert torch.equal(xvla.sample_actions(model, *args, noise=x1), ref)
    other = xvla.sample_actions(model, *args, noise=torch.randn(B, CHUNK, DIM))
    assert not torch.allclose(other, ref)


def test_sample_noise_is_the_draw_the_base_makes():
    # check_step5a's first check: seed, draw with model.sample_noise, fix that noise -> the base's own chunk
    policy = installed()
    ref = lerobot_chunk(policy.model, policy.batch_inputs, seed=21)
    torch.manual_seed(21)
    drawn = policy.model.sample_noise((1, CHUNK, DIM), torch.device("cpu"))
    assert drawn.dtype == torch.float32 and tuple(drawn.shape) == (1, CHUNK, DIM)
    assert torch.equal(xvla.sample_actions(policy.model, *policy.batch_inputs, noise=drawn), ref)


def test_no_graph_is_built_as_in_lerobot():
    model, args = TinyModel(), inputs()
    assert not xvla.sample_actions(model, *args).requires_grad
    assert not xvla.sample_actions(model, *args, noise=torch.randn(B, CHUNK, DIM)).requires_grad


def test_a_noise_of_another_shape_is_refused():
    model, args = TinyModel(), inputs()
    with pytest.raises(ValueError, match="noise has shape"):
        xvla.sample_actions(model, *args, noise=torch.randn(B, 50, 32))


class FakePolicy(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.config = SimpleNamespace(num_denoising_steps=10)
        self.batch_inputs = None

    def _build_model_inputs(self, batch):
        return dict(zip(xvla.INPUT_ORDER, self.batch_inputs))

    def _get_action_chunk(self, batch):  # lerobot's: calls generate_actions directly, ignoring any wrapper
        return self.model.generate_actions(**self._build_model_inputs(batch), steps=self.config.num_denoising_steps)


class TinyModelWithGenerate(TinyModel):
    generate_actions = XVLAModel.generate_actions


def installed():
    torch.manual_seed(1)
    policy = FakePolicy(TinyModelWithGenerate())
    policy.batch_inputs = inputs()
    xvla.install_sampler(policy)
    return policy


def test_install_adds_methods_through_the_class_not_the_instance():
    policy = installed()
    assert "sample_actions" not in vars(policy.model) and "_get_action_chunk" not in vars(policy)
    assert isinstance(policy.model, TinyModelWithGenerate) and isinstance(policy, FakePolicy)
    cls_model, cls_policy = type(policy.model), type(policy)
    xvla.install_sampler(policy)  # idempotent: no second subclass
    assert type(policy.model) is cls_model and type(policy) is cls_policy
    assert cls_model.__mro__[1] is xvla._ModelSampler and cls_policy.__mro__[1] is xvla._PolicyChunk


def test_the_policy_chunk_with_nothing_installed_equals_lerobots():
    policy = installed()
    torch.manual_seed(5)
    ours = policy._get_action_chunk({})
    ref = lerobot_chunk(policy.model, policy.batch_inputs, seed=5)
    assert torch.equal(ours, ref)


def test_the_fixed_noise_wrapper_reaches_the_chunk_and_uninstalls_cleanly():
    from deep_noise_search import install_fixed_noise, make_noise, uninstall_fixed_noise

    policy = installed()
    z = make_noise("repeat", 3, policy.model.config.chunk_size, policy.model.config.max_action_dim)
    assert tuple(z.shape) == (1, CHUNK, DIM)
    install_fixed_noise(policy, z)
    a = policy._get_action_chunk({})
    torch.manual_seed(99)
    b = policy._get_action_chunk({})
    assert torch.equal(a, b)
    assert torch.equal(a, xvla.sample_actions(policy.model, *policy.batch_inputs, noise=z))
    uninstall_fixed_noise(policy)
    # the adapter survives the wrapper's uninstall (eval_noise_selection uninstalls before every episode)
    torch.manual_seed(5)
    assert torch.equal(policy._get_action_chunk({}), lerobot_chunk(policy.model, policy.batch_inputs, seed=5))


def test_a_noise_process_reaches_every_inference():
    from noise_processes import NoiseProcess, install_noise_process
    from deep_noise_search import uninstall_fixed_noise

    policy = installed()
    proc = NoiseProcess("ar_repeat", 2, CHUNK, DIM, rho=0.5)
    install_noise_process(policy, proc)
    a, b = policy._get_action_chunk({}), policy._get_action_chunk({})
    assert not torch.equal(a, b)  # the process moves on at every inference
    again = NoiseProcess("ar_repeat", 2, CHUNK, DIM, rho=0.5)
    assert torch.equal(a, xvla.sample_actions(policy.model, *policy.batch_inputs, noise=again.next()))
    assert torch.equal(b, xvla.sample_actions(policy.model, *policy.batch_inputs, noise=again.next()))
    uninstall_fixed_noise(policy)


def test_batch_and_device_read_the_state_in_fifth_position():
    from sampler_call import batch_and_device

    args = inputs()
    assert batch_and_device(args) == (B, args[4].device)


def test_install_refuses_a_shape_the_wrappers_would_get_wrong():
    policy = FakePolicy(TinyModelWithGenerate(max_action_dim=32))
    with pytest.raises(ValueError, match="max_action_dim"):
        xvla.install_sampler(policy)
    policy = FakePolicy(TinyModelWithGenerate(chunk_size=50))
    with pytest.raises(ValueError, match="chunk_size"):
        xvla.install_sampler(policy)


def test_install_refuses_after_a_wrapper():
    policy = FakePolicy(TinyModelWithGenerate())
    policy.model.sample_actions = lambda *a, **k: None
    with pytest.raises(RuntimeError, match="before any noise wrapper"):
        xvla.install_sampler(policy)


def test_the_mixin_goes_in_front_of_the_real_xvla_policy_class():
    p = XVLAPolicy.__new__(XVLAPolicy)
    xvla._with_mixin(p, xvla._PolicyChunk)
    assert type(p).__mro__[1] is xvla._PolicyChunk and type(p).__mro__[2] is XVLAPolicy
    assert type(p)._get_action_chunk is xvla._PolicyChunk._get_action_chunk


# ---- control mode ----

def test_control_mode_per_policy_type():
    assert xvla.control_mode_for("xvla") == "absolute"
    for t in ("smolvla", "pi0", "pi05"):
        assert xvla.control_mode_for(t) == "relative"


def test_the_env_config_carries_the_control_mode():
    from vla_core.envs import libero_env_config

    cfg = libero_env_config(0)
    assert cfg.control_mode == "relative"
    # the other settings stay lerobot-eval's (results_300926)
    assert (cfg.episode_length, cfg.observation_height, cfg.observation_width, cfg.hard_reset) == (520, 256, 256, True)
    assert libero_env_config(0, control_mode="absolute").control_mode == "absolute"
    with pytest.raises(ValueError, match="control_mode"):
        libero_env_config(0, control_mode="delta")


def _loader(monkeypatch, policy_type, made):
    import lerobot.configs.policies as cp
    import lerobot.envs.factory as ef
    import lerobot.policies.factory as pf

    monkeypatch.setattr(cp.PreTrainedConfig, "from_pretrained",
                        classmethod(lambda cls, path: SimpleNamespace(type=policy_type, n_action_steps=30)))
    def make_policy(cfg, env_cfg, rename_map):
        if made is not None:
            made.config = SimpleNamespace(device="cpu", num_denoising_steps=10)
        return made

    monkeypatch.setattr(pf, "make_policy", make_policy)
    monkeypatch.setattr(pf, "make_pre_post_processors", lambda **k: (None, None))
    monkeypatch.setattr(ef, "make_env_pre_post_processors", lambda **k: (None, None))


@pytest.mark.parametrize("policy_type,wrong", [("xvla", "relative"), ("smolvla", "absolute"), ("pi05", "absolute")])
def test_the_loader_refuses_the_wrong_control_mode(monkeypatch, policy_type, wrong):
    from vla_core.policy import load_base_policy

    _loader(monkeypatch, policy_type, None)
    with pytest.raises(ValueError, match="needs control_mode"):
        load_base_policy("p", SimpleNamespace(control_mode=wrong), device="cpu")


def test_the_loader_installs_the_sampler_on_xvla(monkeypatch):
    from vla_core.policy import load_base_policy

    torch.manual_seed(1)
    made = FakePolicy(TinyModelWithGenerate())
    made.batch_inputs = inputs()
    _loader(monkeypatch, "xvla", made)
    base = load_base_policy("p", SimpleNamespace(control_mode="absolute"), device="cpu")
    assert type(base.policy)._get_action_chunk is xvla._PolicyChunk._get_action_chunk
    assert type(base.policy.model).sample_actions is xvla._ModelSampler.sample_actions


def test_the_loader_does_not_touch_other_policies(monkeypatch):
    from vla_core.policy import load_base_policy

    made = FakePolicy(TinyModelWithGenerate())
    _loader(monkeypatch, "pi05", made)
    base = load_base_policy("p", SimpleNamespace(control_mode="relative"), device="cpu")
    assert type(base.policy) is FakePolicy and type(base.policy.model) is TinyModelWithGenerate


def test_policy_control_mode_reads_the_checkpoint_type(monkeypatch):
    import lerobot.configs.policies as cp

    from vla_core.policy import policy_control_mode

    monkeypatch.setattr(cp.PreTrainedConfig, "from_pretrained",
                        classmethod(lambda cls, path: SimpleNamespace(type="xvla" if "xvla" in path else "smolvla")))
    assert policy_control_mode("lerobot/xvla-libero") == "absolute"
    assert policy_control_mode("lerobot/smolvla_libero") == "relative"


# ---- the simulator's controllers ----

def _sim_env(*use_delta):
    robots = [SimpleNamespace(controller=SimpleNamespace(use_delta=d)) for d in use_delta]
    return SimpleNamespace(_env=SimpleNamespace(robots=robots))


def test_the_controller_mode_is_read_from_the_simulator():
    from vla_core.envs import controller_control_mode

    assert controller_control_mode(_sim_env(False)) == "absolute"
    assert controller_control_mode(_sim_env(True)) == "relative"
    with pytest.raises(RuntimeError, match="different control modes"):
        controller_control_mode(_sim_env(True, False))
    with pytest.raises(RuntimeError, match="first reset"):
        controller_control_mode(SimpleNamespace(_env=None))


class _ResetEnv:
    """reset_to_init_state's interface; the arm's mode is what LiberoEnv.reset would leave."""
    task_description = "fake"

    def __init__(self, use_delta):
        self._env = SimpleNamespace(robots=[SimpleNamespace(controller=SimpleNamespace(use_delta=use_delta))])
        self.steps = 0

    def reset(self, seed=None):
        return {}, {}

    def step(self, action):
        self.steps += 1
        return {}, 0.0, False, False, {"is_success": True}


@pytest.mark.parametrize("use_delta, asked, ok", [(False, "absolute", True), (True, "relative", True),
                                                  (True, "absolute", False), (False, "relative", False)])
def test_run_episode_checks_the_controllers_before_the_first_action(use_delta, asked, ok):
    from vla_core.evaluation import run_episode

    env = _ResetEnv(use_delta)
    if ok:
        assert run_episode(env, 0, 0, lambda obs: None, 5, control_mode=asked) == {"success": True, "steps": 1}
    else:
        with pytest.raises(RuntimeError, match=f"control, not {asked}"):
            run_episode(env, 0, 0, lambda obs: None, 5, control_mode=asked)
        assert env.steps == 0


def test_run_episode_without_a_mode_does_not_read_the_controllers():
    from vla_core.evaluation import run_episode

    env = _ResetEnv(True)
    env._env = None                       # would raise if it were read
    assert run_episode(env, 0, 0, lambda obs: None, 5)["success"] is True
