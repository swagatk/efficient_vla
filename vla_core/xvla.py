"""X-VLA (lerobot ``policy.type=xvla``) behind the same sampler call as SmolVLA, pi0 and pi0.5.

Two things differ from the other policies here, and this module covers both, without editing lerobot:

1. **Noise.** X-VLA ignores the ``noise`` argument of ``select_action`` / ``predict_action_chunk`` and draws its
   flow-matching start inside ``XVLAModel.generate_actions`` with ``torch.randn`` (lerobot ``b6ec006``,
   ``modeling_xvla.py``). Every fixed-noise wrapper in ``noise_reachability`` replaces ``model.sample_actions`` and
   passes ``noise=``. ``install_sampler`` gives X-VLA's model that method: lerobot's loop, line for line, with the
   start ``x1`` taken from ``noise`` when one is given and drawn by the same ``torch.randn`` call otherwise, so with
   nothing installed the policy draws the same numbers and returns the same chunk as lerobot's own code
   (``tests/test_xvla_sampler.py``). The policy's ``_get_action_chunk`` then calls ``model.sample_actions`` with the
   five model inputs by position; the fifth is ``proprio``, the state, as for SmolVLA and pi0
   (``noise_reachability/sampler_call.py`` takes batch size and device from it).
2. **Control.** The LIBERO checkpoint outputs absolute end-effector poses; lerobot runs it with
   ``--env.control_mode=absolute``. ``CONTROL_MODE`` maps a policy type to the control mode it needs;
   ``vla_core.policy.load_base_policy`` refuses an env config with another mode.

``SOURCE_SHA256`` pins the source of lerobot's ``generate_actions`` and ``_get_action_chunk``: if lerobot changes
either, the test fails and the copies below have to be checked again.
"""
from __future__ import annotations

# Policy types whose actions are absolute targets; every other type is run with relative (delta) control.
CONTROL_MODE = {"xvla": "absolute"}

# sha256 of inspect.getsource(...) at lerobot b6ec006 (the version Colab installs) of the two methods copied here
SOURCE_SHA256 = {
    "XVLAModel.generate_actions": "8faac5479ba9f18a959e759a81994a2e0460119cce2383959f04093b9f3c49e5",
    "XVLAPolicy._get_action_chunk": "63f750e482861b3b93d3b09a58eb0bdb16952bdd2e7dd92377a9a91b981f00f3",
}

# the order of XVLAPolicy._build_model_inputs' keys as generate_actions takes them
INPUT_ORDER = ("input_ids", "image_input", "image_mask", "domain_id", "proprio")


def control_mode_for(policy_type: str) -> str:
    """The LIBERO control mode a policy of ``policy_type`` must run with."""
    return CONTROL_MODE.get(policy_type, "relative")


def sample_actions(model, input_ids, image_input, image_mask, domain_id, proprio, noise=None, steps=None):
    """``XVLAModel.generate_actions`` with an optional fixed start ``noise`` of shape (B, chunk_size, dim_action),
    under ``torch.no_grad`` as lerobot's is.

    ``steps`` defaults to the config's ``num_denoising_steps`` (what ``XVLAPolicy._get_action_chunk`` passes).
    """
    import torch

    with torch.no_grad():
        return _sample_actions(model, input_ids, image_input, image_mask, domain_id, proprio, noise, steps)


def _sample_actions(model, input_ids, image_input, image_mask, domain_id, proprio, noise, steps):
    import torch

    if steps is None:
        steps = model.config.num_denoising_steps
    model.eval()

    target_dtype = model._get_target_dtype()
    image_input = image_input.to(dtype=target_dtype)
    proprio = proprio.to(dtype=target_dtype)

    enc = model.forward_vlm(input_ids, image_input, image_mask)

    batch_size = input_ids.shape[0]
    action_dim = model.dim_action

    if noise is None:
        x1 = torch.randn(batch_size, model.chunk_size, action_dim, device=proprio.device, dtype=target_dtype)
    else:
        expected = (batch_size, model.chunk_size, action_dim)
        if tuple(noise.shape) != expected:
            raise ValueError(f"noise has shape {tuple(noise.shape)}, expected {expected}")
        x1 = noise.to(device=proprio.device, dtype=target_dtype)
    action = torch.zeros_like(x1)

    steps = max(1, int(steps))
    for i in range(steps, 0, -1):
        t = torch.full((batch_size,), i / steps, device=proprio.device, dtype=target_dtype)
        x_t = x1 * t.view(-1, 1, 1) + action * (1 - t).view(-1, 1, 1)
        proprio_m, x_t_m = model.action_space.preprocess(proprio, x_t)
        action = model.transformer(
            domain_id=domain_id,
            action_with_noise=x_t_m,
            proprio=proprio_m,
            t=t,
            **enc,
        )
    return model.action_space.postprocess(action)


class _ModelSampler:
    """Mixed in before ``XVLAModel``: ``sample_actions`` as a class method, so ``vars(model)`` stays empty and the
    noise wrappers install on and uninstall from the instance exactly as they do on SmolVLA, pi0 and pi0.5.
    Noise selection (``noise_selection.install``) also needs ``denoise_step``, which X-VLA does not have: it stops
    with an AttributeError on X-VLA, by design (no protocol here uses it on X-VLA)."""

    def sample_actions(self, input_ids, image_input, image_mask, domain_id, proprio, noise=None, steps=None):
        return sample_actions(self, input_ids, image_input, image_mask, domain_id, proprio, noise=noise, steps=steps)

    def sample_noise(self, shape, device):
        """The draw ``sample_actions`` makes when no noise is given (same call, dtype and device), so a seed followed
        by this returns the noise the base itself would have drawn (check_step5a's first check)."""
        import torch

        return torch.randn(*shape, device=device, dtype=self._get_target_dtype())


class _PolicyChunk:
    """Mixed in before ``XVLAPolicy``: the chunk comes from ``self.model.sample_actions``, looked up at every call,
    so a wrapper installed on the model instance is used."""

    def _get_action_chunk(self, batch):
        inputs = self._build_model_inputs(batch)
        if set(inputs) != set(INPUT_ORDER):
            raise RuntimeError(f"XVLAPolicy._build_model_inputs returned {sorted(inputs)}, expected {INPUT_ORDER}")
        return self.model.sample_actions(*(inputs[k] for k in INPUT_ORDER), steps=self.config.num_denoising_steps)


_SUBCLASSES: dict = {}


def _with_mixin(obj, mixin) -> None:
    cls = type(obj)
    if issubclass(cls, mixin):
        return
    key = (mixin, cls)
    if key not in _SUBCLASSES:
        _SUBCLASSES[key] = type(f"{cls.__name__}{mixin.__name__}", (mixin, cls), {})
    obj.__class__ = _SUBCLASSES[key]


def install_sampler(policy) -> None:
    """Give an ``XVLAPolicy``'s model a ``sample_actions(input_ids, image_input, image_mask, domain_id, proprio,
    noise=None, steps=None)`` and route the policy's chunk through it. Idempotent; changes only the classes of
    these two instances (a subclass adding the methods above), no lerobot code and no instance attributes."""
    model = policy.model
    if int(model.config.max_action_dim) != int(model.dim_action):
        # the noise wrappers draw (chunk_size, config.max_action_dim); generate_actions uses (chunk_size, dim_action)
        raise ValueError(f"X-VLA max_action_dim {model.config.max_action_dim} != dim_action {model.dim_action}: "
                         "the fixed-noise wrappers would draw the wrong shape")
    if int(model.config.chunk_size) != int(model.chunk_size):
        raise ValueError(f"X-VLA config chunk_size {model.config.chunk_size} != model chunk_size {model.chunk_size}")
    if "sample_actions" in vars(model) or "_get_action_chunk" in vars(policy):
        raise RuntimeError("install the X-VLA sampler before any noise wrapper")
    _with_mixin(model, _ModelSampler)
    _with_mixin(policy, _PolicyChunk)
