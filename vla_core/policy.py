"""Frozen SmolVLA base policy with lerobot-eval's per-step observation and action processing.

`BasePolicy.act` runs exactly the chain of ``lerobot_eval.rollout`` for one environment: LeRobot's
``preprocess_observation`` -> task string -> LIBERO env processor (180-degree image rotation, 8-dimensional
eef-pos / axis-angle / gripper state) -> policy preprocessor (renaming, normalisation, tokenisation, device)
-> ``select_action`` under ``torch.inference_mode`` -> policy postprocessor (un-normalisation) -> env
postprocessor. The returned action is in the environment's action units, which is where a residual must be
added (see ``vla_core.residual``).

The base policy is not an ``nn.Module`` attribute of any trainable model, so calling ``.eval()`` or
``.train()`` on a residual head never recurses into SmolVLA.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vla_core.envs import add_batch_dim
from vla_core.xvla import control_mode_for, install_sampler

# The LIBERO env key of the third-person camera; after the env processor it is the first image the policy sees.
AGENTVIEW_KEY = "observation.images.image"
# lerobot/smolvla_libero (the default base policy) names its cameras camera1/camera2; the older
# HuggingFaceVLA/smolvla_libero uses the LIBERO names and needs no renaming.
DEFAULT_RENAME_MAP = {"observation.images.image": "observation.images.camera1",
                      "observation.images.image2": "observation.images.camera2"}


def action_queue(policy):
    """The queue ``select_action`` takes its actions from: pi0 and pi0.5 keep it in ``_action_queue`` (their
    ``_queues[ACTION]`` exists but stays empty), SmolVLA in ``_queues[ACTION]``."""
    from lerobot.utils.constants import ACTION

    return policy._action_queue if hasattr(policy, "_action_queue") else policy._queues[ACTION]


@dataclass
class BasePolicy:
    policy: Any
    preprocessor: Any
    postprocessor: Any
    env_preprocessor: Any
    env_postprocessor: Any

    def reset(self) -> None:
        """Clear the action queue; call at the start of every episode, as lerobot-eval does."""
        self.policy.reset()

    def chunk_position(self) -> int:
        """Position, within its chunk, of the action the last ``act`` returned: 0 if that call ran an inference,
        k for the k-th later action taken from lerobot's queue (which ``select_action`` refills with exactly
        ``n_action_steps`` actions when it is empty). Reads the queue only; call it right after ``act``."""
        n = int(self.policy.config.n_action_steps)
        left = len(action_queue(self.policy))
        if not 0 <= left < n:
            raise RuntimeError(f"action queue holds {left} actions, more than n_action_steps {n} allows")
        return n - 1 - left

    def act(self, observation: dict, task: str) -> tuple[np.ndarray, dict]:
        """Base action for one LiberoEnv observation, in env units, and the env-processed observation.

        The env-processed observation (rotated agentview image in [0, 1], raw 8-dimensional state) is what a
        residual head should look at, so it sees the same pixels as the base policy.
        """
        from lerobot.envs.utils import preprocess_observation
        from lerobot.utils.constants import ACTION

        obs = preprocess_observation(add_batch_dim(observation))
        obs["task"] = [task]
        env_obs = self.env_preprocessor(obs)
        policy_obs = self.preprocessor(dict(env_obs))
        with torch.inference_mode():
            action = self.policy.select_action(policy_obs)
        action = self.postprocessor(action)
        action = self.env_postprocessor({ACTION: action})[ACTION]
        action = action.to("cpu").numpy()
        if action.shape[0] != 1:
            raise ValueError(f"expected one action, got shape {action.shape}")
        return action[0].astype(np.float32), env_obs


def policy_control_mode(policy_path: str) -> str:
    """The LIBERO control mode the checkpoint at ``policy_path`` needs (reads its config only, no weights)."""
    import lerobot.policies  # noqa: F401  (registers the policy config types, as load_base_policy's imports do)
    from lerobot.configs.policies import PreTrainedConfig

    return control_mode_for(PreTrainedConfig.from_pretrained(policy_path).type)


def load_base_policy(policy_path: str, env_cfg, device: str = "cuda", n_action_steps: int | None = None,
                     rename_map: dict[str, str] | None = None) -> BasePolicy:
    """Load and freeze a SmolVLA checkpoint the way lerobot-eval does for ``--policy.path``.

    ``n_action_steps`` and ``rename_map`` mean the same as evaluate_all.py's flags of the same name.
    """
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.factory import make_env_pre_post_processors
    from lerobot.policies.factory import make_policy, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(policy_path)
    needed = control_mode_for(cfg.type)
    if getattr(env_cfg, "control_mode", None) != needed:
        raise ValueError(f"policy type {cfg.type!r} needs control_mode {needed!r}, the env config has "
                         f"{getattr(env_cfg, 'control_mode', None)!r} (build it with libero_env_config(..., "
                         f"control_mode=policy_control_mode(policy_path)))")
    cfg.pretrained_path = Path(policy_path)
    cfg.device = device
    if n_action_steps is not None:
        cfg.n_action_steps = n_action_steps
    # pi0's checkpoint asks for torch.compile, which wraps sample_actions on the instance, where the fixed-noise wrapper
    # goes: off, so every policy runs uncompiled with sampled and with fixed noise (SmolVLA's checkpoint has it off)
    if getattr(cfg, "compile_model", False):
        cfg.compile_model = False
    policy = make_policy(cfg=cfg, env_cfg=env_cfg, rename_map=rename_map or None)
    if cfg.type == "xvla":
        install_sampler(policy)  # X-VLA draws its noise inside generate_actions; see vla_core/xvla.py
    policy.eval()
    for param in policy.parameters():
        param.requires_grad_(False)
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg, pretrained_path=cfg.pretrained_path,
        preprocessor_overrides={"device_processor": {"device": str(policy.config.device)},
                                "rename_observations_processor": {"rename_map": rename_map or {}}},
    )
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=cfg)
    return BasePolicy(policy, preprocessor, postprocessor, env_preprocessor, env_postprocessor)
