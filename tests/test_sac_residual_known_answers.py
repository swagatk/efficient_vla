"""Known-answer CPU tests for the residual-SAC maths that a training run's numbers depend on: the feature
normalisation, the tanh-Gaussian log-probability and its log-std clamp, the SAC critic target and the actor and
temperature losses, replay sampling and potential-based shaping. Added after the
mutation check of 2026-12-04 (Kaggle, CPU) found these unchecked. No checkpoint download, no simulator."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rl_based_tuning"))

import train_online_sac as t  # noqa: E402
from sac_residual import (IMAGENET_MEAN, IMAGENET_STD, HeadConfig, ReplayBuffer, SACConfig,  # noqa: E402
                          SACLearner, SACResidualHead)

SIZE = 32


def make_head(seed=0, **cfg):
    torch.manual_seed(seed)
    return SACResidualHead(HeadConfig(image_size=SIZE, pretrained_vision=False, **cfg))


def batch(n=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    img = lambda: torch.randint(0, 256, (n, 3, SIZE, SIZE), dtype=torch.uint8, generator=g)
    vec = lambda d: torch.rand((n, d), generator=g) * 2 - 1
    terminal = torch.tensor([[float(k % 3 == 0)] for k in range(n)])  # a mix, so (1 - terminal) matters
    return {"image": img(), "state": vec(8), "base_action": vec(7), "delta": vec(7).clamp(-0.99, 0.99),
            "reward": vec(1) * 5, "next_image": img(), "next_state": vec(8), "next_base_action": vec(7),
            "terminal": terminal}


# ---- features ---------------------------------------------------------------------------------------------------

def test_features_normalise_image_and_state_by_hand():
    state_mean, state_std = torch.linspace(-1, 1, 8), torch.linspace(0.5, 2, 8)
    torch.manual_seed(0)
    head = SACResidualHead(HeadConfig(image_size=SIZE, pretrained_vision=False), state_mean, state_std).eval()
    b = batch()
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    with torch.no_grad():
        feats = head.features(b["image"], b["state"], b["base_action"])
        img = (b["image"].float() / 255.0 - mean) / std
        assert torch.allclose(feats[:, :512], head.vision_encoder(img), rtol=1e-5, atol=1e-6)
        assert torch.allclose(feats[:, 512:576], head.state_encoder((b["state"] - state_mean) / state_std),
                              rtol=1e-5, atol=1e-6)
    assert torch.equal(feats[:, 576:], b["base_action"])


# ---- tanh-Gaussian policy ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("init_log_std,clamped", [(-1.0, -1.0), (5.0, 2.0), (-25.0, -20.0)])
def test_sample_log_prob_and_log_std_clamp_by_hand(init_log_std, clamped):
    """Zero-initialised mean and log-std weights: the policy is N(0, exp(clamp(init_log_std, -20, 2))) before tanh."""
    head = make_head(init_log_std=init_log_std)
    assert not head.actor_log_std.weight.any() and not head.actor_mean.weight.any()
    b = batch()
    with torch.no_grad():
        feats = head.features(b["image"], b["state"], b["base_action"])
        torch.manual_seed(7)
        delta, logp = head.sample(feats)
        torch.manual_seed(7)
        normal = torch.distributions.Normal(torch.zeros(8, 7), torch.full((8, 7), clamped).exp())
        x = normal.rsample()
    exp_delta = torch.tanh(x)
    exp_logp = (normal.log_prob(x) - torch.log(1 - exp_delta.pow(2) + 1e-6)).sum(dim=-1, keepdim=True)
    assert torch.allclose(delta, exp_delta, rtol=1e-5, atol=0) and logp.shape == (8, 1)
    assert torch.allclose(logp, exp_logp, rtol=1e-5, atol=1e-4)


# ---- SAC update -------------------------------------------------------------------------------------------------

def test_update_losses_by_hand():
    """With zero learning rates nothing moves, so every loss update() reports can be recomputed from the same
    random draws: the twin-Q target (min of the targets, entropy term, no bootstrap on terminals), the critic
    loss, the actor loss with its L2 penalty, the entropy and the temperature loss."""
    head = make_head()
    with torch.no_grad():  # distinct critics with non-trivial outputs, so min vs max and signs are visible
        for p in list(head.q1.parameters()) + list(head.q2.parameters()):
            p.add_(torch.randn_like(p) * 0.2)
    cfg = SACConfig(gamma=0.9, alpha=0.1, auto_alpha=True, action_l2_penalty_coef=0.5)
    learner = SACLearner(head, cfg, lr=0.0, alpha_lr=0.0)
    learner.target.load_state_dict(head.state_dict())
    b, alpha = batch(), 0.1
    assert learner.alpha == pytest.approx(alpha) and learner.target_entropy == -7.0

    with torch.no_grad():
        torch.manual_seed(3)
        nxt = (b["next_image"], b["next_state"], b["next_base_action"])
        next_delta, next_logp = head.sample(head.features(*nxt))
        tq1, tq2 = learner.target.q_values(learner.target.features(*nxt), next_delta)
        assert not torch.allclose(tq1, tq2)
        target_q = b["reward"] + (1 - b["terminal"]) * 0.9 * (torch.minimum(tq1, tq2) - alpha * next_logp)
        feats = head.features(b["image"], b["state"], b["base_action"])
        q1, q2 = head.q_values(feats, b["delta"])
        critic = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        delta, logp = head.sample(feats)
        q_new = torch.minimum(*head.q_values(feats, delta))
        actor = (alpha * logp - q_new).mean() + 0.5 * (delta ** 2).sum(dim=1).mean()
        alpha_loss = -(np.log(alpha) * (logp - 7.0)).mean()  # target entropy -action_dim

    torch.manual_seed(3)
    out = learner.update(b)
    assert out["critic_loss"] == pytest.approx(critic.item(), rel=1e-5)
    assert out["q_mean"] == pytest.approx(q1.mean().item(), rel=1e-5, abs=1e-6)
    assert out["actor_loss"] == pytest.approx(actor.item(), rel=1e-5)
    assert out["entropy"] == pytest.approx(-logp.mean().item(), rel=1e-5)
    assert out["alpha_loss"] == pytest.approx(alpha_loss.item(), rel=1e-4)
    assert out["alpha"] == pytest.approx(alpha)


# ---- replay sampling --------------------------------------------------------------------------------------------

def _filled(n, capacity=100):
    buf = ReplayBuffer(capacity=capacity, image_size=SIZE, seed=0)
    for k in range(n):
        z = np.zeros(7, np.float32)
        buf.add(np.zeros((3, SIZE, SIZE), np.uint8), np.full(8, k, np.float32), z, z, 0.0,
                np.zeros((3, SIZE, SIZE), np.uint8), np.full(8, k, np.float32), z, False)
    return buf


def test_replay_sample_draws_every_row_including_the_first():
    rows = _filled(2).sample(400)["state"][:, 0]
    assert set(rows.tolist()) == {0.0, 1.0}


def test_replay_sample_default_draws_uniformly_not_from_successes():
    buf = _filled(100)
    buf.mark_success(range(50))  # rows 0-49
    rows = torch.cat([buf.sample(40)["state"][:, 0] for _ in range(25)])
    # Uniform: about half from the success rows. A forced success fraction of 1 would draw every row of a batch
    # (40, fewer than the 50 success rows) from them.
    assert 0.4 < (rows < 50).float().mean() < 0.6


def test_replay_success_fraction_without_successes_draws_uniformly():
    out = _filled(10).sample(16, success_fraction=0.5)
    assert out["state"].shape == (16, 8)


# ---- shaping and start-steps noise ------------------------------------------------------------------------------

def test_distance_shaping_step_by_hand():
    shaping = object.__new__(t.DistanceShaping)
    shaping.gamma, shaping.prev = 0.9, -2.0
    shaping.potential = lambda: -1.0
    assert shaping.step(False) == pytest.approx(0.9 * -1.0 - (-2.0))
    assert shaping.prev == -1.0
    assert shaping.step(True) == pytest.approx(0.0 - (-1.0))  # phi of a terminal state is 0
    assert shaping.prev == 0.0
