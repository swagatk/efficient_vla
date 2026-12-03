"""Constant action offsets: the action-space control of step 19 (README "## Step 19").

A constant noise held for the episode (``repeat``) solves states that sampling never solves (steps 5a, 8, 11). A
reviewer can ask whether any perturbation held for the episode and found by search would do as well, so that nothing
about the policy's *noise* matters. Step 19 runs the base policy with ordinary sampled noise and adds one constant
offset to every executed action of the episode (environment units, all 7 dimensions, before the environment clips):

    a_t <- a_t + c * ACTION_STD * xi_k,   xi_k ~ N(0, I_7) from the id's own generator (OFFSET_SEED_BASE + k),

so the same id gives the same direction at every scale c. ACTION_STD is, per dimension, the spread over noise ids of
the episode-constant shift that a ``repeat`` noise induces in the executed actions
(``calibration/step19_offset_scale.py``, written to ``week6/noise_reachability_step19/offset_scale.json`` and copied
here before any step-19 episode; a test checks the two agree). c = 0 changes nothing: the harness reruns committed
``repeat`` episodes with ``--action_offset_scale 0`` and must reproduce them exactly.
"""
from __future__ import annotations

import math

OFFSET_SEED_BASE = 60_000_000      # ar_repeat 40,000,000 and scaled 50,000,000 (noise_processes.py)
ACTION_DIM = 7
# Per-dimension std of the episode-constant action shift a `repeat` noise induces (x, y, z, rx, ry, rz, gripper), in
# environment units; from calibration/step19_offset_scale.py (offset_scale.json "action_std").
ACTION_STD = (0.040288, 0.018952, 0.046722, 0.002953, 0.006356, 0.005712, 0.076785)   # offset_scale.json, 2026-12-02


def check_scale(scale: float) -> None:
    if not (isinstance(scale, (int, float)) and math.isfinite(scale) and scale >= 0):
        raise ValueError(f"--action_offset_scale must be a finite number >= 0, got {scale!r}")


def offset_label(scale: float) -> str:
    """The suffix of result and record names: '_offset1', '_offset0.5'."""
    check_scale(scale)
    return f"_offset{scale:g}"


def make_offset(noise_id: int, scale: float, std=None):
    """The constant offset of id ``noise_id`` at ``scale``, float32 of shape (7,), deterministic on every machine."""
    import numpy as np  # not at import time: analyze_step19 reads ACTION_STD under python -S

    check_scale(scale)
    std = ACTION_STD if std is None else std
    if std is None:
        raise RuntimeError("ACTION_STD is not set: run calibration/step19_offset_scale.py first")
    std = np.asarray(std, dtype=np.float64)
    if std.shape != (ACTION_DIM,) or not np.all(np.isfinite(std)) or np.any(std < 0):
        raise ValueError(f"action std must be 7 finite values >= 0, got {std}")
    xi = np.random.default_rng(OFFSET_SEED_BASE + int(noise_id)).standard_normal(ACTION_DIM)
    return (scale * std * xi).astype(np.float32)


def with_offset(choose, offset):
    """``choose(obs) -> action`` with ``offset`` added to every action; the offset is copied, so it cannot change."""
    import numpy as np

    offset = np.array(offset, dtype=np.float32)
    if offset.shape != (ACTION_DIM,):
        raise ValueError(f"offset has shape {offset.shape}, expected ({ACTION_DIM},)")

    def chosen(obs):
        a = choose(obs)
        if a.shape != offset.shape:
            raise ValueError(f"action has shape {a.shape}, expected {offset.shape}")
        return (a + offset).astype(np.float32) if offset.any() else a
    return chosen


# ---- Step 20 (README "## Step 20"): offsets that change at every inference ----------------------------------------
OFFSET_INNOVATION_SEED_BASE = 70_000_000     # the id's innovation stream; make_offset's draw (60,000,000 + k) is o_0


def check_rho(rho: float) -> None:
    if not (isinstance(rho, (int, float)) and math.isfinite(rho) and 0.0 <= rho <= 1.0):
        raise ValueError(f"--offset_rho must be in [0, 1], got {rho!r}")


def rho_label(rho: float) -> str:
    """The suffix after offset_label: '_rho0', '_rho0.5'."""
    check_rho(rho)
    return f"_rho{rho:g}"


class OffsetProcess:
    """The offset of id ``noise_id`` over the inferences of one episode, an AR(1) process per dimension:

        o_0 = make_offset(noise_id, scale),   o_j = rho * o_{j-1} + sqrt(1 - rho^2) * scale * ACTION_STD * xi_j,

    xi_j ~ N(0, I_7) from the id's own innovation stream (OFFSET_INNOVATION_SEED_BASE + noise_id), drawn at every
    inference whatever rho is, so the j-th innovation is the same at every rho. Every o_j has o_0's distribution and
    corr(o_j, o_{j-1}) = rho: rho = 1 is step 19's constant offset exactly, rho = 0 a fresh offset per inference.
    ``advance()`` is called once per inference (``install_offset_process``); ``current`` is the offset in force.
    """

    def __init__(self, noise_id: int, scale: float, rho: float, std=None):
        import numpy as np

        check_rho(rho)
        self.rho, self.scale = float(rho), float(scale)
        self._o0 = make_offset(noise_id, scale, std)          # checks scale and std; float32, as step 19's
        self._step = (self.scale * np.asarray(ACTION_STD if std is None else std, dtype=np.float64))
        self._rng = np.random.default_rng(OFFSET_INNOVATION_SEED_BASE + int(noise_id))
        self._o = None                                        # float64 state; None until the first inference
        self.current = None
        self.inferences = 0

    def advance(self):
        import numpy as np

        if self._o is None:
            self._o = self._o0.astype(np.float64)
            self.current = self._o0.copy()                    # bit-identical to make_offset: o_0 is step 19's offset
        else:
            xi = self._rng.standard_normal(ACTION_DIM)
            if self.rho == 1.0:
                pass                                          # the constant offset; the innovation is still consumed
            else:
                self._o = self.rho * self._o + math.sqrt(1.0 - self.rho ** 2) * self._step * xi
                self.current = self._o.astype(np.float32)
        self.inferences += 1
        return self.current


def install_offset_process(policy, process: OffsetProcess) -> None:
    """Advance ``process`` at every inference of ``policy`` by wrapping that instance's ``sample_actions`` (the call
    every inference makes, as noise_processes.install_noise_process uses); remove with
    deep_noise_search.uninstall_fixed_noise. Only for --family sampled, so no other wrapper may be installed."""
    model = policy.model
    if "sample_actions" in vars(model):
        raise RuntimeError("a sampler wrapper is already installed on this policy")
    original = model.sample_actions

    def sample_actions(*args, **kwargs):
        process.advance()
        return original(*args, **kwargs)

    model.sample_actions = sample_actions


def with_offset_process(choose, process: OffsetProcess):
    """``choose(obs) -> action`` with the offset in force added; ``choose`` runs the policy, so an inference made in
    this step has already advanced ``process`` when its offset is read."""
    def chosen(obs):
        a = choose(obs)
        if process.current is None:
            raise RuntimeError("no inference has advanced the offset process: is it installed on the policy?")
        if a.shape != process.current.shape:
            raise ValueError(f"action has shape {a.shape}, expected {process.current.shape}")
        return (a + process.current).astype("float32")
    return chosen
