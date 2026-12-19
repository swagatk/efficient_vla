"""The call every sampler wrapper here intercepts: ``model.sample_actions``.

SmolVLA and pi0 call it as ``(images, img_masks, lang_tokens, lang_masks, state, noise=..., **kwargs)``; pi0.5 as
``(images, img_masks, tokens, masks, states=..., state_masks=..., **kwargs)``, by keyword, with ``states`` None unless
the checkpoint uses proprioceptive memory (pi0.5 writes the state into the prompt; ``modeling_pi05.py``,
``predict_action_chunk`` and ``_prepare_memory_states``). The first four arguments are positional in all three, so a
wrapper can take the batch size and device from the language tokens (argument 2), and passes every argument through
unchanged. At most five positional arguments are accepted: in all three signatures ``noise`` comes after them, so a
noise passed by position cannot slip past a wrapper that supplies its own.

Where the state is passed by position (SmolVLA, pi0) the batch size and device come from it, exactly as before this
module existed, so those models' wrapped calls are unchanged; only a call without it (pi0.5) uses the tokens.
"""
from __future__ import annotations


def batch_and_device(args: tuple):
    """(batch size, device) of one ``sample_actions`` call, from its positional arguments."""
    if not 4 <= len(args) <= 5:
        raise TypeError(f"sample_actions expects 4 or 5 positional arguments (images, img_masks, tokens, masks"
                        f"[, state]), got {len(args)}")
    # the state (SmolVLA, pi0), else the tokens (pi0.5, whose fifth parameter, ``states``, is usually None)
    carrier = args[4] if len(args) == 5 and args[4] is not None else args[2]
    return carrier.shape[0], carrier.device
