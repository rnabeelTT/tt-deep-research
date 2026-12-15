"""Qwen3.8-27B past its native 262,144 tokens: static YaRN, as the model card prescribes.

tt-cohost `preload` hook (`ttdr_qwen38_yarn:apply`) for the long-context build of the bundle. It
applies the cohost fit (`ttdr_qwen38_fit`), then YaRN with the card's parameters (rope_type yarn,
factor TTDR_QWEN38_YARN_FACTOR, original_max_position_embeddings 262144, beta_fast 32, beta_slow 1),
computed as Hugging Face's `_compute_yarn_parameters` does. The port builds plain RoPE in several
places, each as `1 / theta ** (arange(0, d, 2) / d)` from `args.rope_theta`, so two changes cover all
of them:

1. Frequencies: `args.rope_theta` becomes a float whose power over that exponent tensor returns
   YaRN's per-dimension frequencies (interpolated below the correction range, extrapolated above,
   blended between). Scalar uses (`float(theta)`, `theta ** 2`) are unchanged.
2. Attention factor: YaRN scales cos and sin by 0.1 * ln(factor) + 1. RoPE is linear and the port
   applies it right after the per-head q and k RMSNorms, so the factor is folded exactly into those
   norms' weights over the rotary dimensions (the first rope_head_dim of each head).

The DFlash2 drafter keeps its own plain RoPE: drafts are verified token by token, so it affects only
how many are accepted, never the output. Static YaRN changes short-context behaviour slightly
(the card's note): it belongs in a long-context profile, not the default.
"""

import math
import os

FACTOR = float(os.environ.get("TTDR_QWEN38_YARN_FACTOR", "4.0"))
ORIGINAL_MAX = int(os.environ.get("TTDR_QWEN38_YARN_ORIGINAL", "262144"))
BETA_FAST, BETA_SLOW = 32.0, 1.0
ATTENTION_FACTOR = 0.1 * math.log(FACTOR) + 1.0


def yarn_inv_freq(base: float, dim: int):
    """YaRN's inverse frequencies for a rotary dimension `dim` (HF `_compute_yarn_parameters`)."""
    import torch

    def correction_dim(rotations):
        return (dim * math.log(ORIGINAL_MAX / (rotations * 2 * math.pi))) / (2 * math.log(base))

    low = max(math.floor(correction_dim(BETA_FAST)), 0)
    high = min(math.ceil(correction_dim(BETA_SLOW)), dim - 1)
    if low == high:
        high += 0.001
    ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low), 0, 1)
    pos_freqs = base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    extrapolation = 1.0 / pos_freqs
    interpolation = 1.0 / (FACTOR * pos_freqs)
    extrapolation_weight = 1 - ramp
    return interpolation * (1 - extrapolation_weight) + extrapolation * extrapolation_weight


class YarnTheta(float):
    """rope_theta whose `theta ** (arange(0, d, 2) / d)` gives 1 / YaRN's frequencies."""

    def __pow__(self, exponent, modulo=None):
        import torch

        if isinstance(exponent, torch.Tensor) and exponent.ndim == 1 and exponent.numel() > 1:
            dim = 2 * exponent.numel()
            expected = torch.arange(0, dim, 2, dtype=torch.float32) / dim
            if torch.allclose(exponent.float().cpu(), expected):
                inv = yarn_inv_freq(float(self), dim).to(exponent.device)
                return (1.0 / inv).to(exponent.dtype)
        return float(self).__pow__(exponent) if modulo is None else pow(float(self), exponent, modulo)

    def __reduce__(self):  # pickles as itself, for any worker process
        return (YarnTheta, (float(self),))


def apply():
    import ttdr_qwen38_fit

    ttdr_qwen38_fit.apply()
    if FACTOR <= 1.0:
        return
    import torch
    from loguru import logger
    from qwen38 import model_config
    from qwen38.attention import tp as attention_tp

    Args = model_config.Qwen36ModelArgs
    init = Args.__init__

    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.rope_theta = YarnTheta(self.rope_theta)
        attention_tp._ttdr_rotary = (int(self.rope_head_dim), int(self.head_dim))

    Args.__init__ = __init__

    load = attention_tp.load_attention_weights_tp

    def load_attention_weights_tp(mesh, state_dict, args, cache_dir=None):
        rd, hd = int(args.rope_head_dim), int(args.head_dim)
        scale = torch.ones(hd, dtype=torch.float32)
        scale[:rd] = ATTENTION_FACTOR
        folded = dict(state_dict)
        for key in ("q_norm.weight", "k_norm.weight"):
            w = state_dict[key].to(torch.float32)
            # The port multiplies by (1 + w): fold the factor into that, then take the 1 back off.
            # float32, as the loader adds the 1 in float32: a bf16 round trip would cost precision.
            folded[key] = (1.0 + w) * scale - 1.0
        return load(mesh, folded, args, cache_dir)

    attention_tp.load_attention_weights_tp = load_attention_weights_tp
    from qwen38 import layer

    if getattr(layer, "load_attention_weights_tp", None) is load:
        layer.load_attention_weights_tp = load_attention_weights_tp
    logger.info(
        f"ttdr yarn: factor {FACTOR} over {ORIGINAL_MAX} tokens, attention factor {ATTENTION_FACTOR:.4f} "
        "folded into the q/k norms' rotary dims"
    )
