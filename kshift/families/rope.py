# KernelShift reference: gpt-oss YaRN rotary embedding applied to q and k.
#
# Derived from openai/gpt-oss (Apache-2.0, commit 2770201): gpt_oss/torch/model.py
#   RotaryEmbedding (YaRN NTK-by-parts, concentration 0.1*ln(s)+1) and _apply_rotary_emb
#   (half-split, cos/sin cast to the activation dtype). Positions are an explicit input
#   so batched decode (every sequence at its own position) is expressible.
# SELF-CONTAINED (imports only math + torch). The generator appends a task block.
import math

import torch
import torch.nn as nn


def yarn_inv_freq(head_dim, base, scaling_factor, initial_context_length, ntk_alpha, ntk_beta, device):
    freq = base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    if scaling_factor <= 1.0:
        return 1.0, 1.0 / freq
    concentration = 0.1 * math.log(scaling_factor) + 1.0
    d_half = head_dim / 2
    low = d_half * math.log(initial_context_length / (ntk_beta * 2 * math.pi)) / math.log(base)
    high = d_half * math.log(initial_context_length / (ntk_alpha * 2 * math.pi)) / math.log(base)
    interpolation = 1.0 / (scaling_factor * freq)
    extrapolation = 1.0 / freq
    ramp = (torch.arange(d_half, dtype=torch.float32, device=device) - low) / (high - low)
    mask = 1 - ramp.clamp(0, 1)
    return concentration, interpolation * (1 - mask) + extrapolation * mask


def _rotate(x, cos, sin):
    cos = cos.unsqueeze(-2).to(x.dtype)
    sin = sin.unsqueeze(-2).to(x.dtype)
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


class Model(nn.Module):
    """Inputs: q [T, Hq, D], k [T, Hkv, D], positions [T] int64.
    Output: (q_rot, k_rot), same shapes and dtype."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)

    def forward(self, q, k, positions):
        c = self.cfg
        conc, inv_freq = yarn_inv_freq(
            c["head_dim"], c["rope_theta"], c["rope_scaling_factor"],
            c["initial_context_length"], c["rope_ntk_alpha"], c["rope_ntk_beta"], q.device)
        freqs = positions.float()[:, None] * inv_freq[None, :]
        cos, sin = freqs.cos() * conc, freqs.sin() * conc
        return _rotate(q, cos, sin), _rotate(k, cos, sin)


def make_inputs(case: dict, cfg: dict, seed: int, device: str = "cpu"):
    """case: {phase, T, pos0}. decode: T sequences each at a random position < pos0+1;
    prefill: positions pos0 .. pos0+T-1."""
    g = torch.Generator(device=device).manual_seed(seed)
    dt = getattr(torch, cfg["dtype"])
    T, D = int(case["T"]), int(cfg["head_dim"])
    q = torch.randn((T, cfg["n_heads"], D), generator=g, device=device).to(dt)
    k = torch.randn((T, cfg["n_kv_heads"], D), generator=g, device=device).to(dt)
    if case["phase"] == "decode":
        positions = torch.randint(0, int(case["pos0"]) + 1, (T,), generator=g, device=device)
    else:
        positions = torch.arange(int(case["pos0"]), int(case["pos0"]) + T, device=device)
    return [q, k, positions.to(torch.int64)]
