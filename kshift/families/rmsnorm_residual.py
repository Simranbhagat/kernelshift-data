# KernelShift reference: residual add fused with RMSNorm (gpt-oss block boundary).
#
# Derived from openai/gpt-oss (Apache-2.0, commit 2770201): gpt_oss/torch/model.py
#   AttentionBlock.forward ends with `x + t` and MLPBlock.forward starts with self.norm(x)
#   (RMSNorm: fp32 math, eps=1e-5, fp32 scale). This task fuses the two.
# SELF-CONTAINED (imports only torch). The generator appends a task block.
import torch
import torch.nn as nn


class Model(nn.Module):
    """h = x + residual (in the input dtype, like gpt-oss); y = RMSNorm(h) * scale.

    Inputs: x [T, H], residual [T, H] (same dtype), scale [H] fp32.
    Output: y [T, H] in the input dtype, plus h if cfg["return_residual"] (the updated
    residual stream that the next block needs).
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.eps = float(cfg.get("eps", 1e-5))
        self.return_residual = bool(cfg.get("return_residual", True))

    def forward(self, x, residual, scale):
        h = x + residual
        t = h.float()
        t = t * torch.rsqrt(torch.mean(t * t, dim=-1, keepdim=True) + self.eps)
        y = (t * scale).to(x.dtype)
        if self.return_residual:
            return y, h
        return y


def make_inputs(case: dict, cfg: dict, seed: int, device: str = "cpu"):
    """case: {phase, T}."""
    g = torch.Generator(device=device).manual_seed(seed)
    dt = getattr(torch, cfg["dtype"])
    T, H = int(case["T"]), int(cfg["hidden"])
    x = torch.randn((T, H), generator=g, device=device).to(dt)
    residual = (torch.randn((T, H), generator=g, device=device) * 4.0).to(dt)
    scale = torch.rand((H,), generator=g, device=device) * 1.5 + 0.25
    return [x, residual, scale]
