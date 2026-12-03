# KernelShift reference: MXFP4 weight dequant + matmul + bias (+ gpt-oss clamped SwiGLU).
#
# Derived from openai/gpt-oss (Apache-2.0, commit 2770201):
#   gpt_oss/torch/weights.py::_get_mxfp4_tensor  (FP4 E2M1 LUT, low nibble first, scale-127)
#   gpt_oss/torch/model.py::swiglu / MLPBlock     (interleaved glu/linear, alpha=1.702, limit=7)
# The eager reference dequantizes the whole weight on every call, the way a naive
# PyTorch MoE expert would; a good kernel dequantizes tiles in registers.
# SELF-CONTAINED (imports only torch). The generator appends a task block.
import torch
import torch.nn as nn

FP4_VALUES = [
    +0.0, +0.5, +1.0, +1.5, +2.0, +3.0, +4.0, +6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def dequant_mxfp4(blocks, scales, dtype):
    """blocks [N, K//32, 16] uint8, scales [N, K//32] uint8 (biased by 127) -> [N, K]."""
    N, G, B = blocks.shape
    lut = torch.tensor(FP4_VALUES, dtype=torch.float32, device=blocks.device)
    lo = lut[(blocks & 0x0F).long()]
    hi = lut[(blocks >> 4).long()]
    w = torch.stack((lo, hi), dim=-1).reshape(N, G, 2 * B)  # low nibble = even element
    w = w * torch.exp2(scales.float() - 127.0).unsqueeze(-1)
    return w.reshape(N, G * 2 * B).to(dtype)


def swiglu(x, alpha: float = 1.702, limit: float = 7.0):
    x_glu, x_linear = x[..., ::2], x[..., 1::2]
    x_glu = x_glu.clamp(min=None, max=limit)
    x_linear = x_linear.clamp(min=-limit, max=limit)
    out_glu = x_glu * torch.sigmoid(alpha * x_glu)
    return out_glu * (x_linear + 1)


class Model(nn.Module):
    """y = x @ dequant(W)^T + bias; if cfg["swiglu"], out = swiglu(y) (interleaved columns).

    Inputs: x [M, K] bf16, w_blocks [N, K//32, 16] uint8, w_scales [N, K//32] uint8,
            bias [N] bf16.
    Output: [M, N//2] if swiglu else [M, N], bf16.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.swiglu = bool(cfg.get("swiglu", False))
        self.limit = float(cfg.get("swiglu_limit", 7.0))

    def forward(self, x, w_blocks, w_scales, bias):
        w = dequant_mxfp4(w_blocks, w_scales, x.dtype)
        y = torch.matmul(x, w.t()) + bias
        if self.swiglu:
            y = swiglu(y, limit=self.limit)
        return y


def make_inputs(case: dict, cfg: dict, seed: int, device: str = "cpu"):
    """case: {phase, M}. N, K come from cfg."""
    g = torch.Generator(device=device).manual_seed(seed)
    M, N, K = int(case["M"]), int(cfg["N"]), int(cfg["K"])
    assert K % 32 == 0
    x = torch.randn((M, K), generator=g, device=device).to(torch.bfloat16)
    blocks = torch.randint(0, 256, (N, K // 32, 16), generator=g, device=device).to(torch.uint8)
    # Real gpt-oss expert scales sit a few binades below 2^0; keep outputs O(1).
    scales = torch.randint(119, 123, (N, K // 32), generator=g, device=device).to(torch.uint8)
    bias = (torch.randn((N,), generator=g, device=device) * 0.1).to(torch.bfloat16)
    return [x, blocks, scales, bias]
