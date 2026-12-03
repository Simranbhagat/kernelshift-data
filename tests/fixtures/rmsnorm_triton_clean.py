import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_rmsnorm_kernel(x_ptr, r_ptr, w_ptr, y_ptr, h_ptr, H, eps,
                        BLOCK: tl.constexpr, WRITE_H: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < H
    x = tl.load(x_ptr + row * H + offs, mask=mask, other=0.0)
    r = tl.load(r_ptr + row * H + offs, mask=mask, other=0.0)
    h = x + r
    if WRITE_H:
        tl.store(h_ptr + row * H + offs, h, mask=mask)
    hf = h.to(tl.float32)
    var = tl.sum(hf * hf, axis=0) / H
    w = tl.load(w_ptr + offs, mask=mask, other=0.0)
    y = hf * tl.rsqrt(var + eps) * w
    tl.store(y_ptr + row * H + offs, y.to(x.dtype), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.eps = float(cfg.get("eps", 1e-5))
        self.return_residual = bool(cfg.get("return_residual", True))

    def forward(self, x, residual, scale):
        T, H = x.shape
        y = torch.empty_like(x)
        h = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(H)
        _add_rmsnorm_kernel[(T,)](x, residual, scale, y, h, H, self.eps,
                                  BLOCK=BLOCK, WRITE_H=self.return_residual)
        if self.return_residual:
            return y, h
        return y
