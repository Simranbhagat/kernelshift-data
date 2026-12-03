# KernelShift reference: gpt-oss MoE routing (top-k + softmax + dispatch) and combine.
#
# Derived from openai/gpt-oss (Apache-2.0, commit 2770201): gpt_oss/torch/model.py
#   MLPBlock.forward: topk(sorted=True) over router logits, softmax over the k values,
#   gather experts, weighted sum. Here the gather/scatter is written as the
#   token-permutation that grouped-GEMM MoE kernels actually need.
# SELF-CONTAINED (imports only torch). The generator appends a task block.
import torch
import torch.nn as nn


class Model(nn.Module):
    """mode == "dispatch":
         in : logits [T, E] fp32 (router output; generated tie-free)
         out: weights [T, k] fp32   softmax over the top-k logits (gpt-oss order: sorted desc)
              ids     [T, k] int32  expert ids, sorted by logit descending
              order   [T*k]  int32  flat slot ids (t*k + j) stably sorted by expert id
              offsets [E+1]  int32  start of each expert's rows in `order`
       mode == "combine":
         in : expert_out [T*k, H] (rows in `order` order), order [T*k] int32, weights [T, k] fp32
         out: y [T, H] = sum_j weights[t, j] * expert_out[row of slot t*k+j], in expert_out dtype
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.mode = cfg["mode"]
        self.k = int(cfg["top_k"])
        self.E = int(cfg["n_experts"])

    def forward(self, *args):
        if self.mode == "dispatch":
            (logits,) = args
            vals, ids = torch.topk(logits, k=self.k, dim=-1, sorted=True)
            weights = torch.softmax(vals, dim=-1)
            flat = ids.reshape(-1)
            order = torch.sort(flat, stable=True).indices
            counts = torch.bincount(flat, minlength=self.E)
            offsets = torch.zeros(self.E + 1, dtype=torch.int64, device=logits.device)
            offsets[1:] = torch.cumsum(counts, dim=0)
            return weights, ids.to(torch.int32), order.to(torch.int32), offsets.to(torch.int32)
        expert_out, order, weights = args
        T, k = weights.shape
        unpermuted = torch.empty_like(expert_out)
        unpermuted[order.long()] = expert_out
        y = torch.einsum("tkh,tk->th", unpermuted.view(T, k, -1).float(), weights)
        return y.to(expert_out.dtype)


def _tie_free_logits(T, E, g, device):
    # Random permutation per row + jitter smaller than the gap => no ties, so top-k
    # (and therefore every output) is unique and exactly comparable.
    perm = torch.rand((T, E), generator=g, device=device).argsort(dim=-1).float()
    jitter = torch.rand((T, E), generator=g, device=device) * 0.1
    return (perm * 0.25 + jitter - E * 0.125).contiguous()


def make_inputs(case: dict, cfg: dict, seed: int, device: str = "cpu"):
    """case: {phase, T}."""
    g = torch.Generator(device=device).manual_seed(seed)
    T, E, k = int(case["T"]), int(cfg["n_experts"]), int(cfg["top_k"])
    logits = _tie_free_logits(T, E, g, device)
    if cfg["mode"] == "dispatch":
        return [logits]
    dt = getattr(torch, cfg["dtype"])
    vals, ids = torch.topk(logits, k=k, dim=-1, sorted=True)
    weights = torch.softmax(vals, dim=-1)
    order = torch.sort(ids.reshape(-1), stable=True).indices.to(torch.int32)
    expert_out = torch.randn((T * k, int(cfg["hidden"])), generator=g, device=device).to(dt)
    return [expert_out, order, weights]
