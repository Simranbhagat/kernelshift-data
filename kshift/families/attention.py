# KernelShift reference: gpt-oss GQA attention with learned attention sinks
# (full causal or sliding-window). Used by families attn_decode, attn_prefill, attn_swa.
#
# Derived from openai/gpt-oss (Apache-2.0, commit 2770201):
#   gpt_oss/torch/model.py::sdpa            (sink column appended before softmax)
#   gpt_oss/triton/attention.py::attention_ref  (start_q / banded-window semantics)
# Changes: query-chunked so 128k-token prefill fits in memory; GQA without expand().
#
# This file is SELF-CONTAINED (imports only math + torch). The task generator appends
# a task block (TASK_CONFIG, TASK_CASES, get_inputs, ...) to it.
import math

import torch
import torch.nn as nn


class Model(nn.Module):
    """Grouped-query attention with per-head learned sinks (gpt-oss).

    Inputs (all on one device):
      q     : [B, Tq, Hkv, G, D]   queries (the LAST Tq positions of the sequence)
      k, v  : [B, L,  Hkv, D]      key / value cache, L >= Tq
      sinks : [Hkv * G]            per-head learned sink logit (bf16 in the checkpoint)
    Output: [B, Tq, Hkv * G * D], same dtype as q.

    Query i sits at absolute position p = (L - Tq) + i. Key j is visible iff j <= p and,
    when sliding_window W > 0, j > p - W. The sink adds exp(sink) to the softmax
    denominator only (it has no value vector), exactly like gpt-oss.
    Decode = Tq == 1. Prefill = Tq == L.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.sm_scale = float(cfg.get("sm_scale") or 1.0 / math.sqrt(cfg["head_dim"]))
        self.window = int(cfg.get("sliding_window", 0))
        # Bytes of fp32 logits we allow per chunk (keeps 128k prefill in memory).
        self.chunk_budget = int(cfg.get("chunk_budget_bytes", 1 << 30))

    def forward(self, q, k, v, sinks):
        B, Tq, Hkv, G, D = q.shape
        L = k.shape[1]
        start_q = L - Tq
        H = Hkv * G
        out = torch.empty((B, Tq, Hkv, G, D), dtype=q.dtype, device=q.device)
        s = sinks.float().view(1, Hkv, G, 1, 1)
        # Keys touched by one query chunk: all L (full) or window + chunk - 1 (banded).
        span = L if self.window == 0 else min(L, self.window + 1024)
        chunk = max(1, min(Tq, self.chunk_budget // (B * H * span * 4)))
        if self.window > 0:
            chunk = min(chunk, 1024)
        for q0 in range(0, Tq, chunk):
            q1 = min(q0 + chunk, Tq)
            k_hi = start_q + q1  # exclusive: last visible key of the last query in chunk
            k_lo = 0 if self.window == 0 else max(0, start_q + q0 - self.window + 1)
            qc = q[:, q0:q1].float()
            kc = k[:, k_lo:k_hi].float()
            vc = v[:, k_lo:k_hi].float()
            logits = torch.einsum("bqhmd,bkhd->bhmqk", qc, kc) * self.sm_scale
            qpos = torch.arange(start_q + q0, start_q + q1, device=q.device)
            kpos = torch.arange(k_lo, k_hi, device=q.device)
            mask = kpos[None, :] > qpos[:, None]
            if self.window > 0:
                mask = mask | (kpos[None, :] <= qpos[:, None] - self.window)
            logits = logits.masked_fill(mask, float("-inf"))
            m = torch.maximum(logits.amax(dim=-1, keepdim=True), s)
            p = torch.exp(logits - m)
            denom = p.sum(dim=-1, keepdim=True) + torch.exp(s - m)
            w = p / denom
            out[:, q0:q1] = torch.einsum("bhmqk,bkhd->bqhmd", w, vc).to(q.dtype)
        return out.reshape(B, Tq, H * D)


def make_inputs(case: dict, cfg: dict, seed: int, device: str = "cpu"):
    """Seeded inputs. case: {phase, B, L} (decode: Tq=1, prefill: Tq=L)."""
    g = torch.Generator(device=device).manual_seed(seed)
    dt = getattr(torch, cfg["dtype"])
    B, L = int(case["B"]), int(case["L"])
    Tq = 1 if case["phase"] == "decode" else L
    Hkv, G, D = cfg["n_kv_heads"], cfg["n_heads"] // cfg["n_kv_heads"], cfg["head_dim"]
    q = torch.randn((B, Tq, Hkv, G, D), generator=g, device=device).to(dt)
    k = torch.randn((B, L, Hkv, D), generator=g, device=device).to(dt)
    v = torch.randn((B, L, Hkv, D), generator=g, device=device).to(dt)
    # Real gpt-oss sinks are O(1)..O(5); keep them in a range where they matter.
    sinks = (torch.rand((Hkv * G,), generator=g, device=device) * 4.0 - 1.0).to(torch.bfloat16)
    return [q, k, v, sinks]
