"""Check each family reference against an independent implementation.

The `_gptoss_*` helpers below are copied from openai/gpt-oss (Apache-2.0, commit 2770201)
so our chunked / reorganized references are checked against the upstream math.
"""
import math

import torch

from kshift.families import attention, moe_route, mxfp4_matmul, rmsnorm_residual, rope


# ---- upstream copies (gpt_oss/triton/attention.py::attention_ref, torch/weights.py) ----
def _gptoss_attention_ref(query, key, value, sinks, sm_scale=0.125, sliding_window=None, start_q=0):
    batch_size, num_queries, num_key_value_heads, num_key_value_groups, head_dim = query.shape
    batch_size, num_keys, num_key_value_heads, head_dim = key.shape
    sinks = sinks.view(1, num_key_value_heads, num_key_value_groups, 1, 1).float()
    key = key.unsqueeze(3)
    value = value.unsqueeze(3)
    pos_keys = torch.arange(num_keys, device=query.device)
    pos_queries = torch.arange(num_queries, device=query.device) + start_q
    mask = pos_keys[None, :] > pos_queries[:, None]
    mask = mask.float().masked_fill(mask, float("-inf"))
    if sliding_window:
        too_old = pos_keys[None, :] < (pos_queries[:, None] - sliding_window + 1)
        mask.masked_fill_(too_old, float("-inf"))
    logits = torch.einsum("bqhmd,bkhmd->bhmqk", query.float(), key.float()) * sm_scale
    logits = logits + mask[None, None, None, :, :]
    logits_max = torch.max(logits, dim=-1, keepdim=True).values
    logits_or_sinks_max = torch.maximum(sinks, logits_max)
    sinks = torch.exp(sinks - logits_or_sinks_max)
    unnormalized_scores = torch.exp(logits - logits_or_sinks_max)
    normalizer = unnormalized_scores.sum(dim=-1, keepdim=True) + sinks
    scores = unnormalized_scores / normalizer
    output = torch.einsum("bhmqk,bkhmd->bqhmd", scores, value.float())
    return output.reshape(batch_size, num_queries, num_key_value_heads * num_key_value_groups * head_dim)


def _gptoss_mxfp4(blocks, scales):
    scales = scales.to(torch.int32) - 127
    lut = torch.tensor(mxfp4_matmul.FP4_VALUES, dtype=torch.float32)
    *prefix, G, B = blocks.shape
    rows = math.prod(prefix) * G
    blocks, scales = blocks.reshape(rows, B), scales.reshape(rows, 1)
    out = torch.empty(rows, B * 2, dtype=torch.float32)
    out[:, 0::2] = lut[(blocks & 0x0F).to(torch.long)]
    out[:, 1::2] = lut[(blocks >> 4).to(torch.long)]
    torch.ldexp(out, scales, out=out)
    return out.reshape(*prefix, G, B * 2).view(*prefix, G * B * 2)


CFG_ATT = {"n_heads": 8, "n_kv_heads": 2, "head_dim": 16, "dtype": "float32"}


def _att(phase, B, L, window, budget=1 << 30):
    cfg = dict(CFG_ATT, sliding_window=window, chunk_budget_bytes=budget)
    q, k, v, s = attention.make_inputs({"phase": phase, "B": B, "L": L}, cfg, 7)
    ours = attention.Model(cfg)(q, k, v, s)
    ref = _gptoss_attention_ref(q, k, v, s.float(), 16 ** -0.5, window or None, start_q=L - q.shape[1])
    return ours, ref


def test_attention_decode_matches_upstream():
    for window in (0, 8):
        ours, ref = _att("decode", 3, 37, window)
        torch.testing.assert_close(ours.float(), ref, rtol=1e-5, atol=1e-5)


def test_attention_prefill_matches_upstream_and_chunking_is_exact():
    for window in (0, 5):
        ours, ref = _att("prefill", 2, 29, window)
        torch.testing.assert_close(ours.float(), ref, rtol=1e-5, atol=1e-5)
        tiny, _ = _att("prefill", 2, 29, window, budget=2 * 8 * 29 * 4 * 3)  # forces small chunks
        torch.testing.assert_close(tiny, ours, rtol=1e-6, atol=1e-6)


def test_attention_sinks_matter():
    cfg = dict(CFG_ATT, sliding_window=0)
    q, k, v, s = attention.make_inputs({"phase": "decode", "B": 1, "L": 9}, cfg, 1)
    a = attention.Model(cfg)(q, k, v, s)
    b = attention.Model(cfg)(q, k, v, torch.full_like(s, -1e4))
    assert (a - b).abs().max() > 1e-3


def test_rmsnorm_residual():
    cfg = {"dtype": "float32", "hidden": 64, "eps": 1e-5, "return_residual": True}
    x, r, w = rmsnorm_residual.make_inputs({"phase": "decode", "T": 5}, cfg, 3)
    y, h = rmsnorm_residual.Model(cfg)(x, r, w)
    hh = x + r
    exp = hh / torch.sqrt((hh * hh).mean(-1, keepdim=True) + 1e-5) * w
    torch.testing.assert_close(h, hh)
    torch.testing.assert_close(y, exp, rtol=1e-5, atol=1e-5)
    y_only = rmsnorm_residual.Model(dict(cfg, return_residual=False))(x, r, w)
    assert isinstance(y_only, torch.Tensor)


def test_moe_dispatch_and_combine_roundtrip():
    T, E, k, H = 11, 8, 3, 6
    cfg = {"mode": "dispatch", "n_experts": E, "top_k": k, "hidden": H, "dtype": "float32"}
    (logits,) = moe_route.make_inputs({"phase": "decode", "T": T}, cfg, 5)
    w, ids, order, offsets = moe_route.Model(cfg)(logits)
    assert torch.allclose(w.sum(-1), torch.ones(T))
    # ids are the top-k of a tie-free row, sorted descending
    assert (logits.gather(1, ids.long()).diff(dim=1) < 0).all()
    flat = ids.reshape(-1).long()
    assert torch.equal(flat[order.long()], flat[order.long()].sort().values)  # grouped by expert
    assert offsets[-1] == T * k and torch.equal(offsets.diff().long(), torch.bincount(flat, minlength=E))
    # combine: expert_out row for slot s = s-th one-hot -> y recovers weights
    ccfg = dict(cfg, mode="combine")
    x = torch.randn(T, k, H)
    expert_out = x.reshape(T * k, H)[order.long()]
    y = moe_route.Model(ccfg)(expert_out, order, w)
    torch.testing.assert_close(y, torch.einsum("tkh,tk->th", x, w), rtol=1e-5, atol=1e-5)


def test_moe_logits_tie_free():
    (logits,) = moe_route.make_inputs({"phase": "prefill", "T": 2000},
                                      {"mode": "dispatch", "n_experts": 128, "top_k": 4}, 9)
    s = logits.sort(-1).values
    assert (s.diff(dim=-1) > 0).all()


def test_mxfp4_dequant_matches_upstream_and_matmul():
    cfg = {"N": 6, "K": 64, "swiglu": False}
    x, blocks, scales, bias = mxfp4_matmul.make_inputs({"phase": "decode", "M": 3}, cfg, 2)
    w = mxfp4_matmul.dequant_mxfp4(blocks, scales, torch.float32)
    torch.testing.assert_close(w, _gptoss_mxfp4(blocks, scales))
    y = mxfp4_matmul.Model(cfg)(x.float(), blocks, scales, bias.float())
    torch.testing.assert_close(y, x.float() @ w.t() + bias.float())
    ys = mxfp4_matmul.Model(dict(cfg, swiglu=True))(x.float(), blocks, scales, bias.float())
    assert ys.shape == (3, 3)


def test_mxfp4_known_values():
    blocks = torch.zeros(1, 1, 16, dtype=torch.uint8)
    blocks[0, 0, 0] = 0x7F  # low nibble 0xF -> -6.0 (element 0), high 0x7 -> +6.0 (element 1)
    scales = torch.tensor([[128]], dtype=torch.uint8)  # 2^1
    w = mxfp4_matmul.dequant_mxfp4(blocks, scales, torch.float32)
    assert w[0, 0].item() == -12.0 and w[0, 1].item() == 12.0 and w[0, 2:].abs().sum() == 0


def test_rope_matches_upstream_formula():
    cfg = {"head_dim": 64, "n_heads": 4, "n_kv_heads": 2, "dtype": "float32", "rope_theta": 150000.0,
           "rope_scaling_factor": 32.0, "initial_context_length": 4096, "rope_ntk_alpha": 1.0,
           "rope_ntk_beta": 32.0}
    q, k, pos = rope.make_inputs({"phase": "prefill", "T": 7, "pos0": 0}, cfg, 4)
    qo, ko = rope.Model(cfg)(q, k, pos)
    # rotation preserves the norm of each (x1_i, x2_i) pair up to concentration^2
    conc = 0.1 * math.log(32.0) + 1.0
    n_in = q[..., :32] ** 2 + q[..., 32:] ** 2
    n_out = qo[..., :32] ** 2 + qo[..., 32:] ** 2
    torch.testing.assert_close(n_out, n_in * conc ** 2, rtol=1e-4, atol=1e-4)
    # position 0 is identity * concentration
    torch.testing.assert_close(qo[0], q[0] * conc, rtol=1e-5, atol=1e-5)
