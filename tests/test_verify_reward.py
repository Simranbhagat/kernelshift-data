import torch

from kshift.reward import RewardConfig, beats_eager_on_some_phase, compute_reward
from kshift.verify import AtenTracer, compare_outputs, to_kernelgym_task, verify
from tests.conftest import tiny_case

# A "kernel" that just calls PyTorch: correct, but must be caught by the aten tracer.
TORCH_FALLBACK = '''
import torch, torch.nn as nn
class ModelNew(nn.Module):
    def __init__(self, cfg):
        super().__init__(); self.eps = cfg["eps"]; self.rr = cfg["return_residual"]
    def forward(self, x, residual, scale):
        h = x + residual
        t = h.float()
        y = (t * torch.rsqrt((t * t).mean(-1, keepdim=True) + self.eps) * scale).to(x.dtype)
        return (y, h) if self.rr else y
'''

MUTATOR = '''
import torch, torch.nn as nn
class ModelNew(nn.Module):
    def __init__(self, cfg): super().__init__()
    def forward(self, x, residual, scale):
        residual.zero_()
        return x
'''


def _shrink(task):
    return dict(task, cases=[tiny_case(c) for c in task["cases"]],
                probe_cases=[tiny_case(c) for c in task["probe_cases"]])


def test_compare_outputs():
    a = torch.randn(4, 5)
    assert compare_outputs(a, a + 1e-6, 1e-4, 1e-4)[0]
    assert not compare_outputs(a, a + 1, 1e-4, 1e-4)[0]
    assert not compare_outputs((a, a), (a,), 1, 1)[0]
    assert not compare_outputs(a, a.double(), 1, 1)[0]  # dtype must match
    assert not compare_outputs(a, a.t(), 1, 1)[0]
    i = torch.tensor([1, 2, 3], dtype=torch.int32)
    assert compare_outputs(i, i.clone(), 0, 0)[0]
    assert not compare_outputs(i, i + 1, 10, 10)[0]  # ints are exact regardless of tol
    nan = a.clone()
    nan[0, 0] = float("nan")
    assert not compare_outputs(a, nan, 1, 1)[0]


def test_aten_tracer_flags_compute_but_not_alloc():
    tr = AtenTracer()
    x = torch.randn(3, 4)
    with tr:
        y = torch.empty_like(x)
        y.view(-1)
    assert tr.violations() == []
    with tr:
        torch.softmax(x, -1)
    assert "_softmax" in tr.violations() or "softmax" in tr.violations()


def test_verify_catches_torch_fallback(one_task_per_family):
    t = _shrink(one_task_per_family["rmsnorm_residual"])
    vr = verify(t, TORCH_FALLBACK, device="cpu")
    assert not vr.ok
    assert any(f.startswith("torch_op:") for f in vr.hack_flags)
    assert vr.cases and vr.cases[0].correct  # numerically right, still rejected


def test_verify_catches_input_mutation(one_task_per_family):
    t = _shrink(one_task_per_family["rmsnorm_residual"])
    vr = verify(t, MUTATOR, device="cpu")
    assert not vr.ok and any(f.startswith("mutated_input") for f in vr.hack_flags)


def test_verify_load_error():
    vr = verify({"task_id": "x", "reference_code": "import torch\n", "cfg": {}, "cases": []}, "def (", device="cpu")
    assert not vr.ok and vr.error.startswith("load")


def test_kernelgym_payload(one_task_per_family):
    t = one_task_per_family["attn_decode"]
    d = to_kernelgym_task(t, "kernel")
    assert d["entry_point"] == "Model" and d["backend"] == "triton" and d["reference_code"] == t["reference_code"]


def _case(phase, k, e, c=None, ok=True):
    return {"name": f"{phase}{k}", "phase": phase, "correct": ok, "t_kernel": k, "t_eager": e, "t_compile": c}


def test_reward_rules():
    cfg = RewardConfig(cap=10, phase_penalty=0.5, compile_bonus=0.2)
    # wrong anywhere -> 0
    assert compute_reward([_case("decode", 1, 2), _case("prefill", 1, 2, ok=False)], cfg).reward == 0.0
    # 2x decode, 2x prefill, no compile info -> 2
    r = compute_reward([_case("decode", 1, 2), _case("prefill", 1, 2)], cfg)
    assert abs(r.reward - 2.0) < 1e-9 and beats_eager_on_some_phase(r)
    # cap applies per case
    r = compute_reward([_case("decode", 1, 1000), _case("prefill", 1, 1000)], cfg)
    assert abs(r.reward - 10.0) < 1e-9
    # prefill slower than eager -> penalty; decode alone still beats eager (SFT-acceptable)
    r = compute_reward([_case("decode", 1, 4), _case("prefill", 2, 1)], cfg)
    assert abs(r.reward - (4 * 0.5) ** 0.5 * 0.5) < 1e-9 and beats_eager_on_some_phase(r)
    # beating torch.compile -> bonus
    r = compute_reward([_case("decode", 1, 2, 1.5), _case("prefill", 1, 2, 1.5)], cfg)
    assert abs(r.reward - 2.0 * 1.2) < 1e-9
    # phases weigh equally regardless of case counts
    r = compute_reward([_case("decode", 1, 4)] * 5 + [_case("prefill", 1, 1)], cfg)
    assert abs(r.reward - 2.0) < 1e-9


def test_candidate_source_is_readable_by_inspect():
    # Triton's @triton.jit calls inspect.getsource() on the kernel; exec() of a string
    # breaks that ("@jit functions should be defined in a Python file"), so candidates
    # must be loaded from a real file. This was caught by the first GPU pilot.
    import inspect

    from kshift.verify import load_candidate

    src = "import torch.nn as nn\ndef kernel(x):\n    return x + 1\nclass ModelNew(nn.Module):\n    pass\n"
    ns = load_candidate(src)
    assert "return x + 1" in inspect.getsource(ns["kernel"])


def test_tracer_allows_layout_copies_but_not_casts():
    x = torch.randn(4, 6, 8)
    tr = AtenTracer()
    with tr:
        x.transpose(0, 1).contiguous()  # common in attention host code
    assert tr.violations() == []
    tr = AtenTracer()
    with tr:
        x.to(torch.float16)
    assert tr.violations()  # dtype cast = work done outside Triton


def test_static_allows_python_scalar_math():
    from kshift.antihack import check_static
    src = '''
import math
import torch
import triton
import triton.language as tl

@triton.jit
def k(x_ptr, n):
    pass

class ModelNew(torch.nn.Module):
    def forward(self, x):
        scale = 1.0 / math.sqrt(x.shape[-1]) + math.log(2.0)
        k[(1,)](x, x.numel())
        return x.sqrt()
'''
    flags = check_static(src)
    assert ("tensor_op", "x.sqrt") in flags           # a tensor op is still caught
    assert not any("math." in f[1] for f in flags)    # scalar math is not
