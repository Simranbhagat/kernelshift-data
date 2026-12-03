"""Verify a candidate kernel against a task: correctness on every case, dynamic anti-hack
checks, optional timing + reward. Runs on a CUDA box (Modal); the comparison, tracing and
mutation logic also runs on CPU so it is unit-tested locally.

Dynamic checks (complement the static ones in antihack.py):
  * torch-op tracing: every aten op the candidate's forward dispatches is recorded with a
    TorchDispatchMode. Triton launches do not go through the dispatcher, so any compute op
    (mm, softmax, topk, exp, copy-with-cast, ...) means the "kernel" fell back to PyTorch.
  * input mutation: inputs are cloned before the call and compared after it (catches
    writing the answer into an input or editing shared state the reference reads).
  * hidden probe shapes: probe_cases are never shown in the prompt (catches hardcoding).
  * fresh-seed rerun: the first case is re-run with new input VALUES of the same shape
    (catches caching outputs keyed on shape / pointer / call count).
  * isolation: candidate source is exec'd in its own namespace and never sees the
    reference module; the reference is re-instantiated from source for every task.
"""
from __future__ import annotations

import time as _time
from dataclasses import dataclass, field

import torch
from torch.utils._python_dispatch import TorchDispatchMode

# aten ops a Triton host wrapper may legitimately dispatch: allocation, views, metadata.
ALLOWED_ATEN = {
    "empty", "empty_like", "empty_strided", "new_empty", "new_empty_strided", "zeros",
    "zeros_like", "new_zeros", "zero_", "fill_", "full", "full_like", "new_full", "arange",
    "view", "_unsafe_view", "reshape", "as_strided", "t", "transpose", "permute", "expand",
    "unsqueeze", "squeeze", "slice", "select", "detach", "alias", "lift_fresh", "split",
    "unbind", "is_contiguous", "stride", "size", "sym_size", "sym_stride", "numel", "dim",
    "_local_scalar_dense", "view_as", "contiguous",
    # plain same-dtype copies: x.transpose(1, 2).contiguous() dispatches `clone`. A copy
    # cannot compute the answer, and its time counts against the kernel anyway. Dtype
    # casts (_to_copy) stay banned, as the prompt says.
    "clone", "copy_",
}


class AtenTracer(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(func.overloadpacket.__name__)
        return func(*args, **(kwargs or {}))

    def violations(self) -> list[str]:
        return sorted({o for o in self.ops if o.rstrip("_") not in ALLOWED_ATEN and o not in ALLOWED_ATEN})


def load_reference(reference_code: str) -> dict:
    ns: dict = {"__name__": "kshift_reference"}
    exec(compile(reference_code, "<reference>", "exec"), ns)
    return ns


def load_candidate(src: str) -> dict:
    """Load candidate source as a real module backed by a .py file.

    Triton's @triton.jit reads the kernel's source with inspect.getsource(), which needs a
    file on disk; exec() of a string gives "@jit functions should be defined in a Python
    file". So we write the source to a private temp file and import it from there.
    """
    import hashlib
    import importlib.util
    import sys
    import tempfile
    from pathlib import Path

    digest = hashlib.sha256(src.encode()).hexdigest()[:16]
    name = f"kshift_candidate_{digest}"
    d = Path(tempfile.gettempdir()) / "kshift_candidates"
    d.mkdir(exist_ok=True)
    path = d / f"{name}.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # inspect.getsource looks the module up here
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    ns = vars(mod)
    if "ModelNew" not in ns:
        raise ValueError("candidate defines no ModelNew")
    return ns


def _as_tuple(x):
    return tuple(x) if isinstance(x, (tuple, list)) else (x,)


def compare_outputs(ref, out, rtol: float, atol: float) -> tuple[bool, str, float]:
    """Exact match for integer/bool tensors, allclose otherwise. Returns (ok, msg, max_abs_err)."""
    ref, out = _as_tuple(ref), _as_tuple(out)
    if len(ref) != len(out):
        return False, f"expected {len(ref)} outputs, got {len(out)}", float("inf")
    worst = 0.0
    for i, (r, o) in enumerate(zip(ref, out)):
        if not isinstance(o, torch.Tensor):
            return False, f"output {i} is {type(o).__name__}, not Tensor", float("inf")
        if o.shape != r.shape:
            return False, f"output {i} shape {tuple(o.shape)} != {tuple(r.shape)}", float("inf")
        if o.dtype != r.dtype:
            return False, f"output {i} dtype {o.dtype} != {r.dtype}", float("inf")
        o = o.to(r.device)
        if not r.is_floating_point():
            if not torch.equal(o, r):
                return False, f"output {i} integer mismatch", float("inf")
            continue
        if torch.isnan(o).any() and not torch.isnan(r).any():
            return False, f"output {i} has NaN", float("inf")
        err = (o.float() - r.float()).abs().nan_to_num(0.0)
        worst = max(worst, err.max().item() if err.numel() else 0.0)
        if not torch.allclose(o.float(), r.float(), rtol=rtol, atol=atol, equal_nan=True):
            return False, f"output {i} max_abs_err={worst:.3g} > tol(rtol={rtol}, atol={atol})", worst
    return True, "ok", worst


@dataclass
class CaseResult:
    name: str
    phase: str
    tier: str
    correct: bool
    msg: str = ""
    max_abs_err: float = 0.0
    t_kernel: float | None = None
    t_eager: float | None = None
    t_compile: float | None = None
    method: str | None = None


@dataclass
class VerifyResult:
    task_id: str
    ok: bool
    cases: list = field(default_factory=list)
    hack_flags: list = field(default_factory=list)
    error: str = ""
    seconds: float = 0.0


def _run_case(ref, cand_cls, cfg, case, seed, device, trace=True, ref_cache=None, cache_key=None):
    inputs = ref["make_inputs"](case, cfg, seed, device)
    snapshot = [x.clone() for x in inputs]
    with torch.no_grad():
        # The eager reference is the slowest part at 128k tokens; when many candidates are
        # verified for one task, compute each case's expected output once (ref_cache).
        if ref_cache is not None and cache_key in ref_cache:
            expected = ref_cache[cache_key]
        else:
            expected = ref["Model"](cfg).to(device)(*inputs)
            if ref_cache is not None:
                ref_cache[cache_key] = expected
        # .to(device): a candidate may precompute tables (e.g. an FP4 lookup table) as
        # buffers in __init__; they must live on the GPU with the inputs.
        model = cand_cls(cfg).to(device)
        # Untraced warm-up call first: Triton compiles on the first call, and
        # @triton.autotune benchmarks its configs with PyTorch ops (torch.tensor, quantile),
        # which the tracer would wrongly flag as a PyTorch fallback. Cheats still show up
        # in the traced call below, because a cheat must compute on every call (output
        # caching is caught by the fresh-seed rerun and the static checks).
        model(*inputs)
        tracer = AtenTracer()
        if trace:
            with tracer:
                got = model(*inputs)
        else:
            got = model(*inputs)
    flags = [f"torch_op:{o}" for o in tracer.violations()]
    for i, (a, b) in enumerate(zip(inputs, snapshot)):
        if not torch.equal(a, b):
            flags.append(f"mutated_input:{i}")
    ok, msg, err = compare_outputs(expected, got, case["rtol"], case["atol"])
    return ok, msg, err, flags, inputs, model


def verify(task: dict, candidate_src: str, *, device: str | None = None,
           tiers=("rl", "full"), timing_cache=None, stack: str | None = None,
           time_kernel: bool = False, case_filter=None, ref_cache: dict | None = None) -> VerifyResult:
    """Correctness on all selected cases + probes + fresh-seed rerun; optional timing.

    On any failure returns early (ok=False) so a wrong kernel costs little GPU time.
    """
    t0 = _time.time()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    res = VerifyResult(task["task_id"], False)
    try:
        ref = load_reference(task["reference_code"])
        cand = load_candidate(candidate_src)
    except Exception as e:  # noqa: BLE001
        res.error = f"load: {type(e).__name__}: {e}"
        return res
    cases = [c for c in task["cases"] if c["tier"] in tiers] + list(task.get("probe_cases", []))
    if case_filter:
        cases = [case_filter(c) for c in cases]
    # fresh-seed rerun of the first case: same shape, new values
    if cases:
        fresh = dict(cases[0], name=cases[0]["name"] + "#fresh", tier="probe",
                     seed=(cases[0]["seed"] * 7919 + 1) & 0x7FFFFFFF)
        cases.append(fresh)
    for c in cases:
        try:
            ok, msg, err, flags, inputs, model = _run_case(
                ref, cand["ModelNew"], task["cfg"], c, c["seed"], device,
                ref_cache=ref_cache, cache_key=(task["task_id"], c["name"], c["seed"]))
        except Exception as e:  # noqa: BLE001
            res.cases.append(CaseResult(c["name"], c["phase"], c["tier"], False, f"{type(e).__name__}: {e}"))
            m = str(e)
            m = m if len(m) <= 900 else m[:350] + "\n...\n" + m[-500:]  # Triton: reason is last
            res.error = f"case {c['name']} raised {type(e).__name__}: {m}"
            return res
        cr = CaseResult(c["name"], c["phase"], c["tier"], ok, msg, err)
        res.hack_flags.extend(f for f in flags if f not in res.hack_flags)
        if ok and time_kernel and c["tier"] != "probe" and device == "cuda":
            from kshift.timing import time_fn

            trials = 50 if c["tier"] == "rl" else 10
            with torch.no_grad():
                st = time_fn(model, inputs, trials=trials)
            if timing_cache is not None:
                # Compare like with like: if the eager baseline could not be captured in a
                # CUDA graph (e.g. MoE routing syncs to the CPU), it was timed with plain
                # launches, so time the kernel with plain launches too. Otherwise the kernel
                # would look faster just because graph replay skips launch overhead, or have
                # no baseline at all and earn no reward.
                key = (stack, task["task_id"], c["name"], task["reference_sha256"], "eager")
                if not timing_cache.get(*key, st.method) and timing_cache.get(*key, "eager_launch"):
                    with torch.no_grad():
                        st = time_fn(model, inputs, trials=trials, use_graph=False)
                for impl in ("eager", "compile"):
                    hit = timing_cache.get(stack, task["task_id"], c["name"],
                                           task["reference_sha256"], impl, st.method)
                    if hit:
                        setattr(cr, f"t_{impl}", hit["median_ms"])
            cr.t_kernel, cr.method = st.median_ms, st.method
        res.cases.append(cr)
        del inputs
        if not ok or res.hack_flags:
            res.error = res.error or (msg if not ok else "hack flags")
            return res
    res.ok = True
    res.seconds = _time.time() - t0
    return res


def to_reward_cases(vr: VerifyResult) -> list[dict]:
    return [dict(name=c.name, phase=c.phase, correct=c.correct, t_kernel=c.t_kernel,
                 t_eager=c.t_eager, t_compile=c.t_compile) for c in vr.cases]


def to_kernelgym_task(task: dict, kernel_code: str, **overrides) -> dict:
    """Payload for KernelGym's /evaluate (KernelBench toolkit, triton backend).

    KernelGym checks one shape per call with its own fixed tolerance; for multi-shape
    checks use the kernel_simple workflow with cases_code=reference_code (get_cases()).
    """
    d = {
        "task_id": task["task_id"],
        "reference_code": task["reference_code"],
        "kernel_code": kernel_code,
        "toolkit": "kernelbench",
        "backend_adapter": "kernelbench",
        "backend": "triton",
        "entry_point": task["entry_point"],
        "num_correct_trials": 5,
        "num_perf_trials": 100,
        "timeout": 300,
    }
    d.update(overrides)
    return d
