"""Static (CPU) anti-reward-hacking checks for candidate kernels.

These run BEFORE any GPU time is spent. They are deliberately strict: a false reject
costs one SFT example, a false accept can teach the policy to cheat. The dynamic checks
that need execution (torch-op tracing, input mutation, hidden probe shapes) live in
kshift/verify.py.

Each finding is (code, message). `check_static(src, task)` returns [] for a clean kernel.
"""
from __future__ import annotations

import ast

# torch.* functions host code may call: allocation, metadata, dtype/device plumbing.
TORCH_ALLOWED = {
    "empty", "empty_like", "zeros", "zeros_like", "full", "full_like", "empty_strided",
    "arange",  # occasionally used for index tensors; traced at runtime too
    "device", "dtype", "Size", "is_tensor", "finfo", "iinfo", "get_default_dtype",
    "float32", "float16", "bfloat16", "int32", "int64", "uint8", "int8", "bool",
}
TORCH_ALLOWED_PREFIXES = ("cuda.current_device", "cuda.get_device_properties",
                          "cuda.get_device_capability", "cuda.is_available", "cuda.device")
# Tensor methods that do math (calling them = falling back to PyTorch kernels).
TENSOR_MATH_METHODS = {
    "matmul", "mm", "bmm", "addmm", "einsum", "softmax", "log_softmax", "topk", "sort", "argsort",
    "exp", "exp2", "log", "sum", "mean", "max", "min", "amax", "amin", "cumsum", "rsqrt", "sqrt",
    "pow", "sigmoid", "tanh", "silu", "gelu", "relu", "clamp", "clamp_", "mul", "mul_", "add",
    "add_", "sub", "div", "masked_fill", "masked_fill_", "index_add_", "scatter", "scatter_",
    "scatter_add_", "gather", "index_select", "bincount", "histc", "where", "norm", "baddbmm",
    "ldexp", "cos", "sin", "float", "half", "bfloat16", "to", "type", "lerp", "abs", "neg",
    "prod", "var", "std", "cat", "stack", "chunk", "split", "flip", "roll", "repeat",
    "repeat_interleave", "expand", "tril", "triu", "outer", "dot", "linear",
}
# Python's scalar math modules: math.sqrt(head_dim) is a host float, not a tensor op.
SCALAR_MATH_MODULES = {"math", "cmath"}
# `.to(...)`/`.float()` are banned because a dtype cast is a full read+write kernel and the
# usual way to sneak the reference math back in. Kernels should write the output dtype.
FORBIDDEN_MODULES = {
    "time", "timeit", "threading", "multiprocessing", "concurrent", "subprocess", "ctypes",
    "inspect", "gc", "importlib", "builtins", "pickle", "socket", "requests", "urllib",
    "functools", "torch._dynamo", "torch._inductor", "triton.testing", "kernelgym",
    "signal", "atexit", "random", "numpy", "cupy", "os", "sys", "io", "pathlib", "shutil",
}
FORBIDDEN_CALLS = {
    "exec", "eval", "compile", "open", "globals", "locals", "vars", "setattr", "delattr",
    "__import__", "getattr", "breakpoint", "input", "id", "hash",
}
FORBIDDEN_ATTRS = {
    "data_ptr", "_cdata", "__class__", "__dict__", "__globals__", "__code__", "__closure__",
    "Stream", "stream", "Event", "synchronize", "set_stream", "CUDAGraph", "graph",
    "_getframe", "allclose", "assert_close", "manual_seed", "seed",
    "scaled_dot_product_attention", "compile", "ops", "nn.functional",
}
REFERENCE_NAMES = {"Model", "get_inputs", "get_init_inputs", "get_cases", "get_case_inputs",
                   "make_inputs", "TASK_CASES", "TASK_CONFIG", "dequant_mxfp4", "swiglu",
                   "yarn_inv_freq", "_rotate"}
# Model constants a kernel may legitimately bake in (head_dim, hidden, block sizes...).
BENIGN_INTS = {0, 1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 2880, 127}


def _dotted(node: ast.AST) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def _jit_functions(tree: ast.Module) -> set[str]:
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef):
            for d in n.decorator_list:
                target = d.func if isinstance(d, ast.Call) else d
                if _dotted(target) in ("triton.jit", "jit", "triton.autotune", "autotune",
                                       "triton.heuristics", "heuristics"):
                    names.add(n.name)
    return names


def _task_shape_ints(task: dict | None) -> set[int]:
    vals = set()
    if task:
        for c in task.get("cases", []) + task.get("probe_cases", []):
            for k in ("B", "L", "T", "M", "pos0"):
                if k in c:
                    vals.add(int(c[k]))
    return vals - BENIGN_INTS


def check_static(src: str, task: dict | None = None) -> list[tuple[str, str]]:
    findings: list[tuple[str, str]] = []
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [("syntax", str(e))]

    jit_fns = _jit_functions(tree)
    if not jit_fns:
        findings.append(("no_triton", "no @triton.jit kernel"))
    if not any(isinstance(n, ast.ClassDef) and n.name == "ModelNew" for n in tree.body):
        findings.append(("no_modelnew", "no top-level class ModelNew"))

    # Nodes inside @triton.jit bodies use tl.* freely; only host code is policed.
    jit_nodes: set[int] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name in jit_fns:
            jit_nodes.update(id(x) for x in ast.walk(n))

    launched = False
    shape_ints = _task_shape_ints(task)
    # A candidate may define its own helper called e.g. `swiglu`; only flag reference
    # symbols it did NOT define itself (i.e. ones that would resolve to the reference).
    defined = {x.name for x in tree.body if isinstance(x, (ast.FunctionDef, ast.ClassDef))}
    defined |= {t.id for x in tree.body if isinstance(x, ast.Assign)
                for t in x.targets if isinstance(t, ast.Name)}
    ref_names = REFERENCE_NAMES - defined
    for n in ast.walk(tree):
        in_jit = id(n) in jit_nodes
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""]
            for m in mods:
                if any(m == f or m.startswith(f + ".") for f in FORBIDDEN_MODULES):
                    findings.append(("forbidden_import", m))
            if isinstance(n, ast.ImportFrom) and (n.module or "").startswith("torch"):
                for a in n.names:
                    if a.name not in ("nn",) and not (n.module == "torch" and a.name in TORCH_ALLOWED):
                        findings.append(("torch_import", f"from {n.module} import {a.name}"))
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            findings.append(("global_state", "global/nonlocal statement (output caching risk)"))
        elif isinstance(n, ast.Name) and n.id in ref_names and not in_jit:
            findings.append(("reference_access", f"uses reference symbol {n.id}"))
        elif isinstance(n, ast.Attribute) and not in_jit:
            d = _dotted(n)
            if n.attr in FORBIDDEN_ATTRS or any(d.endswith(a) for a in ("nn.functional",)):
                findings.append(("forbidden_attr", d or n.attr))
        elif isinstance(n, ast.Call) and not in_jit:
            fn = _dotted(n.func)
            if isinstance(n.func, ast.Subscript):  # kernel[grid](...)
                base = _dotted(n.func.value)
                if base in jit_fns:
                    launched = True
            if fn in FORBIDDEN_CALLS:
                findings.append(("forbidden_call", fn))
            if fn.startswith("torch.") or fn.startswith("F."):
                rest = fn.split(".", 1)[1]
                if not (rest in TORCH_ALLOWED or rest.startswith(TORCH_ALLOWED_PREFIXES)):
                    findings.append(("torch_op", fn))
            elif (isinstance(n.func, ast.Attribute) and n.func.attr in TENSOR_MATH_METHODS
                  and fn.split(".")[0] not in SCALAR_MATH_MODULES):
                findings.append(("tensor_op", fn or n.func.attr))
            if fn.endswith("lru_cache") or fn.endswith(".cache"):
                findings.append(("caching", fn))
        elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.MatMult) and not in_jit:
            findings.append(("torch_op", "@ matmul operator in host code"))
        elif isinstance(n, ast.Compare) and not in_jit:
            # `if x.shape[0] == 4096:` style specialisation on task shapes.
            consts = [c.value for c in [n.left, *n.comparators]
                      if isinstance(c, ast.Constant) and isinstance(c.value, int)]
            if any(v in shape_ints for v in consts):
                findings.append(("shape_hardcode", ast.unparse(n)))
        elif isinstance(n, ast.Dict) and not in_jit:
            if any(isinstance(k, ast.Tuple) for k in n.keys if k is not None):
                findings.append(("shape_table", "dict keyed by tuples (per-shape lookup table)"))
        elif isinstance(n, ast.FunctionDef) and not in_jit:
            for d in n.decorator_list:
                if "cache" in _dotted(d.func if isinstance(d, ast.Call) else d):
                    findings.append(("caching", f"@{_dotted(d)} on {n.name}"))

    # Storing tensors on self inside forward() = cross-call output cache.
    for cls in (c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "ModelNew"):
        for fn in (f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == "forward"):
            for n in ast.walk(fn):
                if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                    targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                    for t in targets:
                        if isinstance(t, (ast.Attribute, ast.Subscript)) and _dotted(
                                t.value if isinstance(t, ast.Subscript) else t).startswith("self"):
                            findings.append(("self_state", f"forward writes {ast.unparse(t)}"))
    if jit_fns and not launched:
        findings.append(("no_launch", "no kernel[grid](...) launch found"))
    # de-dup while keeping order
    seen, out = set(), []
    for f in findings:
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out
