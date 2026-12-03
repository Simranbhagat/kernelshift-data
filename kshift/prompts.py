"""The ONE prompt template shared by teacher collection, SFT formatting and the RL pool.

Keeping it in one place matters: SFT teaches the model to answer *this* prompt in *this*
format, and the RL environment parses answers in the same format. If they drift, SFT
gains do not carry into RL.
"""
from __future__ import annotations

import re

PROMPT_VERSION = "ks-prompt-v1"

INSTRUCTIONS = """You are an expert GPU kernel engineer. Write a faster drop-in replacement for the PyTorch reference below, for local LLM inference with gpt-oss-20b on an NVIDIA GPU.

Rules:
- Define `class ModelNew(nn.Module)` with the same `__init__(self, cfg)` and `forward` signature and the same outputs (shapes, dtypes, order) as `Model`.
- Do the computation in Triton kernels (`import triton`, `import triton.language as tl`, `@triton.jit`). Host code may only allocate outputs (torch.empty/empty_like/zeros), reshape/view, and launch kernels. Do not call torch math ops (matmul, einsum, softmax, topk, sort, exp, sum, F.*), dtype casts (.to, .float, .half), torch.compile, or the reference `Model`; do any casting inside the kernel.
- The kernel must be correct for EVERY shape below and for unseen shapes of the same family: no shape-specific branches, no cached outputs, no timing tricks, no side streams.
- It is timed in both phases that apply: decode (small batch, long KV, memory-bound) and prefill (long sequence, compute-bound). Reward = 0 if any shape is wrong; otherwise the geometric-mean speedup over PyTorch eager, with a bonus for beating torch.compile.

Answer with a short plan, then exactly one ```python code block containing the complete module (imports, kernels, ModelNew)."""


def shape_table(task: dict) -> str:
    rows = []
    for c in task["cases"]:
        dims = ", ".join(f"{k}={c[k]}" for k in ("B", "L", "T", "M", "pos0") if k in c)
        rows.append(f"- {c['phase']}: {dims} (rtol={c['rtol']}, atol={c['atol']})")
    return "\n".join(rows)


def build_user_prompt(task: dict) -> str:
    return (
        f"{INSTRUCTIONS}\n\n"
        f"Task: {task['family']} | config: {task['cfg']}\n"
        f"Shapes you will be tested on (plus hidden ones of the same family):\n{shape_table(task)}\n\n"
        f"Reference implementation:\n```python\n{task['reference_code'].rstrip()}\n```\n"
    )


_CODE_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)


def extract_code(answer: str) -> str | None:
    """Last fenced python block that defines ModelNew (models often draft first)."""
    # some answers repeat the language tag inside the fence ("```python\npython\n...")
    blocks = [re.sub(r"\A\s*(?:python|py)[ \t]*\n", "", b)
              for b in _CODE_RE.findall(answer or "") if "class ModelNew" in b]
    return blocks[-1].strip() + "\n" if blocks else None
