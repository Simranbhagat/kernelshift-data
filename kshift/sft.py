"""SFT data pipeline: raw teacher samples -> filtered, verified, deduped Halo SFT rows.

Stages (each reads/writes JSONL so any stage can be rerun alone):
  static   CPU   extract code, static anti-hack filter            raw/*.jsonl -> static.jsonl
  verify   GPU   correctness on ALL shapes + probes + timing       static.jsonl -> verified.jsonl
               (runs inside modal_app.py; `python -m kshift.sft verify` works on any CUDA box)
  select   CPU   accept rule, dedup, per-task / per-family caps    verified.jsonl -> selected.jsonl
  format   CPU   harmony chat rows for Halo SFT                    selected.jsonl -> halo_sft.jsonl

Accept rule (select): correct on every case of every tier and every hidden probe, no hack
flags, and geometric-mean speedup > 1x eager on at least one phase.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import sys
from pathlib import Path

from kshift.antihack import check_static
from kshift.dedup import dedup
from kshift.prompts import PROMPT_VERSION, build_user_prompt, extract_code
from kshift.reward import RewardConfig, beats_eager_on_some_phase, compute_reward


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def load_task_index(paths) -> dict[str, dict]:
    idx = {}
    for p in paths:
        for t in read_jsonl(p):
            idx[t["task_id"]] = t
    return idx


# ----------------------------------------------------------------------------- static
def stage_static(raw_rows: list[dict], tasks: dict[str, dict]) -> tuple[list[dict], collections.Counter]:
    out, why = [], collections.Counter()
    for r in raw_rows:
        if r.get("error"):
            why["api_error"] += 1
            continue
        t = tasks.get(r["task_id"])
        if t is None or t["split"] != "train":
            why["not_train_task"] += 1
            continue
        code = r.get("code") or extract_code(r.get("text", ""))
        if not code:
            why["no_code_block"] += 1
            continue
        findings = check_static(code, t)
        if findings:
            for code_, _ in findings:
                why[f"static:{code_}"] += 1
            continue
        why["passed_static"] += 1
        out.append({**{k: v for k, v in r.items() if k not in ("text",)}, "code": code,
                    "plan": (r.get("text") or "").split("```")[0].strip()[:2000]})
    return out, why


# ----------------------------------------------------------------------------- verify (GPU)
def verify_rows(rows: list[dict], tasks: dict[str, dict], timing_cache_path: str,
                expand_siblings: int = 0, timeout_s: float = 1800.0) -> list[dict]:
    # timeout_s covers the whole check of one kernel, incl. the eager reference on 128k-token
    # 'full' cases (minutes for attention prefill), not just the kernel itself.
    """GPU. For each candidate, verify on its task (all tiers) and optionally on up to
    `expand_siblings` other train suites of the same variant (kernels are meant to be
    shape-generic, so this both strengthens the correctness filter and yields more rows)."""
    from kshift.isolate import IsolatedVerifier
    from kshift.timing import TimingCache, stack_fingerprint
    from kshift.verify import to_reward_cases

    stack = TimingCache.stack_id(stack_fingerprint())  # provenance: which GPU/software stack
    by_variant = collections.defaultdict(list)
    for t in tasks.values():
        if t["split"] == "train":
            by_variant[(t["family"], json.dumps(t["variant"], sort_keys=True))].append(t)
    out = []
    # Each kernel runs in an isolated worker (time limit; a crash or a broken CUDA context
    # only fails that kernel). Rows are grouped by task so the worker computes each task's
    # reference outputs once.
    with IsolatedVerifier(timing_cache_path, device="cuda", timeout_s=timeout_s) as iv:
        for r in sorted(rows, key=lambda r: r["task_id"]):
            t = tasks[r["task_id"]]
            targets = [t] + [s for s in by_variant[(t["family"], json.dumps(t["variant"], sort_keys=True))]
                             if s["task_id"] != t["task_id"]][:expand_siblings]
            for tt in targets:
                vr = iv.verify(tt, r["code"], tiers=("rl", "full"), time_kernel=True)
                res = compute_reward(to_reward_cases(vr)) if vr.ok else None
                out.append({**r, "task_id": tt["task_id"], "verified_on": tt["task_id"],
                            "sibling_of": r["task_id"] if tt is not t else None,
                            "ok": vr.ok, "error": vr.error, "hack_flags": vr.hack_flags,
                            "reward": res.reward if res else 0.0,
                            "phase_speedup": res.phase_speedup if res else {},
                            "vs_compile": res.vs_compile if res else None,
                            "cases": [c.__dict__ for c in vr.cases], "stack": stack})
                if not vr.ok:
                    break  # failed on its own task or a sibling: drop the whole kernel
    return out


# ----------------------------------------------------------------------------- select
def stage_select(rows: list[dict], max_per_task: int = 4, max_family_share: float = 0.3,
                 dedup_threshold: float = 0.85) -> tuple[list[dict], collections.Counter]:
    why = collections.Counter()
    # a kernel that failed on any sibling is dropped everywhere
    failed_kernels = {(r.get("sibling_of") or r["task_id"], r["teacher"], r["sample_idx"])
                      for r in rows if not r["ok"]}
    acc = []
    for r in rows:
        key = (r.get("sibling_of") or r["task_id"], r["teacher"], r["sample_idx"])
        if key in failed_kernels or not r["ok"]:
            why["incorrect_or_flagged"] += 1
            continue
        res = compute_reward([dict(c, correct=c["correct"]) for c in r["cases"]], RewardConfig())
        if not beats_eager_on_some_phase(res):
            why["no_phase_beats_eager"] += 1
            continue
        acc.append({**r, "score": res.reward})
    before = len(acc)
    acc = dedup(acc, code_key="code", group_key="task_id", threshold=dedup_threshold, score_key="score")
    why["near_duplicate"] += before - len(acc)
    per_task = collections.defaultdict(list)
    for r in sorted(acc, key=lambda r: -r["score"]):
        if len(per_task[r["task_id"]]) < max_per_task:
            per_task[r["task_id"]].append(r)
        else:
            why["over_task_cap"] += 1
    sel = [r for v in per_task.values() for r in v]
    # family balance: no family above max_family_share of the set
    fam = collections.Counter(r["family"] for r in sel)
    cap = max(1, int(max_family_share * len(sel))) if len(fam) > 1 else len(sel)
    out, used = [], collections.Counter()
    for r in sorted(sel, key=lambda r: -r["score"]):
        if used[r["family"]] < cap:
            out.append(r)
            used[r["family"]] += 1
        else:
            why["over_family_cap"] += 1
    why["selected"] = len(out)
    return out, why


# ----------------------------------------------------------------------------- format
def render_harmony_preview(messages: list[dict], reasoning_effort: str = "medium") -> str:
    """Approximate render of gpt-oss-harmony.jinja for ONE user turn + ONE assistant turn
    (for length checks / eyeballing only; Halo renders the real template at train time)."""
    sys_msg = ("<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n"
               "Knowledge cutoff: 2024-06\n\nReasoning: " + reasoning_effort +
               "\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>")
    out = [sys_msg]
    for m in messages:
        if m["role"] == "user":
            out.append(f"<|start|>user<|message|>{m['content']}<|end|>")
        elif m["role"] == "assistant":
            if m.get("thinking"):
                out.append(f"<|start|>assistant<|channel|>analysis<|message|>{m['thinking']}<|end|>")
            out.append(f"<|start|>assistant<|channel|>final<|message|>{m['content']}<|return|>")
    return "".join(out)


def approx_tokens(text: str) -> int:
    # o200k_harmony averages ~3.2-4 chars/token on code; be conservative.
    return int(len(text) / 3.2) + 1


def format_row(r: dict, task: dict, max_thinking_chars: int = 6000) -> dict:
    plan = (r.get("plan") or "").strip()
    thinking = (r.get("reasoning") or plan or "").strip()[:max_thinking_chars]
    short_plan = plan[:800].strip()
    answer = (short_plan + "\n\n" if short_plan else "") + f"```python\n{r['code'].rstrip()}\n```"
    messages = [
        {"role": "user", "content": build_user_prompt(task)},
        {"role": "assistant", "content": answer, **({"thinking": thinking} if thinking else {})},
    ]
    return {
        "messages": messages,
        "reasoning_effort": "medium",
        # provenance (Halo ignores extra columns when a single source is used)
        "task_id": r["task_id"], "family": task["family"], "teacher": r.get("teacher"),
        "prompt_version": PROMPT_VERSION, "reward": r.get("score"),
        "phase_speedup": r.get("phase_speedup"),
    }


def stage_format(rows: list[dict], tasks: dict[str, dict], max_tokens: int = 8192):
    out, why = [], collections.Counter()
    for r in rows:
        row = format_row(r, tasks[r["task_id"]])
        n = approx_tokens(render_harmony_preview(row["messages"]))
        if n > max_tokens:
            # drop the thinking first; drop the row only if still too long
            row["messages"][1].pop("thinking", None)
            n = approx_tokens(render_harmony_preview(row["messages"]))
            why["thinking_dropped_for_length"] += 1
        if n > max_tokens:
            why["too_long"] += 1
            continue
        row["approx_tokens"] = n
        out.append(row)
    why["formatted"] = len(out)
    return out, why


# ----------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--tasks", nargs="+", default=["data/tasks/train.jsonl"])
    s = sub.add_parser("static", parents=[common])
    s.add_argument("--raw", nargs="+", required=True, help="glob(s) of teacher raw JSONL")
    s.add_argument("--out", default="data/sft/static.jsonl")
    v = sub.add_parser("verify", parents=[common])
    v.add_argument("--inp", default="data/sft/static.jsonl")
    v.add_argument("--out", default="data/sft/verified.jsonl")
    v.add_argument("--timing-cache", required=True)
    v.add_argument("--expand-siblings", type=int, default=1)
    se = sub.add_parser("select", parents=[common])
    se.add_argument("--inp", default="data/sft/verified.jsonl")
    se.add_argument("--out", default="data/sft/selected.jsonl")
    se.add_argument("--max-per-task", type=int, default=4)
    f = sub.add_parser("format", parents=[common])
    f.add_argument("--inp", default="data/sft/selected.jsonl")
    f.add_argument("--out", default="data/sft/halo_sft.jsonl")
    f.add_argument("--max-tokens", type=int, default=8192)
    a = ap.parse_args(argv)
    tasks = load_task_index(a.tasks)

    if a.cmd == "static":
        raw = [r for g in a.raw for p in sorted(glob.glob(g)) for r in read_jsonl(p)]
        rows, why = stage_static(raw, tasks)
    elif a.cmd == "verify":
        rows = verify_rows(read_jsonl(a.inp), tasks, a.timing_cache, a.expand_siblings)
        why = collections.Counter(ok=sum(r["ok"] for r in rows), total=len(rows))
    elif a.cmd == "select":
        rows, why = stage_select(read_jsonl(a.inp), max_per_task=a.max_per_task)
    else:
        rows, why = stage_format(read_jsonl(a.inp), tasks, a.max_tokens)
    write_jsonl(a.out, rows)
    print(json.dumps(dict(why), indent=2, sort_keys=True), file=sys.stderr)
    print(f"wrote {len(rows)} rows -> {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
