"""Collect teacher kernels from a frontier model via OpenRouter.

    export OPENROUTER_API_KEY=...        # optional: if unset, you are prompted (hidden); never written
    python -m kshift.teacher --tasks data/tasks/train.jsonl --model <openrouter-model-id> \
        --samples 4 --out data/sft/raw/<model-slug>.jsonl [--dry-run] [--limit 5]

Output rows (one per sample): task_id, model, prompt_version, prompt_sha256, temperature,
sample_idx, response text, extracted code, usage, latency. No headers, no key, no request
ids that could identify the account are stored.

LICENSE NOTE: the teacher's terms of use decide whether its outputs may train another
model and be published. See DATA.md "Teacher choice"; prefer open-weight teachers
(gpt-oss-120b: Apache-2.0; DeepSeek / Qwen: check the current model license).
Only the train split is ever sent to a teacher (held-out splits stay unseen).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from kshift.prompts import PROMPT_VERSION, build_user_prompt, extract_code

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def _key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not k and sys.stdin.isatty():  # ask once, hidden; kept in memory only, never written
        import getpass

        k = getpass.getpass("OpenRouter API key (hidden): ")
    # terminals can wrap a paste in bracketed-paste markers (ESC[200~ ... ESC[201~)
    k = k.replace("\x1b[200~", "").replace("\x1b[201~", "").strip().strip("'\"")
    k = "".join(k.split())  # keys never contain whitespace; copies from some pages add a space
    if not k:
        raise SystemExit("OPENROUTER_API_KEY is not set (export it, or run in a terminal to be "
                         "prompted; never put it in a file)")
    if not k.startswith("sk-or-"):  # never print the value itself
        raise SystemExit(f"That doesn't look like an OpenRouter API key (expected it to start with "
                         f"'sk-or-'; got {len(k)} characters). Create one at openrouter.ai/keys; "
                         f"the promo code is not an API key.")
    os.environ["OPENROUTER_API_KEY"] = k  # this process only; worker threads reuse it
    return k


def call_openrouter(model: str, prompt: str, temperature: float, max_tokens: int,
                    timeout: float = 600, retries: int = 4, history: list | None = None,
                    reasoning_max_tokens: int = 0) -> dict:
    """history: earlier turns (for a repair turn); `prompt` is the newest user message."""
    req_body = {
        "model": model,
        "messages": [*(history or []), {"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if reasoning_max_tokens:  # cap thinking so a reasoning model still has room to answer
        req_body["reasoning"] = {"max_tokens": reasoning_max_tokens}
    body = json.dumps(req_body).encode()
    for attempt in range(retries + 1):
        req = urllib.request.Request(OPENROUTER_URL, data=body, method="POST", headers={
            "Authorization": f"Bearer {_key()}",
            "Content-Type": "application/json",
            "X-Title": "kernelshift-data",
        })
        try:
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read())
            msg = data["choices"][0]["message"]
            return {"text": msg.get("content") or "", "reasoning": msg.get("reasoning") or "",
                    "usage": data.get("usage", {}), "latency_s": round(time.time() - t0, 2),
                    "finish_reason": data["choices"][0].get("finish_reason")}
        except urllib.error.HTTPError as e:
            # never echo request headers; the body of an error response is safe to show
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(2 ** attempt + random.random())
                continue
            return {"error": f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"}
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < retries:
                time.sleep(2 ** attempt + random.random())
                continue
            return {"error": f"{type(e).__name__}: {e}"}
    return {"error": "exhausted retries"}


def load_tasks(path, split_required="train") -> list[dict]:
    tasks = [json.loads(line) for line in open(path) if line.strip()]
    bad = [t["task_id"] for t in tasks if t["split"] != split_required]
    if bad:
        raise SystemExit(f"refusing: {len(bad)} non-{split_required} tasks (held-out must stay unseen)")
    return tasks


REPAIR_PROMPT = """Your kernel did not pass. The checker reported:

{feedback}

Fix the problem and answer again with a short note on the fix, then exactly one ```python code block containing the complete module (imports, kernels, ModelNew). The same rules and Triton cheat-sheet apply."""


def repair_feedback(row: dict, task: dict, report_rows: dict) -> str | None:
    """Why this answer failed, in words the model can act on; None if it passed."""
    from kshift.antihack import check_static

    if not row.get("code"):
        return "Your answer had no ```python code block defining class ModelNew."
    flags = check_static(row["code"], task)
    if flags:
        return "Static check (host code rules) rejected it:\n" + "\n".join(f"- {a}: {b}" for a, b in flags)
    rep = report_rows.get((row["task_id"], row.get("sample_idx")))
    if rep is None or rep.get("ok"):
        return None
    if rep.get("hack_flags"):
        return "Runtime check rejected it (calls PyTorch ops or mutates inputs): " + ", ".join(rep["hack_flags"])
    return "GPU check failed: " + rep.get("error", "unknown error")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--model", required=True, help="OpenRouter model id")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only the first N tasks")
    ap.add_argument("--one-per-variant", action="store_true",
                    help="prompt only the first suite of each variant (saves cost; kernels are "
                         "shape-generic so they are verified on sibling suites later)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true", help="print one prompt and exit")
    ap.add_argument("--reasoning-max-tokens", type=int, default=0,
                    help="cap a reasoning model's thinking (OpenRouter `reasoning.max_tokens`)")
    ap.add_argument("--repair-from", default="", help="raw teacher rows to repair (one retry each)")
    ap.add_argument("--report", default="", help="pilot report.json with the GPU errors for --repair-from")
    a = ap.parse_args(argv)

    tasks = load_tasks(a.tasks)
    if a.one_per_variant:
        seen, keep = set(), []
        for t in tasks:
            k = (t["family"], json.dumps(t["variant"], sort_keys=True))
            if k not in seen:
                seen.add(k)
                keep.append(t)
        tasks = keep
    if a.limit:  # spread across families (the file is sorted by family, so [:N] is one family)
        from kshift.pilot import pick_tasks
        tasks = pick_tasks(tasks, a.limit)
    if a.dry_run:
        p = build_user_prompt(tasks[0])
        print(p)
        print(f"\n[{len(tasks)} tasks x {a.samples} samples; prompt ~{len(p)//4} tokens]", file=sys.stderr)
        return
    _key()  # fail fast
    if a.repair_from:
        return _repair(a)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():  # resumable; rows that errored (auth, network) are dropped and retried
        rows = [json.loads(x) for x in out.read_text().splitlines() if x.strip()]
        kept = [r for r in rows if not r.get("error")]
        if len(kept) < len(rows):
            out.write_text("".join(json.dumps(r) + "\n" for r in kept))
            print(f"retrying {len(rows) - len(kept)} rows that errored last time", file=sys.stderr)
        done = {(r["task_id"], r["sample_idx"]) for r in kept}
    jobs = [(t, i) for t in tasks for i in range(a.samples) if (t["task_id"], i) not in done]
    print(f"{len(jobs)} requests ({len(done)} already done)", file=sys.stderr)

    def work(job):
        t, i = job
        prompt = build_user_prompt(t)
        r = call_openrouter(a.model, prompt, a.temperature, a.max_tokens,
                            reasoning_max_tokens=a.reasoning_max_tokens)
        return {
            "task_id": t["task_id"], "family": t["family"], "sample_idx": i,
            "teacher": a.model, "prompt_version": PROMPT_VERSION,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "temperature": a.temperature, **r,
            "code": extract_code(r.get("text", "")),
        }

    with open(out, "a") as f, cf.ThreadPoolExecutor(a.workers) as ex:
        for n, row in enumerate(ex.map(work, jobs), 1):
            f.write(json.dumps(row) + "\n")
            f.flush()
            if n % 20 == 0:
                print(f"  {n}/{len(jobs)}", file=sys.stderr)


def _repair(a):
    """One retry per failed answer, with the checker's message as the next user turn."""
    tasks = {t["task_id"]: t for t in load_tasks(a.tasks)}
    rep = json.load(open(a.report)) if a.report else {}
    report_rows = {(r["task_id"], r.get("sample_idx")): r for r in (rep.get("teacher") or {}).get("rows", [])}
    raw = [json.loads(x) for x in open(a.repair_from) if x.strip()]
    jobs = []
    for r in raw:
        if r.get("error") or r["task_id"] not in tasks:
            continue
        fb = repair_feedback(r, tasks[r["task_id"]], report_rows)
        if fb:
            jobs.append((r, fb))
    print(f"{len(jobs)} of {len(raw)} answers failed; asking for one fix each", file=sys.stderr)

    def work(job):
        r, fb = job
        prompt = build_user_prompt(tasks[r["task_id"]])
        hist = [{"role": "user", "content": prompt}, {"role": "assistant", "content": r.get("text", "")}]
        res = call_openrouter(a.model, REPAIR_PROMPT.format(feedback=fb), a.temperature,
                              a.max_tokens, history=hist, reasoning_max_tokens=a.reasoning_max_tokens)
        return {"task_id": r["task_id"], "family": r["family"], "sample_idx": r["sample_idx"],
                "attempt": 1, "repair_feedback": fb, "teacher": a.model,
                "prompt_version": PROMPT_VERSION, "temperature": a.temperature, **res,
                "code": extract_code(res.get("text", ""))}

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f, cf.ThreadPoolExecutor(a.workers) as ex:
        for n, row in enumerate(ex.map(work, jobs), 1):
            f.write(json.dumps(row) + "\n")
            f.flush()
            if n % 5 == 0:
                print(f"  {n}/{len(jobs)}", file=sys.stderr)


if __name__ == "__main__":
    main()
