"""Teacher bake-off: same 20 family-spread tasks, one compile-error retry, GPU check on Modal.

    .venv/bin/python scripts/bakeoff.py            # asks for the OpenRouter key once (hidden)
    .venv/bin/python scripts/bakeoff.py --models qwen/qwen3-coder deepseek/deepseek-v3.2

Per model: teacher answers -> H100 check -> one retry with the checker's message -> H100 check.
Results go to data/bakeoff/<model-slug>/ and a table prints at the end. The key stays in this
process; it is removed from the environment of the Modal subprocesses and never written to disk.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kshift import teacher  # noqa: E402

DEFAULT_MODELS = ["thinkingmachines/inkling", "moonshotai/kimi-k2.7-code",
                  "qwen/qwen3-coder", "deepseek/deepseek-v3.2"]
ATTN = ("attn_decode", "attn_prefill")
# Reasoning models spent all 12k tokens thinking and never answered (first bake-off run).
# Cap thinking at 10k and leave ~10k for the answer. Results go to a separate folder.
THINKING = {"thinkingmachines/inkling", "moonshotai/kimi-k2.7-code"}
THINK_ARGS = ["--max-tokens", "20000", "--reasoning-max-tokens", "10000"]


def _static_passes(teacher_file: Path) -> int:
    from kshift.sft import load_task_index, stage_static

    rows = [json.loads(x) for x in teacher_file.open() if x.strip()] if teacher_file.exists() else []
    ok, _ = stage_static(rows, load_task_index([str(ROOT / "data/tasks/train.jsonl")]))
    return len(ok)


def _modal_check(teacher_file: Path, out: Path, log: Path) -> dict:
    if out.exists() and out.stat().st_mtime > teacher_file.stat().st_mtime:
        return json.loads(out.read_text())  # resumable: a check of unchanged answers is reused
    if _static_passes(teacher_file) == 0:  # nothing to put on the GPU; don't pay for a pilot run
        return {}
    env = {k: v for k, v in os.environ.items() if k != "OPENROUTER_API_KEY"}
    env.setdefault("KS_GPU", "H100")
    with open(log, "w") as f:
        subprocess.run([str(ROOT / ".venv/bin/modal"), "run", "scripts/modal_app.py::pilot",
                        "--teacher", str(teacher_file), "--out", str(out)],
                       cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, check=False)
    return json.loads(out.read_text()) if out.exists() else {}


def _has_api_errors(path: Path) -> bool:
    return any(json.loads(x).get("error") for x in path.open() if x.strip())


def _ok_tasks(report: dict) -> set[str]:
    return {r["task_id"] for r in (report.get("teacher") or {}).get("rows", []) if r.get("ok")}


def _cost(path: Path) -> float:
    if not path.exists():
        return 0.0
    return sum(((json.loads(x).get("usage") or {}).get("cost") or 0) for x in path.open() if x.strip())


def run_model(model: str, n: int, log) -> dict:
    think = model in THINKING
    d = ROOT / "data" / "bakeoff" / (model.replace("/", "__") + ("-think10k" if think else ""))
    d.mkdir(parents=True, exist_ok=True)
    tasks_arg = ["--tasks", str(ROOT / "data/tasks/train.jsonl"), "--model", model,
                 *(THINK_ARGS if think else [])]
    raw, fix = d / "raw.jsonl", d / "fix.jsonl"
    log(f"{model}: asking for {n} kernels")
    teacher.main([*tasks_arg, "--one-per-variant", "--limit", str(n), "--samples", "1", "--out", str(raw)])
    log(f"{model}: GPU check 1")
    rep1 = _modal_check(raw, d / "report_raw.json", d / "modal_raw.log")
    log(f"{model}: retry with error messages")
    if not fix.exists() or _has_api_errors(fix) or fix.stat().st_mtime < raw.stat().st_mtime:
        rep_arg = ["--report", str(d / "report_raw.json")] if (d / "report_raw.json").exists() else []
        teacher.main([*tasks_arg, "--repair-from", str(raw), *rep_arg, "--out", str(fix)])
    log(f"{model}: GPU check 2")
    rep2 = _modal_check(fix, d / "report_fix.json", d / "modal_fix.log")

    rows = [json.loads(x) for x in raw.open() if x.strip()]
    fam = {r["task_id"]: r["family"] for r in rows}
    first, final = _ok_tasks(rep1), _ok_tasks(rep1) | _ok_tasks(rep2)
    res = {"model": model, "n": len(rows),
           "first_try": len(first), "after_retry": len(final),
           "attn_after_retry": sum(fam.get(t) in ATTN for t in final),
           "attn_n": sum(f in ATTN for f in fam.values()),
           "passed_families": sorted({fam[t] for t in final}),
           "api_errors": sum(bool(r.get("error")) for r in rows),
           "cost_usd": round(_cost(raw) + _cost(fix), 3)}
    (d / "summary.json").write_text(json.dumps(res, indent=2))
    log(f"{model}: done {res['after_retry']}/{res['n']}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--n-tasks", type=int, default=20)
    a = ap.parse_args()
    teacher._key()  # ask once, before the threads start

    def log(msg):
        print(f"[bakeoff] {msg}", file=sys.stderr, flush=True)

    with cf.ThreadPoolExecutor(len(a.models)) as ex:
        futs = {ex.submit(run_model, m, a.n_tasks, log): m for m in a.models}
        results = []
        for f in cf.as_completed(futs):
            try:
                results.append(f.result())
            except Exception as e:  # noqa: BLE001  one model failing must not stop the rest
                log(f"{futs[f]}: FAILED {type(e).__name__}: {e}")
    results.sort(key=lambda r: (-r["attn_after_retry"], -r["after_retry"]))
    print("\nmodel                          first  retry  attention  cost$   families passed")
    for r in results:
        print(f"{r['model'][:30]:30} {r['first_try']:>2}/{r['n']:<3} {r['after_retry']:>2}/{r['n']:<3} "
              f"{r['attn_after_retry']:>3}/{r['attn_n']:<5}  {r['cost_usd']:<6} {', '.join(r['passed_families'])}")
    out = ROOT / "data" / "bakeoff" / "results.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nrule: switch only if attention >= 3/8 and >= 25% overall. Full results -> {out}")


if __name__ == "__main__":
    main()
