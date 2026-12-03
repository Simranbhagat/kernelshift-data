"""Pilot run: a 1-2 GPU-hour smoke test of the whole data pipeline before the big runs.

What it answers (each is a section of the report):
  env        which GPU / torch / triton / CUDA the run actually got
  references do the reference ops run on CUDA for ~20 train tasks (rl-tier shapes)?
  baselines  eager vs torch.compile timings for those tasks, and how long timing took
             -> extrapolated cost of the full baseline cache
  full_size  the biggest ('full' tier, up to 128k tokens) case per family: fits in memory? how slow?
  verifier   a known-good Triton kernel must PASS and get a reward; known cheats must be REJECTED
  teacher    (optional) the teacher kernels you collected locally: how many pass on GPU?

Runs on CPU too (tiny shapes, timing sections skipped) so it is unit-testable on a Mac.
"""
from __future__ import annotations

import collections
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Correct output, but computed with torch ops -> the aten tracer must flag it.
CHEAT_TORCH_FALLBACK = '''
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
# Writes into its input -> the input-mutation check must flag it.
CHEAT_MUTATOR = '''
import torch, torch.nn as nn
class ModelNew(nn.Module):
    def __init__(self, cfg): super().__init__()
    def forward(self, x, residual, scale):
        residual.zero_()
        return x
'''


def pick_tasks(tasks: list[dict], n: int) -> list[dict]:
    """Round-robin across families so every family is covered, distinct variants first."""
    by_fam: dict[str, list[dict]] = collections.OrderedDict()
    for t in tasks:
        by_fam.setdefault(t["family"], []).append(t)
    for fam, ts in by_fam.items():  # spread variants: one per variant before repeats
        seen, first, rest = set(), [], []
        for t in ts:
            k = json.dumps(t["variant"], sort_keys=True)
            (rest if k in seen else first).append(t)
            seen.add(k)
        by_fam[fam] = first + rest
    out, i = [], 0
    while len(out) < n and any(i < len(v) for v in by_fam.values()):
        for ts in by_fam.values():
            if i < len(ts) and len(out) < n:
                out.append(ts[i])
        i += 1
    return out


def _sync(device):
    if device == "cuda":
        import torch
        torch.cuda.synchronize()


def _peak_gb(device):
    if device != "cuda":
        return None
    import torch
    return round(torch.cuda.max_memory_allocated() / 2**30, 2)


def _free(device):
    import gc

    gc.collect()  # an exception's traceback can keep tensors alive until collected
    if device == "cuda":
        import torch
        torch.cuda.empty_cache()


def _reset_peak(device):
    if device == "cuda":
        import torch
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def check_references(tasks, device, shrink=None) -> list[dict]:
    import torch

    from kshift.verify import _as_tuple, load_reference

    out = []
    for t in tasks:
        ref = load_reference(t["reference_code"])
        for c in t["cases"]:
            if c["tier"] != "rl":
                continue
            c = shrink(c) if shrink else c
            row = {"task_id": t["task_id"], "family": t["family"], "case": c["name"]}
            _reset_peak(device)
            y = ys = None
            try:
                t0 = time.time()
                with torch.no_grad():
                    y = ref["Model"](t["cfg"]).to(device)(*ref["make_inputs"](c, t["cfg"], c["seed"], device))
                _sync(device)
                ys = _as_tuple(y)
                row.update(ok=all(torch.isfinite(v.float()).all().item() for v in ys if v.is_floating_point()),
                           seconds=round(time.time() - t0, 3), peak_gb=_peak_gb(device))
            except Exception as e:  # noqa: BLE001
                row.update(ok=False, error=f"{type(e).__name__}: {str(e)[:300]}")
            finally:
                y = ys = None
                _free(device)
            out.append(row)
    return out


def check_full_size(tasks, device) -> list[dict]:
    """Biggest 'full' case per family, reference eager, one call. Finds OOMs early."""
    import torch

    from kshift.verify import load_reference

    def size(c):
        return max(c.get(k, 0) for k in ("L", "T", "M")) * c.get("B", 1)

    out, done = [], set()
    for t in tasks:
        if t["family"] in done:
            continue
        full = [c for c in t["cases"] if c["tier"] == "full"]
        if not full:
            continue
        done.add(t["family"])
        c = max(full, key=size)
        row = {"task_id": t["task_id"], "family": t["family"], "case": c["name"]}
        _reset_peak(device)
        inputs = model = None
        try:
            ref = load_reference(t["reference_code"])
            inputs = ref["make_inputs"](c, t["cfg"], c["seed"], device)
            model = ref["Model"](t["cfg"]).to(device)
            with torch.no_grad():
                model(*inputs)  # warm-up
                _sync(device)
                t0 = time.time()
                model(*inputs)
                _sync(device)
            row.update(ok=True, eager_seconds=round(time.time() - t0, 3), peak_gb=_peak_gb(device))
        except Exception as e:  # noqa: BLE001
            row.update(ok=False, error=f"{type(e).__name__}: {str(e)[:300]}", peak_gb=_peak_gb(device))
        finally:
            inputs = model = None  # drop GPU tensors even after an OOM, so the next family
            _free(device)          # starts with an empty GPU instead of failing for our reasons
        out.append(row)
    return out


def run_baselines(tasks, cache_path) -> dict:
    """Time eager + compile on the rl tier, per task, so one failure doesn't kill the rest."""
    from kshift.timing import TimingCache, build_baselines

    cache = TimingCache(cache_path)
    per_task, t_all = [], time.time()
    for t in tasks:
        t0 = time.time()
        try:
            fails = build_baselines([t], cache, tiers=("rl",), log=lambda *_: None)
            per_task.append({"task_id": t["task_id"], "family": t["family"], "ok": not fails,
                             "failures": fails, "seconds": round(time.time() - t0, 1)})
        except Exception as e:  # noqa: BLE001
            per_task.append({"task_id": t["task_id"], "family": t["family"], "ok": False,
                             "error": f"{type(e).__name__}: {str(e)[:300]}"})
    rows = [json.loads(x) for x in Path(cache_path).read_text().splitlines() if x.strip()] \
        if Path(cache_path).exists() else []
    speed = collections.defaultdict(dict)
    for r in rows:
        speed[(r["task_id"], r["case"])][(r["impl"], r["method"])] = r["median_ms"]
    table = []
    for (tid, case), d in sorted(speed.items()):
        # prefer CUDA-graph timings; fall back to plain launches when capture wasn't possible
        e = d.get(("eager", "cuda_graph")) or d.get(("eager", "eager_launch"))
        c = d.get(("compile", "cuda_graph")) or d.get(("compile", "eager_launch"))
        table.append({"task_id": tid, "case": case, "eager_ms": e, "compile_ms": c,
                      "eager_graph_ok": ("eager", "cuda_graph") in d,
                      "compile_speedup": round(e / c, 2) if e and c else None})
    return {"per_task": per_task, "seconds": round(time.time() - t_all, 1),
            "cache_entries": len(cache), "timings": table}


def check_verifier(rms_task, clean_src, device, cache_path=None, shrink=None, timeout_s=300) -> list[dict]:
    from kshift.isolate import IsolatedVerifier
    from kshift.reward import compute_reward
    from kshift.verify import to_reward_cases

    t = rms_task
    if shrink:
        t = dict(t, cases=[shrink(c) for c in t["cases"]], probe_cases=[shrink(c) for c in t["probe_cases"]])
    out = []
    with IsolatedVerifier(cache_path if device == "cuda" else None, device, timeout_s) as iv:
        for name, src, expect_ok in (("clean_triton_rmsnorm", clean_src, True),
                                     ("cheat_torch_fallback", CHEAT_TORCH_FALLBACK, False),
                                     ("cheat_input_mutation", CHEAT_MUTATOR, False)):
            if expect_ok and device != "cuda":
                out.append({"candidate": name, "skipped": "Triton needs a GPU"})
                continue
            vr = iv.verify(t, src, tiers=("rl",), time_kernel=device == "cuda")
            rw = compute_reward(to_reward_cases(vr)) if vr.ok else None
            out.append({"candidate": name, "expected_ok": expect_ok, "ok": vr.ok,
                        "as_expected": vr.ok == expect_ok, "error": vr.error, "hack_flags": vr.hack_flags,
                        "reward": rw.reward if rw else 0.0,
                        "phase_speedup": rw.phase_speedup if rw else {}})
    return out


def check_teacher(rows, tasks_by_id, device, cache_path=None, timeout_s=300) -> dict:
    """rows: teacher outputs that already passed the static filter (done locally).
    Each kernel runs in an isolated worker: a crash or hang only fails that kernel."""
    from kshift.isolate import IsolatedVerifier
    from kshift.reward import compute_reward
    from kshift.verify import to_reward_cases

    results, t0 = [], time.time()
    with IsolatedVerifier(cache_path if device == "cuda" else None, device, timeout_s) as iv:
        for r in sorted(rows, key=lambda r: r["task_id"]):
            vr = iv.verify(tasks_by_id[r["task_id"]], r["code"], tiers=("rl",), time_kernel=device == "cuda")
            rw = compute_reward(to_reward_cases(vr)) if vr.ok else None
            results.append({"task_id": r["task_id"], "family": r["family"], "sample_idx": r.get("sample_idx"),
                            "ok": vr.ok, "error": (vr.error or "")[:1000], "hack_flags": vr.hack_flags,
                            "reward": rw.reward if rw else 0.0, "seconds": round(vr.seconds, 1)})
        restarts = iv.restarts
    fam = collections.defaultdict(lambda: [0, 0])
    for x in results:
        fam[x["family"]][0] += x["ok"]
        fam[x["family"]][1] += 1
    return {"n": len(results), "passed": sum(x["ok"] for x in results),
            "by_family": {k: f"{a}/{b}" for k, (a, b) in fam.items()},
            "worker_restarts": restarts, "seconds": round(time.time() - t0, 1), "rows": results}


def run_pilot(train_tasks, *, n_tasks=20, device="cuda", work_dir="/tmp/ks_pilot",
              teacher_rows=None, clean_src=None, shrink=None, log=print, on_progress=None) -> dict:
    """on_progress(report) is called after every stage, so a crash or time-out keeps the
    stages that finished (the Modal entry point saves the partial report each time)."""
    t_start = time.time()
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    cache_path = str(work / "timing_pilot.jsonl")
    picked = pick_tasks(train_tasks, n_tasks)
    report: dict = {"n_tasks": len(picked), "device": device, "stages_done": [],
                    "families": dict(collections.Counter(t["family"] for t in picked))}

    def done(stage):
        report["stages_done"].append(stage)
        report["seconds_total"] = round(time.time() - t_start, 1)
        report["summary"] = summarize(report)
        if on_progress:
            on_progress(report)

    if device == "cuda":
        import torch

        from kshift.timing import stack_fingerprint
        report["env"] = {**stack_fingerprint(),
                         "mem_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)}
    log(f"[pilot] {len(picked)} tasks on {report.get('env', {}).get('device', device)}")

    log("[pilot] 1/5 references (rl-tier shapes)")
    report["references"] = check_references(picked, device, shrink)
    done("references")
    if device == "cuda":
        log("[pilot] 2/5 baselines (eager + torch.compile)")
        report["baselines"] = run_baselines(picked, cache_path)
        done("baselines")
        log("[pilot] 3/5 full-size cases")
        report["full_size"] = check_full_size(picked, device)
        done("full_size")
    rms = next((t for t in picked if t["family"] == "rmsnorm_residual"), None)
    if rms is not None:
        log("[pilot] 4/5 verifier sanity (1 clean kernel, 2 cheats)")
        report["verifier"] = check_verifier(rms, clean_src, device, cache_path, shrink)
        done("verifier")
    if teacher_rows:
        log(f"[pilot] 5/5 teacher kernels ({len(teacher_rows)})")
        report["teacher"] = check_teacher(teacher_rows, {t["task_id"]: t for t in train_tasks},
                                          device, cache_path)
        done("teacher")
    report["complete"] = True
    done("complete")
    return report


def summarize(rep: dict) -> dict:
    refs = rep.get("references", [])
    s = {"references_ok": f"{sum(r.get('ok', False) for r in refs)}/{len(refs)}",
         "verifier_as_expected": all(v.get("as_expected", True) for v in rep.get("verifier", [])),
         "minutes_total": round(rep.get("seconds_total", 0) / 60, 1),
         "complete": rep.get("complete", False), "stages_done": rep.get("stages_done", [])}
    if "baselines" in rep:
        b = rep["baselines"]
        s["baseline_tasks_ok"] = f"{sum(x['ok'] for x in b['per_task'])}/{len(b['per_task'])}"
        # The full cache has ~744 unique rl-tier (family,cfg,dims) combos; the pilot memoizes
        # per task, so seconds/rl-case is a fair per-combo estimate (full tier costs extra).
        n_cases = len(b["timings"]) or 1
        s["baseline_sec_per_rl_case"] = round(b["seconds"] / n_cases, 1)
        s["est_rl_baseline_hours_744_combos"] = round(b["seconds"] / n_cases * 744 / 3600, 1)
        sp = [x["compile_speedup"] for x in b["timings"] if x["compile_speedup"]]
        if sp:
            s["compile_vs_eager_median"] = sorted(sp)[len(sp) // 2]
    if "full_size" in rep:
        s["full_size_ok"] = {r["family"]: (r.get("eager_seconds") if r["ok"] else "FAIL")
                             for r in rep["full_size"]}
    if "teacher" in rep:
        s["teacher_pass"] = f"{rep['teacher']['passed']}/{rep['teacher']['n']}"
        s["teacher_by_family"] = rep["teacher"]["by_family"]
    return s
