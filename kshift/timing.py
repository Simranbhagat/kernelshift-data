"""GPU timing + the per-GPU baseline timing cache.

Why a cache: every RL rollout needs speedup = t_eager / t_kernel per shape. Measuring
PyTorch eager and torch.compile again for every rollout would double or triple GPU cost,
and they never change for a fixed (GPU, software stack, task, shape, seed). So we measure
them ONCE per GPU type and look them up.

Timing protocol (identical for baselines and candidates, so ratios are fair):
  1. Build inputs once from the case seed; run fn `warmup` times (also triggers Triton
     autotune / torch.compile compilation, which is never timed).
  2. Try to capture ONE call in a CUDA graph. Graph replay removes Python + launch
     overhead, which otherwise dominates small decode shapes and would reward
     "fewer launches" more than "faster kernels". If capture fails (data-dependent
     shapes, host syncs) fall back to plain calls and record method="eager_launch".
  3. For each of `trials` iterations: flush L2 (write a buffer larger than L2) -- untimed,
     then time one replay with CUDA events. Report the MEDIAN (robust to clock jitter and
     stray context switches) plus p10/p90 for noise monitoring.
  4. Times of one candidate are always compared with baselines measured with the same
     `method`; the cache stores both graph and launch timings when available.

Cache key: (gpu_slug, stack_fingerprint, task_id, case_name, reference_sha256, impl)
where impl in {"eager", "compile"}. File: data/timing/<gpu_slug>.jsonl, append-only.
"""
from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

L2_FLUSH_BYTES = 256 << 20  # > L2 on RTX PRO 6000 Blackwell (128 MB) and H100 (50 MB)


@dataclass
class TimingStat:
    median_ms: float
    p10_ms: float
    p90_ms: float
    trials: int
    method: str  # "cuda_graph" | "eager_launch"


def stack_fingerprint() -> dict:
    import torch
    import triton  # noqa: F401  (GPU images only)

    return {
        "torch": torch.__version__,
        "triton": __import__("triton").__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "cc": "%d.%d" % torch.cuda.get_device_capability(),
    }


def gpu_slug(name: str) -> str:
    return "".join(ch if ch.isalnum() else "-" for ch in name.lower()).strip("-")


def summarize(times_ms: list[float], method: str) -> TimingStat:
    xs = sorted(times_ms)
    q = lambda p: xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))]  # noqa: E731
    return TimingStat(statistics.median(xs), q(0.1), q(0.9), len(xs), method)


def time_fn(fn, args, *, warmup: int = 10, trials: int = 50, use_graph: bool = True,
            flush_l2: bool = True) -> TimingStat:
    """Median wall time of fn(*args) on the current CUDA device (milliseconds)."""
    import torch

    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    flush = torch.empty(L2_FLUSH_BYTES, dtype=torch.uint8, device="cuda") if flush_l2 else None

    run, method, g = (lambda: fn(*args)), "eager_launch", None
    if use_graph:
        try:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                fn(*args)  # warm allocator on the capture stream
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn(*args)
            run, method = g.replay, "cuda_graph"
        except Exception:  # capture not possible: data-dependent shapes, syncs, OOM, ...
            # drop the half-built graph, or its memory pool stays allocated
            g = None
            _release_cuda_memory()

    times = []
    for _ in range(trials):
        if flush is not None:
            flush.zero_()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        run()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    # Free the graph's private memory pool now. Without this, the memory captured graphs
    # hold piles up across cases and later (bigger) cases run out of memory.
    run = g = flush = None
    _release_cuda_memory()
    return summarize(times, method)


def _release_cuda_memory():
    import gc

    import torch

    gc.collect()  # tracebacks / graphs can keep tensors alive until collected
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


class TimingCache:
    """Append-only JSONL cache of baseline timings for one GPU type."""

    def __init__(self, path: Path | str):
        """path: one JSONL file, or a glob like "/vol/timing/*.jsonl" to read every shard
        that `baselines` wrote (read-only then; entries carry their GPU/software stack, so
        files from different GPUs never mix)."""
        import glob

        self.read_only = any(ch in str(path) for ch in "*?[")
        files = sorted(glob.glob(str(path))) if self.read_only else [str(path)]
        self.path = Path(path)
        self._d: dict[tuple, dict] = {}
        for f in files:
            if not Path(f).exists():
                continue
            for line in Path(f).read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    self._d[self._key(r)] = r

    @staticmethod
    def _key(r: dict) -> tuple:
        return (r["stack"], r["task_id"], r["case"], r["reference_sha256"], r["impl"], r["method"])

    @staticmethod
    def stack_id(fp: dict) -> str:
        return f"{fp['device']}|cc{fp['cc']}|torch{fp['torch']}|triton{fp['triton']}|cuda{fp['cuda']}"

    def get(self, stack: str, task_id: str, case: str, ref_sha: str, impl: str, method: str):
        return self._d.get((stack, task_id, case, ref_sha, impl, method))

    def put(self, stack: str, task_id: str, case: str, ref_sha: str, impl: str, stat: TimingStat):
        if self.read_only:
            raise ValueError("TimingCache opened from a glob is read-only")
        r = {"stack": stack, "task_id": task_id, "case": case, "reference_sha256": ref_sha,
             "impl": impl, **asdict(stat)}
        self._d[self._key(r)] = r
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(r, sort_keys=True) + "\n")

    def __len__(self):
        return len(self._d)


def build_baselines(tasks: list[dict], cache: TimingCache, *, tiers=("rl", "full"),
                    impls=("eager", "compile"), trials_by_tier=None, log=print) -> list[dict]:
    """Measure eager + torch.compile for every (task, case) not already cached. GPU only.

    Note several tasks share a (family, cfg, case dims) -- the input *values* differ by seed
    but timing does not depend on values, so we time each unique (family, cfg, dims) once
    and fan the result out to every task that has it. This cuts baseline cost ~3-5x.
    """
    import torch

    from kshift.verify import load_reference

    # 'full' cases (up to 128k-token prefill) take seconds per eager call: fewer trials,
    # graph timing only (time_fn falls back to launch timing if capture fails).
    trials_by_tier = trials_by_tier or {"rl": 50, "full": 5, "probe": 10}
    warmup_by_tier = {"rl": 10, "full": 2, "probe": 3}
    stack = TimingCache.stack_id(stack_fingerprint())
    memo: dict[tuple, dict[str, TimingStat]] = {}
    failures: list[dict] = []
    for t in tasks:
        ref = load_reference(t["reference_code"])
        for c in t["cases"]:
            if c["tier"] not in tiers:
                continue
            dims_key = (t["family"], json.dumps(t["cfg"], sort_keys=True),
                        json.dumps({k: v for k, v in c.items() if k not in ("seed", "name", "tier")},
                                   sort_keys=True))
            if dims_key not in memo:
                memo[dims_key] = {}
                inputs = ref["make_inputs"](c, t["cfg"], c["seed"], "cuda")
                model = ref["Model"](t["cfg"]).cuda().eval()
                for impl in impls:
                    # One impl failing (e.g. torch.compile of attention prefill materializes
                    # the full T x T logits and runs out of memory) must not throw away the
                    # other impl's timings. A missing compile baseline only means no
                    # "beats torch.compile" bonus for that case.
                    try:
                        fn = model if impl == "eager" else torch.compile(model, dynamic=False)
                        with torch.no_grad():
                            for use_graph in ((True, False) if c["tier"] == "rl" else (True,)):
                                st = time_fn(fn, inputs, trials=trials_by_tier[c["tier"]],
                                             warmup=warmup_by_tier[c["tier"]], use_graph=use_graph)
                                memo[dims_key][(impl, st.method)] = st
                    except Exception as e:  # noqa: BLE001
                        failures.append({"task_id": t["task_id"], "case": c["name"], "impl": impl,
                                         "error": f"{type(e).__name__}: {str(e)[:200]}"})
                        log(f"baselines: {t['task_id']} {c['name']} {impl} FAILED: {type(e).__name__}")
                    finally:
                        fn = None
                        _release_cuda_memory()
                inputs = model = None
                _release_cuda_memory()
            for (impl, _method), st in memo[dims_key].items():
                cache.put(stack, t["task_id"], c["name"], t["reference_sha256"], impl, st)
        log(f"baselines: {t['task_id']} done ({len(cache)} entries)")
    return failures
