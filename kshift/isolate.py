"""Run untrusted candidate kernels in a separate worker process, with a time limit.

Why: a kernel that reads out of bounds leaves the GPU context broken ("illegal memory access"),
so every later kernel in the same process fails too; a kernel that loops forever hangs the whole
job. Running each candidate in a worker process contains both:

  * time limit   -> the worker is killed and replaced; the candidate gets error "timeout"
  * crash        -> (segfault, os._exit, ...) the worker is replaced; error "worker crashed"
  * CUDA error   -> the worker reports the result, then is replaced so the next kernel gets a
                    clean GPU context

One long-lived worker (not one process per kernel) because importing torch and initializing
CUDA costs several seconds; with ~3.4k candidates that would add hours.
"""
from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import asdict

# Error text that means the CUDA context may be poisoned for every later kernel.
_POISON = ("illegal memory access", "cuda error", "device-side assert", "unspecified launch failure",
           "misaligned address", "an illegal instruction")


def _worker_main(conn, timing_cache_path: str | None, device: str | None):
    from kshift.verify import verify

    cache = stack = None
    if timing_cache_path:
        import torch

        if torch.cuda.is_available():
            from kshift.timing import TimingCache, stack_fingerprint

            cache, stack = TimingCache(timing_cache_path), TimingCache.stack_id(stack_fingerprint())
    ref_cache: dict = {}
    current = None
    while True:
        job = conn.recv()
        if job is None:
            return
        task, src, kw = job
        if task["task_id"] != current:  # reference outputs are cached per task only
            ref_cache.clear()
            current = task["task_id"]
        try:
            vr = verify(task, src, device=device, timing_cache=cache, stack=stack,
                        ref_cache=ref_cache, **kw)
            conn.send(("ok", asdict(vr)))
        except BaseException as e:  # noqa: BLE001  (verify catches most things itself)
            conn.send(("raised", f"{type(e).__name__}: {str(e)[:300]}"))


class IsolatedVerifier:
    """verify() in a replaceable worker process. Use as a context manager."""

    def __init__(self, timing_cache_path: str | None = None, device: str | None = None,
                 timeout_s: float = 300.0):
        self.timing_cache_path, self.device, self.timeout_s = timing_cache_path, device, timeout_s
        self._ctx = mp.get_context("spawn")  # never fork a process that has touched CUDA
        self._proc = self._conn = None
        self.restarts = 0

    def _start(self):
        parent, child = self._ctx.Pipe()
        self._proc = self._ctx.Process(target=_worker_main, args=(child, self.timing_cache_path, self.device),
                                       daemon=True)
        self._proc.start()
        child.close()
        self._conn = parent
        self._fresh = True  # first job pays torch import + CUDA init

    def _kill(self):
        if self._proc is not None:
            self._proc.kill()
            self._proc.join(10)
        self._proc = self._conn = None
        self.restarts += 1

    def verify(self, task: dict, src: str, **kw):
        """Same arguments as kshift.verify.verify (minus timing_cache/stack/ref_cache).
        Always returns a VerifyResult; never raises because of the candidate."""
        from kshift.verify import CaseResult, VerifyResult

        if self._proc is None or not self._proc.is_alive():
            self._start()
        t0 = time.time()
        self._conn.send((task, src, kw))
        status, payload = "crashed", None
        try:
            grace = 60 if self._fresh else 0
            self._fresh = False
            if self._conn.poll(self.timeout_s + grace):
                status, payload = self._conn.recv()
            else:
                status = "timeout"
        except (EOFError, ConnectionError):
            status = "crashed"
        if status == "ok":
            d = payload
            vr = VerifyResult(**{**d, "cases": [CaseResult(**c) for c in d["cases"]]})
            if any(p in (vr.error + " ".join(c.msg for c in vr.cases)).lower() for p in _POISON):
                self._kill()  # result is valid, but the GPU context is not
            return vr
        self._kill()
        msg = {"timeout": f"timeout after {self.timeout_s:.0f}s", "crashed": "worker crashed",
               "raised": f"worker raised: {payload}"}[status]
        return VerifyResult(task["task_id"], False, error=msg, seconds=round(time.time() - t0, 1))

    def close(self):
        if self._proc is not None and self._proc.is_alive():
            try:
                self._conn.send(None)
                self._proc.join(10)
            except (BrokenPipeError, OSError):
                pass
            if self._proc.is_alive():
                self._proc.kill()
        self._proc = self._conn = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
