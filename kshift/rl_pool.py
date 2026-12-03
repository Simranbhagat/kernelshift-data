"""RL prompt pool: keep tasks the current policy solves 10-90% of the time.

Why: GRPO learns from the *difference* between samples for the same prompt. If all k
samples fail (pass rate 0) or all succeed (1), every sample gets the same reward, the
advantage is zero and the prompt teaches nothing while still costing rollouts + GPU timing.

Procedure (run once on the SFT checkpoint, then again every ~N RL steps -- the band moves):
  1. sample    GPU  k completions per train task from the policy (vLLM, same prompt as SFT)
  2. score     GPU  verify each completion on the task's RL-tier cases + probes (no timing
                    needed: "pass" = correct + no hack flags) -> pass_rates.jsonl
  3. select    CPU  keep 0.1 <= pass_rate <= 0.9 (with k=8: 1..7 passes), write Halo GRPO rows

    python -m kshift.rl_pool select --rates data/rl/pass_rates.jsonl --tasks data/tasks/train.jsonl \
        --out data/rl/pool.jsonl [--lo 0.1 --hi 0.9 --k 8]

Statistics: with k=8 a task with true rate 0.05 still shows >=1 pass 34% of the time, so the
band edges are noisy. `select` therefore uses a Wilson interval: a task is kept if its
interval overlaps [lo, hi]; tasks with 0/k are kept only if a family-mate is in band
(cheap exploration), capped by --max-zero-share.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
from pathlib import Path

from kshift.prompts import build_user_prompt


def wilson(passes: int, n: int, z: float = 1.64) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = passes / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def select(rates: list[dict], lo: float = 0.1, hi: float = 0.9, max_zero_share: float = 0.1,
           seed: int = 0) -> tuple[list[dict], dict]:
    """rates: [{task_id, family, passes, n}] -> (kept rows with 'why', stats)."""
    kept, zeros, stats = [], [], collections.Counter()
    in_band_fams = set()
    for r in rates:
        p = r["passes"] / r["n"] if r["n"] else 0.0
        a, b = wilson(r["passes"], r["n"])
        if lo <= p <= hi:
            kept.append({**r, "pass_rate": p, "why": "in_band"})
            in_band_fams.add(r["family"])
            stats["in_band"] += 1
        elif r["passes"] == r["n"]:
            stats["too_easy"] += 1
        elif r["passes"] == 0:
            zeros.append(r)
        elif a <= hi and b >= lo:
            kept.append({**r, "pass_rate": p, "why": "interval_overlaps_band"})
            stats["interval"] += 1
        else:
            stats["out_of_band"] += 1
    rng = random.Random(seed)
    rng.shuffle(zeros)
    budget = int(max_zero_share * max(1, len(kept)))
    for r in zeros:
        if budget > 0 and r["family"] in in_band_fams:
            kept.append({**r, "pass_rate": 0.0, "why": "explore_zero"})
            budget -= 1
            stats["explore_zero"] += 1
        else:
            stats["too_hard"] += 1
    stats["kept"] = len(kept)
    stats["per_family"] = dict(collections.Counter(r["family"] for r in kept))
    return kept, dict(stats)


def to_halo_grpo_rows(kept: list[dict], tasks: dict[str, dict]) -> list[dict]:
    """Halo async-GRPO-with-environments rows: `prompt` (+ `answer`, which here carries the
    task id the KernelShift environment uses to look up reference + cases + baselines)."""
    rows = []
    for r in kept:
        t = tasks[r["task_id"]]
        rows.append({
            "prompt": [{"role": "user", "content": build_user_prompt(t)}],
            "answer": t["task_id"],
            "task_id": t["task_id"], "family": t["family"], "pass_rate": r["pass_rate"],
        })
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--rates", required=True)
    s.add_argument("--tasks", nargs="+", default=["data/tasks/train.jsonl"])
    s.add_argument("--out", default="data/rl/pool.jsonl")
    s.add_argument("--lo", type=float, default=0.1)
    s.add_argument("--hi", type=float, default=0.9)
    s.add_argument("--max-zero-share", type=float, default=0.1)
    a = ap.parse_args(argv)
    rates = [json.loads(line) for line in open(a.rates) if line.strip()]
    tasks = {}
    for p in a.tasks:
        for line in open(p):
            t = json.loads(line)
            if t["split"] != "train":
                raise SystemExit(f"{t['task_id']} is {t['split']}: held-out tasks never enter the RL pool")
            tasks[t["task_id"]] = t
    kept, stats = select(rates, a.lo, a.hi, a.max_zero_share)
    rows = to_halo_grpo_rows(kept, tasks)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
