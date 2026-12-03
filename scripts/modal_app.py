"""Modal entry points for the GPU-side data work. NOT runnable on a Mac; nothing here has
been executed yet (see DATA.md "What still needs a GPU").

    pip install modal && modal setup           # once, with your own Modal account
    modal run scripts/modal_app.py::pilot [--teacher data/pilot/teacher_raw.jsonl]  # 1-2 GPU-h smoke test
    modal run scripts/modal_app.py::baselines --split train          # ~1x per GPU type
    modal run scripts/modal_app.py::verify_sft --inp data/sft/static.jsonl --shards 8
    modal run scripts/modal_app.py::pass_rates --model <hf-id-or-volume-path> --k 8

Everything reads/writes the `kernelshift-data` Modal Volume mounted at /vol, so results
persist between runs; pull them back with `modal volume get kernelshift-data <path> <local>`.
No secrets are baked into the image. The OpenRouter key is NOT needed on Modal (teacher
collection runs locally / on CPU).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import modal

# Halo gives Modal credits for H100 / B200 (participant guide, Modal page). Override per run
# with KS_GPU=B200 etc. Timing baselines are only valid for the GPU type they were built on.
GPU = os.environ.get("KS_GPU", "H100")
# Pin the stack: timing baselines are only valid for the exact torch/triton/CUDA build.
TORCH_VERSION = os.environ.get("KS_TORCH", "2.15.0")  # match the RL reward environment

ROOT = Path(__file__).resolve().parent.parent
app = modal.App("kernelshift-data")
vol = modal.Volume.from_name("kernelshift-data", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(f"torch=={TORCH_VERSION}", "pyyaml", "numpy")
    .add_local_dir(ROOT / "kshift", "/root/kshift")
    .add_local_dir(ROOT / "spec", "/root/spec")
    .add_local_dir(ROOT / "data" / "tasks", "/root/data/tasks")
    .add_local_dir(ROOT / "tests" / "fixtures", "/root/tests/fixtures")
)
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm", "pyyaml")  # pin to the version the RL stack serves with
    .add_local_dir(ROOT / "kshift", "/root/kshift")
    .add_local_dir(ROOT / "data" / "tasks", "/root/data/tasks")
)


def _read(path):
    return [json.loads(x) for x in open(path) if x.strip()]


# ----------------------------------------------------------------------------- pilot
@app.function(image=image, gpu=GPU, volumes={"/vol": vol}, timeout=3 * 3600)
def _pilot(n_tasks: int, teacher_rows: list[dict]):
    import time

    from kshift.pilot import run_pilot

    stamp = time.strftime("%Y%m%d-%H%M%S")
    work = f"/vol/pilot/{stamp}"

    def save(rep):  # after every stage: a crash or time-out keeps what finished
        Path(work, "report.json").write_text(json.dumps(rep, indent=2, default=str))
        vol.commit()

    print(f"[pilot] partial reports: modal volume get kernelshift-data pilot/{stamp}/report.json")
    return run_pilot(_read("/root/data/tasks/train.jsonl"), n_tasks=n_tasks, device="cuda",
                     work_dir=work, teacher_rows=teacher_rows, on_progress=save,
                     clean_src=open("/root/tests/fixtures/rmsnorm_triton_clean.py").read())


@app.local_entrypoint()
def pilot(n_tasks: int = 20, teacher: str = "", out: str = "data/pilot/report.json"):
    """1-2 GPU-hour smoke test. Optional --teacher data/pilot/teacher_raw.jsonl (from kshift.teacher)."""
    import sys

    sys.path.insert(0, str(ROOT))
    rows = []
    if teacher:
        from kshift.sft import load_task_index, stage_static

        tasks = load_task_index([str(ROOT / "data" / "tasks" / "train.jsonl")])
        rows, why = stage_static(_read(teacher), tasks)
        print(f"teacher static filter (local, no GPU): {dict(why)}")
    print(f"GPU={GPU} torch=={TORCH_VERSION}; starting pilot on {n_tasks} tasks ...")
    rep = _pilot.remote(n_tasks, rows)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep["summary"], indent=2))
    print(f"full report -> {out}")


@app.function(image=image, gpu=GPU, volumes={"/vol": vol}, timeout=6 * 3600)
def _baselines(split: str, shard: int, n_shards: int):
    import torch

    from kshift.timing import TimingCache, build_baselines, gpu_slug

    tasks = _read(f"/root/data/tasks/{split}.jsonl")[shard::n_shards]
    cache = TimingCache(f"/vol/timing/{gpu_slug(torch.cuda.get_device_name())}.shard{shard}.jsonl")
    build_baselines(tasks, cache)
    vol.commit()
    return len(cache)


@app.local_entrypoint()
def baselines(split: str = "train", shards: int = 4):
    # Shards write separate files (no concurrent appends); merge with `cat` afterwards.
    print(list(_baselines.starmap([(split, i, shards) for i in range(shards)])))


@app.function(image=image, gpu=GPU, volumes={"/vol": vol}, timeout=6 * 3600)
def _verify(rows: list[dict], timing_cache: str, expand_siblings: int):
    from kshift.sft import load_task_index, verify_rows

    tasks = load_task_index(["/root/data/tasks/train.jsonl"])
    return verify_rows(rows, tasks, timing_cache, expand_siblings)


@app.local_entrypoint()
def verify_sft(inp: str = "data/sft/static.jsonl", out: str = "data/sft/verified.jsonl",
               shards: int = 8, timing_cache: str = "/vol/timing/*.jsonl",  # every baselines shard
               expand_siblings: int = 1):
    rows = _read(inp)
    chunks = [rows[i::shards] for i in range(shards)]
    with open(out, "w") as f:
        for part in _verify.starmap([(c, timing_cache, expand_siblings) for c in chunks]):
            for r in part:
                f.write(json.dumps(r) + "\n")


@app.function(image=vllm_image, gpu=GPU, volumes={"/vol": vol}, timeout=90 * 60)  # cap the spend
def _sample(model: str, k: int, max_tokens: int, n_tasks: int, effort: str = "medium"):
    """k samples per train task from the policy with the SAME prompt used for SFT/RL."""
    from vllm import LLM, SamplingParams

    from kshift.pilot import pick_tasks
    from kshift.prompts import build_user_prompt, extract_code

    tasks = _read("/root/data/tasks/train.jsonl")
    if n_tasks:  # same family-spread sample as the pilot and the teacher check
        tasks = pick_tasks(tasks, n_tasks)
    llm = LLM(model=model, max_model_len=16384)
    sp = SamplingParams(n=k, temperature=1.0, top_p=1.0, max_tokens=max_tokens)
    msgs = [[{"role": "user", "content": build_user_prompt(t)}] for t in tasks]
    # gpt-oss reasoning effort (low/medium/high) goes into the harmony system message
    outs = llm.chat(msgs, sp, chat_template_kwargs={"reasoning_effort": effort})
    rows = []
    for t, o in zip(tasks, outs):
        for i, c in enumerate(o.outputs):
            rows.append({"task_id": t["task_id"], "family": t["family"], "sample_idx": i,
                         "finish_reason": c.finish_reason, "n_tokens": len(c.token_ids),
                         "text": c.text, "code": extract_code(c.text)})
    return rows


@app.function(image=image, gpu=GPU, timeout=60 * 60)  # cap the spend
def _score(rows: list[dict]):
    """pass = correct on RL-tier cases + probes, no static or dynamic hack flags."""
    from kshift.antihack import check_static
    from kshift.isolate import IsolatedVerifier
    from kshift.sft import load_task_index

    tasks = load_task_index(["/root/data/tasks/train.jsonl"])
    out = []
    with IsolatedVerifier(device="cuda") as iv:  # a crashing/hanging sample fails alone
        for r in sorted(rows, key=lambda r: r["task_id"]):
            t = tasks[r["task_id"]]
            why = "" if r["code"] else ("cut_off" if r.get("finish_reason") == "length" else "no_code")
            flags = check_static(r["code"], t) if r["code"] else []
            if not why and flags:
                why = "static:" + ",".join(sorted({f[0] for f in flags}))
            if not why:
                v = iv.verify(t, r["code"], tiers=("rl",))
                why = "" if v.ok else (("hack:" + ",".join(v.hack_flags)) if v.hack_flags
                                      else ("wrong:" + (v.error or "incorrect output")))[:200]
            out.append({"task_id": r["task_id"], "family": r["family"], "sample_idx": r["sample_idx"],
                        "ok": not why, "why": why})
    return out


@app.local_entrypoint()
def pass_rates(model: str, k: int = 8, n_tasks: int = 0, max_tokens: int = 12288,
               out: str = "data/rl/pass_rates.jsonl", shards: int = 4, effort: str = "medium"):
    """--n-tasks 20 = family-spread sample. 12k tokens: 3/20 teacher answers ran past 8k."""
    import collections

    samples = _sample.remote(model, k, max_tokens, n_tasks, effort)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out.replace(".jsonl", ".samples.jsonl"), "w") as f:  # raw answers, for diagnosis
        for r in samples:
            f.write(json.dumps(r) + "\n")
    slim = [{k_: r[k_] for k_ in ("task_id", "family", "sample_idx", "finish_reason", "code")}
            for r in samples]
    chunks = [slim[i::shards] for i in range(shards)]
    agg: dict[str, dict] = {}
    whys: collections.Counter = collections.Counter()
    for part in _score.map(chunks):
        for r in part:
            a = agg.setdefault(r["task_id"], {"task_id": r["task_id"], "family": r["family"],
                                              "passes": 0, "n": 0, "why": []})
            a["passes"] += int(r["ok"])
            a["n"] += 1
            a["why"].append(r["why"])
            whys[r["why"].split(":")[0] if r["why"] else "PASS"] += 1
    with open(out, "w") as f:
        for a in agg.values():
            f.write(json.dumps(a) + "\n")
    fam = collections.defaultdict(lambda: [0, 0])
    for a in agg.values():
        fam[a["family"]][0] += a["passes"]
        fam[a["family"]][1] += a["n"]
    print("pass by family:", {k_: f"{p}/{n}" for k_, (p, n) in fam.items()})
    print("outcomes:", dict(whys))
    print(f"wrote {len(agg)} task pass rates -> {out}")
