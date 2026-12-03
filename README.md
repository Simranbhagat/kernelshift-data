# KernelShift: data side

Training data and evaluation tooling for teaching **gpt-oss-20b** to write **Triton GPU kernels**
that speed up gpt-oss's own inference ops, in both the **decode** phase (small batch, long
KV cache, memory-bound) and the **prefill** phase (long prompts, compute-bound).
Built for the [Halo](https://whitecircle.com/halo/competition) gpt-oss post-training track.

## What's here

| Piece | Where | What it does |
|---|---|---|
| Task corpus | `data/tasks/*.jsonl`, `kshift/corpus.py`, `spec/corpus.yaml` | 532 KernelBench-style tasks over 6 gpt-oss op families: attention decode and prefill with sinks, fused residual + RMSNorm, MoE top-4 routing, MXFP4 dequant + matmul + clamped SwiGLU, and YaRN RoPE. |
| Splits | same | 424 train, 76 **held-out shapes** (new sizes of the trained ops) and 32 **held-out family** (sliding-window attention, never trained on). |
| Reference math | `kshift/families/` | Self-contained PyTorch references matching [openai/gpt-oss](https://github.com/openai/gpt-oss) (Apache-2.0). |
| Verifier | `kshift/verify.py`, `kshift/antihack.py`, `kshift/isolate.py` | Correctness on every shape plus hidden "probe" shapes. Rejects kernels that fall back to PyTorch ops, mutate their inputs or hard-code shapes. Each kernel runs in an isolated worker with a time limit. |
| Reward | `kshift/reward.py` | 0 if any shape is wrong; otherwise the per-phase geometric-mean speedup over PyTorch eager, with a bonus for beating `torch.compile`. |
| Timing | `kshift/timing.py` | CUDA-graph timing with L2 flush, median of N runs, and a baseline cache keyed by GPU and software versions. |
| SFT data | `kshift/teacher.py`, `kshift/sft.py`, `kshift/dedup.py` | Teacher sampling → static filter → GPU verification → dedup → Halo harmony-format rows. |
| RL prompt pool | `kshift/rl_pool.py` | Keeps tasks the model solves 10–90% of the time (Wilson interval). |
| Contamination | `kshift/contamination.py` | MinHash near-duplicate check against public kernel datasets. Result: no overlaps found. |
| GPU runs | `scripts/modal_app.py` | Modal entry points: `pilot`, `baselines`, `verify_sft` and `pass_rates`. |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest -q                       # CPU tests, no GPU needed
python -m kshift.corpus                   # regenerate data/tasks (deterministic)
```

GPU work runs on [Modal](https://modal.com). Start with the 1–2 GPU-hour pilot in
**[PILOT.md](PILOT.md)**.

## Docs

- **[DATA.md](DATA.md)** is the full design: task format, splits, anti-cheating checks, SFT and RL
  data plans, timing, data-source licenses and GPU budget.
- **[PILOT.md](PILOT.md)** explains how to run the pilot and read its report.

## License

Apache-2.0 (see `LICENSE`). Reference math is adapted from openai/gpt-oss, Apache-2.0; see
`NOTICE`. Third-party datasets used for contamination checks are not redistributed here.
