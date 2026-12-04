# KernelShift pilot on Modal (1–2 GPU-hours)

A smoke test before the big runs. It does not train anything. It checks that the data pipeline
works on a real GPU and measures how long the big runs will take.

## 0. One-time setup (about 5 minutes)

The Halo guide (Modal page) gives **$200 of Modal credit per participant** for H100 and B200 GPUs.
Credits go to the **workspace** named in the credit-claim form. The team should pick one shared
workspace and redeem everyone's codes there. Modal requires a card on file to use GPUs, even when
you pay with credits.

```bash
cd ~/Projects/halo-hackathon/kernelshift-data
source .venv/bin/activate          # modal is already installed in here
modal setup                        # opens a browser; log in to the TEAM's shared workspace
```

The default GPU is an **H100**. If your teammate's pilot uses a B200, match it with
`export KS_GPU=B200`, because timings from different GPU types can't be compared.
An H100 costs about $4/hour on Modal, so the pilot costs roughly $4–8.
An H100 has 80 GB of memory. The biggest cases were sized for a 96 GB card, so `full_size_ok`
tells you whether anything needs shrinking.

## 1. (Optional, ~5 min, a few cents) Collect 20 teacher kernels locally

This step needs an OpenRouter key. Set it in your terminal only and never put it in a file.

```bash
export OPENROUTER_API_KEY=...      # paste your key; it lives only in this terminal
python -m kshift.teacher --tasks data/tasks/train.jsonl --model deepseek/deepseek-v3.2 \
    --one-per-variant --limit 20 --samples 1 --out data/pilot/teacher_raw.jsonl
```

## 2. Run the pilot

```bash
modal run scripts/modal_app.py::pilot --teacher data/pilot/teacher_raw.jsonl
# or, without step 1:
modal run scripts/modal_app.py::pilot
```

The first run spends about 5 minutes building the image (it installs torch). Then the pilot runs on
one GPU. A summary prints at the end, and the full report goes to `data/pilot/report.json`
(and to `/pilot/<timestamp>/` on the `kernelshift-data` Modal volume).

## 3. Read the summary

| Field | Good | What to do if not |
|---|---|---|
| `references_ok` | `N/N` | A reference crashed on CUDA. Look in `references` for the error. |
| `verifier_as_expected` | `true` | The clean kernel must pass and both cheats must fail. If not, the verifier is broken; fix it before any SFT. |
| `full_size_ok` | a time per family | `FAIL` = out of memory at full size. Shrink that family's `full` tier in `spec/corpus.yaml`. |
| `baseline_sec_per_rl_case`, `est_rl_baseline_hours_744_combos` | a few hours | This is the real cost of the baseline cache. Compare it with the 10–14 h estimate. |
| `compile_vs_eager_median` | ≥ 1 | How much torch.compile beats eager, which shows how hard the "beat compile" bonus is. |
| `teacher_pass` | anything above 0 | The share of teacher kernels that pass. Use it to size the SFT collection (DATA.md). |
| `minutes_total` | ≤ 120 | The GPU time the pilot used. |

Send `data/pilot/report.json` to the team so the two pilots can be compared.

## Results: H100 pilot, 2026-12-03

Stack: NVIDIA H100 80GB HBM3 · torch 2.15.0+cu132 · Triton 3.9.0 · CUDA 13.2. 20 tasks (all six
families), 7.0 minutes of GPU time, roughly $0.50.

| Check | Result |
|---|---|
| References on CUDA (rl tier) | 78/78 cases OK; largest peak 17.5 GB (attn decode, B=64, L=32k) |
| Baselines | 20/20 tasks, 78 cases, no failures (eager and torch.compile) |
| Largest case per family (full tier) | all fit; largest peak 5.7 GB; 32k-token attention prefill 1.2 s in eager |
| Verifier | clean Triton RMSNorm passes, reward 4.12 (decode 2.9x, prefill 5.8x); both cheats rejected |
| Baseline-cache estimate | ~1 GPU-hour for the 744 rl-tier combos (full-tier compile builds come on top) |

torch.compile speedup over eager, by family (median, with range):

| Family | compile / eager | Note |
|---|---|---|
| attn_decode | 2.2x (1.0–2.6) | |
| attn_prefill | 3.3x | |
| rmsnorm_residual | 3.7x (2.4–8.0) | |
| rope | 6.3x (5.5–7.5) | |
| moe_route | 1.0x (0.7–1.5) | launch-overhead bound; eager CUDA-graph capture fails on 10/16 cases |
| mxfp4_matmul | 12.9x (2.6–16.2) | eager re-dequantizes the weights every call, so the eager baseline is very weak |

**Decision needed (reward design):** with the speedup over eager capped at 10x, MXFP4 kernels
can hit the cap just by matching torch.compile. Consider scoring this family (or every family)
against torch.compile instead of eager.

Bugs found and fixed by the pilot runs (L4 smoke tests and this run): Triton kernels couldn't be
loaded; autotuned kernels were flagged as cheats; kernels with precomputed tables were left on the
CPU; `.contiguous()` was flagged as a cheat; graph-memory leaks; a failed compile timing threw away
eager timings; the SFT step read a baseline file that was never written; the timing-method mismatch
for MoE/MXFP4; and the report table.
