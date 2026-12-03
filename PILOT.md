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
python -m kshift.teacher --tasks data/tasks/train.jsonl --model openai/gpt-oss-120b \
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
