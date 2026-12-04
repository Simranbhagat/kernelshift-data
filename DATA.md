# KernelShift data

Everything the model is trained and evaluated on for KernelShift (Halo `ft-gpt-oss` track):
the task corpus, the three splits, the anti-hacking filters, the SFT data pipeline, the RL
prompt pool, and the baseline timing cache. It is a standalone project with no proprietary code, no
personal or health data, and no secrets.

Status (2026-12-02): CPU side is built and tested (`pytest`: 46 passing). Nothing that
needs a GPU has run yet; see [What still needs a GPU](#what-still-needs-a-gpu).

```
spec/corpus.yaml        families, variants, shape grids, tolerances, split rules (the source of truth)
spec/sources.yaml       every external source with its license and how we may use it
kshift/families/*.py    self-contained PyTorch references (derived from openai/gpt-oss, Apache-2.0)
kshift/corpus.py        generator -> data/tasks/{train,heldout_shapes,heldout_family}.jsonl
kshift/prompts.py       THE prompt (shared by teacher, SFT and RL) + answer parser
kshift/antihack.py      static anti-reward-hacking checks (CPU)
kshift/verify.py        correctness + dynamic anti-hack checks + timing hook (GPU; logic tested on CPU)
kshift/reward.py        reward from per-case results
kshift/timing.py        timing protocol + per-GPU baseline cache
kshift/teacher.py       teacher kernels via OpenRouter (key from env only)
kshift/sft.py           static -> verify -> select (dedup, caps) -> Halo harmony rows
kshift/rl_pool.py       10-90% pass-rate band selection -> Halo GRPO rows
kshift/contamination.py near-duplicate + name check vs KernelBench / Dr. Kernel / KernelBook
scripts/modal_app.py    GPU entry points (baselines, SFT verification, pass rates)
```

Quick start (CPU):

```bash
python3.13 -m venv .venv && .venv/bin/pip install -r requirements-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m kshift.corpus                 # regenerates data/tasks/* (deterministic)
.venv/bin/python -m pytest -q
```

## 1. Task corpus

**What a task is.** A task is one PyTorch reference module plus a *suite* of input shapes.
The model must write `ModelNew`, a Triton version with the same inputs and outputs. A
task = (family, variant, shape suite). The reference shown to the model is the family's
source file with a generated *task block* appended (`TASK_CONFIG`, `TASK_CASES`,
`get_init_inputs()`, `get_inputs()`, `get_cases()`), which is the KernelBench / KernelGym
convention (`class Model`, `get_inputs`, `get_init_inputs`; KernelGym's `kernel_simple`
toolkit reads `get_cases()` for multi-shape checks). `verify.to_kernelgym_task()` builds a
KernelGym `/evaluate` payload if we run the KernelGym server.

**Families** (all math from openai/gpt-oss `gpt_oss/torch/model.py`, `torch/weights.py`,
`triton/attention.py`, Apache-2.0, commit `2770201`; every reference is checked against
upstream code in `tests/test_references.py`):

| family | what it computes | phases | split |
|---|---|---|---|
| `attn_decode` | 1 new query vs a KV cache; GQA, learned sinks, full causal | decode | train |
| `attn_prefill` | causal self-attention over the whole prompt; GQA, sinks | prefill | train |
| `attn_swa` | the same with a 128-token sliding window (gpt-oss even layers) | both | **held-out family** |
| `rmsnorm_residual` | `h = x + residual; y = RMSNorm(h)`; returns `(y, h)` or `y` | both | train |
| `moe_route` | top-4 routing + softmax + token permutation grouped by expert (`dispatch`), or the weighted un-permute (`combine`) | both | train |
| `mxfp4_matmul` | MXFP4 (4-bit, 32-wide blocks) weight dequant + matmul + bias (+ gpt-oss clamped SwiGLU) | both | train |
| `rope` (optional 6th) | YaRN rotary embedding on q and k at given positions | both | train |

Variants come from real deployment configurations: attention head counts for tensor-
parallel shards (64/8, 32/4, 16/2, 8/1 query/KV heads), bf16/fp16 (fp32 for RMSNorm),
20b (32 experts) vs 120b (128 experts) routing, and MXFP4 projection shapes
(gate_up with SwiGLU, down proj; TP 1/2/3/4 shards).

**Shapes.** Decode: batch 1-64, KV length 1k-128k (B x L capped at 2^21 tokens so the KV
cache fits). Prefill: sequence 2k-128k (batch 1). Token-wise families use T = batch
(decode) or T = sequence (prefill); per-expert MXFP4 matmuls use M = batch (decode) or
M = seq x 4/32 (prefill tokens routed to one expert). Each phase gets one small, one
medium and one large case (two for `attn_swa` and `rope`), plus one **hidden probe case**
per phase that is never shown in the prompt.

**Tiers.** `rl` cases are cheap enough to time on every RL rollout (attention prefill
<= 16k, decode KV <= 32k, others <= 32k tokens). `full` cases (up to 128k) are used for
the SFT filter and final evaluation only. Every task has at least one `rl` case per phase.

**Inputs and tolerances.** `make_inputs(case, cfg, seed, device)` is deterministic per
seed; seeds are derived from the task id, so regeneration is byte-identical. Router
logits are generated tie-free so top-k (and therefore integer outputs) are unique and
compared exactly. Float outputs use `torch.allclose`:

| family | bf16 | fp16 | fp32 |
|---|---|---|---|
| attention | 2e-2 / 2e-2 | 1e-2 / 1e-2 | - |
| rmsnorm_residual | 1.6e-2 | 2e-3 | 1e-5 |
| moe_route (combine) | 1.6e-2 | 2e-3 | 1e-5 / 1e-6 (dispatch weights) |
| mxfp4_matmul | 3e-2 | - | - |
| rope | 3e-2 | 4e-3 | - |

(rtol / atol. Values are about 2-4 bf16/fp16 ulps of the outputs; the attention reference
computes in fp32 like gpt-oss's own `attention_ref`.)

## 2. Splits

| split | tasks | cases (+1 probe/phase) | used for |
|---|---|---|---|
| `train` | **424** (attn_decode 80, attn_prefill 80, rmsnorm 72, moe 72, mxfp4 72, rope 48) | 1,968 | teacher prompts, SFT, RL |
| `heldout_shapes` | **76** (same families) | 344 | eval only: generalization to unseen shapes |
| `heldout_family` | **32** (`attn_swa`) | 128 | eval only: generalization to an unseen op |

Rules, enforced by `corpus.check_splits` and tests:
- `heldout_shapes` draws every varying dimension (KV length, sequence length, token
  count) from a grid disjoint from train's, including non-powers-of-two (1536, 5000,
  40000, 98304, 3000, 50000, 100000) that exercise tail masking; batch sizes 3/12/48.
- No train task uses a sliding window; `attn_swa` appears only in `heldout_family`.
- `teacher.py` and `rl_pool.py` refuse to load non-train tasks.

**Honest size note.** 424 tasks is in the 300-600 target, but they are 44 variants x
~10 shape suites of 6 operations. For learning, the *effective* diversity is closer to 44
than to 424. That is fine for a focused project, and it is why we keep a held-out family.

### Contamination check

`python -m kshift.contamination fetch && python -m kshift.contamination check --ours data/tasks/*.jsonl`
compares our code with KernelBench (levels 1-4), Dr. Kernel (cold-start 8k, validation;
RL prompts with `--include-large`) and KernelBook: 7-token shingles after normalizing
(comments and docstrings stripped, identifiers -> `ID`, numbers -> `NUM`), MinHash-LSH for
candidates, exact Jaccard to confirm (>= 0.8 near copy, >= 0.5 similar), plus a name scan
for distinctive terms (sinks, MXFP4, YaRN, gpt-oss SwiGLU, fused add-RMSNorm, MoE align).
Run it again on `data/sft/halo_sft.jsonl` once teacher kernels exist (a teacher may
reproduce a public solution). Results of the first run: see
[Contamination results](#contamination-results).

## 3. SFT data

### Sources and licenses (full list: `spec/sources.yaml`)

| source | license | use |
|---|---|---|
| openai/gpt-oss reference code | Apache-2.0 | references (attribution in `NOTICE`) |
| KernelGym (format only) | Apache-2.0 | task format; no code copied |
| KernelBench | MIT | contamination check only |
| Dr. Kernel cold-start / RL / validation (hkust-nlp) | MIT | contamination check; optional train mix, **off by default** |
| KernelBook (GPU MODE) | "June 9 Researcher Reciprocity License" (RAIL-D style, use restriction) | contamination check only |
| kernelbot-data (GPU MODE) | same as KernelBook | not used |
| teacher model outputs | depends on teacher (below) | train |

KernelBook's file is called `dataset_permissive`, but in 2026 the dataset itself moved to a
license with a use-based restriction on training AI systems. It is **not** permissive for
our purpose; do not train on it unless the team reads Attachment A and agrees. Its Triton
side is TorchInductor output anyway, which teaches little about hand-fused kernels.
Dr. Kernel data is MIT, but it is the prior work we must stay distinct from, it is
KernelBench-derived (a likely eval set), and its teacher provenance is undocumented, so
it is not mixed in by default.

### Teacher choice (decide before spending money)

The SFT set is made of kernels written by a stronger "teacher" model and then verified.
Whether a teacher's outputs may be used to train another model and be published is set by
that provider's terms, not by us. Many closed-model terms forbid using outputs to develop
competing models. Chosen (2026-12-04): **DeepSeek-V3.2** (`deepseek/deepseek-v3.2`, open weights, MIT). It won
the 20-task teacher bake-off: 6/20 after one retry, 3/8 attention, $0.09 (gpt-oss-120b: 2/16,
0 attention). The Halo terms allow any teacher whose license permits it, as long as every model
and version is listed in the submission. Record the teacher per row (we do).

### Pipeline

```bash
export OPENROUTER_API_KEY=...   # in your shell only; the code never writes it anywhere
python -m kshift.teacher --tasks data/tasks/train.jsonl --model <openrouter-id> --samples 8 \
    --out data/sft/raw/<teacher>.jsonl            # --dry-run prints the prompt; resumable
python -m kshift.sft static --raw 'data/sft/raw/*.jsonl'          # CPU filters
modal run scripts/modal_app.py::verify_sft --inp data/sft/static.jsonl   # GPU
python -m kshift.sft select                                        # accept rule, dedup, caps
python -m kshift.sft format                                        # -> data/sft/halo_sft.jsonl
python -m kshift.contamination check --ours data/sft/halo_sft.jsonl
```

**Filters**, in order (cheap first, so wrong kernels cost no GPU time):

1. *Parse*: one ```python block defining `ModelNew` (`prompts.extract_code`).
2. *Static anti-hacking* (`antihack.check_static`, CPU): must contain an `@triton.jit`
   kernel and a `kernel[grid](...)` launch. Host code (outside `@triton.jit`) may only
   allocate, view and launch. Rejected: torch math calls and tensor math methods (incl.
   `.float()`/`.to()` casts and the `@` operator), `torch.compile`, `F.*`; using reference
   symbols (`Model`, `get_inputs`, `make_inputs`, ...) it did not define itself; `global`
   state, `lru_cache`, writing `self.*` inside `forward` (output caching); `data_ptr`,
   `id`, `hash`; comparisons against the task's shape values and tuple-keyed lookup tables
   (shape hardcoding); `time`, `os`, `sys`, threads, side streams, events, `synchronize`,
   CUDA graphs, `triton.testing` (timing tricks); `exec`/`eval`/`open`/`setattr`/`inspect`
   (editing the reference or the harness).
3. *Dynamic checks* (`verify.verify`, GPU): correct on **every** case of every tier and on
   the hidden probe shapes; a fresh-seed rerun of the first case (same shape, new values)
   catches cached outputs; inputs are snapshotted and compared after the call (catches
   writing into inputs); a `TorchDispatchMode` tracer records every aten op the forward
   dispatches, and anything other than allocation/view ops is a hack flag (Triton
   launches bypass the dispatcher, so this catches hidden PyTorch fallbacks the static
   check missed). The candidate runs in its own namespace and never sees the reference.
   With `--expand-siblings 1` a kernel must also pass a second shape suite of the same
   variant; one failure anywhere drops the kernel everywhere.
4. *Accept*: no hack flags, and geometric-mean speedup over eager > 1x on at least one
   phase (`reward.beats_eager_on_some_phase`).
5. *Dedup* (`dedup.py`): exact duplicates after normalization, then near-duplicates
   (Jaccard >= 0.85 on token shingles) within a task; the fastest kernel of a cluster
   wins. Caps: at most 4 kernels per task, no family above 30% of the set.
6. *Format* (below), dropping rows over 8,192 tokens (thinking is trimmed first).

**Halo SFT format.** Checked against Halo's docs (`human-docs/data.md`,
`agent-docs/models/gpt-oss.md`, `jinja-templates/gpt-oss/`, repo commit `aece45c`; the
`whitehalo` 1.3.0 wheel is only the launcher). Each row:

```json
{"messages": [
   {"role": "user", "content": "<prompts.build_user_prompt(task)>"},
   {"role": "assistant", "thinking": "<teacher reasoning or plan>",
    "content": "<short plan>\n\n```python\n<verified kernel>\n```"}],
 "reasoning_effort": "medium",
 "task_id": "...", "family": "...", "teacher": "...", "reward": 2.3, "phase_speedup": {...}}
```

Recommended Halo config: `conversation_field: messages`,
`chat_template: jinja-templates/gpt-oss/gpt-oss-harmony.jinja`, `force_chat_template: true`,
`assistant_message_template: "<|start|>assistant"`, `max_length: 8192`. With that template
the `thinking` field renders as the harmony `analysis` channel and `content` as `final`,
so the model learns to reason before writing the kernel, and SFT renders prompts exactly
like the RL stage (Halo requires the harmony template for gpt-oss RL so training and
serving log-probs match). Halo's shipped SFT examples instead use
`gpt-oss-multiturn.jinja`, which **drops** `thinking` and trains an empty analysis
channel; use that only if we decide not to train reasoning. Also from Halo's gpt-oss notes:
override `router_aux_loss_coef` to 0.001 on aux-loss runs (the checkpoint ships 0.9), use a
flash backend if packing, and keep sinks live for RL.

### Size estimate

From 424 tasks x 8 samples = ~3,400 teacher calls. Guesses to replace with measured rates
after a 20-task pilot: ~75% pass static, ~35-50% of those pass every shape, ~70% of
correct ones beat eager on a phase -> ~650-900 accepted kernels; sibling expansion and
dedup leave roughly **1,000-1,500 SFT rows**. The low end of the 1-3k target is
realistic; 3k would need ~16+ samples per task, roughly doubling teacher and verification
cost, and many extra rows would be near-duplicates of the same 44 variants. Recommendation:
aim for ~1.2k, spend the saved GPU hours on RL.

## 4. RL prompt pool

`rl_pool.py` keeps tasks the current policy solves 10-90% of the time. In plain terms:
GRPO compares several answers to the same prompt; if all fail or all pass, every answer
gets the same reward, so there is nothing to learn from that prompt but it still costs
rollouts and GPU timing.

1. `modal run scripts/modal_app.py::pass_rates --model <SFT checkpoint> --k 8`: samples 8
   answers per train task with the same prompt, verifies each on `rl`-tier cases + probes
   (pass = correct, no static or dynamic hack flags; timing is not needed for pass/fail).
2. `python -m kshift.rl_pool select --rates data/rl/pass_rates.jsonl`: keeps
   1/8..7/8; with k=8 the edges are noisy, so a task whose Wilson interval overlaps the
   band is kept too; 0/8 tasks get a few exploration slots only if a task of the same
   family is in band. Output rows are Halo GRPO rows (`prompt` + `answer` = task id that
   the KernelShift environment uses to fetch reference, cases and baselines).
3. Re-measure every few hundred RL steps (the band moves as the policy improves) and on
   the base model too, to report how much SFT shifted the pool.

## 5. Baseline timing cache

Every reward needs speedup = t_eager / t_kernel per shape. Eager and `torch.compile` times
never change for a fixed GPU + software stack + shape, so they are measured once per GPU
type (`timing.build_baselines`, `modal run scripts/modal_app.py::baselines`) and looked up.

- **Protocol** (identical for baselines and candidates): seeded inputs built once; warmup
  (10 calls; 2 for `full` tier), which also absorbs Triton autotuning and `torch.compile`
  compilation; capture one call in a **CUDA graph** and time graph replays (removes Python
  and launch overhead that would otherwise dominate small decode shapes); flush L2 (256 MB
  write, untimed) before every trial; CUDA events; report the **median** of N (50 for
  `rl`, 5 for `full`) plus p10/p90 for noise monitoring. If capture fails (e.g. the eager
  MoE dispatch uses `bincount`, which has a data-dependent output size), fall back to
  timed launches and record `method`; a candidate is always compared with a baseline
  measured by the same method.
- **Key**: (stack = GPU name + compute capability + torch + triton + CUDA version,
  task_id, case, reference_sha256, impl in {eager, compile}, method). A torch/driver
  upgrade or reference edit invalidates entries automatically.
- **Dedup**: timing doesn't depend on input values, so each unique (family, cfg, dims) is
  timed once and fanned out: 950 unique combinations (744 `rl`, 206 `full`) across all
  splits.
- **Storage**: append-only JSONL per GPU (`data/timing/<gpu>.jsonl`, sharded on Modal
  then concatenated), published with the data so organizers can check rewards.
- **Drift**: before each RL run, re-time ~3% of entries; if medians moved > 5% (clocks,
  thermal, different node), rebuild the cache for that GPU.

## Contamination results

First run (2026-12-02) of the 7 family references (all splits) against KernelBench
levels 1-4, Dr. Kernel cold-start 8k + validation, and KernelBook:

| source | code items scanned | flags at Jaccard >= 0.3 | name hits |
|---|---|---|---|
| KernelBench L1-4 | 270 | 0 | none |
| Dr. Kernel cold-start 8k | 97,381 | 0 | sink 2, gpt-oss SwiGLU 22, sliding_window 21,135* |
| Dr. Kernel validation | 200 | 0 | none |
| KernelBook | 54,486 | 0 | gpt-oss SwiGLU 76, sliding_window 31 |

No near-copies or similar code (threshold lowered to 0.3 for this run; 15 min on a laptop
CPU). *The sliding_window count came from the regex also matching the word "bandwidth"
(memory bandwidth appears in most kernel prose); the regex is fixed. The few sink / SwiGLU
name hits are worth a manual look before release, but none share code with our references.
The full report goes to `data/contamination_report.json` (not committed; regenerate it).

## Known risks

- **Eager baseline is generous.** The attention reference upcasts K/V chunks to fp32 (as
  gpt-oss's `attention_ref` does) and the MXFP4 reference dequantizes the whole weight
  per call. Beating eager is easy; the per-case cap (10x) and the torch.compile bonus are
  what separate good kernels. Consider reporting speedup vs torch.compile as the headline.
- **`full`-tier eager is slow** (128k-token prefill attention: seconds per call). Fine for
  one-off baselines and SFT filtering; never put `full` cases in the RL reward loop.
- **Static filter false rejects** (e.g. a legitimate `.to()` on a tiny tensor, `os` for
  Triton env flags). Deliberately strict; review the `static:*` reject counts after the
  pilot and relax rules with evidence.
- **Tracer blind spots**: custom CUDA extensions or `ctypes` calls bypass the dispatcher
  (both are statically banned). Triton kernels that copy a precomputed answer are caught
  by the fresh-seed rerun and probes, not by the tracer.
- **Prompt drift**: SFT and RL must use the same `prompts.PROMPT_VERSION` and the same chat
  template; change both together.
- **Low effective diversity** (44 variants): watch held-out-shapes vs train gap; if SFT
  overfits, cut samples per task rather than adding near-duplicate rows.
- **Teacher terms** (see above) and **KernelBook's license** are the two legal risks.
- **Unmeasured guesses**: pass rates, acceptance rates and GPU-hour estimates below are
  estimates until the pilot runs.

## What still needs a GPU

Compute: Halo gives $200 of Modal credit per participant, usable on H100 / B200 (Modal is about
$4/h for an H100, so roughly 50 H100-hours per person). The team pools credits in one workspace.
The estimates below assumed a 96 GB card. On an 80 GB H100 the biggest cases may need shrinking,
and the pilot checks this. Triton/torch.compile compile time is CPU-bound but still bills the GPU.

| step | command | est. GPU-hours |
|---|---|---|
| 0. Pilot: verify the references run on CUDA at full size, time 20 tasks, 20-task teacher pilot | `modal run scripts/modal_app.py::pilot` (see PILOT.md) | 1-2 |
| 1. Baseline cache, all splits | `modal run scripts/modal_app.py::baselines` | 10-14 (mostly ~950 torch.compile builds + 128k eager prefill) |
| 2. SFT verification (~3.4k candidates, siblings) | `verify_sft` | 25-35 |
| 3. Pass rates on SFT checkpoint (424 x 8), re-run 2-3x during RL | `pass_rates` | 6-8 each, ~20-25 total |
| **data side total** | | **~55-75 of the ~200** |

Also needed before step 2: use one GPU type for everything (default `KS_GPU=H100`) and pin torch /
triton to exactly the versions the RL reward environment uses (`scripts/modal_app.py`). The data
side (~55-75 H100-hours, about $220-300) is more than one person's $200, so it needs pooled credits.
