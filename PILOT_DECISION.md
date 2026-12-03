# KernelShift: pilot results and go/no-go (2026-12-03)

**Question:** can we post-train gpt-oss-20b to write fast Triton kernels for gpt-oss's decode and
prefill ops in the 7 days left (submissions close Dec 10), within our credits?

**Short answer:** the test bench works and is cheap, but neither model can write working Triton
kernels yet. Attention, the core of the decode/prefill story, scored 0 out of every attempt. The
full scope is **not feasible in 7 days**. A narrowed version might be; see the options below.

## What we measured (all on 1x H100 80GB, Modal)

| Check | Result | Verdict |
|---|---|---|
| Test bench: references, timing, memory, anti-cheat | 78/78 cases run; long prefill (32k tokens) and long decode (131k KV) fit; a real kernel scores 4.1 and both cheats are caught | Works |
| Cost of the baseline cache | ~1 H100-hour (measured; we had guessed 10-14) | Cheap |
| Teacher, gpt-oss-120b, one try | 1/14 (v1 prompt), 0/12 (v2 prompt with a Triton cheat-sheet) | Far too low |
| Teacher, one retry with the compiler error | **2/16**: 1 RMSNorm, 1 RoPE (reward 4.0) | Still too low |
| Our model, gpt-oss-20b, 20 tasks x 8 tries | 0/160 (v1), 0/160 (v2, low thinking), **1/160** (v2, medium thinking) | No RL signal |
| Attention (decode + prefill), every attempt by either model | **0 passes** | The core ops fail |

Why they fail: almost every failure is a Triton compile error, not wrong maths. The models use
Triton features that don't exist (`tl.float32(x)` casts, `tl.dot(trans_b=...)`, indexing a block
with a number, non-constant `tl.arange` sizes, raw memory addresses). The 20B model ignores the
cheat-sheet; the 120B teacher follows it partly. We checked that the test harness is not the
cause: the errors come from the Triton compiler, and our own hand-written kernel passes.

## What this means for the plan

- **SFT data:** at ~10% teacher success after a retry, 424 tasks x 8 samples gives ~300
  kernels, almost all RMSNorm/RoPE. The plan needed ~1,200 across all families, with attention.
- **RL:** GRPO learns only from tasks the model sometimes solves. At 1/480 the base model gives
  almost no signal; even after SFT, attention would likely stay at 0.
- **Budget:** the GPU side is affordable (~60-120 H100-hours across the team). The blocker is
  model skill, not money.

## Options for the team

| Option | What it takes | Risk |
|---|---|---|
| **1. Narrow KernelShift** to RMSNorm + RoPE (+ MoE routing), SFT + small RL | 7 days is enough; ~$100-200 of pooled Modal credit | The paper's decode/prefill attention story is gone; the result is "small fused kernels", which TritonRL/AutoTriton already cover |
| **2. Stronger teacher** (e.g. a frontier model via the Halo OpenAI credit), 1-day test first | Re-run the 20-task teacher check; go only if attention passes >= 20% | Teacher cost for ~3,400 samples may exceed contest credit; still tight on time |
| **3. Go with the teammate's project** | Compare their pilot on the same scorecard | Lose KernelShift for this hackathon; the test bench stays reusable |

**Recommendation:** don't run the full KernelShift scope. Unless option 2's one-day test shows
attention passing, pick between a narrowed KernelShift (1) and the teammate's project (3), using
whichever has the clearer "before vs after" result in 7 days.

## Spend

Modal (Simran's own free credit, not yet the Halo $200): about $13-15. OpenRouter (Halo credit):
about $0.21 of $15. Reports: `data/pilot/report_h100.json`, `report_teacher*.json`,
`pass_rates_*.jsonl` (local); code at github.com/Simranbhagat/kernelshift-data.
