# KernelShift: pilot results and go/no-go (updated 2026-12-04)

**Question:** can we post-train gpt-oss-20b to write fast Triton kernels for gpt-oss's decode and
prefill ops by Dec 10, within our credits?

**Short answer: yes, with DeepSeek-V3.2 as the teacher.** The test bench works and is cheap. Our
first teacher (gpt-oss-120b) couldn't write attention kernels, but in a 5-model bake-off,
DeepSeek-V3.2 wrote working, fast attention kernels for both decode and prefill. The remaining
risk is whether SFT lifts our 20B model enough for RL to have signal. That's the next thing we measure.

## 1. Test bench (1x H100 80GB, Modal)

| Check | Result |
|---|---|
| References, timing, memory, anti-cheat | 78/78 cases run; 32k-token prefill and 131k-KV decode fit; a real kernel scores 4.1; both cheats caught |
| Baseline cache | ~1 H100-hour (we had guessed 10-14) |

## 2. Teacher bake-off (same 20 tasks, all 6 families, one retry with the compiler error)

| Teacher | Pass after retry | Attention (of 8) | Cost | Families passed |
|---|---|---|---|---|
| **DeepSeek-V3.2** (MIT) | **6/20 (30%)** | **3** | **$0.09** | attention decode, attention prefill, RMSNorm |
| Inkling (thinking capped) | 4/20 first try; retry cut off by our key limit | 2 so far | $0.49 | attention prefill, RMSNorm |
| Qwen3-Coder | 2/20 | 0 | $0.14 | RMSNorm |
| gpt-oss-120b | 2/16 | 0 | ~$0.15 | RMSNorm, RoPE |
| Kimi K2.7-code | incomplete (key limit) | - | $0.55 | - |

Our rule, set before the bake-off: switch teachers only if attention passes >= 3/8 and >= 25% overall.
DeepSeek-V3.2 is the only model that met it. Its kernels are fast: prefill attention reward 9.0,
decode attention 4.0 and 2.0, RMSNorm 3.4-3.9 (reward = speedup over eager PyTorch).

**Rules check:** the Halo terms don't limit teacher models. They require that we list every
model and version used and respect each model's license (DeepSeek-V3.2 is MIT, so the data is
publishable). Still to do: check the gpt-oss track's own Track Rules on the submission platform.

## 3. Our model before training (gpt-oss-20b, 20 tasks x 8 tries)

0/160 (v1 prompt), 0/160 (v2, low thinking), **1/160** (v2, medium thinking). Almost every
failure is a Triton compile error: the model uses Triton features that don't exist. That
gives a clear "before" number. It also means RL can't start from the base model: SFT has to come first.

## 4. Plan for the remaining days

| Day | Step | Cost |
|---|---|---|
| Dec 4-5 | DeepSeek writes 424 tasks x 8 samples + one retry; GPU-verify them | ~$10-12 OpenRouter, a few H100-hours |
| Dec 5 | Expect roughly 1,000 verified kernels across families, including attention; build the SFT set | CPU |
| Dec 6 | SFT gpt-oss-20b with Halo; re-measure pass rate (go/no-go for RL: >= 10% on some families) | H100 / B200 hours |
| Dec 7-8 | GRPO on the tasks with a 10-90% pass rate | bulk of the Modal credit |
| Dec 9-10 | Held-out eval (before vs after), write-up, submit | small |

**Main risks:**
- 20 tasks is a small sample: DeepSeek's real pass rate could be anywhere from about 15% to 50%.
- SFT may not lift attention enough for RL to work. If so, we submit the SFT result plus the bench.

**Open team decisions:**
- Score MXFP4 (or every family) against torch.compile instead of eager. Eager is so weak on MXFP4 that a kernel can hit the 10x cap just by matching torch.compile.
- Pool the Halo Modal credit into one workspace.

## Spend so far

- Modal: about $18-20 of Simran's own free $30. No Halo credit used yet.
- OpenRouter (Halo credit): about $5 of $15.

Reports are in `data/pilot/` and `data/bakeoff/` (local). Code: github.com/Simranbhagat/kernelshift-data.
