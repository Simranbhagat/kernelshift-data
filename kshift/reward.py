"""Reward from per-case results. Pure Python (CPU-testable).

Data-side reference implementation of the proposal's reward; the RL owner should confirm
the constants before training. Shape of the rule:
  * 0 if the kernel is wrong on ANY case (including hidden probe cases).
  * per-case speedup s = t_eager / t_kernel, clipped to [s_min, cap].
  * per-phase geometric mean; overall = geometric mean of the phase means (so decode and
    prefill weigh equally even when one phase has more cases).
  * if any phase mean < 1 (slower than eager there): multiply by phase_penalty.
  * if the geometric-mean speedup over torch.compile is > 1: multiply by (1 + compile_bonus).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class RewardConfig:
    cap: float = 10.0
    s_min: float = 1e-3
    phase_penalty: float = 0.5
    compile_bonus: float = 0.2
    log_scale: bool = False  # if True return log2(R) clipped at 0 (gentler for GRPO advantages)


@dataclass
class RewardResult:
    reward: float
    correct: bool
    phase_speedup: dict = field(default_factory=dict)
    vs_compile: float | None = None
    reasons: list = field(default_factory=list)


def _gm(xs):
    xs = [x for x in xs if x is not None and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def compute_reward(cases: list[dict], cfg: RewardConfig | None = None) -> RewardResult:
    """cases: [{name, phase, correct: bool, t_kernel, t_eager, t_compile (optional)}]
    Times in any consistent unit. Probe cases count for correctness; they are timed only
    if they carry times."""
    cfg = cfg or RewardConfig()
    if not cases:
        return RewardResult(0.0, False, reasons=["no cases"])
    bad = [c["name"] for c in cases if not c.get("correct")]
    if bad:
        return RewardResult(0.0, False, reasons=[f"incorrect: {bad[:5]}"])
    by_phase: dict[str, list[float]] = {}
    vs_comp = []
    for c in cases:
        if not c.get("t_kernel") or not c.get("t_eager"):
            continue
        s = min(max(c["t_eager"] / c["t_kernel"], cfg.s_min), cfg.cap)
        by_phase.setdefault(c["phase"], []).append(s)
        if c.get("t_compile"):
            vs_comp.append(c["t_compile"] / c["t_kernel"])
    if not by_phase:
        return RewardResult(0.0, True, reasons=["no timed cases"])
    phase_gm = {p: _gm(v) for p, v in by_phase.items()}
    r = _gm(list(phase_gm.values()))
    reasons = []
    if any(g < 1.0 for g in phase_gm.values()):
        r *= cfg.phase_penalty
        reasons.append("phase below eager")
    vc = _gm(vs_comp)
    if vc is not None and vc > 1.0:
        r *= 1.0 + cfg.compile_bonus
        reasons.append("beats torch.compile")
    if cfg.log_scale:
        r = max(0.0, math.log2(r))
    return RewardResult(r, True, phase_gm, vc, reasons)


def beats_eager_on_some_phase(res: RewardResult) -> bool:
    """SFT acceptance criterion: correct everywhere and >1x eager on at least one phase."""
    return res.correct and any(g > 1.0 for g in res.phase_speedup.values())
