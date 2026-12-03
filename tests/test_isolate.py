from kshift.isolate import IsolatedVerifier
from tests.test_verify_reward import TORCH_FALLBACK, _shrink

HANG = '''
import torch.nn as nn
class ModelNew(nn.Module):
    def __init__(self, cfg): super().__init__()
    def forward(self, *a):
        while True: pass
'''
CRASH = '''
import os, torch.nn as nn
class ModelNew(nn.Module):
    def __init__(self, cfg): super().__init__()
    def forward(self, *a):
        os._exit(3)
'''


def test_isolated_verifier_contains_hangs_and_crashes(one_task_per_family):
    t = _shrink(one_task_per_family["rmsnorm_residual"])
    with IsolatedVerifier(device="cpu", timeout_s=5) as iv:
        # normal result comes back intact (cheat is flagged, cases are CaseResult objects)
        vr = iv.verify(t, TORCH_FALLBACK, tiers=("rl",))
        assert not vr.ok and any(f.startswith("torch_op:") for f in vr.hack_flags)
        assert vr.cases and vr.cases[0].correct
        # infinite loop -> timeout, worker replaced
        vr = iv.verify(t, HANG, tiers=("rl",))
        assert not vr.ok and vr.error.startswith("timeout")
        # hard crash -> reported, worker replaced
        vr = iv.verify(t, CRASH, tiers=("rl",))
        assert not vr.ok and vr.error == "worker crashed"
        assert iv.restarts == 2
        # and the next candidate still runs normally
        vr = iv.verify(t, TORCH_FALLBACK, tiers=("rl",))
        assert vr.cases and vr.cases[0].correct
