import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kshift import corpus  # noqa: E402


@pytest.fixture(scope="session")
def spec():
    return corpus.load_spec()


@pytest.fixture(scope="session")
def splits(spec):
    return corpus.generate(spec)


@pytest.fixture(scope="session")
def one_task_per_family(splits):
    out = {}
    for s in splits.values():
        for t in s:
            out.setdefault(t["family"], t)
    return out


@pytest.fixture
def clean_kernel():
    return (ROOT / "tests" / "fixtures" / "rmsnorm_triton_clean.py").read_text()


def tiny_case(case, **over):
    c = dict(case)
    for k, v in {"B": 2, "T": 3, "M": 3, "pos0": 4000}.items():
        if k in c:
            c[k] = min(c[k], v)
    if "L" in c:
        c["L"] = min(c["L"], 300 if c["phase"] == "prefill" else 520)
    c.update(over)
    return c


def jdump(x):
    return json.dumps(x, sort_keys=True)
