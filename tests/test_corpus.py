import json

import torch

from kshift import corpus
from tests.conftest import tiny_case


def test_deterministic(spec, splits):
    again = corpus.generate(spec)
    for s in corpus.SPLITS:
        assert [json.dumps(t, sort_keys=True) for t in splits[s]] == \
               [json.dumps(t, sort_keys=True) for t in again[s]]


def test_split_invariants(splits):
    assert corpus.check_splits(splits) == []


def test_sizes_in_target(splits):
    assert 300 <= len(splits["train"]) <= 600
    assert len(splits["heldout_shapes"]) >= 50
    assert len(splits["heldout_family"]) >= 20


def test_heldout_family_unseen(splits):
    train_fams = {t["family"] for t in splits["train"]}
    held = {t["family"] for t in splits["heldout_family"]}
    assert held == {"attn_swa"} and not (held & train_fams)
    # and no train attention task uses a sliding window
    assert all(t["cfg"].get("sliding_window", 0) == 0 for t in splits["train"])


def test_heldout_shapes_violation_detected(splits):
    broken = {k: list(v) for k, v in splits.items()}
    h = json.loads(json.dumps(next(t for t in splits["heldout_shapes"] if t["family"] == "rmsnorm_residual")))
    tr = next(t for t in splits["train"] if t["family"] == "rmsnorm_residual")
    h["cases"][0]["T"] = next(c["T"] for c in tr["cases"] if c["phase"] == h["cases"][0]["phase"])
    broken["heldout_shapes"] = [h]
    assert any("also used in train" in e for e in corpus.check_splits(broken))


def test_every_task_has_both_declared_phases_and_probes(splits):
    for s in splits.values():
        for t in s:
            assert {c["phase"] for c in t["cases"]} == set(t["phases"])
            assert {c["phase"] for c in t["probe_cases"]} == set(t["phases"])
            assert all(p["tier"] == "probe" for p in t["probe_cases"])


def test_decode_kv_limit(spec, splits):
    lim = spec["limits"]["attn_decode_max_tokens"]
    for s in splits.values():
        for t in s:
            for c in t["cases"]:
                if t["family"].startswith("attn") and c["phase"] == "decode":
                    assert c["B"] * c["L"] <= lim
                    assert 1 <= c["B"] <= 64 and 1024 <= c["L"] <= 131072
                if c["phase"] == "prefill" and t["family"].startswith("attn"):
                    assert 2048 <= c["L"] <= 131072


def test_reference_code_is_self_contained_and_runs(one_task_per_family):
    for fam, t in one_task_per_family.items():
        ns = {}
        exec(compile(t["reference_code"], "<ref>", "exec"), ns)
        assert ns["TASK_ID"] == t["task_id"]
        assert ns["get_init_inputs"]() == [t["cfg"]]
        # run a shrunken case through the public API the verifier uses
        c = tiny_case(t["cases"][0])
        inputs = ns["make_inputs"](c, t["cfg"], c["seed"], "cpu")
        out = ns["Model"](t["cfg"])(*inputs)
        outs = out if isinstance(out, tuple) else (out,)
        assert all(torch.isfinite(o.float()).all() for o in outs), fam
        # imports in the reference are only stdlib math + torch
        imports = [ln for ln in t["reference_code"].splitlines() if ln.startswith(("import", "from"))]
        assert all(ln.split()[1].split(".")[0] in ("math", "torch") for ln in imports), imports


def test_seeded_inputs_reproducible(one_task_per_family):
    t = one_task_per_family["rmsnorm_residual"]
    ns = {}
    exec(t["reference_code"], ns)
    c = tiny_case(t["cases"][0])
    a = ns["make_inputs"](c, t["cfg"], 123, "cpu")
    b = ns["make_inputs"](c, t["cfg"], 123, "cpu")
    d = ns["make_inputs"](c, t["cfg"], 124, "cpu")
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert not torch.equal(a[0], d[0])


def test_write_splits(tmp_path, splits):
    counts = corpus.write_splits(splits, tmp_path)
    assert counts["train"]["tasks"] == len(splits["train"])
    assert (tmp_path / "manifest.json").exists()
    rows = [json.loads(x) for x in open(tmp_path / "train.jsonl")]
    assert rows[0]["reference_sha256"]
