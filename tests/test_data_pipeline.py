import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kshift import contamination, rl_pool, sft, teacher
from kshift.dedup import dedup, exact_hash, jaccard, shingles
from kshift.prompts import build_user_prompt, extract_code


# ----------------------------------------------------------------------------- dedup
def test_dedup_renamed_identifiers_are_duplicates(clean_kernel):
    renamed = clean_kernel.replace("_add_rmsnorm_kernel", "my_k").replace("hf", "acc").replace("BLOCK", "BS")
    commented = "# a comment\n" + clean_kernel.replace("    row = tl.program_id(0)", "    row = tl.program_id(0)  # row")
    assert exact_hash(clean_kernel) == exact_hash(renamed) == exact_hash(commented)
    rows = [{"task_id": "t", "code": clean_kernel, "score": 1.0},
            {"task_id": "t", "code": renamed, "score": 2.0},
            {"task_id": "u", "code": clean_kernel, "score": 1.0}]
    kept = dedup(rows)
    assert len(kept) == 2 and {r["task_id"] for r in kept} == {"t", "u"}
    assert next(r for r in kept if r["task_id"] == "t")["score"] == 2.0  # best score kept


def test_dedup_keeps_different_kernels(clean_kernel):
    other = clean_kernel.replace("var = tl.sum(hf * hf, axis=0) / H",
                                 "var = tl.sum(hf * hf, axis=0) / H\n    var = tl.maximum(var, 0.0)\n"
                                 "    pid1 = tl.program_id(1)\n    acc2 = tl.zeros([BLOCK], dtype=tl.float32)")
    assert jaccard(shingles(clean_kernel), shingles(other)) < 0.95
    assert len(dedup([{"task_id": "t", "code": clean_kernel}, {"task_id": "t", "code": other}],
                     threshold=0.95, score_key=None)) == 2


# ----------------------------------------------------------------------------- prompts
def test_prompt_and_extract(one_task_per_family, clean_kernel):
    t = one_task_per_family["moe_route"]
    p = build_user_prompt(t)
    assert "class ModelNew" in p and t["reference_code"].strip()[:50] in p
    assert all(c["name"].split("_")[0] in p for c in t["cases"])
    assert not any(str(pc["seed"]) in p for pc in t["probe_cases"])  # probes stay hidden
    ans = f"plan...\n```python\nx=1\n```\nfinal:\n```python\n{clean_kernel}```"
    assert extract_code(ans).startswith("import torch")
    assert extract_code("no code") is None


# ----------------------------------------------------------------------------- sft stages
def _raw(task, code, **kw):
    return {"task_id": task["task_id"], "family": task["family"], "sample_idx": 0, "teacher": "t/x",
            "text": f"Plan: fuse add+norm.\n```python\n{code}```", "code": None, **kw}


def test_stage_static(splits, clean_kernel):
    t = next(x for x in splits["train"] if x["family"] == "rmsnorm_residual")
    held = splits["heldout_family"][0]
    tasks = {x["task_id"]: x for s in splits.values() for x in s}
    rows = [_raw(t, clean_kernel), _raw(t, "import torch\nclass ModelNew: pass\n"),
            _raw(t, "", error="HTTP 429"), _raw(held, clean_kernel)]
    out, why = sft.stage_static(rows, tasks)
    assert len(out) == 1 and out[0]["plan"].startswith("Plan")
    assert why["api_error"] == 1 and why["not_train_task"] == 1 and why["static:no_triton"] == 1


def _verified(task_id, family, code, ok=True, dec=(1.0, 2.0), pre=(1.0, 0.8), sample=0, sib=None):
    return {"task_id": task_id, "family": family, "teacher": "t/x", "sample_idx": sample, "code": code,
            "plan": "p", "ok": ok, "sibling_of": sib,
            "cases": [{"name": "d", "phase": "decode", "correct": ok, "t_kernel": dec[0], "t_eager": dec[1]},
                      {"name": "p", "phase": "prefill", "correct": ok, "t_kernel": pre[0], "t_eager": pre[1]}]}


def test_stage_select_rules(clean_kernel):
    k2 = clean_kernel.replace("tl.rsqrt(var + eps)", "1.0 / tl.sqrt(var + eps)") + "\n# variant\nX_UNUSED = 1\n"
    rows = [
        _verified("a", "rmsnorm_residual", clean_kernel),                          # accept
        _verified("a", "rmsnorm_residual", clean_kernel, sample=1),                # exact dup -> drop
        _verified("b", "rmsnorm_residual", k2, dec=(1, 0.5), pre=(1, 0.9)),         # slower both phases
        _verified("c", "rmsnorm_residual", k2, sample=2),                          # accept
        _verified("c2", "rmsnorm_residual", k2, ok=False, sample=2, sib="c"),      # sibling failed -> drops c too
    ]
    out, why = sft.stage_select(rows, max_family_share=1.0)
    assert [r["task_id"] for r in out] == ["a"]
    assert why["no_phase_beats_eager"] == 1 and why["near_duplicate"] == 1


def test_stage_format_harmony(splits, clean_kernel):
    t = next(x for x in splits["train"] if x["family"] == "rmsnorm_residual")
    tasks = {t["task_id"]: t}
    r = dict(_verified(t["task_id"], t["family"], clean_kernel), score=2.0, reasoning="think " * 50)
    out, why = sft.stage_format([r], tasks)
    row = out[0]
    msgs = row["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[1]["thinking"].startswith("think")
    assert extract_code(msgs[1]["content"]).strip() == clean_kernel.strip()
    text = sft.render_harmony_preview(msgs)
    assert "<|channel|>analysis<|message|>think" in text and text.endswith("<|return|>")
    json.dumps(row)  # serializable
    # too-long rows: thinking dropped first, then the row
    out2, why2 = sft.stage_format([dict(r, reasoning="x" * 30000)], tasks, max_tokens=4000)
    assert "thinking" not in out2[0]["messages"][1] and why2["thinking_dropped_for_length"] == 1
    out3, _ = sft.stage_format([r], tasks, max_tokens=100)
    assert out3 == []


# ----------------------------------------------------------------------------- rl pool
def test_rl_pool_band():
    rates = [{"task_id": f"t{i}", "family": "f" if i < 8 else "g", "passes": i, "n": 8} for i in range(9)]
    rates.append({"task_id": "z", "family": "g", "passes": 0, "n": 8})
    kept, stats = rl_pool.select(rates, lo=0.1, hi=0.9, max_zero_share=1.0)
    ids = {r["task_id"] for r in kept}
    assert {"t1", "t2", "t3", "t4", "t5", "t6", "t7"} <= ids
    assert "t8" not in ids  # 8/8 too easy
    assert "t0" in ids  # 0/8 but family f has in-band tasks -> exploration slot
    assert "z" not in ids  # family g has no in-band task
    assert stats["too_easy"] == 1


def test_rl_pool_rows_and_heldout_guard(splits, tmp_path):
    t = splits["train"][0]
    rows = rl_pool.to_halo_grpo_rows([{"task_id": t["task_id"], "pass_rate": 0.5}], {t["task_id"]: t})
    assert rows[0]["answer"] == t["task_id"] and rows[0]["prompt"][0]["role"] == "user"
    held = tmp_path / "held.jsonl"
    held.write_text(json.dumps(splits["heldout_family"][0]) + "\n")
    rates = tmp_path / "r.jsonl"
    rates.write_text(json.dumps({"task_id": "x", "family": "f", "passes": 1, "n": 2}) + "\n")
    with pytest.raises(SystemExit):
        rl_pool.main(["select", "--rates", str(rates), "--tasks", str(held), "--out", str(tmp_path / "o")])


# ----------------------------------------------------------------------------- teacher
def test_teacher_never_writes_key(monkeypatch, tmp_path, splits, clean_kernel):
    secret = "sk-or-TEST-SECRET-123"
    monkeypatch.setenv("OPENROUTER_API_KEY", secret)
    tasks = tmp_path / "train.jsonl"
    tasks.write_text("".join(json.dumps(t) + "\n" for t in splits["train"][:2]))
    monkeypatch.setattr(teacher, "call_openrouter", lambda *a, **k: {
        "text": f"plan\n```python\n{clean_kernel}```", "usage": {"total_tokens": 1}, "latency_s": 0.1})
    out = tmp_path / "raw.jsonl"
    teacher.main(["--tasks", str(tasks), "--model", "x/y", "--samples", "2", "--out", str(out), "--workers", "2"])
    body = out.read_text()
    assert secret not in body and len(body.splitlines()) == 4
    assert json.loads(body.splitlines()[0])["code"].startswith("import torch")
    # resumable: rerun makes no new requests
    teacher.main(["--tasks", str(tasks), "--model", "x/y", "--samples", "2", "--out", str(out)])
    assert len(out.read_text().splitlines()) == 4


def test_teacher_refuses_heldout(tmp_path, splits):
    p = tmp_path / "h.jsonl"
    p.write_text(json.dumps(splits["heldout_shapes"][0]) + "\n")
    with pytest.raises(SystemExit):
        teacher.load_tasks(p)


def test_teacher_missing_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        teacher._key()


# ----------------------------------------------------------------------------- contamination
def test_contamination_flags_near_copy(tmp_path, monkeypatch, splits):
    t = next(x for x in splits["train"] if x["family"] == "attn_decode")
    fam_src = t["reference_code"].split("# KernelShift task block")[0]
    near = fam_src.replace("logits", "scores_").replace("# ", "## ")
    unrelated = "import torch\n" + "\n".join(f"def f{i}(x):\n    return torch.relu(x) * {i}" for i in range(40))
    ext = tmp_path / "external" / "fakebench"
    ext.mkdir(parents=True)
    pq.write_table(pa.table({"code": [near, unrelated], "msg": [[{"content": "x"}], [{"content": "y"}]]}),
                   ext / "a.parquet")
    monkeypatch.setattr(contamination, "EXT", tmp_path / "external")
    ours = tmp_path / "ours.jsonl"
    ours.write_text(json.dumps(t) + "\n")
    rep = contamination.check([str(ours)], ["fakebench"])
    assert rep["summary"]["near_copies"] == 1
    flag = rep["flags"][0]
    assert flag["public"].startswith("fakebench:a.parquet:0:code") and "sink" in flag["shared_names"]


def test_timing_cache_reads_all_shards_from_glob(tmp_path):
    # `baselines` writes one file per shard; SFT verification must see all of them.
    import pytest

    from kshift.timing import TimingCache, TimingStat

    for i in range(2):
        TimingCache(tmp_path / f"gpu.shard{i}.jsonl").put(
            "stackA", f"task{i}", "c", "sha", "eager", TimingStat(1.0 + i, 1.0, 1.0, 5, "cuda_graph"))
    merged = TimingCache(str(tmp_path / "*.jsonl"))
    assert len(merged) == 2
    assert merged.get("stackA", "task1", "c", "sha", "eager", "cuda_graph")["median_ms"] == 2.0
    with pytest.raises(ValueError):
        merged.put("stackA", "x", "c", "sha", "eager", TimingStat(1, 1, 1, 1, "cuda_graph"))
