"""Contamination check: our tasks / SFT kernels vs public kernel datasets.

    python -m kshift.contamination fetch            # downloads the 'contam' sources (see spec/sources.yaml)
    python -m kshift.contamination check --ours data/tasks/*.jsonl [data/sft/halo_sft.jsonl] \
        --report data/contamination_report.json

Two signals, reported per (our item, public item) pair:
  1. near-duplicate code: Jaccard similarity of 7-token shingles after normalization
     (comments/docstrings stripped, identifiers -> ID, numbers -> NUM). MinHash-LSH finds
     candidates, exact Jaccard confirms. Threshold 0.5 = flag, 0.8 = near-copy.
  2. name match: distinctive op names (sinks, mxfp4, yarn, swiglu-clamp, ...) appearing in a
     public item's identifiers/text. Overlap of a *name* is not contamination by itself, it
     tells us which public items to eyeball.

Public files are untrusted data: we only read parquet columns as strings; nothing is executed.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

import yaml

from kshift.dedup import LSHIndex, jaccard, minhash, shingles

ROOT = Path(__file__).resolve().parent.parent
EXT = ROOT / "data" / "external"

DISTINCTIVE_NAMES = {
    "sink": r"\battn(?:ention)?_?sinks?\b|\bsinks\b|\bs_aux\b",
    "mxfp4": r"\bmxfp4\b|\bfp4_values\b|\be2m1\b",
    "yarn": r"\byarn\b|\bntk_alpha\b|\bntk_beta\b",
    "gptoss_swiglu": r"swiglu_limit|1\.702|x_linear\s*\+\s*1",
    "gpt_oss": r"gpt[-_]?oss",
    "sliding_window": r"\bsliding_window\b|\bwindow_size\b",
    "fused_add_rmsnorm": r"fused_add_rms_?norm|add_rms_?norm|residual.*rms_?norm",
    "moe_align": r"moe_align|sorted_token_ids|expert_offsets",
}
CODE_MIN_CHARS = 200


def _hf_url(repo: str, rev: str, fname: str) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{fname}"


def fetch(names: list[str] | None = None, include_large: bool = False):
    spec = yaml.safe_load(open(ROOT / "spec" / "sources.yaml"))["sources"]
    for name, s in spec.items():
        if s.get("use") not in ("contam", "train") or "files" not in s:
            continue
        if names and name not in names:
            continue
        if name == "drkernel-rl-data" and not include_large:
            print(f"skip {name} (418 MB; pass --include-large)", file=sys.stderr)
            continue
        repo = s["url"].split("/datasets/")[1]
        for fname in s["files"]:
            dst = EXT / name / Path(fname).name
            if dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            print(f"fetch {repo}@{s['revision']} {fname}", file=sys.stderr)
            urllib.request.urlretrieve(_hf_url(repo, s["revision"], fname), dst)


def iter_public_items(name: str):
    """Yield (item_id, text) for every string cell that looks like code."""
    import pyarrow.parquet as pq

    for f in sorted((EXT / name).glob("*.parquet")):
        pf = pq.ParquetFile(f)
        for bi, batch in enumerate(pf.iter_batches(batch_size=512)):
            cols = batch.to_pydict()
            n = batch.num_rows
            for i in range(n):
                for col, vals in cols.items():
                    for j, text in enumerate(_strings(vals[i])):
                        if len(text) >= CODE_MIN_CHARS and ("torch" in text or "triton" in text or "__global__" in text):
                            yield f"{name}:{f.name}:{bi * 512 + i}:{col}:{j}", text


def _strings(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, dict):
        for x in v.values():
            yield from _strings(x)
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from _strings(x)


_FENCE = re.compile(r"```(?:python|py|cuda|cpp)?\s*\n(.*?)```", re.S)


def code_segments(text: str) -> list[str]:
    segs = _FENCE.findall(text)
    return segs if segs else [text]


def our_items(paths: list[str]):
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            if "reference_code" in r:  # task
                # compare only the family part (the generated task block is ours by construction)
                yield r["task_id"], r["reference_code"].split("# KernelShift task block")[0]
            elif "messages" in r:  # SFT row: compare the assistant's code
                for seg in code_segments(r["messages"][-1]["content"]):
                    yield f"sft:{r.get('task_id')}", seg


def names_in(text: str) -> set[str]:
    t = text.lower()
    return {k for k, rx in DISTINCTIVE_NAMES.items() if re.search(rx, t)}


def check(ours_paths: list[str], sources: list[str], flag: float = 0.5, near_copy: float = 0.8,
          max_public: int | None = None) -> dict:
    ours = {}
    for oid, code in our_items(ours_paths):
        ours.setdefault(oid, code)  # tasks of one family share a source; keep one per id
    uniq: dict[str, list[str]] = {}
    for oid, code in ours.items():
        uniq.setdefault(code, []).append(oid)
    index = LSHIndex(bands=32)  # 2 rows/band: catches Jaccard down to ~0.3
    sh_ours = {}
    for k, (code, ids) in enumerate(uniq.items()):
        sh = shingles(code)
        sh_ours[k] = (sh, ids, names_in(code))
        index.add(k, minhash(sh))
    report = {"sources": {}, "flags": [], "params": {"flag": flag, "near_copy": near_copy}}
    for src in sources:
        n = hits = 0
        name_hits: dict[str, int] = {}
        for pid, text in iter_public_items(src):
            n += 1
            if max_public and n > max_public:
                break
            pnames = names_in(text)
            for nm in pnames:
                name_hits[nm] = name_hits.get(nm, 0) + 1
            for seg in code_segments(text):
                sh = shingles(seg)
                if len(sh) < 5:
                    continue
                for k in index.query(minhash(sh)):
                    osh, ids, onames = sh_ours[k]
                    j = jaccard(osh, sh)
                    if j >= flag:
                        hits += 1
                        report["flags"].append({
                            "ours": ids[:3], "n_ours": len(ids), "public": pid, "jaccard": round(j, 3),
                            "level": "near_copy" if j >= near_copy else "similar",
                            "shared_names": sorted(onames & pnames),
                            "public_snippet": seg[:300]})
        report["sources"][src] = {"items_scanned": n, "code_flags": hits, "name_hits": name_hits}
    report["summary"] = {
        "our_unique_sources": len(uniq),
        "near_copies": sum(f["level"] == "near_copy" for f in report["flags"]),
        "similar": sum(f["level"] == "similar" for f in report["flags"]),
    }
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--only", nargs="*")
    f.add_argument("--include-large", action="store_true")
    c = sub.add_parser("check")
    c.add_argument("--ours", nargs="+", required=True)
    c.add_argument("--sources", nargs="*", default=None)
    c.add_argument("--report", default=str(ROOT / "data" / "contamination_report.json"))
    c.add_argument("--flag", type=float, default=0.5)
    c.add_argument("--max-public", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        fetch(a.only, a.include_large)
        return
    sources = a.sources or sorted(p.name for p in EXT.iterdir() if p.is_dir() and any(p.glob("*.parquet")))
    rep = check(a.ours, sources, flag=a.flag, max_public=a.max_public)
    Path(a.report).write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps({"summary": rep["summary"], "sources": rep["sources"]}, indent=2))
    if rep["summary"]["near_copies"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
