"""Code normalization, near-duplicate detection (MinHash over token shingles).

Used twice: (1) dedup SFT kernels, (2) contamination check vs public datasets.
Pure Python + hashlib; no extra deps.
"""
from __future__ import annotations

import ast
import hashlib
import io
import keyword
import re
import tokenize

_NUM_PERM = 64
_P = (1 << 61) - 1
_rng_state = 0x9E3779B97F4A7C15
_PERMS = []
for i in range(_NUM_PERM):
    _rng_state = (_rng_state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
    a = (_rng_state >> 3) % _P or 1
    _rng_state = (_rng_state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
    _PERMS.append((a, (_rng_state >> 3) % _P))


def strip_comments_docstrings(src: str) -> str:
    try:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Module, ast.AsyncFunctionDef)):
                body = node.body
                if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                        and isinstance(body[0].value.value, str):
                    node.body = body[1:] or [ast.Pass()]
        return ast.unparse(tree)  # also drops comments and normalizes whitespace
    except SyntaxError:
        return re.sub(r"#.*", "", src)


def tokens(src: str, rename_identifiers: bool = True) -> list[str]:
    """Token stream with identifiers -> ID (keeps keywords, attributes of tl/triton/torch)."""
    src = strip_comments_docstrings(src)
    out: list[str] = []
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    except (tokenize.TokenError, IndentationError):
        return src.split()
    prev = ""
    for t in toks:
        if t.type in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
                      tokenize.COMMENT, tokenize.ENDMARKER):
            continue
        s = t.string
        if t.type == tokenize.NAME and rename_identifiers and not keyword.iskeyword(s) \
                and prev != "." and s not in ("tl", "triton", "torch", "nn", "F", "self"):
            s = "ID"
        elif t.type == tokenize.NUMBER:
            s = "NUM"
        elif t.type == tokenize.STRING:
            s = "STR"
        out.append(s)
        prev = t.string
    return out


def exact_hash(src: str) -> str:
    return hashlib.sha256(" ".join(tokens(src)).encode()).hexdigest()


def shingles(src: str, k: int = 7) -> set[int]:
    toks = tokens(src)
    if len(toks) < k:
        return {int.from_bytes(hashlib.blake2b(" ".join(toks).encode(), digest_size=8).digest(), "little")} if toks else set()
    return {int.from_bytes(hashlib.blake2b(" ".join(toks[i:i + k]).encode(), digest_size=8).digest(), "little")
            for i in range(len(toks) - k + 1)}


def minhash(sh: set[int]) -> tuple[int, ...]:
    if not sh:
        return tuple([_P] * _NUM_PERM)
    return tuple(min((a * x + b) % _P for x in sh) for a, b in _PERMS)


def jaccard_est(m1, m2) -> float:
    return sum(x == y for x, y in zip(m1, m2)) / len(m1)


def jaccard(s1: set, s2: set) -> float:
    return len(s1 & s2) / len(s1 | s2) if (s1 or s2) else 1.0


class LSHIndex:
    """Banded LSH over MinHash signatures: candidate pairs with Jaccard >~ 0.6 collide."""

    def __init__(self, bands: int = 16):
        self.bands = bands
        self.rows = _NUM_PERM // bands
        self.buckets: dict[tuple, list] = {}
        self.items: dict = {}

    def add(self, key, sig):
        self.items[key] = sig
        for b in range(self.bands):
            self.buckets.setdefault((b, sig[b * self.rows:(b + 1) * self.rows]), []).append(key)

    def query(self, sig) -> set:
        hits = set()
        for b in range(self.bands):
            hits.update(self.buckets.get((b, sig[b * self.rows:(b + 1) * self.rows]), ()))
        return hits


def dedup(rows: list[dict], code_key: str = "code", group_key: str | None = "task_id",
          threshold: float = 0.85, score_key: str | None = "score") -> list[dict]:
    """Keep one representative per near-duplicate cluster (highest score wins).
    Exact duplicates (after normalization) are always dropped. Within `group_key` only, if set."""
    order = sorted(range(len(rows)), key=lambda i: -(rows[i].get(score_key) or 0) if score_key else i)
    kept, seen_exact, index = [], set(), LSHIndex()
    sigs = {}
    for i in order:
        r = rows[i]
        g = r.get(group_key) if group_key else None
        h = (g, exact_hash(r[code_key]))
        if h in seen_exact:
            continue
        sh = shingles(r[code_key])
        sig = minhash(sh)
        dup = False
        for j in index.query(sig):
            if group_key and rows[j].get(group_key) != g:
                continue
            if jaccard(sh, sigs[j]) >= threshold:
                dup = True
                break
        if dup:
            continue
        seen_exact.add(h)
        index.add(i, sig)
        sigs[i] = sh
        kept.append(r)
    return kept
