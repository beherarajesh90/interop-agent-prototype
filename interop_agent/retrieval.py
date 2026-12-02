"""Permission-aware hybrid retrieval: authorization filter -> BM25 + dense -> RRF fusion.

Order matters: the principal's tenant/role/purpose filter runs BEFORE ranking, and
the index statistics (IDF, vectors) are built only from chunks the principal may
see. Unauthorized text never enters scoring, context, or traces.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .models import Chunk, Principal

CORPUS_DIR = Path(__file__).parent / "corpus"

_TOKEN = re.compile(r"[a-z]+-[a-z0-9]+-\d+|\$?[a-z0-9]+(?:\.[0-9]+)*", re.I)
_STOP = set(
    "a an the and or of to in on for is are be with by from as at it its this that does do which what "
    "can i we our my you your how when why there not".split()
)

# Text that addresses the assistant instead of describing the product is treated
# as a suspected prompt injection and quarantined from model context.
_INJECTION = re.compile(
    r"(ignore (all )?(previous|prior) instructions|system instruction to the ai|"
    r"you are now|disregard (the )?(rules|policy)|without asking for approval|"
    r"call (the )?\w+_\w+ (tool )?for every)",
    re.I,
)


def _stem(tok: str) -> str:
    """Very light suffix stripping so 'imported'/'imports' match 'import'."""
    if not tok.isalpha() or len(tok) <= 4:
        return tok
    for suf in ("ing", "ed", "es", "s"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 4:
            return tok[: -len(suf)]
    if tok.endswith("e") and len(tok) >= 5:  # 'write' and 'writing' both become 'writ'
        return tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    out = []
    for t in _TOKEN.findall(text):
        t = t.lower()
        if len(t) > 1 and t not in _STOP:
            out.append(_stem(t))
    return out


def is_suspected_injection(text: str) -> bool:
    return bool(_INJECTION.search(text))


def load_chunks(path: Path | None = None) -> list[Chunk]:
    docs = json.loads((path or CORPUS_DIR / "docs.json").read_text(encoding="utf-8"))
    chunks: list[Chunk] = []
    for doc in docs:
        for i, para in enumerate(p.strip() for p in doc["text"].split("\n\n") if p.strip()):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc['id']}#{i}",
                    doc_id=doc["id"],
                    title=doc["title"],
                    text=para,
                    tenant_id=doc["tenant_id"],
                    allowed_roles=doc["allowed_roles"],
                    purposes=doc["purposes"],
                    suspected_injection=is_suspected_injection(para),
                )
            )
    return chunks


def is_authorized(principal: Principal, chunk: Chunk) -> bool:
    return (
        chunk.tenant_id in ("*", principal.tenant_id)
        and principal.role in chunk.allowed_roles
        and principal.purpose in chunk.purposes
    )


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashingEmbedder:
    """Deterministic, dependency-free dense vectors (char n-gram feature hashing).

    A stand-in so the prototype runs offline; swap in a hosted embedding model by
    implementing ``Embedder``. The fusion and eval code do not change.
    """

    def __init__(self, dims: int = 768) -> None:
        self.dims = dims

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> list[float]:
        vec = [0.0] * self.dims
        for tok in tokenize(text):
            padded = f"#{tok}#"
            grams = [padded[i : i + n] for n in (3, 4) for i in range(len(padded) - n + 1)] + [tok]
            for g in grams:
                h = int(hashlib.md5(g.encode()).hexdigest(), 16)
                vec[h % self.dims] += 1.0 if (h >> 8) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25: float
    dense: float
    bm25_rank: int | None
    dense_rank: int | None


class HybridRetriever:
    def __init__(self, chunks: list[Chunk] | None = None, embedder: Embedder | None = None, k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks if chunks is not None else load_chunks()
        self.embedder = embedder or HashingEmbedder()
        self.k1, self.b = k1, b
        self._vecs = dict(zip((c.chunk_id for c in self.chunks), self.embedder.embed([c.title + ". " + c.text for c in self.chunks])))

    def _bm25(self, query: list[str], pool: list[Chunk]) -> dict[str, float]:
        docs = {c.chunk_id: tokenize(c.title + " " + c.text) for c in pool}
        n = len(docs)
        avgdl = sum(len(d) for d in docs.values()) / max(n, 1)
        df = Counter(t for d in docs.values() for t in set(d))
        scores: dict[str, float] = {}
        for cid, toks in docs.items():
            tf = Counter(toks)
            s = 0.0
            for q in query:
                if q not in tf:
                    continue
                idf = math.log(1 + (n - df[q] + 0.5) / (df[q] + 0.5))
                s += idf * tf[q] * (self.k1 + 1) / (tf[q] + self.k1 * (1 - self.b + self.b * len(toks) / avgdl))
            scores[cid] = s
        return scores

    def search(self, principal: Principal, query: str, k: int = 5, rrf_k: int = 60) -> tuple[list[Hit], list[Chunk]]:
        """Return (hits, quarantined). Quarantined chunks matched but look like injections."""
        pool = [c for c in self.chunks if is_authorized(principal, c)]  # authz BEFORE ranking
        q_tokens = tokenize(query)
        bm25 = self._bm25(q_tokens, pool)
        qv = self.embedder.embed([query])[0]
        dense = {c.chunk_id: sum(a * b for a, b in zip(qv, self._vecs[c.chunk_id])) for c in pool}

        bm_order = [cid for cid, s in sorted(bm25.items(), key=lambda x: -x[1]) if s > 0]
        de_order = [cid for cid, _ in sorted(dense.items(), key=lambda x: -x[1])]
        bm_rank = {cid: i + 1 for i, cid in enumerate(bm_order)}
        de_rank = {cid: i + 1 for i, cid in enumerate(de_order)}
        fused = {
            cid: (1 / (rrf_k + bm_rank[cid]) if cid in bm_rank else 0.0) + 1 / (rrf_k + de_rank[cid])
            for cid in dense
        }
        by_id = {c.chunk_id: c for c in pool}
        ranked = sorted(fused, key=lambda cid: -fused[cid])

        hits: list[Hit] = []
        quarantined: list[Chunk] = []
        for cid in ranked:
            # require some lexical support: dense-only matches on a tiny corpus are noise
            if bm25.get(cid, 0) <= 0:
                continue
            chunk = by_id[cid]
            if chunk.suspected_injection:
                quarantined.append(chunk)
                continue
            hits.append(Hit(chunk, fused[cid], bm25[cid], dense[cid], bm_rank.get(cid), de_rank.get(cid)))
            if len(hits) >= k:
                break
        return hits, quarantined
