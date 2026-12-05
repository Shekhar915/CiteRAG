import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Callable

from citerag.evaluation.dataset import GoldenItem
from citerag.evaluation.metrics import first_relevant_rank, hit_rate, mean_reciprocal_rank
from citerag.retrieval.vectorstore import SearchHit

Retriever = Callable[[str, int], list[SearchHit]]


class HashingEmbedder:
    """Deterministic bag-of-words embedder so evaluations run offline and in CI."""

    def __init__(self, dims: int = 256):
        self.dims = dims

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * self.dims
        for token in re.findall(r"\w+", text.lower()):
            digest = hashlib.md5(token.encode()).digest()
            vec[int.from_bytes(digest[:4], "big") % self.dims] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


@dataclass
class EvalReport:
    k: int
    total: int
    hit_rate: float
    mrr: float
    misses: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(
            {
                "k": self.k,
                "total": self.total,
                "hit_rate": round(self.hit_rate, 4),
                "mrr": round(self.mrr, 4),
                "misses": self.misses,
            },
            indent=2,
        )

    def format(self) -> str:
        lines = [
            f"questions: {self.total}",
            f"hit rate @{self.k}: {self.hit_rate:.3f}",
            f"MRR: {self.mrr:.3f}",
        ]
        if self.misses:
            lines.append("missed questions:")
            lines.extend(f"  - {q}" for q in self.misses)
        return "\n".join(lines)


def is_relevant(hit: SearchHit, item: GoldenItem) -> bool:
    return hit.chunk.source == item.source and item.evidence.lower() in hit.chunk.text.lower()


def evaluate(retrieve: Retriever, items: list[GoldenItem], k: int = 5) -> EvalReport:
    """Score a retriever: did the evidence passage come back, and how high?"""
    ranks: list[int | None] = []
    misses: list[str] = []
    for item in items:
        hits = retrieve(item.question, k)
        rank = first_relevant_rank([is_relevant(h, item) for h in hits])
        ranks.append(rank)
        if rank is None:
            misses.append(item.question)
    return EvalReport(k, len(items), hit_rate(ranks, k), mean_reciprocal_rank(ranks), misses)


def passes_gate(report: EvalReport, min_hit_rate: float, min_mrr: float) -> bool:
    return report.hit_rate >= min_hit_rate and report.mrr >= min_mrr
