"""Retrieval metrics: hit rate and mean reciprocal rank."""


def first_relevant_rank(relevant_flags: list[bool]) -> int | None:
    """1-based rank of the first relevant result, or None if there is none."""
    for rank, relevant in enumerate(relevant_flags, start=1):
        if relevant:
            return rank
    return None


def hit_rate(ranks: list[int | None], k: int) -> float:
    """Share of questions whose first relevant result is within the top k."""
    if not ranks:
        return 0.0
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mean_reciprocal_rank(ranks: list[int | None]) -> float:
    """Average of 1/rank, counting a miss as 0."""
    if not ranks:
        return 0.0
    return sum(1 / r for r in ranks if r) / len(ranks)
