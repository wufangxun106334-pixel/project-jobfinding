"""Retrieval metrics shared by tests and ml/ experiments."""


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    top = ranked[:k]
    if not top:
        return 0.0
    return sum(1 for j in top if j in relevant) / k


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0
