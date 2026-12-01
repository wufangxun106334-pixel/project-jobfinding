"""Retrieval and diagnostic metrics shared by tests and offline evaluation."""


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top = ranked[:k]
    if not top:
        return 0.0
    return sum(1 for j in top if j in relevant) / k


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if k <= 0 or not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def hard_blocker_precision(predicted_skips: set[str], true_blockers: set[str]) -> float:
    """Fraction of predicted Skip/blocked jobs that truly have a hard blocker."""
    if not predicted_skips:
        return 1.0
    return len(predicted_skips & true_blockers) / len(predicted_skips)


def expired_leak_rate(expired_flags: list[bool]) -> float:
    """Fraction of returned matches that are already expired."""
    if not expired_flags:
        return 0.0
    return sum(1 for flag in expired_flags if flag) / len(expired_flags)
