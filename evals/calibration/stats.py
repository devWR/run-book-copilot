from collections.abc import Sequence

Pair = tuple[bool, bool]  # (human says correct, judge says correct)


def agreement(pairs: Sequence[Pair]) -> float:
    return sum(h == j for h, j in pairs) / len(pairs)


def kappa(pairs: Sequence[Pair]) -> float | None:
    # Percent agreement alone rewards a judge that always says "correct" when most answers are.
    n = len(pairs)
    observed = agreement(pairs)
    h_true = sum(h for h, _ in pairs) / n
    j_true = sum(j for _, j in pairs) / n
    chance = h_true * j_true + (1 - h_true) * (1 - j_true)
    if chance == 1:
        return None
    return (observed - chance) / (1 - chance)
