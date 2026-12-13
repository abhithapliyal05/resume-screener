"""Ranking metrics, written out so each one can be explained."""

import math

from scipy.stats import spearmanr


def spearman(scores: list[float], true_ranks: list[int]) -> float:
    """Rank correlation between system scores and the human-style ranking.

    Rank 1 is best, so ranks are negated to point the same way as scores.
    Tied scores get their average rank.
    """
    return float(spearmanr(scores, [-r for r in true_ranks]).statistic)


def ndcg_at_k(scores: list[float], grades: list[int], k: int = 10) -> float:
    """How much relevance sits in the top k, compared with a perfect ordering.

    Gain is the grade (0-3), discounted by log2(position + 1). Candidates with
    equal scores have no defined order, so each position in a tied group gets
    the group's average gain. That way ties can neither help nor hurt by luck.
    """
    order = sorted(zip(scores, grades), key=lambda pair: -pair[0])
    gains: list[float] = []
    i = 0
    while i < len(order):
        tied = [g for s, g in order[i:] if s == order[i][0]]
        gains += [sum(tied) / len(tied)] * len(tied)
        i += len(tied)

    def dcg(values):
        return sum(v / math.log2(pos + 2) for pos, v in enumerate(values[:k]))

    ideal = dcg(sorted(grades, reverse=True))
    return dcg(gains) / ideal if ideal else 0.0


def rank_of(score: float, others: list[float]) -> float:
    """Position of `score` among `others` (1 = top), ties sharing the average."""
    higher = sum(o > score for o in others)
    equal = sum(o == score for o in others)
    return 1 + higher + equal / 2
