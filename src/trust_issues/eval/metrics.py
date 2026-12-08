"""Metrics against RAMDocs labels."""

from __future__ import annotations

from collections import Counter

from trust_issues.candidates import normalize


def token_f1(a: str, b: str) -> float:
    ta, tb = normalize(a).split(), normalize(b).split()
    common = sum((Counter(ta) & Counter(tb)).values())
    if not common:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


def answers_match(a: str, b: str, f1: float = 0.5) -> bool:
    """Lenient match: normalized equality, containment either way, or token F1 >= f1.
    "3,559" matches "3,559 people"; "AFL" matches "AFL"."""
    na, nb = normalize(a), normalize(b)
    if not na or not nb:
        return False
    return na == nb or na in nb or nb in na or token_f1(a, b) >= f1


def match_index(answer: str, candidates: list[str]) -> int:
    """Index of the first candidate matching `answer`, or -1."""
    return next((k for k, c in enumerate(candidates) if answers_match(answer, c)), -1)


def candidate_recall(candidates: list[str], gold: tuple[str, ...], wrong: tuple[str, ...]) -> dict:
    """Fraction of distinct gold and wrong answers covered by some candidate. Log every run."""
    g = sorted({normalize(x): x for x in gold}.values())
    w = sorted({normalize(x): x for x in wrong}.values())
    hit = lambda xs: [match_index(x, candidates) >= 0 for x in xs]
    hg, hw = hit(g), hit(w)
    return {
        "gold": sum(hg) / len(hg) if hg else float("nan"),
        "wrong": sum(hw) / len(hw) if hw else float("nan"),
        "all": (sum(hg) + sum(hw)) / (len(hg) + len(hw)),
    }
