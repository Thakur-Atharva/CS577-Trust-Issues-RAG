"""Read conflict off W.

Two questions, two kinds of readout:
- whether there is a conflict: an absolute size of the second side, in nats
  (`m2`, `pairwise_opposition`) or a probability level
  (`max_second_answer_prob`). Thresholded per scorer model, chosen on dev.
- how evenly the documents split: a balance ratio (`rho_count`, `rho`), scale-free in [0, 1].
  The report uses `m2` for detection and reports `rho` only as a split ratio.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ConflictResult:
    spread: np.ndarray       # d_s, how strongly each document takes a side (see `spread` below), shape (p,)
    allegiance: np.ndarray   # a(s) = argmax_k W[s,k] over non-abstain k, shape (p,); -1 if d_s <= threshold
    mass: np.ndarray         # M_k, coalition mass per candidate, shape (K,); 0 for abstain
    counts: np.ndarray       # number of sources per candidate, shape (K,)
    rho: float               # M_(2) / M_(1); 0 = one-sided, 1 = evenly split
    rho_count: float         # same ratio on counts: separates one strong dissenter from two balanced sides
    m2: float = 0.0          # M_(2): mass of the second-largest side, in nats. Detection readout


SPREADS = ("range", "margin", "pospull")


def conflict(W: np.ndarray, threshold: float = 0.0, abstain_idx: int | None = None,
             spread: str = "range") -> ConflictResult:
    """Spread, allegiance, coalition mass and counts, and rho.

    `spread` defines d_s (how strongly a source takes a side):
      range    max_k W - min_k W  (the original definition; inflated by
               candidates no source supports, since informative sources push
               those down hard)
      margin   W[s, a(s)] - max_{k != a(s)} W[s, k]  (lead over the runner-up)
      pospull  max(W[s, a(s)], 0)  (how hard it pushes its favored answer up)

    The abstain candidate is excluded from spread, allegiance and rho, or
    every source that merely fails to answer would look like it takes a side.
    With fewer than two real candidates there is nothing to conflict over:
    spread is 0 and rho is 0.
    """
    p, K = W.shape
    keep = np.array([k for k in range(K) if k != abstain_idx], dtype=int)
    mass, counts = np.zeros(K), np.zeros(K, dtype=int)
    if len(keep) < 2:
        return ConflictResult(np.zeros(p), np.full(p, -1), mass, counts, 0.0, 0.0)

    Wk = W[:, keep]
    order = np.sort(Wk, axis=1)
    if spread == "range":
        d = order[:, -1] - order[:, 0]
    elif spread == "margin":
        d = order[:, -1] - order[:, -2]
    elif spread == "pospull":
        d = np.clip(order[:, -1], 0, None)
    else:
        raise ValueError(spread)
    allegiance = keep[Wk.argmax(1)]
    allegiance[d <= threshold] = -1
    for s in range(p):
        if allegiance[s] >= 0:
            mass[allegiance[s]] += d[s]
            counts[allegiance[s]] += 1

    def ratio(x):
        top = np.sort(x[keep])[::-1]
        return float(top[1] / top[0]) if top[0] > 0 else 0.0

    m2 = float(np.sort(mass[keep])[::-1][1])
    return ConflictResult(d, allegiance, mass, counts, ratio(mass), ratio(counts.astype(float)), m2)


def pairwise_opposition(W: np.ndarray, abstain_idx: int | None = None) -> float:
    """Detection readout from the sign structure of W, in nats.

    For each pair of real candidates (A, B), with d_s = W[s, A] - W[s, B]:
    support for A over B is the sum of the positive d_s, support for B over A
    the sum of the negative ones. A conflict needs both directions, so the pair
    scores the smaller of the two; the question scores its best pair. Two
    phrasings of one answer rise and fall together under every source and score
    about 0, unlike under `conflict(...).m2`.
    """
    keep = [k for k in range(W.shape[1]) if k != abstain_idx]
    best = 0.0
    for i, a in enumerate(keep):
        for b in keep[i + 1:]:
            d = W[:, a] - W[:, b]
            best = max(best, float(min(np.clip(d, 0, None).sum(), np.clip(-d, 0, None).sum())))
    return best


def max_second_answer_prob(Y_full: np.ndarray, Y_contexts: np.ndarray, abstain_idx: int | None = None) -> float:
    """Detection readout from probability levels ("answer probabilities per document").

    Over the full context and every other scored context (rows of `Y_contexts`:
    each source alone for solo+full, or the random masks), the highest
    probability that any real candidate other than the full-context favorite
    reaches. Probabilities are normalized over all candidates, `unknown`
    included, so a context that says nothing puts its mass on `unknown`.
    """
    from scipy.special import softmax

    real = [k for k in range(len(Y_full)) if k != abstain_idx]
    if len(real) < 2:
        return 0.0
    top = real[int(np.argmax(np.asarray(Y_full)[real]))]
    others = [k for k in real if k != top]
    P = softmax(np.vstack([Y_full, Y_contexts]), axis=-1)
    return float(P[:, others].max())
