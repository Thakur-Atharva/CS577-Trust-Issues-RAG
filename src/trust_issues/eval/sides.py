"""Side F1: does a method put each document on the side of the answer it supports?

Counted on RAMDocs conflict questions, over documents. A document's gold side is the candidate matching its
labelled answer (trust_issues.eval.metrics.match_index); noise documents and documents whose answer is not
among the candidates have no gold side.
  - true positive:  the predicted side equals the gold side;
  - false negative: a document with a gold side gets a different side or none;
  - false positive: any side given that differs from the gold side (including a side for a document
    with no gold side).
F1 = 2 TP / (2 TP + FP + FN), micro-averaged over the documents of all questions.

The report uses the "group-matched" (label-free) variant: each question's predicted groups are first mapped
one-to-one onto its gold sides with the Hungarian algorithm, so a method that only forms groups (NLI) can be
scored, and every method is scored the same way. The "string" variant skips the mapping.

The side read-out (`from_W`) differs slightly from the detection read-out in trust_issues.conflict: a document
takes its top real candidate as its side when its strength is at least tau and its push toward that
candidate is positive, and the strength is the margin or the range (chosen on validation), not the
positive push.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from trust_issues.eval.metrics import match_index

TAUS = (0.0, 0.5, 1.0, 2.0, 4.0)
NLI_TAUS = (0.5, 0.9, 0.99, 0.999, 0.9999)


def gold_sides(lab, cands, abstain):
    """Per document: index of the candidate matching its labelled answer, or -1 (noise, or not among the candidates)."""
    real = [c for k, c in enumerate(cands) if k != abstain]
    idx = [k for k in range(len(cands)) if k != abstain]
    out = []
    for ans, t in zip(lab.doc_answers, lab.doc_types):
        k = match_index(ans, real) if t != "noise" else -1
        out.append(idx[k] if k >= 0 else -1)
    return out


def counts(gold, pred):
    """(TP, FP, FN, both sides found) for one question; -1 means no side."""
    tp = fp = fn = 0
    ok = set()
    for g, p in zip(gold, pred):
        if g >= 0:
            if p == g:
                tp += 1
                ok.add(g)
            else:
                fn += 1
                fp += int(p != -1)
        elif p != -1:
            fp += 1
    return tp, fp, fn, len(ok) >= 2


def relabel(gold, pred):
    """Map predicted groups onto gold sides to maximise agreement (group-matched, label-free)."""
    P = sorted({p for p in pred if p >= 0})
    G = sorted({g for g in gold if g >= 0})
    if not P or not G:
        return [-1 if p < 0 else -2 for p in pred]
    M = np.zeros((len(P), len(G)))
    for g, p in zip(gold, pred):
        if g >= 0 and p >= 0:
            M[P.index(p), G.index(g)] += 1
    r, c = linear_sum_assignment(-M)
    m = {P[i]: G[j] for i, j in zip(r, c)}
    return [m.get(p, -2) if p >= 0 else -1 for p in pred]     # -2: a group with no gold partner


def from_W(W, abstain, spread, tau):
    """Sides from an effect table: each document's top real candidate, if its strength reaches tau."""
    W = np.asarray(W, float)
    real = [k for k in range(W.shape[1]) if k != abstain]
    pred = []
    for row in W:
        k = real[int(np.argmax(row[real]))]
        srt = np.sort(row)[::-1]
        d = (row[k] - max(v for j, v in enumerate(row) if j != k)) if spread == "margin" else (srt[0] - srt[-1])
        pred.append(k if d >= tau and row[k] > 0 else -1)
    return pred


def from_nli(pm, tau):
    """Two groups from pairwise contradiction: the most contradictory pair seeds the two sides; every other
    document joins the side opposite to the seed it contradicts more, if that contradiction reaches tau."""
    pm = np.asarray(pm, float)
    p = len(pm)
    pred = [-1] * p
    if p < 2 or pm.max() < tau:
        return pred
    i, j = np.unravel_index(np.argmax(pm), pm.shape)
    pred[i], pred[j] = 0, 1
    for s in range(p):
        if s not in (i, j) and max(pm[s, i], pm[s, j]) >= tau:
            pred[s] = 1 if pm[s, i] > pm[s, j] else 0
    return pred


def _f1(t):
    P, R = t[0] / max(t[0] + t[1], 1), t[0] / max(t[0] + t[2], 1)
    return 2 * P * R / max(P + R, 1e-9)


def f1(rows, getter, mode):
    """Micro-averaged side F1 of `getter` (row -> predicted side per document) over question rows."""
    T = np.zeros(3)
    both, per_q = [], []
    for r in rows:
        pred = getter(r)
        if mode == "label-free":
            pred = relabel(r["gold"], pred)
        tp, fp, fn, b = counts(r["gold"], pred)
        T += (tp, fp, fn)
        both.append(b)
        per_q.append((tp, fp, fn))
    P, R = T[0] / max(T[0] + T[1], 1), T[0] / max(T[0] + T[2], 1)
    return {"f1": 2 * P * R / max(P + R, 1e-9), "precision": P, "recall": R, "both_sides_found": float(np.mean(both)),
            "per_q": per_q}


def boot(per_q, b=1000, seed=0):
    """95% interval for F1, resampling questions."""
    a = np.array(per_q, float)
    rng = np.random.default_rng(seed)
    out = [_f1(a[rng.integers(0, len(a), len(a))].sum(0)) for _ in range(b)]
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def paired_diff(a_q, b_q, b=1000, seed=0):
    """F1(a) - F1(b) on the same questions, with a bootstrap over questions using the same draws."""
    A, B = np.array(a_q, float), np.array(b_q, float)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(b):
        i = rng.integers(0, len(A), len(A))
        out.append(_f1(A[i].sum(0)) - _f1(B[i].sum(0)))
    return float(_f1(A.sum(0)) - _f1(B.sum(0))), [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]
