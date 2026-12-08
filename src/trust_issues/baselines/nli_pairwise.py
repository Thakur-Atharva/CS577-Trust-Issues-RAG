"""Pairwise sentence-level NLI baseline.

For every pair of documents, run an NLI cross-encoder on every pair of their
sentences in both directions and keep the highest contradiction probability.
The question score is the highest over document pairs; a document's score is
the highest over pairs involving it. Question-blind by design: that is the
property the injection control tests.
"""

from __future__ import annotations

import re
import time

import numpy as np
import torch


from trust_issues.data import Example


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

_SPLIT = re.compile(r"(?<=[.!?])\s+")


def sentences(doc: str, max_sent: int = 12, min_words: int = 4) -> list[str]:
    out = [s.strip() for s in _SPLIT.split(doc) if len(s.split()) >= min_words]
    return out[:max_sent] or [doc.strip()]


class PairwiseNLI:
    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-large", device: str | None = None,
                 batch_size: int = 32, max_sent: int = 12, max_length: int = 256):
        from sentence_transformers import CrossEncoder

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CrossEncoder(model_name, device=device, max_length=max_length)
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.contra = labels["contradiction"]
        self.batch_size, self.max_sent = batch_size, max_sent

    def score(self, ex: Example) -> dict:
        _sync()
        t0 = time.perf_counter()
        sents = [sentences(d, self.max_sent) for d in ex.documents]
        p = len(sents)
        pairs, owner = [], []
        for i in range(p):
            for j in range(i + 1, p):
                for a in sents[i]:
                    for b in sents[j]:
                        pairs += [(a, b), (b, a)]
                        owner += [(i, j), (i, j)]
        pair_max = np.zeros((p, p))
        if pairs:
            logits = np.asarray(self.model.predict(pairs, batch_size=self.batch_size, convert_to_numpy=True))
            z = np.exp(logits - logits.max(-1, keepdims=True))
            contra = (z / z.sum(-1, keepdims=True))[:, self.contra]
            for (i, j), c in zip(owner, contra):
                if c > pair_max[i, j]:
                    pair_max[i, j] = pair_max[j, i] = c
        _sync()
        return {
            "score": float(pair_max.max()) if p > 1 else 0.0,
            "doc_scores": pair_max.max(1).tolist() if p > 1 else [0.0] * p,
            "pair_max": pair_max.round(4).tolist(),
            "n_pairs": len(pairs),
            "seconds": time.perf_counter() - t0,
        }
