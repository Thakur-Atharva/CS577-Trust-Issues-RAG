"""Random subset design for Pass B."""

from __future__ import annotations

import zlib

import numpy as np


def sample_masks(n: int, p: int, rng: np.random.Generator) -> np.ndarray:
    """(n, p) i.i.d. Bernoulli(1/2) masks, as int8.

    Keep coordinates independent: no hand-picked rows (singletons, full
    context) or the coefficient estimates are no longer unbiased.
    """
    return rng.integers(0, 2, size=(n, p), dtype=np.int8)


def question_rng(seed: int, qid: str) -> np.random.Generator:
    """Per-question generator: reproducible, and different masks per question."""
    return np.random.default_rng([seed, zlib.crc32(qid.encode())])
