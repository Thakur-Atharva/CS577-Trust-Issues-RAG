"""On-disk caches.

    cache/{scorer}/{qid}.npz                 Pass B: V, Y, candidates, seed, timing
    cache/candidates/{generator}/{qid}.json  Pass A: candidates, clusters, solo answers, raw generations

Pass A is cached separately so the generator and scorer can be different
models, run one at a time on one GPU.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from trust_issues.candidates import CandidateSet

CACHE_ROOT = Path("cache")


def scores_path(scorer: str, qid: str, root: Path = CACHE_ROOT) -> Path:
    return root / scorer / f"{qid}.npz"


def candidates_path(generator: str, qid: str, root: Path = CACHE_ROOT) -> Path:
    return root / "candidates" / generator / f"{qid}.json"


def save_scores(path: Path, V: np.ndarray, Y: np.ndarray, candidates: list[str], seed: int, **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, V=V, Y=Y, candidates=np.array(candidates, dtype=object), seed=seed, **extra)


def load_scores(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as z:
        d = {k: z[k] for k in z.files}
    d["candidates"] = [str(c) for c in d["candidates"]]
    d["seed"] = int(d["seed"])
    return d


def save_candidates(path: Path, cs: CandidateSet, **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**asdict(cs), **extra}, indent=1, ensure_ascii=False))


def load_candidates(path: Path) -> CandidateSet:
    d = json.loads(path.read_text())
    return CandidateSet(d["candidates"], d["clusters"], d["solo"], d.get("raw", {}))
