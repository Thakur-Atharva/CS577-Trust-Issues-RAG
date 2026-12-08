"""RAMDocs (HanNight/RAMDocs): one test split, under 1K questions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HF_NAME = "HanNight/RAMDocs"


@dataclass(frozen=True)
class Example:
    """What the method may see: the question and the document texts."""

    qid: str
    question: str
    documents: tuple[str, ...]


@dataclass(frozen=True)
class Labels:
    """EVAL ONLY. Never pass these into trust_issues.candidates/scoring/pipeline."""

    qid: str
    gold_answers: tuple[str, ...]
    wrong_answers: tuple[str, ...]
    disambig_entity: tuple[str, ...]  # a list in the raw data, one per gold answer
    doc_types: tuple[str, ...]    # "correct" | "misinfo" | "noise", per document
    doc_answers: tuple[str, ...]  # per document; "unknown" for noise


def load_ramdocs() -> tuple[list[Example], list[Labels]]:
    """Load RAMDocs. The row index is the question id, zero-padded."""
    from datasets import load_dataset

    ds = load_dataset(HF_NAME, split="test")
    examples, labels = [], []
    for i, row in enumerate(ds):
        qid = f"ramdocs_{i:04d}"
        docs = row["documents"]
        examples.append(Example(qid, row["question"], tuple(d["text"] for d in docs)))
        labels.append(
            Labels(
                qid=qid,
                gold_answers=tuple(row["gold_answers"]),
                wrong_answers=tuple(row["wrong_answers"]),
                disambig_entity=tuple(row["disambig_entity"]),
                doc_types=tuple(d["type"] for d in docs),
                doc_answers=tuple(d["answer"] for d in docs),
            )
        )
    return examples, labels


def split_dev_test(qids: list[str], dev_size: int = 100, seed: int = 0) -> tuple[set[str], set[str]]:
    """Fixed dev/test split. Choose thresholds and alpha on dev, report on test.

    Deterministic in (qids, dev_size, seed). Don't change the seed once
    results exist, or dev questions leak into the reported numbers.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(qids))
    dev = {qids[i] for i in order[:dev_size]}
    return dev, set(qids) - dev
