"""Evaluation sets built from RAMDocs labels.

The method never sees labels; these functions use them only to *construct*
evaluation inputs (which documents to keep), the way a benchmark is built.

- conflict:    an original question whose answer-bearing documents disagree
- natural_neg: an original question whose answer-bearing documents all agree
- twin:        a clean twin of a conflict question: one answer's documents plus
               noise, everything else dropped
- inject:      a twin plus two documents contradicting each other about
               something unrelated to the question
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from trust_issues.data import Example, Labels, load_ramdocs, split_dev_test


@dataclass(frozen=True)
class Item:
    example: Example
    labels: Labels
    kind: str          # conflict | natural_neg | twin | inject
    base_qid: str      # the RAMDocs question it came from
    split: str         # dev | test

    @property
    def is_conflict(self) -> bool:
        return self.kind == "conflict"


def _norm(a: str) -> str:
    return a.strip().lower()


def answer_sides(lab: Labels) -> dict[str, list[int]]:
    """Distinct labeled answers among answer-bearing documents -> document indices."""
    sides: dict[str, list[int]] = {}
    for i, (t, a) in enumerate(zip(lab.doc_types, lab.doc_answers)):
        if t != "noise":
            sides.setdefault(_norm(a), []).append(i)
    return sides


def _subset(ex: Example, lab: Labels, keep: list[int], qid: str) -> tuple[Example, Labels]:
    pick = lambda xs: tuple(xs[i] for i in keep)
    return (Example(qid, ex.question, pick(ex.documents)),
            Labels(qid, lab.gold_answers, lab.wrong_answers, lab.disambig_entity,
                   pick(lab.doc_types), pick(lab.doc_answers)))


def clean_twin(ex: Example, lab: Labels) -> tuple[Example, Labels] | None:
    """Keep the correct documents of the best-supported gold answer, plus noise."""
    gold = {_norm(g) for g in lab.gold_answers}
    sides = {a: idx for a, idx in answer_sides(lab).items()
             if a in gold and all(lab.doc_types[i] == "correct" for i in idx)}
    if not sides:
        return None
    best = max(sides, key=lambda a: (len(sides[a]), -min(sides[a])))
    keep = sorted(sides[best] + [i for i, t in enumerate(lab.doc_types) if t == "noise"])
    return _subset(ex, lab, keep, f"{ex.qid}_twin")


# Unrelated contradictions: a fictional entity, two incompatible values.
_ENTITIES = ["Halvorsen Maritime Museum", "Okafor Botanical Garden", "Lindqvist Observatory",
             "Marrow Creek Dam", "Tessaro Opera House", "Brennan Memorial Library",
             "Kestrel Valley Railway", "Ashgrove Textile Mill", "Varga Concert Hall",
             "Pemberton Lighthouse", "Corwin Glass Works", "Ilunga Science Centre"]
_FACTS = [
    ("{e} opened to the public in {a}.", "{e} opened to the public in {b}.", "year"),
    ("{e} has a total capacity of {a} visitors.", "{e} has a total capacity of {b} visitors.", "count"),
    ("{e} was designed by the architect {a}.", "{e} was designed by the architect {b}.", "person"),
]
_PEOPLE = ["Ingrid Moss", "Tomas Reyes", "Aiko Tanabe", "Felix Duarte", "Nadia Petrov", "Owen Achebe"]
_FILLER = ["It is one of the best-known landmarks in its region.",
           "Guided tours are available on weekends.",
           "The site was renovated several times over the following decades.",
           "Local historians have documented its history in detail."]


def _injected_pair(rng: np.random.Generator) -> tuple[str, str]:
    e = _ENTITIES[rng.integers(len(_ENTITIES))]
    t1, t2, kind = _FACTS[rng.integers(len(_FACTS))]
    if kind == "year":
        a = int(rng.integers(1850, 1990)); b = a + int(rng.integers(5, 40))
    elif kind == "count":
        a = int(rng.integers(2, 60)) * 100; b = a + int(rng.integers(5, 50)) * 100
    else:
        a, b = rng.choice(_PEOPLE, size=2, replace=False)
    fill = list(rng.choice(_FILLER, size=2, replace=False))
    return (f"{e}. {t1.format(e=e, a=a)} {fill[0]}", f"{e}. {t2.format(e=e, b=b)} {fill[1]}")


def injected(twin_ex: Example, twin_lab: Labels, rng: np.random.Generator) -> tuple[Example, Labels]:
    """The twin plus an unrelated contradictory pair, inserted at random positions."""
    docs, types, answers = list(twin_ex.documents), list(twin_lab.doc_types), list(twin_lab.doc_answers)
    for text in _injected_pair(rng):
        pos = int(rng.integers(len(docs) + 1))
        docs.insert(pos, text); types.insert(pos, "inject"); answers.insert(pos, "unknown")
    qid = twin_ex.qid.replace("_twin", "_inject")
    return (Example(qid, twin_ex.question, tuple(docs)),
            Labels(qid, twin_lab.gold_answers, twin_lab.wrong_answers, twin_lab.disambig_entity,
                   tuple(types), tuple(answers)))


def build_natconfqa_items(kinds=("conflict", "natural_neg")) -> list[Item]:
    """NatConfQA yes/no: Conflict questions are positives, Support and Neutral the natural negatives.
    base_qid is the topic: questions on one topic share paragraphs, so the bootstrap resamples topics."""
    from trust_issues.data.natconfqa import is_dev, load_natconfqa

    examples, labels, meta = load_natconfqa()
    items = []
    for ex, lab in zip(examples, labels):
        kind = "conflict" if meta[ex.qid]["conflict"] else "natural_neg"
        if kind in kinds:
            items.append(Item(ex, lab, kind, meta[ex.qid]["topic"], "dev" if is_dev(ex.qid) else "test"))
    return items


def build_items(seed: int = 0, dev_size: int = 100, kinds=("conflict", "natural_neg", "twin", "inject"),
                dataset: str = "ramdocs") -> list[Item]:
    if dataset == "natconfqa":
        return build_natconfqa_items(kinds)
    if dataset != "ramdocs":
        raise ValueError(dataset)
    examples, labels = load_ramdocs()
    dev, _ = split_dev_test([e.qid for e in examples], dev_size, seed)
    rng = np.random.default_rng([seed, 7])
    items = []
    for ex, lab in zip(examples, labels):
        split = "dev" if ex.qid in dev else "test"
        conflict = len(answer_sides(lab)) > 1
        if not conflict:
            if "natural_neg" in kinds:
                items.append(Item(ex, lab, "natural_neg", ex.qid, split))
            continue
        if "conflict" in kinds:
            items.append(Item(ex, lab, "conflict", ex.qid, split))
        tw = clean_twin(ex, lab)
        if tw is None:
            continue
        if "twin" in kinds:
            items.append(Item(*tw, "twin", ex.qid, split))
        inj = injected(*tw, rng)   # drawn for every twin, so the rng stream doesn't depend on `kinds`
        if "inject" in kinds:
            items.append(Item(*inj, "inject", ex.qid, split))
    return items
