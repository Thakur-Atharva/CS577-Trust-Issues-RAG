"""NatConfQA (ContraQA v1.0, github.com/EN555/ContraQA), yes/no questions only.

588 questions over Wikipedia-style paragraphs (mean 5.8, about 250 words each):
180 Conflict, 319 Support, 89 Neutral (the paragraphs do not answer). Conflict is
the positive class; Support and Neutral are the natural negatives.

setup.sh downloads the file (about 25 MB) to data/raw/natconfqa/ContraQA.json from
    https://raw.githubusercontent.com/EN555/ContraQA/main/data/v1.0/ContraQA.json

Candidates for a yes/no question are fixed ("Yes", "No", "unknown"), which follows
from the question type alone, so no answer label reaches the method.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

from trust_issues.data.ramdocs import Example, Labels

RAW = Path("data/raw/natconfqa/ContraQA.json")
YES_NO = ["Yes", "No", "unknown"]


def _field(x):
    """Some fields are stored as Python-literal strings."""
    return ast.literal_eval(x) if isinstance(x, str) and x[:1] in "[{" else x


def _split_key(qid: str) -> str:
    """natconfqa_<question_id> -> natconfqa-<question_id>, the key the validation split hashes."""
    return "natconfqa-" + qid.removeprefix("natconfqa_")


def is_dev(qid: str) -> bool:
    """Validation split: 30% of topics, by hash of the topic id."""
    key = _split_key(qid).rsplit(".", 1)[0]
    return int(hashlib.sha256(key.encode()).hexdigest(), 16) % 10 < 3


def load_natconfqa(path: Path = RAW) -> tuple[list[Example], list[Labels], dict[str, dict]]:
    """Returns examples, labels and per-question metadata (EVAL ONLY: answer_type, topic)."""
    rows = json.loads(Path(path).read_text())["ContraQA"]
    examples, labels, meta = [], [], {}
    for r in rows:
        if r["question_type"] != "boolean":
            continue
        qid = f"natconfqa_{r['question_id']}"
        paragraphs = tuple(_field(r["paragraphs"]))
        evidences = _field(r["evidences"])
        answers = _field(r["answers"])
        gold = tuple("Yes" if a["answer"] else "No" for a in answers)
        # Which answers each paragraph backs, through the evidence links (about 3% point past the end).
        backs: dict[int, set[str]] = {}
        for a, g in zip(answers, gold):
            for eid in a["evidence_ids"]:
                if 0 <= eid < len(evidences):
                    backs.setdefault(evidences[eid]["paragraph_id"], set()).add(g)
        doc_types, doc_answers = [], []
        for j in range(len(paragraphs)):
            b = backs.get(j, set())
            doc_types.append("correct" if len(b) == 1 else ("mixed" if b else "noise"))
            doc_answers.append(next(iter(b)) if len(b) == 1 else "unknown")
        examples.append(Example(qid, r["question"], paragraphs))
        labels.append(Labels(qid, gold, (), (), tuple(doc_types), tuple(doc_answers)))
        meta[qid] = {"answer_type": r["answer_type"], "topic": r["topic_id"],
                     "conflict": r["answer_type"] == "Conflict"}
    return examples, labels, meta
