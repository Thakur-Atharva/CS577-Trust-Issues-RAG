"""Turn a question and a subset of documents into a prompt.

Documents are not numbered: with numbering, deleting one source would
renumber the others and change their text, coupling sources that should be
independent.
"""

from __future__ import annotations

import numpy as np

ANSWER_INSTRUCTION = (
    "Answer the question using the documents below. Reply with only the short "
    "answer (a few words), no explanation. If the documents do not contain the "
    'answer, reply "unknown".'
)

LIST_INSTRUCTION = (
    "The documents below may disagree or refer to different entities with the "
    "same name. List every distinct answer to the question that appears in the "
    "documents, one short answer per line, no explanation."
)

CLOSED_BOOK_INSTRUCTION = "Answer the question. Reply with only the short answer (a few words), no explanation."

NO_DOCUMENTS = "(no documents)"


def build_context(documents: tuple[str, ...], mask: np.ndarray) -> str:
    """Concatenate the kept documents (mask[i] == 1), in their original order."""
    kept = [d.strip() for d, m in zip(documents, mask) if m]
    if not kept:
        return NO_DOCUMENTS
    return "\n\n".join(f"Document:\n{d}" for d in kept)


def build_prompt(question: str, context: str, instruction: str = ANSWER_INSTRUCTION) -> str:
    """User-turn text. The chat template is applied in scoring/candidates, not here."""
    return f"{instruction}\n\n{context}\n\nQuestion: {question}"


def build_closed_book_prompt(question: str) -> str:
    return f"{CLOSED_BOOK_INSTRUCTION}\n\nQuestion: {question}"


def chat_prefix(tok, prompt: str) -> str:
    """Chat-formatted text ending right after the assistant header.

    enable_thinking=False makes Qwen3-style templates close an empty think block, so the
    scored answer is the reply itself. Templates without the flag (Qwen2.5, Gemma-3) ignore
    it and render byte-identically."""
    msgs = [{"role": "user", "content": prompt}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
