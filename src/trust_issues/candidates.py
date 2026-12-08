"""Pass A: enumerate candidate answers by generation.

Subset design is hand-picked, and these subsets are never mixed into Pass B's
design matrix:

- each document alone (greedy): what does this document claim?
- full context x n_full (sampled): what does the model say with everything?
- full context, "list every distinct answer" (greedy): recall booster for
  ambiguous questions, where one forced answer hides the others
- closed book (greedy): the model's prior, which can compete with the context

Candidate recall is the hard failure: an answer missed here is invisible to
everything downstream. The extra prompts trade a few generations for recall.
"""

from __future__ import annotations

import hashlib
import json
import re
import string
from pathlib import Path
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import torch

from trust_issues.data import Example
from trust_issues.prompts import (
    LIST_INSTRUCTION,
    build_closed_book_prompt,
    build_context,
    build_prompt,
    chat_prefix,
)

ABSTAIN_PATTERNS = (
    "unknown", "not stated", "not mentioned", "not provided", "not specified",
    "not available", "no answer", "no information", "none", "n/a", "not given",
    "does not", "do not", "cannot", "can't", "insufficient", "not enough",
    "not clear", "unclear", "no mention",
)

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans("", "", string.punctuation)


@dataclass
class CandidateSet:
    candidates: list[str]                     # strings to score in Pass B; last one is ABSTAIN
    clusters: list[list[str]]                 # raw answers per non-abstain candidate
    solo: list[int]                           # per document: candidate index (abstain_idx if it abstained)
    raw: dict = field(default_factory=dict)   # every generation, by source

    @property
    def abstain_idx(self) -> int:
        return len(self.candidates) - 1


def normalize(answer: str) -> str:
    """Lowercase, strip articles, punctuation and trailing periods."""
    a = answer.strip().lower()
    a = re.sub(r"^(answer|final answer)\s*:\s*", "", a)
    a = a.translate(_PUNCT)
    a = _ARTICLES.sub(" ", a)
    return " ".join(a.split())


_ABSTAIN_RE = re.compile(r"\b(" + "|".join(re.escape(p.translate(_PUNCT)) for p in ABSTAIN_PATTERNS) + r")\b")

ABSTAIN = "unknown"  # the exact string the answer prompt asks for; scored as the last candidate


def is_abstain(answer: str) -> bool:
    n = normalize(answer)
    return not n or _ABSTAIN_RE.search(n) is not None


def clean_generation(text: str) -> str:
    """First line, without list markers or surrounding quotes."""
    line = text.strip().split("\n")[0].strip()
    line = re.sub(r"^(\d+[.)]|[-*•])\s*", "", line)
    return line.strip(" \"'`").rstrip(".").strip()


def parse_list(text: str) -> list[str]:
    out = []
    for line in text.strip().split("\n"):
        line = re.sub(r"^(\d+[.)]|[-*•])\s*", "", line.strip()).strip(" \"'`").rstrip(".").strip()
        if line:
            out.append(line)
    return out


@torch.no_grad()
def generate(model, tok, prompts: list[str], max_new_tokens: int = 32, temperature: float = 0.0,
             batch_size: int = 8, seed: int = 0) -> list[str]:
    """Batched chat generation with left padding. temperature 0 = greedy."""
    tok.padding_side = "left"
    outs = []
    for i in range(0, len(prompts), batch_size):
        texts = [chat_prefix(tok, p) for p in prompts[i : i + batch_size]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
        if temperature > 0:
            torch.manual_seed(seed + i)
            kw.update(do_sample=True, temperature=temperature, top_p=1.0, top_k=0)
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        gen = model.generate(**enc, **kw)
        outs += tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    return outs


class GenCache:
    """Persistent cache of generations, keyed by prompt and decoding settings.

    Twins and injected variants share documents with their original question,
    so their per-document (solo) generations are identical and come from here.
    """

    def __init__(self, path: Path | None):
        self.path, self.data = path, {}
        if path is not None and path.exists():
            for line in path.read_text().splitlines():
                k, v = json.loads(line)
                self.data[k] = v

    @staticmethod
    def key(*parts) -> str:
        return hashlib.sha1(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()

    def get(self, k):
        return self.data.get(k)

    def put(self, k, v):
        self.data[k] = v
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps([k, v], ensure_ascii=False) + "\n")


def _cached_generate(model, tok, cache: GenCache | None, prompts: list[str], **kw) -> list[str]:
    """Greedy generation per prompt, served from cache where possible."""
    keys = [GenCache.key("greedy", p, kw.get("max_new_tokens", 32)) for p in prompts]
    hits = [cache.get(k) if cache else None for k in keys]
    todo = [i for i, h in enumerate(hits) if h is None]
    if todo:
        outs = generate(model, tok, [prompts[i] for i in todo], **kw)
        for i, o in zip(todo, outs):
            hits[i] = o
            if cache:
                cache.put(keys[i], o)
    return hits


def generate_raw_answers(model, tok, example: Example, n_full: int = 5, temperature: float = 0.7,
                         seed: int = 0, use_list: bool = True, use_closed_book: bool = True,
                         cache: GenCache | None = None) -> dict:
    """Raw answers keyed by source: solo (per document), full, list, closed_book."""
    p = len(example.documents)
    solo_prompts = [build_prompt(example.question, build_context(example.documents, np.eye(p, dtype=int)[i]))
                    for i in range(p)]
    full_ctx = build_context(example.documents, np.ones(p, dtype=int))
    full_prompt = build_prompt(example.question, full_ctx)

    raw = {"solo": [clean_generation(t) for t in _cached_generate(model, tok, cache, solo_prompts)]}

    k = GenCache.key("sample", full_prompt, n_full, temperature, seed)
    full = cache.get(k) if cache else None
    if full is None:
        full = generate(model, tok, [full_prompt] * n_full, temperature=temperature, seed=seed)
        if cache:
            cache.put(k, full)
    raw["full"] = [clean_generation(t) for t in full]
    if use_list:
        list_prompt = build_prompt(example.question, full_ctx, instruction=LIST_INSTRUCTION)
        raw["list"] = parse_list(_cached_generate(model, tok, cache, [list_prompt], max_new_tokens=96)[0])[:8]
    if use_closed_book:
        raw["closed_book"] = [clean_generation(
            _cached_generate(model, tok, cache, [build_closed_book_prompt(example.question)])[0])]
    return raw


class EntailmentClusterer:
    """Bidirectional-entailment clustering with an NLI cross-encoder.

    Answers are wrapped with the question ("Who directed X? Mahesh Bhatt")
    before NLI; bare fragments give unreliable entailment judgments.
    """

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-large", device: str | None = None):
        from sentence_transformers import CrossEncoder

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CrossEncoder(model_name, device=device)
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.entail = labels["entailment"]

    def _entails(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        if not pairs:
            return np.zeros(0, dtype=bool)
        logits = np.asarray(self.model.predict(pairs, convert_to_numpy=True))
        return logits.argmax(-1) == self.entail

    def cluster(self, question: str, answers: list[str]) -> list[int]:
        """Cluster id per answer; `answers` should be in decreasing support.

        An answer joins the first representative it entails in both
        directions. Failing that, it joins a representative related in one
        direction only ("hockey" / "Ice hockey", "1937" / "May 27, 1937"):
        nested answers are compatible, not conflicting. It does so only if
        exactly one representative relates; an answer compatible with two
        ("Puerto Rico" vs "Aguadilla" and "San Juan") is vague and would
        bridge two sides, so it stays separate.
        """
        wrap = lambda a: f"{question} {a}."
        n = len(answers)
        pairs = [(wrap(answers[i]), wrap(answers[j])) for i in range(n) for j in range(n) if i != j]
        flat = iter(self._entails(pairs))
        E = np.zeros((n, n), dtype=bool)
        for i in range(n):
            for j in range(n):
                if i != j:
                    E[i, j] = next(flat)

        reps: list[int] = []
        ids: list[int] = []
        for i in range(n):
            both = [c for c, r in enumerate(reps) if E[i, r] and E[r, i]]
            one = [c for c, r in enumerate(reps) if E[i, r] or E[r, i]]
            if both:
                ids.append(both[0])
            elif len(one) == 1:
                ids.append(one[0])
            else:
                reps.append(i)
                ids.append(len(reps) - 1)
        return ids


_CONJ = re.compile(r"\s*(?:,|;|/|&|\band\b)\s*")


def is_redundant_conjunction(norm_raw: str, others: set[str]) -> bool:
    """True if `norm_raw` ("Mahesh Bhatt, Raj Kapoor") splits into 2+ parts that are all other answers."""
    parts = [normalize(x) for x in _CONJ.split(norm_raw) if normalize(x)]
    return len(parts) >= 2 and all(x in others for x in parts)


def build_candidate_set(question: str, raw: dict, clusterer: EntailmentClusterer | None,
                        max_candidates: int = 6) -> CandidateSet:
    """Normalize, drop abstentions, merge exact duplicates, cluster by entailment."""
    all_answers = [a for src in ("solo", "full", "list", "closed_book") for a in raw.get(src, [])]
    real = [a for a in all_answers if not is_abstain(a)]

    # Exact duplicates after normalization share one entry; count support.
    by_norm: dict[str, list[str]] = {}
    for a in real:
        by_norm.setdefault(normalize(a), []).append(a)
    norms = sorted(by_norm, key=lambda n: -len(by_norm[n]))
    norms = [n for n in norms if not is_redundant_conjunction(by_norm[n][0], set(by_norm) - {n})]

    if clusterer is not None and len(norms) > 1:
        cid = clusterer.cluster(question, [by_norm[n][0] for n in norms])
    else:
        cid = list(range(len(norms)))

    groups: dict[int, list[str]] = {}
    for n, c in zip(norms, cid):
        groups.setdefault(c, []).extend(by_norm[n])
    ordered = sorted(groups.values(), key=len, reverse=True)[:max_candidates]

    def representative(cluster: list[str]) -> str:
        """Most supported normalized form, then its most common spelling, then shortest."""
        norm_counts = Counter(normalize(a) for a in cluster)
        best = min(norm_counts, key=lambda n: (-norm_counts[n], len(n)))
        spellings = Counter(a for a in cluster if normalize(a) == best)
        return min(spellings, key=lambda a: (-spellings[a], len(a)))

    candidates = [representative(c) for c in ordered] + [ABSTAIN]
    abstain_idx = len(candidates) - 1
    index = {a: k for k, c in enumerate(ordered) for a in c}
    # A solo answer whose cluster was cut by max_candidates also maps to -1.
    solo = [abstain_idx if is_abstain(a) else index.get(a, -1) for a in raw["solo"]]
    return CandidateSet(candidates, ordered, solo, raw)


def enumerate_candidates(model, tok, example: Example, clusterer: EntailmentClusterer | None = None,
                         n_full: int = 5, temperature: float = 0.7, seed: int = 0,
                         cache: GenCache | None = None) -> CandidateSet:
    raw = generate_raw_answers(model, tok, example, n_full=n_full, temperature=temperature, seed=seed, cache=cache)
    return build_candidate_set(example.question, raw, clusterer)


def answer_cluster(cs: CandidateSet, answer: str) -> int:
    """Candidate index a raw answer belongs to; abstain_idx for abstentions, -1 if cut."""
    if is_abstain(answer):
        return cs.abstain_idx
    for k, cluster in enumerate(cs.clusters):
        if answer in cluster:
            return k
    return -1
