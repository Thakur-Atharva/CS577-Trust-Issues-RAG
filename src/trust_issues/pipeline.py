"""Pass B for one question: score every candidate under several subset designs.

All designs share one scorer call path (trust_issues.scoring.score_prompts):

- random:  n i.i.d. Bernoulli(1/2) masks -> the method's design matrix V, Y
- full:    all documents -> Y_full (for the runner-up-probability baseline)
- loo:     all documents minus one, for each document -> Y_loo (leave-one-out baseline)
- judge:   all documents, asked "do they conflict? Yes/No" -> log p(Yes) - log p(No)
- solo:    each document alone -> Y_solo (the solo+full baseline; score_solo)

Only `random` feeds W. The other designs are baselines and never enter V.
"""

from __future__ import annotations

import time

import numpy as np
import torch


from trust_issues.data import Example
from trust_issues.masks import question_rng, sample_masks
from trust_issues.prompts import build_context, build_prompt, chat_prefix
from trust_issues.scoring import score_prompts


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

JUDGE_QUESTION = "Do the documents give conflicting answers to this question? Answer Yes or No."


def judge_prompt(question: str, documents: tuple[str, ...]) -> str:
    ctx = build_context(documents, np.ones(len(documents), dtype=int))
    return f"Below are documents retrieved for a question.\n\n{ctx}\n\nQuestion: {question}\n\n{JUDGE_QUESTION}"


def _timed(fn):
    _sync()
    t0 = time.perf_counter()
    out = fn()
    _sync()
    return out, time.perf_counter() - t0


def score_item(model, tok, example: Example, candidates: list[str], n_masks: int = 64, seed: int = 0,
               loo: bool = True, judge: bool = True) -> dict:
    p = len(example.documents)
    prompts = lambda masks: [build_prompt(example.question, build_context(example.documents, v)) for v in masks]
    n_tok = lambda ps: int(sum(len(tok(chat_prefix(tok, x), add_special_tokens=False).input_ids) for x in ps))

    V = sample_masks(n_masks, p, question_rng(seed, example.qid))
    mask_prompts = prompts(V)
    Y, t_masks = _timed(lambda: score_prompts(model, tok, mask_prompts, candidates))
    full_prompts = prompts([np.ones(p, dtype=int)])
    Y_full, t_full = _timed(lambda: score_prompts(model, tok, full_prompts, candidates)[0])
    out = dict(V=V, Y=Y, Y_full=Y_full, t_masks=t_masks, t_full=t_full,
               tokens_masks=n_tok(mask_prompts), tokens_full=n_tok(full_prompts))
    if loo:
        V_loo = 1 - np.eye(p, dtype=np.int8)
        loo_prompts = prompts(V_loo)
        out["Y_loo"], out["t_loo"] = _timed(lambda: score_prompts(model, tok, loo_prompts, candidates))
        out["V_loo"], out["tokens_loo"] = V_loo, n_tok(loo_prompts)
    if judge:
        jp = [judge_prompt(example.question, example.documents)]
        s, out["t_judge"] = _timed(lambda: score_prompts(model, tok, jp, ["Yes", "No"])[0])
        out["judge_logodds"] = float(s[0] - s[1])
    return out


def score_solo(model, tok, example: Example, candidates: list[str]) -> dict:
    """Each document alone (p prompts). Baseline only; never enters V."""
    p = len(example.documents)
    V_solo = np.eye(p, dtype=np.int8)
    ps = [build_prompt(example.question, build_context(example.documents, v)) for v in V_solo]
    Y_solo, t_solo = _timed(lambda: score_prompts(model, tok, ps, candidates))
    return dict(V_solo=V_solo, Y_solo=Y_solo, t_solo=t_solo)
