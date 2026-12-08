"""Scorer checks (determinism, cached vs reference scorer, tokenizer boundary), on GPU with Qwen2.5-0.5B."""

import numpy as np
import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPT = "Document:\nThe bridge opened in 1937.\n\nQuestion: When did the bridge open?"
CANDS = ["1937", "1938", "May 27, 1937", "unknown"]


@pytest.fixture(scope="module")
def model_tok():
    from trust_issues.models import load_model

    return load_model(MODEL)


def test_same_prompt_scored_twice_is_identical(model_tok):
    from trust_issues.scoring import score_candidates

    a = score_candidates(*model_tok, PROMPT, CANDS)
    b = score_candidates(*model_tok, PROMPT, CANDS)
    assert a == b


def test_cached_scorer_matches_reference(model_tok):
    from trust_issues.scoring import score_candidates, score_candidates_reference

    fast = score_candidates(*model_tok, PROMPT, CANDS)
    ref = score_candidates_reference(*model_tok, PROMPT, CANDS)
    assert np.allclose(fast, ref, atol=0.1), (fast, ref)


def test_supported_answer_scores_highest(model_tok):
    from trust_issues.scoring import score_candidates

    s = score_candidates(*model_tok, PROMPT, ["1937", "1938"])
    assert s[0] > s[1]


def test_terminator_penalizes_truncated_answer(model_tok):
    """'May 27' alone should lose probability once the end token is scored,
    because the model wants to continue with ', 1937'."""
    from trust_issues.scoring import score_candidates

    prompt = "Document:\nThe bridge opened on May 27, 1937.\n\nQuestion: On what date did the bridge open?"
    with_t = score_candidates(*model_tok, prompt, ["May 27"], terminator=True)[0]
    without = score_candidates(*model_tok, prompt, ["May 27"], terminator=False)[0]
    assert with_t < without


def test_boundary_check_runs(model_tok):
    from trust_issues.prompts import chat_prefix
    from trust_issues.scoring import encode_candidates

    tok = model_tok[1]
    pre, suf, n = encode_candidates(tok, chat_prefix(tok, PROMPT), CANDS)
    assert all(len(s) == k + 1 for s, k in zip(suf, n))


@pytest.fixture(scope="module")
def model_tok_fp32():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).cuda().eval()
    return model, tok


BATCH_PROMPTS = [PROMPT, "Question: When did the bridge open?",
                 "Document:\nThe bridge opened in 1938 after delays.\n\n" + PROMPT]


def test_batched_scorer_matches_single_at_fp32(model_tok_fp32):
    """Left padding, position ids and the repeated cache are exact: at fp32 the
    batched scorer equals one-prompt-at-a-time scoring."""
    from trust_issues.scoring import score_candidates, score_prompts

    batched = score_prompts(*model_tok_fp32, BATCH_PROMPTS, CANDS, token_budget=10_000)
    single = np.array([score_candidates(*model_tok_fp32, p, CANDS) for p in BATCH_PROMPTS])
    assert np.allclose(batched, single, atol=1e-3), (batched, single)


def test_batched_scorer_is_deterministic_at_bf16(model_tok):
    from trust_issues.scoring import score_prompts

    a = score_prompts(*model_tok, BATCH_PROMPTS, CANDS, token_budget=10_000)
    b = score_prompts(*model_tok, BATCH_PROMPTS, CANDS, token_budget=10_000)
    assert (a == b).all()
