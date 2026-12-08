"""Pass B: teacher-forced log-probability of each candidate under one prompt.

Deterministic: the same mask must give the same float. No sampling here.

Two choices beyond a plain per-candidate scorer:

- **End-of-answer token.** Each candidate is scored together with the token
  that closes the assistant turn (`<|im_end|>` for Qwen). Without it, "1937"
  gets credit whenever the model would continue "1937 and 1938", and a short
  candidate that is a prefix of a longer one is scored as if it were the
  whole answer.
- **Boundary check against the concatenation.** Checking `decode(cand_ids) ==
  c` is nearly always true. The real risk is that tokenizing prefix +
  candidate together gives different ids than tokenizing them apart, so
  that is what we compare.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from trust_issues.prompts import chat_prefix


@lru_cache(maxsize=8)
def _terminator_ids(tok) -> tuple[int, ...]:
    """First token the chat template places after an assistant message."""
    marker = "XQZXQZ"
    msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": marker}]
    rendered = tok.apply_chat_template(msgs, tokenize=False)
    after = rendered.split(marker, 1)[1]
    ids = tok(after, add_special_tokens=False).input_ids
    if not ids:
        raise ValueError("chat template puts nothing after the assistant message")
    return (ids[0],)


def encode_candidates(tok, prefix: str, candidates: list[str], terminator: bool = True):
    """Return (prefix_ids, [suffix_ids per candidate], [n answer tokens per candidate])."""
    pre_ids = tok(prefix, add_special_tokens=False).input_ids
    term = list(_terminator_ids(tok)) if terminator else []
    suffixes, n_answer = [], []
    for c in candidates:
        c_ids = tok(c, add_special_tokens=False).input_ids
        joint = tok(prefix + c, add_special_tokens=False).input_ids
        if joint != pre_ids + c_ids:
            # Some tokenizers (SentencePiece) merge the candidate's first token
            # with what precedes it. If the prefix ids are intact, score the
            # candidate exactly as it tokenizes in context.
            if joint[: len(pre_ids)] != pre_ids:
                raise ValueError(f"tokenizer boundary mismatch for candidate {c!r}")
            c_ids = joint[len(pre_ids):]
        suffixes.append(c_ids + term)
        n_answer.append(len(c_ids))
    return pre_ids, suffixes, n_answer


@torch.no_grad()
def score_candidates(model, tok, prompt: str, candidates: list[str], terminator: bool = True) -> list[float]:
    """f_k = sum_t log p(a_t | prompt, a_<t) for each candidate, in nats.

    The prompt is prefilled once; its KV cache is repeated K times and all
    candidate suffixes run as one right-padded batch. Right padding needs no
    attention mask: padded positions come after every real token, so causal
    attention never lets a real token see them, and their outputs are dropped.
    """
    prefix = chat_prefix(tok, prompt)
    pre_ids, suffixes, _ = encode_candidates(tok, prefix, candidates, terminator)
    K, L = len(suffixes), max(len(s) for s in suffixes)
    dev = model.device

    out = model(torch.tensor([pre_ids], device=dev), use_cache=True, logits_to_keep=1)
    first_logits = out.logits[:, -1]                      # predicts suffix token 0
    cache = out.cache
    cache.batch_repeat_interleave(K)

    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    ids = torch.full((K, L), pad, dtype=torch.long, device=dev)
    valid = torch.zeros((K, L), dtype=torch.bool, device=dev)
    for k, s in enumerate(suffixes):
        ids[k, : len(s)] = torch.tensor(s, device=dev)
        valid[k, : len(s)] = True

    suffix_logits = model(ids, cache=cache, use_cache=False).logits
    # Position t's logits predict token t+1: suffix token 0 comes from the prefix
    # pass, suffix token j >= 1 from suffix position j-1.
    logits = torch.cat([first_logits.expand(K, 1, -1), suffix_logits[:, :-1]], dim=1)
    logp = F.log_softmax(logits.float(), dim=-1)
    tok_lp = logp.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    return (tok_lp * valid).sum(1).tolist()


@torch.no_grad()
def score_candidates_reference(model, tok, prompt: str, candidates: list[str], terminator: bool = True) -> list[float]:
    """Slow, obviously-correct scorer: one full forward pass per candidate.

    Kept for tests: score_candidates must agree with it to bf16 tolerance.
    """
    prefix = chat_prefix(tok, prompt)
    pre_ids, suffixes, _ = encode_candidates(tok, prefix, candidates, terminator)
    out = []
    for s in suffixes:
        ids = torch.tensor([pre_ids + s], device=model.device)
        logits = model(ids).logits
        logp = F.log_softmax(logits[:, :-1].float(), -1)
        tok_lp = logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        out.append(tok_lp[0, -len(s):].sum().item())
    return out


def default_token_budget(model) -> int:
    """Prefix tokens per chunk. 24k fits a 24 GB GPU up to ~4B parameters in bf16; the 7B
    model's activations need a smaller chunk. A fixed function of the model, so the batch
    layout (and the bf16 floats) is reproducible."""
    n = sum(p.numel() for p in model.parameters())
    return 24_000 if n <= 4.5e9 else 6_000


@torch.no_grad()
def score_prompts(model, tok, prompts: list[str], candidates: list[str], terminator: bool = True,
                  token_budget: int | None = None) -> np.ndarray:
    """Score every candidate under every prompt. Returns (len(prompts), K) in nats.

    Prompts are processed in chunks of up to `token_budget` prefix tokens. Each
    chunk is one left-padded prefix pass with a KV cache, then one pass over all
    (prompt, candidate) suffixes with the cache repeated K times. Position ids
    are computed from the attention mask, so padding does not shift positions.

    At fp32 this is exactly equal to scoring one prompt at a time. At bf16 the
    chunk layout changes floating-point reduction order, which moves scores by
    up to ~0.5 nats for a 0.5B model: that is the noise floor, measured and
    reported per model. The layout is a deterministic function of the inputs,
    so the same call always returns the same floats.
    """
    if getattr(model, "is_remote", False):   # trust_issues.remote.RemoteScorer: same encoding, server forward pass
        return model.score_prompts(tok, prompts, candidates, terminator)
    if token_budget is None:
        token_budget = default_token_budget(model)
    dev = model.device
    prefixes = [chat_prefix(tok, p) for p in prompts]
    _, suffixes, _ = encode_candidates(tok, prefixes[0], candidates, terminator)
    pre_ids = [tok(x, add_special_tokens=False).input_ids for x in prefixes]
    K, Ls = len(suffixes), max(len(s) for s in suffixes)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    suf = torch.full((K, Ls), pad, dtype=torch.long, device=dev)
    suf_valid = torch.zeros((K, Ls), dtype=torch.long, device=dev)
    for k, s in enumerate(suffixes):
        suf[k, : len(s)] = torch.tensor(s, device=dev)
        suf_valid[k, : len(s)] = 1

    # Chunk in order of length so each chunk needs little padding: at bf16,
    # padding changes the kernels' reduction order and the result by up to
    # ~0.5 nats for small models (exact at fp32; see tests).
    chunks, cur, cur_max = [], [], 0
    for i in sorted(range(len(pre_ids)), key=lambda j: len(pre_ids[j])):
        x = pre_ids[i]
        m = max(cur_max, len(x))
        if cur and m * (len(cur) + 1) * max(1, K // 2) > token_budget:
            chunks.append(cur)
            cur, m = [], len(x)
        cur.append(i)
        cur_max = m
    if cur:
        chunks.append(cur)

    out = np.zeros((len(prompts), K))
    for idx in chunks:
        B, Lp = len(idx), max(len(pre_ids[i]) for i in idx)
        ids = torch.full((B, Lp), pad, dtype=torch.long, device=dev)
        attn = torch.zeros((B, Lp), dtype=torch.long, device=dev)
        for b, i in enumerate(idx):
            x = pre_ids[i]
            ids[b, Lp - len(x):] = torch.tensor(x, device=dev)
            attn[b, Lp - len(x):] = 1
        pos = (attn.cumsum(1) - 1).clamp(min=0)
        o = model(ids, attention_mask=attn, position_ids=pos, use_cache=True, logits_to_keep=1)
        first = o.logits[:, -1]
        cache = o.cache
        cache.batch_repeat_interleave(K)

        s_ids, s_valid = suf.repeat(B, 1), suf_valid.repeat(B, 1)
        attn_full = torch.cat([attn.repeat_interleave(K, 0), s_valid], 1)
        s_pos = attn.sum(1).repeat_interleave(K)[:, None] + torch.arange(Ls, device=dev)[None]
        o2 = model(s_ids, attention_mask=attn_full, position_ids=s_pos, cache=cache, use_cache=False)
        logits = torch.cat([first.repeat_interleave(K, 0)[:, None], o2.logits[:, :-1]], 1)
        lp = F.log_softmax(logits.float(), -1).gather(-1, s_ids[..., None]).squeeze(-1)
        out[idx] = (lp * s_valid).sum(1).view(B, K).cpu().numpy()
    return out
