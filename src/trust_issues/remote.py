"""Pass B on a bigger GPU: teacher-forced scoring through an OpenAI-compatible vLLM server.

Same method as trust_issues.scoring.score_prompts. The prompt text, the chat template
(rendered here, with the model's own Hugging Face tokenizer), the candidate tokens, the
end-of-turn token and the tokenizer boundary check are all computed locally by the same
functions; only the forward pass runs on the server. The server receives token ids, so its
own tokenization never enters.

For each (prompt, candidate) pair one /v1/completions request is sent with the ids of
prefix + candidate + end-of-turn and `prompt_logprobs`, and the candidate's tokens are
summed. vLLM returns the log-probability of every prompt token, so this is exactly
f_k(v) = sum_t log p(a_t | q, C(v), a_<t).

Start a server (vLLM 0.33.0, one GPU with at least 80 GB for the BF16 checkpoint):
    vllm serve Qwen/Qwen3.5-35B-A3B --enable-prefix-caching --language-model-only \
        --max-model-len 32768 --gpu-memory-utilization 0.92
and run, with the same model id for the tokenizer:
    python scripts/run_method.py --stage b --backend vllm --base-url http://localhost:8000/v1 \
        --scorer Qwen/Qwen3.5-35B-A3B --n-masks 64
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from trust_issues.prompts import chat_prefix
from trust_issues.scoring import encode_candidates


class RemoteScorer:
    """Stands in for the model object in trust_issues.pipeline (score_prompts dispatches on is_remote)."""

    is_remote = True
    device = "remote"

    def __init__(self, base_url: str, served_name: str, concurrency: int = 32, api_key: str | None = None,
                 timeout: float = 600.0):
        self.urls = [u.rstrip("/") for u in base_url.split(",")]   # several servers: requests are spread
        self.name = served_name
        self.pool = ThreadPoolExecutor(concurrency)
        self.key = api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")
        self.timeout = timeout
        self.stats = {"requests": 0, "prompt_tokens": 0}

    def parameters(self):   # default_token_budget() counts parameters; nothing to count here
        return iter(())

    def _post(self, url: str, body: dict) -> dict:
        req = urllib.request.Request(url + "/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {self.key}"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read())
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)

    def _score_one(self, i: int, pre_ids: list[int], suffix: list[int]) -> float:
        ids = pre_ids + suffix
        body = {"model": self.name, "prompt": ids, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 0}
        out = self._post(self.urls[i % len(self.urls)], body)
        lps = out["choices"][0]["prompt_logprobs"]
        self.stats["requests"] += 1
        self.stats["prompt_tokens"] += len(ids)
        # lps[pos] maps token id (as a string) -> {"logprob": ...}; the actual prompt token is always present.
        return float(sum(lps[pos][str(t)]["logprob"] for pos, t in zip(range(len(pre_ids), len(ids)), suffix)))

    def score_prompts(self, tok, prompts: list[str], candidates: list[str], terminator: bool = True) -> np.ndarray:
        jobs = []
        for i, p in enumerate(prompts):
            pre_ids, suffixes, _ = encode_candidates(tok, chat_prefix(tok, p), candidates, terminator)
            for k, s in enumerate(suffixes):
                jobs.append((i, k, self.pool.submit(self._score_one, i, pre_ids, s)))
        out = np.zeros((len(prompts), len(candidates)))
        for i, k, f in jobs:
            out[i, k] = f.result()
        return out
