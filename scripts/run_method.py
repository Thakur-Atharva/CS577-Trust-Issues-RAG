"""Run the GPU stages over the evaluation items and cache everything.

Items are RAMDocs conflict questions, natural no-conflict questions, clean
twins and injected twins (trust_issues.eval.variants), or with --dataset natconfqa
the NatConfQA yes/no questions (conflict vs natural no-conflict). Stages:

    a          Pass A: candidate generation          cache/candidates/{generator}/{qid}.json
    fixed      yes/no questions: write the fixed candidates (Yes, No, unknown)
                                                     cache/candidates/yesno/{qid}.json
    b          Pass B: masks, full context, leave-one-out and direct-judge scores
                                                     cache/{scorer}/{qid}.npz
    solo       each document alone (solo+full baseline)  cache/{scorer}/solo/{qid}.npz
    nli        pairwise sentence NLI baseline        cache/nli/{qid}.json

Examples:
    python scripts/run_method.py --stage a --split all
    python scripts/run_method.py --stage b --scorer Qwen/Qwen2.5-1.5B-Instruct --n-masks 64
    python scripts/run_method.py --stage nli --split all

    # NatConfQA: fixed candidates instead of Pass A, then the same Pass B
    python scripts/run_method.py --dataset natconfqa --stage fixed
    python scripts/run_method.py --dataset natconfqa --stage b --n-masks 64
    python scripts/run_method.py --dataset natconfqa --stage solo
"""

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

import yaml
from tqdm import tqdm

from trust_issues import cache
from trust_issues.eval.variants import build_items
from trust_issues.models import load_model as _load_local, short_name

ARGS = None


def load_model(name):
    """Local transformers model, or with --backend vllm a RemoteScorer plus the model's tokenizer."""
    if ARGS is not None and ARGS.backend == "vllm":
        from transformers import AutoTokenizer

        from trust_issues.remote import RemoteScorer
        return RemoteScorer(ARGS.base_url, ARGS.served_name or name, ARGS.concurrency), AutoTokenizer.from_pretrained(name)
    return _load_local(name)


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

KIND_ORDER = {"conflict": 0, "natural_neg": 1, "twin": 2, "inject": 3}


def select(cfg, args):
    kinds = tuple(k for k in args.kinds if args.dataset == "ramdocs" or k in ("conflict", "natural_neg"))
    items = build_items(cfg["seed"], cfg["dev_size"], kinds=kinds, dataset=args.dataset)
    if args.split != "all":
        items = [i for i in items if i.split == args.split]
    if args.qids:
        items = [i for i in items if i.example.qid in set(args.qids) or i.base_qid in set(args.qids)]
    # Originals first: their Pass A runs from scratch, so its timing is the honest cost.
    items.sort(key=lambda i: (KIND_ORDER[i.kind], i.example.qid))
    return items[: args.limit] if args.limit else items


def free(*objs):
    del objs
    gc.collect()
    torch.cuda.empty_cache()


def stage_a(items, cfg, args):
    from trust_issues.candidates import EntailmentClusterer, GenCache, enumerate_candidates

    gen = short_name(args.generator)
    todo = [i for i in items if args.overwrite or not cache.candidates_path(gen, i.example.qid).exists()]
    if not todo:
        return
    model, tok = load_model(args.generator)
    clusterer = EntailmentClusterer(cfg["pass_a"]["nli_model"])
    gcache = GenCache(cache.CACHE_ROOT / "gen" / f"{gen}.jsonl")
    for it in tqdm(todo, desc=f"Pass A [{gen}]"):
        n_before = len(gcache.data)
        _sync()
        t0 = time.perf_counter()
        cs = enumerate_candidates(model, tok, it.example, clusterer, n_full=cfg["pass_a"]["n_full"],
                                  temperature=cfg["pass_a"]["temperature"], seed=cfg["seed"], cache=gcache)
        _sync()
        secs = time.perf_counter() - t0
        cache.save_candidates(cache.candidates_path(gen, it.example.qid), cs, generator=args.generator,
                              seconds=secs, fresh=(len(gcache.data) - n_before) > 0)
    free(model, tok, clusterer)


def stage_fixed(items, cfg, args):
    """Yes/no questions: the candidates follow from the question type, so Pass A is skipped."""
    from trust_issues.candidates import CandidateSet
    from trust_issues.data.natconfqa import YES_NO

    for it in items:
        cs = CandidateSet(list(YES_NO), [["Yes"], ["No"]], [len(YES_NO) - 1] * len(it.example.documents), {})
        cache.save_candidates(cache.candidates_path("yesno", it.example.qid), cs, generator="yesno",
                              seconds=0.0, fresh=False, fixed=True)


def stage_b(items, cfg, args):
    from trust_issues.pipeline import score_item

    scorer = short_name(args.scorer) + args.tag
    gen = short_name(args.generator)
    todo = [i for i in items if args.overwrite or not cache.scores_path(scorer, i.example.qid).exists()]
    if not todo:
        return
    model, tok = load_model(args.scorer)
    for it in tqdm(todo, desc=f"Pass B [{scorer}]"):
        cands = cache.load_candidates(cache.candidates_path(gen, it.example.qid)).candidates
        res = score_item(model, tok, it.example, cands, n_masks=args.n_masks, seed=cfg["seed"],
                         loo=not args.no_extras, judge=not args.no_extras)
        cache.save_scores(cache.scores_path(scorer, it.example.qid), res.pop("V"), res.pop("Y"), cands,
                          cfg["seed"], scorer=args.scorer, generator=args.generator, **res)
    free(model, tok)


def stage_solo(items, cfg, args):
    from trust_issues.pipeline import score_solo

    scorer = short_name(args.scorer) + args.tag
    gen = short_name(args.generator)
    root = cache.CACHE_ROOT / scorer / "solo"
    todo = [i for i in items if args.overwrite or not (root / f"{i.example.qid}.npz").exists()]
    if not todo:
        return
    root.mkdir(parents=True, exist_ok=True)
    model, tok = load_model(args.scorer)
    for it in tqdm(todo, desc=f"Solo [{scorer}]"):
        cands = cache.load_candidates(cache.candidates_path(gen, it.example.qid)).candidates
        res = score_solo(model, tok, it.example, cands)
        np.savez(root / f"{it.example.qid}.npz", candidates=np.array(cands, dtype=object), **res)
    free(model, tok)


def stage_nli(items, cfg, args):
    from trust_issues.baselines.nli_pairwise import PairwiseNLI

    todo = [i for i in items if args.overwrite or not (cache.CACHE_ROOT / "nli" / f"{i.example.qid}.json").exists()]
    if not todo:
        return
    nli = PairwiseNLI(cfg["pass_a"]["nli_model"])
    for it in tqdm(todo, desc="NLI"):
        out = nli.score(it.example)
        path = cache.CACHE_ROOT / "nli" / f"{it.example.qid}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out))
    free(nli)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    ap.add_argument("--dataset", choices=["ramdocs", "natconfqa"], default="ramdocs")
    ap.add_argument("--stage", choices=["a", "fixed", "b", "solo", "nli"], required=True)
    ap.add_argument("--split", choices=["dev", "test", "all"], default="all")
    ap.add_argument("--kinds", nargs="+", default=["conflict", "natural_neg", "twin", "inject"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--qids", nargs="*", default=None)
    ap.add_argument("--generator", default=None, help="Pass A model (default from config)")
    ap.add_argument("--scorer", default=None, help="Pass B model (default from config)")
    ap.add_argument("--n-masks", type=int, default=None)
    ap.add_argument("--no-extras", action="store_true", help="Pass B: skip leave-one-out and direct judge")
    ap.add_argument("--tag", default="", help="suffix for the Pass B cache folder")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--backend", choices=["local", "vllm"], default="local",
                    help="vllm: Pass B / solo forward passes on an OpenAI-compatible server (see src/trust_issues/remote.py)")
    ap.add_argument("--base-url", default=None, help="server(s), comma-separated, e.g. http://host:8000/v1")
    ap.add_argument("--served-name", default=None, help="model name the server expects (default: --scorer)")
    ap.add_argument("--concurrency", type=int, default=32)
    args = ap.parse_args()
    global ARGS
    ARGS = args
    if args.backend == "vllm" and args.stage not in ("b", "solo"):
        ap.error("--backend vllm supports the scoring stages b and solo only")

    cfg = yaml.safe_load(args.config.read_text())
    args.generator = args.generator or ("yesno" if args.dataset == "natconfqa" else cfg["candidate_model"])
    args.scorer = args.scorer or cfg["model"]
    args.n_masks = args.n_masks or cfg["pass_b"]["n_masks"]
    items = select(cfg, args)
    print(f"{len(items)} items")
    {"a": stage_a, "fixed": stage_fixed, "b": stage_b, "solo": stage_solo, "nli": stage_nli}[args.stage](items, cfg, args)


if __name__ == "__main__":
    main()
