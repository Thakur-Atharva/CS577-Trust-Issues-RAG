"""Compute every method's output per item from the caches. No GPU, no labels.

    python scripts/analyze.py --scorer Qwen2.5-1.5B-Instruct --generator Qwen2.5-7B-Instruct
    -> outputs/analysis/{scorer}.jsonl

For our method, rho is computed over a grid of analysis settings (mask count n,
spread definition, score normalization, spread threshold). The setting is
chosen on the validation split by the evaluation scripts, never here.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, softmax

from trust_issues import cache
from trust_issues.attribution import fit_W
from trust_issues.candidates import ABSTAIN, answer_cluster
from trust_issues.conflict import SPREADS, conflict, max_second_answer_prob, pairwise_opposition

N_GRID = (8, 16, 32, 64)
TAU_GRID = (0.0, 0.5, 1.0, 2.0)
ALPHA = 0.05


def normalize(Y: np.ndarray) -> np.ndarray:
    """Log-probabilities renormalized over the candidate set."""
    return Y - logsumexp(Y, axis=-1, keepdims=True)


def rho_grid(W: np.ndarray, abstain: int | None) -> dict:
    out = {}
    for sp in SPREADS:
        for tau in TAU_GRID:
            r = conflict(W, threshold=tau, abstain_idx=abstain, spread=sp)
            out[f"{sp}|{tau}"] = [r.rho, r.rho_count, r.m2]
    return out


def solo_scores(cs) -> dict:
    real = [s for s in cs.solo if 0 <= s < cs.abstain_idx]
    counts = sorted(np.bincount(real).tolist(), reverse=True) if real else []
    counts = [c for c in counts if c > 0]
    ratio = counts[1] / counts[0] if len(counts) > 1 else 0.0
    return {"solo_ratio": ratio}


def semantic_entropy(cs) -> float:
    ids = [answer_cluster(cs, a) for a in cs.raw.get("full", [])]
    if not ids:
        return 0.0
    _, c = np.unique(ids, return_counts=True)
    q = c / c.sum()
    return float(-(q * np.log(q)).sum())


def perdoc_scored(Y_solo, abstain) -> float:
    """Per-document answers read from the scorer (each document alone, argmax over the candidates):
    documents on the second most common answer over documents on the most common. Documents whose
    argmax is `unknown` abstain. Works for fixed candidates too, unlike Pass A's solo answers."""
    fav = [int(k) for k in np.argmax(Y_solo, axis=1) if k != abstain]
    counts = sorted(np.bincount(fav).tolist(), reverse=True) if fav else []
    counts = [c for c in counts if c > 0]
    return counts[1] / counts[0] if len(counts) > 1 else 0.0


def solo_full(Y_full, Y_solo, abstain) -> float:
    """Answer probabilities per document: trust_issues.conflict.max_second_answer_prob over each document alone."""
    return max_second_answer_prob(Y_full, Y_solo, abstain)


def analyze(d: dict, cs, fixed: bool = False) -> dict:
    V, Y, cands = d["V"], d["Y"], d["candidates"]
    abstain = cands.index(ABSTAIN) if ABSTAIN in cands else None
    p, K = V.shape[1], len(cands)
    row = {"p": p, "K": K, "candidates": cands, "abstain_idx": abstain, "n_masks": len(V)}

    # Our method over the analysis grid.
    grid, opp = {}, {}
    for n in [n for n in N_GRID if n <= len(V)]:
        for norm in ("raw", "norm"):
            Yn = Y[:n] if norm == "raw" else normalize(Y[:n])
            Wn = fit_W(V[:n], Yn, alpha=ALPHA)
            grid[f"{n}|{norm}"] = rho_grid(Wn, abstain)
            opp[f"{n}|{norm}"] = pairwise_opposition(Wn, abstain)
    row["rho"] = grid
    row["opposition"] = opp

    # Main W (all masks, raw scores), used for the sides (side F1).
    row["W"] = fit_W(V, Y, alpha=ALPHA).round(4).tolist()

    # Full-context baselines: runner-up probability over the real candidates.
    real = [k for k in range(K) if k != abstain]
    if len(real) >= 2:
        pr = softmax(d["Y_full"][real])
        row["runner_up"] = float(np.sort(pr)[::-1][1])
    else:
        row["runner_up"] = 0.0

    # Leave-one-out: same scorer and readout, p+1 prompts.
    if "Y_loo" in d:
        loo = {}
        for norm in ("raw", "norm"):
            Yf, Yl = (d["Y_full"], d["Y_loo"]) if norm == "raw" else (normalize(d["Y_full"]), normalize(d["Y_loo"]))
            W_loo = Yf[None, :] - Yl
            loo[norm] = rho_grid(W_loo, abstain)
            if norm == "raw":
                row["W_loo"] = W_loo.round(4).tolist()
        row["rho_loo"] = loo
    if "judge_logodds" in d:
        row["judge_direct"] = float(d["judge_logodds"])

    # Pass A baselines (none for fixed candidates: there is no Pass A).
    if not fixed:
        row.update(solo_scores(cs))
        row["semantic_entropy"] = semantic_entropy(cs)
        row["solo"] = cs.solo

    # Cost.
    for k in ("t_masks", "t_full", "t_loo", "t_judge", "tokens_masks", "tokens_full", "tokens_loo"):
        if k in d:
            row[k] = float(d[k])
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer", required=True, help="cache subfolder, e.g. Qwen2.5-1.5B-Instruct")
    ap.add_argument("--generator", default="Qwen2.5-7B-Instruct")
    ap.add_argument("--prefix", default="", help="only question ids starting with this, e.g. ramdocs_")
    args = ap.parse_args()

    files = sorted((cache.CACHE_ROOT / args.scorer).glob(f"{args.prefix}*.npz"))
    out = Path("outputs/analysis") / f"{args.scorer}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for path in files:
            d = cache.load_scores(path)
            cpath = cache.candidates_path(args.generator, path.stem)
            if not cpath.exists():   # yes/no questions: fixed candidates, no Pass A
                cpath = cache.candidates_path("yesno", path.stem)
            cs = cache.load_candidates(cpath)
            meta = json.loads(cpath.read_text())
            row = {"qid": path.stem, **analyze(d, cs, fixed=meta.get("fixed", False)),
                   "passA_seconds": meta.get("seconds"), "passA_fresh": meta.get("fresh")}
            spath = path.parent / "solo" / path.name
            if spath.exists():
                sd = np.load(spath, allow_pickle=True)
                assert list(sd["candidates"]) == list(d["candidates"]), spath
                row["solo_full"] = solo_full(d["Y_full"], sd["Y_solo"], row["abstain_idx"])
                row["perdoc_scored"] = perdoc_scored(sd["Y_solo"], row["abstain_idx"])
                row["t_solo"] = float(sd["t_solo"])
            f.write(json.dumps(row) + "\n")
    print(f"{len(files)} items -> {out}")


if __name__ == "__main__":
    main()
