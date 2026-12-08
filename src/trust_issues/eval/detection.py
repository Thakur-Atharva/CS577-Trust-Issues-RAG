"""Detection protocol shared by the evaluation scripts.

- Main metric: AUROC matched on the number of documents. Only conflict / no-conflict pairs with the same
  number of documents are compared, because conflicting questions tend to have more documents.
- Every method is scored on the same test questions. Its read-out setting (score normalization, strength
  definition, threshold tau) is chosen on the validation split by matched AUROC.
- 95% intervals: bootstrap over base questions (RAMDocs: a question together with its clean twin;
  NatConfQA: a topic, because questions on one topic share paragraphs). Paired differences use the same
  draws.

Inputs are the per-question rows of outputs/analysis/{scorer}.jsonl (scripts/analyze.py).
"""

import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from trust_issues.conflict import SPREADS

TAUS = (0.0, 0.5, 1.0, 2.0)
B = 1000
REFERENCE = "ours_m2"
READOUT = {"rho": 0, "rho_count": 1, "m2": 2}


def auroc(y, s) -> float:
    y, s = np.asarray(y), np.asarray(s, float)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def matched_auroc(y, s, strata) -> float:
    """AUROC over conflict / no-conflict pairs in the same stratum (number of documents); ties count 1/2."""
    y, s, strata = np.asarray(y), np.asarray(s, float), np.asarray(strata)
    conc = tot = 0.0
    for k in np.unique(strata):
        a, b = s[(strata == k) & (y == 1)], s[(strata == k) & (y == 0)]
        if len(a) and len(b):
            d = a[:, None] - b[None, :]
            conc += (d > 0).sum() + 0.5 * (d == 0).sum()
            tot += d.size
    return float(conc / tot) if tot else float("nan")


def cluster_draws(bases, b=B, seed=0):
    """Index arrays for a bootstrap over clusters (base questions or topics)."""
    groups = defaultdict(list)
    for i, g in enumerate(bases):
        groups[g].append(i)
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    return [np.concatenate([groups[keys[k]] for k in rng.choice(len(keys), len(keys))]) for _ in range(b)]


def ci(vals):
    vals = [v for v in vals if not np.isnan(v)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [np.nan, np.nan]


def load_rows(scorer, dataset, root=Path("outputs/analysis")):
    """This dataset's rows of the scorer's analysis file, by question id."""
    rows = map(json.loads, (Path(root) / f"{scorer}.jsonl").read_text().splitlines())
    return {r["qid"]: r for r in rows if r["qid"].startswith(f"{dataset}_")}


def ours(row, norm, spread, tau, which, n=None):
    n = n or row["n_masks"]
    return row["rho"][f"{min(n, row['n_masks'])}|{norm}"][f"{spread}|{tau}"][READOUT[which]]


def loo(row, norm, spread, tau, which):
    return row["rho_loo"][norm][f"{spread}|{tau}"][READOUT[which]]


def select(dev, rows, fn, grid):
    """The grid point with the best matched AUROC on the validation items."""
    y = [i.is_conflict for i in dev]
    p = [len(i.example.documents) for i in dev]
    best, arg = -1.0, grid[0]
    for g in grid:
        a = matched_auroc(y, [fn(rows[i.example.qid], *g) for i in dev], p)
        if not np.isnan(a) and a > best:
            best, arg = a, g
    return arg, best


def build_methods(rows, dev, n=None):
    """name -> (score(qid), seconds(qid), description), with settings chosen on `dev`.

    n: use only the first n masks for our method (the mask-count sweep)."""
    nm = lambda row: min(n or row["n_masks"], row["n_masks"])
    r = lambda q: rows[q]
    masks_t = lambda q: r(q)["t_masks"] * nm(r(q)) / r(q)["n_masks"]
    pa = lambda q: r(q).get("passA_seconds") or 0.0
    grid = list(itertools.product(("raw", "norm"), SPREADS, TAUS))
    M, chosen = {}, {}
    for which in ("m2", "rho"):
        g, a = select(dev, rows, lambda row, *x: ours(row, *x, which, n), grid)
        chosen[f"ours_{which}"] = {"norm": g[0], "spread": g[1], "tau": g[2], "dev_matched_auroc": a}
        M[f"ours_{which}"] = (lambda q, g=g, w=which: ours(r(q), *g, w, n), lambda q: pa(q) + masks_t(q),
                              f"our masks, readout {which}")
    g, a = select(dev, rows, lambda row, norm: row["opposition"][f"{nm(row)}|{norm}"], [("raw",), ("norm",)])
    chosen["ours_opposition"] = {"norm": g[0], "dev_matched_auroc": a}
    M["ours_opposition"] = (lambda q, g=g: r(q)["opposition"][f"{nm(r(q))}|{g[0]}"],
                            lambda q: pa(q) + masks_t(q), "our masks, pairwise-opposition readout")
    if all("rho_loo" in rows[q] for q in rows):
        g, a = select(dev, rows, lambda row, *x: loo(row, *x[:3], x[3]), [x + (w,) for x in grid for w in ("m2", "rho")])
        chosen["leave_one_out"] = {"norm": g[0], "spread": g[1], "tau": g[2], "which": g[3], "dev_matched_auroc": a}
        M["leave_one_out"] = (lambda q, g=g: loo(r(q), *g[:3], g[3]), lambda q: pa(q) + r(q)["t_full"] + r(q)["t_loo"],
                              "same scorer, delete one document at a time")
    M["runner_up_prob"] = (lambda q: r(q)["runner_up"], lambda q: pa(q) + r(q)["t_full"], "2nd candidate prob, full context")
    if all("solo_full" in rows[q] for q in rows):
        M["solo_full"] = (lambda q: r(q)["solo_full"], lambda q: pa(q) + r(q)["t_full"] + r(q)["t_solo"],
                          "max 2nd-answer prob over each doc alone + full")
        M["perdoc_scored"] = (lambda q: r(q)["perdoc_scored"], lambda q: pa(q) + r(q)["t_solo"],
                              "per-document answers from the scorer, count ratio")
    if all("solo_ratio" in rows[q] for q in rows):
        M["perdoc_generated"] = (lambda q: r(q)["solo_ratio"], pa, "per-document answers from Pass A, count ratio")
        M["semantic_entropy"] = (lambda q: r(q)["semantic_entropy"], pa, "entropy of sampled full-context answers")
    if all("judge_direct" in rows[q] for q in rows):
        M["judge_same_model"] = (lambda q: r(q)["judge_direct"], lambda q: r(q)["t_judge"], "scorer as yes/no judge")
    M["num_documents"] = (lambda q: r(q)["p"], lambda q: 0.0, "number of documents (the confound)")
    return M, chosen


def has(score, q):
    """True if the method has a finite score for question q."""
    try:
        v = score(q)
        return v is not None and not np.isnan(v)
    except (KeyError, TypeError, FileNotFoundError):
        return False
