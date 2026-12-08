"""Detection results (Tables 1 and 2, Figure 3, Appendix tables): matched AUROC of every method.

    python scripts/evaluate_detection.py --dataset ramdocs --scorer Qwen2.5-1.5B-Instruct
    -> outputs/detection/{dataset}_{scorer}.json, and a table on stdout

Needs outputs/analysis/{scorer}.jsonl (scripts/analyze.py) and, for sentence-pair NLI, cache/nli/.

- RAMDocs: positives are the conflict questions; negatives are the natural no-conflict questions and the
  clean twins. NatConfQA: conflict questions against its natural negatives (it has no twins).
- Every method's read-out setting is chosen on the validation split (trust_issues.eval.detection); numbers are
  reported on test. Our detection score is M2 (`ours_m2`), the reference for paired differences.
- RAMDocs injection control: each method's threshold is chosen by Youden's J on validation conflicts vs
  natural + twin negatives; the false-alarm rates are then measured on the test twins and on the same twins
  with two invented, mutually contradicting documents inserted (`injection` in the output).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from trust_issues.eval.detection import REFERENCE, auroc, build_methods, ci, cluster_draws, has, load_rows, matched_auroc
from trust_issues.eval.variants import build_items


def nli_score(q):
    path = Path(f"cache/nli/{q}.json")
    return json.loads(path.read_text())["score"] if path.exists() else None


def nli_seconds(q):
    return json.loads(Path(f"cache/nli/{q}.json").read_text())["seconds"]


def youden(pos, neg):
    best, thr = -1, None
    for t in np.unique(np.r_[pos, neg]):
        jv = np.mean(np.asarray(pos) >= t) - np.mean(np.asarray(neg) >= t)
        if jv > best:
            best, thr = jv, t
    return float(thr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["ramdocs", "natconfqa"], required=True)
    ap.add_argument("--scorer", required=True, help="name of the scorer's cache folder, e.g. Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", type=Path, default=Path("outputs/detection"))
    args = ap.parse_args()
    ds = args.dataset

    rows = load_rows(args.scorer, ds)
    kinds = ("conflict", "natural_neg", "twin") if ds == "ramdocs" else ("conflict", "natural_neg")
    items = [i for i in build_items(kinds=kinds, dataset=ds) if i.example.qid in rows]
    dev = [i for i in items if i.split == "dev"]
    test_all = [i for i in items if i.split == "test"]
    M, chosen = build_methods(rows, dev)
    M["nli_sentence"] = (nli_score, nli_seconds, "sentence-pair NLI, DeBERTa-v3-large, max contradiction")

    # A method that lacks more than 5% of the test items is left out rather than shrinking the set for all.
    dropped = {n: sum(not has(s, i.example.qid) for i in test_all) for n, (s, _, _) in M.items()}
    excluded = {n: c for n, c in dropped.items() if c > 0.05 * len(test_all)}
    for n, c in excluded.items():
        print(f"excluded {n}: no score for {c} of {len(test_all)} test items")
        del M[n]
    test = [i for i in test_all if all(has(s, i.example.qid) for s, _, _ in M.values())]
    y = np.array([i.is_conflict for i in test])
    p = np.array([len(i.example.documents) for i in test])
    draws = cluster_draws([i.base_qid for i in test])
    S = {n: np.array([s(i.example.qid) for i in test], float) for n, (s, _, _) in M.items()}
    ref = S[REFERENCE]
    neg_sizes = set(p[~y])
    out = {"dataset": ds, "scorer": args.scorer, "chosen_on_dev": chosen, "excluded": excluded, "methods": {},
           "n_test": {k: sum(i.kind == k for i in test) for k in kinds}, "n_test_before_intersection": len(test_all),
           "n_conflict_without_same_size_negative": int(sum(n not in neg_sizes for n in p[y]))}
    conf = [i for i in test if i.is_conflict]
    print(f"{ds} {args.scorer}: test {out['n_test']} (of {len(test_all)})")
    print("| Method | Matched AUROC [95% CI] | minus ours_m2 [95% CI] | Plain AUROC | s/q |\n|---|---|---|---|---|")
    for n, s in sorted(S.items(), key=lambda kv: -matched_auroc(y, kv[1], p)):
        m = {"description": M[n][2], "matched": matched_auroc(y, s, p),
             "matched_ci": ci([matched_auroc(y[d], s[d], p[d]) for d in draws]),
             "auroc": auroc(y, s), "auroc_ci": ci([auroc(y[d], s[d]) for d in draws])}
        d = "reference"
        if n != REFERENCE:
            m["matched_minus_ours_m2"] = m["matched"] - matched_auroc(y, ref, p)
            m["matched_minus_ours_m2_ci"] = ci([matched_auroc(y[k], s[k], p[k]) - matched_auroc(y[k], ref[k], p[k])
                                                for k in draws])
            d = f"{m['matched_minus_ours_m2']:+.3f} [{m['matched_minus_ours_m2_ci'][0]:+.3f}, {m['matched_minus_ours_m2_ci'][1]:+.3f}]"
        sec = ""
        try:   # median seconds per test conflict question, on the GPU that produced the cache
            m["seconds_median"] = float(np.median([M[n][1](i.example.qid) for i in conf]))
            sec = f"{m['seconds_median']:.2f}"
        except (KeyError, TypeError, FileNotFoundError):
            pass
        out["methods"][n] = m
        print(f"| {n} | {m['matched']:.3f} [{m['matched_ci'][0]:.3f}, {m['matched_ci'][1]:.3f}] | {d} | {m['auroc']:.3f} | {sec} |")

    if ds == "ramdocs":
        inj = [i for i in build_items(kinds=("inject",), dataset=ds) if i.split == "test"]
        twins_test = [i for i in test if i.kind == "twin"]
        pairs = [(t, j) for t in twins_test for j in inj if j.base_qid == t.base_qid]
        if pairs:
            out["injection"] = {}
            print("\nInjection control (threshold by Youden's J on validation; rates on test)")
            print("| Method | TPR | FA natural | FA twin | FA injected twin | injected-vs-twin AUROC |\n|---|---|---|---|---|---|")
            for n, (s, _, _) in M.items():
                if not all(has(s, j.example.qid) for _, j in pairs):
                    continue
                thr = youden([s(i.example.qid) for i in dev if i.kind == "conflict"],
                             [s(i.example.qid) for i in dev if i.kind in ("natural_neg", "twin")])
                rate = lambda xs: float(np.mean([s(i.example.qid) >= thr for i in xs]))
                r = {"threshold": thr, "tpr": rate(conf), "fa_natural": rate([i for i in test if i.kind == "natural_neg"]),
                     "fa_twin": rate([t for t, _ in pairs]), "fa_inject": rate([j for _, j in pairs]),
                     "inject_vs_twin_auroc": auroc(np.r_[np.ones(len(pairs)), np.zeros(len(pairs))],
                                                   np.r_[[s(j.example.qid) for _, j in pairs], [s(t.example.qid) for t, _ in pairs]]),
                     "n_pairs": len(pairs)}
                out["injection"][n] = r
                print(f"| {n} | {r['tpr']:.3f} | {r['fa_natural']:.3f} | {r['fa_twin']:.3f} | {r['fa_inject']:.3f} | {r['inject_vs_twin_auroc']:.3f} |")

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{ds}_{args.scorer}.json"
    path.write_text(json.dumps(out, indent=1))
    print("->", path)


if __name__ == "__main__":
    main()
