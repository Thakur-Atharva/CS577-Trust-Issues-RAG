"""Print the method's output for one question: candidates, effect table W, each document's side, and M2.

    python scripts/show_question.py --scorer Qwen2.5-1.5B-Instruct --qid ramdocs_0073
    python scripts/show_question.py --scorer Qwen2.5-0.5B-Instruct_smoke --qid ramdocs_0073

Reads cache/{scorer}/{qid}.npz (Pass B). The read-out here is fixed (raw scores, positive-push strength,
tau 1.0, the setting chosen on validation for the 1.5B scorer); the evaluation scripts choose it per scorer.
"""

import argparse

import numpy as np

from trust_issues import cache
from trust_issues.attribution import fit_W
from trust_issues.candidates import ABSTAIN
from trust_issues.conflict import conflict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer", required=True, help="cache folder, e.g. Qwen2.5-1.5B-Instruct")
    ap.add_argument("--qid", required=True)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--spread", default="pospull", choices=["range", "margin", "pospull"])
    args = ap.parse_args()

    d = cache.load_scores(cache.scores_path(args.scorer, args.qid))
    cands = d["candidates"]
    abstain = cands.index(ABSTAIN) if ABSTAIN in cands else None
    W = fit_W(d["V"], d["Y"], alpha=0.05)
    r = conflict(W, threshold=args.tau, abstain_idx=abstain, spread=args.spread)
    print(f"{args.qid}: {d['V'].shape[1]} documents, {len(d['V'])} masks, scorer {args.scorer}")
    print("effect table W (nats; rows = documents, columns = candidates):")
    width = max(12, *(len(c) for c in cands))
    print(" " * 6 + "".join(f"{c[:width]:>{width + 2}}" for c in cands) + "   side")
    for s, row in enumerate(W):
        side = cands[r.allegiance[s]] if r.allegiance[s] >= 0 else "-"
        print(f"doc {s + 1:<2}" + "".join(f"{v:>{width + 2}.2f}" for v in row) + f"   {side}")
    if len([c for c in cands if c != ABSTAIN]) < 2:
        print("only one candidate besides 'unknown', so no document can take a side and there is no conflict")
    else:
        print("support per answer: " + (", ".join(f"{c} {m:.2f}" for c, m in zip(cands, r.mass) if m > 0) or "none"))
    print(f"M2 = {r.m2:.2f} nats (0 when every document that takes a side picks the same answer); "
          f"split ratio rho = {r.rho:.2f}")


if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True)
    main()
