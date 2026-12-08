"""Localization results (Tables 1 and 2): side F1 on RAMDocs conflict questions (trust_issues.eval.sides).

    python scripts/evaluate_sides.py --scorer Qwen2.5-1.5B-Instruct
    -> outputs/side_f1/{scorer}.json

Needs outputs/analysis/{scorer}.jsonl, cache/{scorer}/solo/ and cache/nli/. Methods: our masks, deleting one
document at a time, each document's answer when read alone (from the scorer, and from the generator's Pass A),
and sentence-pair NLI. Settings (strength definition, threshold) are chosen on the validation split by the
metric reported, then applied to test. The report quotes the "label-free" (group-matched) numbers.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from trust_issues.eval.sides import NLI_TAUS, TAUS, boot, f1, from_nli, from_W, gold_sides, paired_diff
from trust_issues.eval.variants import build_items

OURS = "random masks (ours)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer", required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/side_f1"))
    args = ap.parse_args()
    ana = {r["qid"]: r for r in map(json.loads, open(f"outputs/analysis/{args.scorer}.jsonl"))}
    rows = {"dev": [], "test": []}
    for it in build_items(kinds=("conflict",), dataset="ramdocs"):
        q = it.example.qid
        if q not in ana:
            continue
        a = ana[q]
        nli = Path(f"cache/nli/{q}.json")
        spath = Path(f"cache/{args.scorer}/solo/{q}.npz")
        Ys = None
        if spath.exists():
            sd = np.load(spath, allow_pickle=True)
            assert list(sd["candidates"]) == list(a["candidates"]), spath
            Ys = sd["Y_solo"].tolist()
        rows[it.split].append({"qid": q, "W": a["W"], "W_loo": a.get("W_loo"), "abstain": a["abstain_idx"],
                               "solo": a.get("solo"), "Y_solo": Ys,
                               "gold": gold_sides(it.labels, a["candidates"], a["abstain_idx"]),
                               "pm": json.loads(nli.read_text())["pair_max"] if nli.exists() else None})
    dev, test = rows["dev"], rows["test"]
    print(f"{args.scorer}: {len(test)} test and {len(dev)} validation conflict questions; "
          f"{sum(g >= 0 for r in test for g in r['gold'])} test documents with a labelled side among the candidates")
    out = {"scorer": args.scorer, "n_test": len(test), "methods": {}}
    perq = {}

    def report(name, getter_for, grid, modes=("string", "label-free")):
        for mode in modes:
            best = max(grid, key=lambda g: f1(dev, getter_for(*g), mode)["f1"]) if len(grid) > 1 else grid[0]
            r = f1(test, getter_for(*best), mode)
            perq[(name, mode)] = r["per_q"]
            r["ci"] = boot(r.pop("per_q"))
            r["chosen_on_dev"] = list(best)
            ref = perq.get((OURS, mode))
            if ref is not None and name != OURS:
                r["minus_masks"], r["minus_masks_ci"] = paired_diff(perq[(name, mode)], ref)
            out["methods"].setdefault(name, {})[mode] = r
            print(f"  {name:34s} {mode:10s} F1 {r['f1']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]"
                  f"  P {r['precision']:.3f} R {r['recall']:.3f}  setting {best}"
                  + (f"  minus masks {r['minus_masks']:+.3f} [{r['minus_masks_ci'][0]:+.3f}, {r['minus_masks_ci'][1]:+.3f}]"
                     if "minus_masks" in r else ""))

    grid = list(itertools.product(("margin", "range"), TAUS))
    report(OURS, lambda sp, t: (lambda r: from_W(r["W"], r["abstain"], sp, t)), grid)
    if all(r["W_loo"] is not None for r in dev + test):
        report("leave-one-out", lambda sp, t: (lambda r: from_W(r["W_loo"], r["abstain"], sp, t)), grid)
    if all(r["solo"] is not None for r in dev + test):
        report("per-document answers (Pass A)",
               lambda: (lambda r: [s if 0 <= s != r["abstain"] else -1 for s in r["solo"]]), [()])
    if all(r["Y_solo"] is not None for r in dev + test):
        # The scorer's own answer from each document alone: argmax over all candidates; `unknown` = no side.
        report("per-document answers (scorer)",
               lambda: (lambda r: [int(k) if k != r["abstain"] else -1 for k in np.argmax(np.asarray(r["Y_solo"]), axis=1)]),
               [()])
    if all(r["pm"] is not None for r in dev + test):
        report("sentence-level NLI", lambda t: (lambda r: from_nli(r["pm"], t)), [(t,) for t in NLI_TAUS],
               modes=("label-free",))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.scorer}.json"
    path.write_text(json.dumps(out, indent=1))
    print("->", path)


if __name__ == "__main__":
    main()
