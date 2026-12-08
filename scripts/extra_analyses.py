"""Appendix analyses for one scorer (Implementation Details appendix: the analyses table and the mask-count sweep).

    python scripts/extra_analyses.py --scorer Qwen2.5-1.5B-Instruct
    -> outputs/extra_analyses_{scorer}.json, and a summary on stdout

1. The read-out settings chosen on the validation split (detection and side F1).
2. A trivial side-F1 floor: every document of a question put in one group.
3. Misinformation vs ambiguity: a conflict question is "misinformation" if any of its documents is labelled
   misinformation, otherwise "ambiguity". Matched AUROC of each type against all negatives (natural + twins),
   and side F1 per type.
4. Redundancy: side F1 over documents whose labelled answer is also stated by another non-noise document,
   vs documents that are their answer's only support.
5. Mask-count sweep: matched AUROC of M2 using the first 8, 16, 32 and 64 masks.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from trust_issues.eval import sides as sf
from trust_issues.eval.detection import build_methods, ci, cluster_draws, has, load_rows, matched_auroc
from trust_issues.eval.variants import build_items


def is_misinfo(it):
    return any(t == "misinfo" for t in it.labels.doc_types)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer", default="Qwen2.5-1.5B-Instruct")
    args = ap.parse_args()
    SC = args.scorer
    out = {"scorer": SC}

    # ---- detection (same code path as evaluate_detection.py)
    rows = load_rows(SC, "ramdocs")
    items = [i for i in build_items(kinds=("conflict", "natural_neg", "twin"), dataset="ramdocs") if i.example.qid in rows]
    dev = [i for i in items if i.split == "dev"]
    M, chosen = build_methods(rows, dev)
    out["detection_settings_chosen_on_dev"] = chosen
    test = [i for i in items if i.split == "test" and all(has(M[k][0], i.example.qid) for k in ("ours_m2", "leave_one_out", "solo_full"))]

    def auc_subset(keep, key):
        sub = [i for i in test if (not i.is_conflict) or keep(i)]
        y = np.array([i.is_conflict for i in sub])
        p = np.array([len(i.example.documents) for i in sub])
        s = np.array([M[key][0](i.example.qid) for i in sub], float)
        draws = cluster_draws([i.base_qid for i in sub])
        return {"matched": matched_auroc(y, s, p), "ci": ci([matched_auroc(y[d], s[d], p[d]) for d in draws]),
                "n_conflict": int(y.sum())}

    out["detection_by_type"] = {
        t: {k: auc_subset(f, k) for k in ("ours_m2", "leave_one_out", "solo_full", "judge_same_model")}
        for t, f in (("misinformation", is_misinfo), ("ambiguity", lambda i: not is_misinfo(i)))}

    sweep = {}
    for n in (8, 16, 32, 64):
        Mn, _ = build_methods(rows, dev, n)
        y = np.array([i.is_conflict for i in test])
        p = np.array([len(i.example.documents) for i in test])
        s = np.array([Mn["ours_m2"][0](i.example.qid) for i in test], float)
        draws = cluster_draws([i.base_qid for i in test])
        sweep[n] = {"matched": matched_auroc(y, s, p), "ci": ci([matched_auroc(y[d], s[d], p[d]) for d in draws])}
    out["mask_sweep_m2"] = sweep

    # ---- side F1: settings, floor, by type, by redundancy
    ana = {r["qid"]: r for r in map(json.loads, open(f"outputs/analysis/{SC}.jsonl"))}
    conf = [i for i in build_items(kinds=("conflict",), dataset="ramdocs") if i.example.qid in ana]
    R = {"dev": [], "test": []}
    for it in conf:
        a = ana[it.example.qid]
        sp = Path(f"cache/{SC}/solo/{it.example.qid}.npz")
        Ys = np.load(sp, allow_pickle=True)["Y_solo"] if sp.exists() else None
        gold = sf.gold_sides(it.labels, a["candidates"], a["abstain_idx"])
        support = {}
        for g in gold:
            if g >= 0:
                support[g] = support.get(g, 0) + 1
        R[it.split].append({"qid": it.example.qid, "W": a["W"], "W_loo": a.get("W_loo"), "abstain": a["abstain_idx"],
                            "Y_solo": Ys, "gold": gold, "misinfo": is_misinfo(it),
                            "redundant": [g >= 0 and support[g] >= 2 for g in gold]})

    grid = [(sp_, t) for sp_ in ("margin", "range") for t in sf.TAUS]
    getters = {"masks": lambda sp_, t: (lambda r: sf.from_W(r["W"], r["abstain"], sp_, t)),
               "deletion": lambda sp_, t: (lambda r: sf.from_W(r["W_loo"], r["abstain"], sp_, t))}
    chosen_sf = {k: max(grid, key=lambda g: sf.f1(R["dev"], getter(*g), "label-free")["f1"]) for k, getter in getters.items()}
    out["side_f1_settings_chosen_on_dev"] = {k: {"spread": v[0], "tau": v[1]} for k, v in chosen_sf.items()}
    pred = {"masks": getters["masks"](*chosen_sf["masks"]), "deletion": getters["deletion"](*chosen_sf["deletion"]),
            "doc alone": lambda r: [int(k) if k != r["abstain"] else -1 for k in np.argmax(np.asarray(r["Y_solo"]), axis=1)],
            "floor: all documents one group": lambda r: [0] * len(r["gold"])}

    def f1_rows(rows_, getter, doc_mask=None):
        T = np.zeros(3)
        per_q = []
        for r in rows_:
            pr = sf.relabel(r["gold"], getter(r))
            g = r["gold"]
            if doc_mask is not None:
                keep = doc_mask(r)
                g = [x for x, k in zip(g, keep) if k]
                pr = [x for x, k in zip(pr, keep) if k]
            tp, fp, fn, _ = sf.counts(g, pr)
            T += (tp, fp, fn)
            per_q.append((tp, fp, fn))
        P, Rr = T[0] / max(T[0] + T[1], 1), T[0] / max(T[0] + T[2], 1)
        return {"f1": float(2 * P * Rr / max(P + Rr, 1e-9)), "ci": sf.boot(per_q), "docs": int(T[0] + T[2])}

    test_rows = R["test"]
    out["side_f1"] = {name: {
        "all": f1_rows(test_rows, g),
        "misinformation": f1_rows([r for r in test_rows if r["misinfo"]], g),
        "ambiguity": f1_rows([r for r in test_rows if not r["misinfo"]], g),
        "answer supported by 2+ documents": f1_rows(test_rows, g, lambda r: r["redundant"]),
        "answer supported by 1 document": f1_rows(test_rows, g, lambda r: [gd >= 0 and not red for gd, red in zip(r["gold"], r["redundant"])]),
    } for name, g in pred.items() if not (name == "doc alone" and any(r["Y_solo"] is None for r in test_rows))}
    out["n_test_conflicts"] = {"misinformation": sum(r["misinfo"] for r in test_rows),
                               "ambiguity": sum(not r["misinfo"] for r in test_rows)}

    Path("outputs").mkdir(exist_ok=True)
    path = Path(f"outputs/extra_analyses_{SC}.json")
    path.write_text(json.dumps(out, indent=1, default=str))
    print("settings for M2:", chosen["ours_m2"], " side F1:", out["side_f1_settings_chosen_on_dev"])
    print("mask sweep M2:", {n: round(v["matched"], 3) for n, v in sweep.items()})
    for t, d in out["detection_by_type"].items():
        print("detection", t, {k: f"{v['matched']:.3f} (n={v['n_conflict']})" for k, v in d.items()})
    for name, d in out["side_f1"].items():
        print("side F1", name, {k: f"{v['f1']:.3f}" for k, v in d.items()})
    print("->", path)


if __name__ == "__main__":
    main()
