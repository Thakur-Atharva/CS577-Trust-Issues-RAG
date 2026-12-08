"""Section 5.4: asking a larger model vs measuring the 1.5B model with random masks, on the same RAMDocs questions.

    python scripts/compare_models.py
    -> outputs/compare_models.json, and a summary on stdout

Our score is the 1.5B scorer's M2 with the setting chosen on the validation split. The larger models' score is
their answer to the yes/no question (`judge_direct` in their analysis files; no masks involved). The difference
in matched AUROC has a bootstrap interval over base questions (a question and its clean twin move together).
Negatives: natural no-conflict questions plus clean twins.
"""

import json
from pathlib import Path

import numpy as np

from trust_issues.eval.detection import build_methods, ci, cluster_draws, has, load_rows, matched_auroc
from trust_issues.eval.variants import build_items

OURS = "Qwen2.5-1.5B-Instruct"
ASKED = ["Qwen2.5-7B-Instruct", "Qwen3.5-35B-A3B"]


def main():
    rows = load_rows(OURS, "ramdocs")
    items = [i for i in build_items(kinds=("conflict", "natural_neg", "twin"), dataset="ramdocs") if i.example.qid in rows]
    dev = [i for i in items if i.split == "dev"]
    M, chosen = build_methods(rows, dev)
    ours = M["ours_m2"][0]
    out = {"ours": OURS, "ours_m2_setting": chosen["ours_m2"], "asked": {}}
    print("1.5B M2 setting chosen on validation:", chosen["ours_m2"])
    for sc in ASKED:
        if not Path(f"outputs/analysis/{sc}.jsonl").exists():
            print(f"skipping {sc}: no outputs/analysis/{sc}.jsonl")
            continue
        jr = load_rows(sc, "ramdocs")
        judge = lambda q: jr[q]["judge_direct"]
        test = [i for i in items if i.split == "test" and has(ours, i.example.qid) and has(judge, i.example.qid)]
        y = np.array([i.is_conflict for i in test])
        p = np.array([len(i.example.documents) for i in test])
        a = np.array([judge(i.example.qid) for i in test], float)
        b = np.array([ours(i.example.qid) for i in test], float)
        draws = cluster_draws([i.base_qid for i in test])
        d = matched_auroc(y, a, p) - matched_auroc(y, b, p)
        dci = ci([matched_auroc(y[k], a[k], p[k]) - matched_auroc(y[k], b[k], p[k]) for k in draws])
        n = {k: sum(i.kind == k for i in test) for k in ("conflict", "natural_neg", "twin")}
        out["asked"][sc] = {"asked_matched": matched_auroc(y, a, p), "ours_matched": matched_auroc(y, b, p),
                            "asked_minus_ours": d, "asked_minus_ours_ci": dci, "n_test": n}
        print(f"asking {sc}: {matched_auroc(y, a, p):.3f}  vs 1.5B masks M2 {matched_auroc(y, b, p):.3f}  "
              f"difference {d:+.3f} [{dci[0]:+.3f}, {dci[1]:+.3f}]  on {n}")
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/compare_models.json").write_text(json.dumps(out, indent=1))
    print("-> outputs/compare_models.json")


if __name__ == "__main__":
    main()
