"""Section 6: how much the validation-chosen read-out setting matters for the 7B scorer on NatConfQA.

    python scripts/setting_stability.py
    -> outputs/setting_stability.json

Compares M2's test matched AUROC with 64 masks under two read-out settings: the one chosen on the validation
split for this run (detection/natconfqa_Qwen2.5-7B-Instruct.json), and the one chosen in our earlier 32-mask
run (detection/natconfqa_Qwen2.5-7B-Instruct_n32.json). Needs outputs/analysis/Qwen2.5-7B-Instruct.jsonl.
"""

import argparse
import json
from pathlib import Path

from trust_issues.eval.detection import load_rows, matched_auroc, ours
from trust_issues.eval.variants import build_items

SCORER = "Qwen2.5-7B-Instruct"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detection", type=Path, default=Path("outputs/detection"),
                    help="folder with the two detection files")
    args = ap.parse_args()
    rows = load_rows(SCORER, "natconfqa")
    test = [i for i in build_items(kinds=("conflict", "natural_neg"), dataset="natconfqa")
            if i.example.qid in rows and i.split == "test"]
    y = [i.is_conflict for i in test]
    p = [len(i.example.documents) for i in test]
    out = {"scorer": SCORER, "dataset": "natconfqa", "n_test": len(test), "m2_test_matched_auroc": {}}
    for name, f in (("setting chosen with 64 masks", f"natconfqa_{SCORER}.json"),
                    ("setting chosen in the 32-mask run", f"natconfqa_{SCORER}_n32.json")):
        c = json.loads((args.detection / f).read_text())["chosen_on_dev"]["ours_m2"]
        a = matched_auroc(y, [ours(rows[i.example.qid], c["norm"], c["spread"], c["tau"], "m2") for i in test], p)
        out["m2_test_matched_auroc"][name] = {"setting": {k: c[k] for k in ("norm", "spread", "tau")}, "matched": a}
        print(f"{name}: {c['norm']}, {c['spread']}, tau {c['tau']}  ->  M2 matched AUROC {a:.3f}")
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/setting_stability.json").write_text(json.dumps(out, indent=1))
    print("-> outputs/setting_stability.json")


if __name__ == "__main__":
    main()
