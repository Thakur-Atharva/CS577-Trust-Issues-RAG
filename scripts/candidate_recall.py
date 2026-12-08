"""Candidate recall of Pass A on RAMDocs (Section 6 and the Implementation Details appendix): the ceiling on detection and localization.

    python scripts/candidate_recall.py [--generator Qwen2.5-7B-Instruct]
    -> outputs/candidate_recall_{generator}.json

A conflict the method can see needs at least two of its answers on the candidate list. Labels are used only
here, for evaluation. Reported per split, on conflict questions:
  recall_all / gold / wrong  distinct gold and wrong answers covered by a candidate, averaged over questions
  doc_coverage               share of non-noise documents whose labelled answer matches a candidate
                             (the documents side F1 can count as correct)
  conflict_visible           share of questions where the non-noise documents' answers map to at least two
                             different candidates: the conflict is on the list
  mean_candidates            candidates per question, not counting `unknown`
"""
import argparse
import json
from pathlib import Path

import numpy as np

from trust_issues import cache
from trust_issues.eval.metrics import candidate_recall, match_index
from trust_issues.eval.variants import build_items

ap = argparse.ArgumentParser()
ap.add_argument("--generator", default="Qwen2.5-7B-Instruct", help="Pass A cache folder")
GEN = ap.parse_args().generator
out = {"generator": GEN}
for split in ("dev", "test"):
    items = [i for i in build_items(kinds=("conflict",), dataset="ramdocs") if i.split == split]
    rec, rg, rw, cov_hit, cov_n, vis = [], [], [], 0, 0, []
    for it in items:
        cs = cache.load_candidates(cache.candidates_path(GEN, it.example.qid))
        real = [c for k, c in enumerate(cs.candidates) if k != cs.abstain_idx]
        r = candidate_recall(real, it.labels.gold_answers, it.labels.wrong_answers)
        rec.append(r["all"]); rg.append(r["gold"]); rw.append(r["wrong"])
        hit = set()
        for ans, t in zip(it.labels.doc_answers, it.labels.doc_types):
            if t == "noise":
                continue
            k = match_index(ans, real)
            cov_n += 1
            if k >= 0:
                cov_hit += 1; hit.add(k)
        vis.append(len(hit) >= 2)
    out[split] = {"n_conflict_questions": len(items),
                  "recall_all": float(np.nanmean(rec)), "recall_gold": float(np.nanmean(rg)),
                  "recall_wrong": float(np.nanmean(rw)),
                  "doc_coverage": cov_hit / cov_n, "n_non_noise_docs": cov_n,
                  "conflict_visible": float(np.mean(vis)),
                  "mean_candidates": float(np.mean([len(cache.load_candidates(cache.candidates_path(GEN, i.example.qid)).candidates) - 1
                                                    for i in items]))}
    print(split, json.dumps(out[split]))
Path("outputs").mkdir(exist_ok=True)
Path(f"outputs/candidate_recall_{GEN}.json").write_text(json.dumps(out, indent=1))
print(f"-> outputs/candidate_recall_{GEN}.json")
