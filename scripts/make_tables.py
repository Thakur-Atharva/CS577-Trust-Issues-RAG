"""The report's tables, and the results quoted in its text, from the result files.

    python scripts/make_tables.py            # outputs/ -> outputs/report/

The .tex files have the names the report's LaTeX source includes (rows only; the report adds the headers):
    table1_same_model.tex          Table 1: the same 1.5B model read in different ways (RAMDocs)
    table2_sidef1_by_size.tex      Table 2: detection / side F1 by scorer (RAMDocs)
    tableC_ramdocs.tex, tableC_natconfqa.tex, tableC_*_n.tex
                                   Full Detection Results appendix: every method x every scorer, matched AUROC, and the test counts
    tableD_settings.tex            Implementation Details appendix: read-out settings chosen on the validation split
    tableD_analyses.tex, tableD_sweep.tex
                                   Implementation Details appendix: question type and redundancy analyses; mask-count sweep (1.5B)
    numbers_in_text.md             the results quoted in the text, each with the file it comes from
"""

import argparse
import json
from pathlib import Path

SCORERS = [("Qwen2.5-0.5B-Instruct", "0.5B"), ("Qwen2.5-1.5B-Instruct", "1.5B"), ("Qwen2.5-3B-Instruct", "3B"),
           ("Qwen2.5-7B-Instruct", "7B"), ("Qwen3.5-35B-A3B", "35B-A3B")]
MAIN = "Qwen2.5-1.5B-Instruct"
OURS_SF = "random masks (ours)"


def f(x):
    return f"{x:.2f}"


def fci(m, key="matched"):
    lo, hi = m[f"{key}_ci"] if f"{key}_ci" in m else m["ci"]
    return f"{f(m[key])} [{f(lo)}, {f(hi)}]"


def tex_ci(v, lo, hi):
    return f"{f(v)} {{\\scriptsize [{f(lo)}, {f(hi)}]}}"


def diff(m, key="matched_minus_ours_m2"):
    lo, hi = m[f"{key}_ci"]
    return f"{m[key]:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("outputs"))
    ap.add_argument("--out", type=Path, default=Path("outputs/report"))
    args = ap.parse_args()
    R, out_dir = args.results, args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    def load(name):
        p = R / name
        return json.loads(p.read_text()) if p.exists() else None

    def det(ds, sc):
        return load(f"detection/{ds}_{sc}.json")

    def side(sc):
        """Group-matched (label-free) side F1 per method, or None."""
        d = load(f"side_f1/{sc}.json")
        return {k: v["label-free"] for k, v in d["methods"].items()} if d else None

    # Table 1: the same 1.5B model, read in different ways, plus NLI.
    D, S = det("ramdocs", MAIN), side(MAIN)
    m, inj = D["methods"], D["injection"]
    rows = [("\\textbf{Random masks, $M_2$ (ours)}", "ours_m2", OURS_SF, "yes"),
            ("Ask the model (yes/no)", "judge_same_model", None, "no"),
            ("Delete one document at a time", "leave_one_out", "leave-one-out", "yes"),
            ("Read each document alone$^a$", "solo_full", "per-document answers (scorer)", "yes"),
            ("Runner-up answer probability", "runner_up_prob", None, "no"),
            ("Sentence-pair NLI (no LLM)$^b$", "nli_sentence", "sentence-level NLI", "groups")]
    lines = []
    for label, dk, sk, sides in rows:
        sf = tex_ci(S[sk]["f1"], *S[sk]["ci"]) if sk else "--"
        lines.append(f"{label} & {tex_ci(m[dk]['matched'], *m[dk]['matched_ci'])} & {sf} & "
                     f"{f(inj[dk]['fa_twin'])} $\\to$ {f(inj[dk]['fa_inject'])} & {sides} \\\\")
    (out_dir / "table1_same_model.tex").write_text("\n".join(lines) + "\n")

    # Table 2: detection / side F1 by scorer, for the methods that give sides.
    lines = []
    for sc, lab in SCORERS:
        s, d = side(sc), det("ramdocs", sc)
        if s is None or d is None:
            continue
        mm = d["methods"]
        cells = [(mm["ours_m2"]["matched"], s[OURS_SF]["f1"]),
                 (mm["solo_full"]["matched"], s["per-document answers (scorer)"]["f1"]),
                 (mm["leave_one_out"]["matched"], s["leave-one-out"]["f1"])]
        lines.append(f"{lab} & " + " & ".join(f"{f(a)} / {f(b)}" for a, b in cells) + " \\\\")
    (out_dir / "table2_sidef1_by_size.tex").write_text("\n".join(lines) + "\n")

    # Full Detection Results appendix: every method x every scorer, matched AUROC.
    METHODS = [("ours_m2", "Random masks, $M_2$ (ours)"), ("ours_rho", "Random masks, $\\rho$"),
               ("ours_opposition", "Random masks, opposition"), ("judge_same_model", "Ask the same model (yes/no)"),
               ("leave_one_out", "Delete one document at a time"), ("solo_full", "Answer probabilities per document"),
               ("perdoc_scored", "Each document's answer (same model)"), ("perdoc_generated", "Each document's answer (7B)"),
               ("runner_up_prob", "Runner-up answer probability"), ("semantic_entropy", "Semantic entropy (7B samples)"),
               ("nli_sentence", "Sentence-pair NLI"), ("num_documents", "Number of documents")]
    for ds in ("ramdocs", "natconfqa"):
        res = {sc: det(ds, sc) for sc, _ in SCORERS}
        lines = []
        for key, label in METHODS:
            cells = [f(r["methods"][key]["matched"]) if r and key in r["methods"] else "--" for r in res.values()]
            if any(c != "--" for c in cells):
                lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
        n = res[MAIN]["n_test"]
        (out_dir / f"tableC_{ds}.tex").write_text("\n".join(lines) + "\n")
        (out_dir / f"tableC_{ds}_n.tex").write_text(", ".join(f"{v} {k.replace('_', ' ')}" for k, v in n.items()) + "\n")

    # Implementation Details appendix: read-out settings chosen on the validation split (RAMDocs).
    NORM = {"raw": "raw", "norm": "normalized"}
    SPREAD = {"range": "range", "margin": "margin", "pospull": "positive push"}
    lines = []
    for sc, lab in SCORERS:
        d, s = det("ramdocs", sc), load(f"side_f1/{sc}.json")
        if d is None or s is None:
            continue
        c = d["chosen_on_dev"]["ours_m2"]
        sfm = s["methods"][OURS_SF]["label-free"]["chosen_on_dev"]
        lines.append(f"{lab} & {NORM[c['norm']]}, {SPREAD[c['spread']]}, $\\tau={c['tau']:g}$ & "
                     f"{SPREAD[sfm[0]]}, $\\tau={sfm[1]:g}$ \\\\")
    (out_dir / "tableD_settings.tex").write_text("\n".join(lines) + "\n")

    # Implementation Details appendix: question type and redundancy analyses, and the mask-count sweep (1.5B).
    A = load(f"extra_analyses_{MAIN}.json")
    if A:
        bt, sfa = A["detection_by_type"], A["side_f1"]
        rows = [("Random masks (ours)", "ours_m2", "masks"), ("Delete one document at a time", "leave_one_out", "deletion"),
                ("Each document alone", "solo_full", "doc alone"), ("Ask the model", "judge_same_model", None),
                ("All documents in one group", None, "floor: all documents one group")]
        lines = []
        for label, dk, sk in rows:
            cells = [f(bt["misinformation"][dk]["matched"]) if dk else "--", f(bt["ambiguity"][dk]["matched"]) if dk else "--"]
            for col in ("misinformation", "ambiguity", "answer supported by 2+ documents", "answer supported by 1 document"):
                cells.append(f(sfa[sk][col]["f1"]) if sk else "--")
            lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
        (out_dir / "tableD_analyses.tex").write_text("\n".join(lines) + "\n")
        sw = A["mask_sweep_m2"]
        (out_dir / "tableD_sweep.tex").write_text(", ".join(f"{f(sw[str(n)]['matched'])} with {n}" for n in (8, 16, 32, 64)) + "\n")

    # Numbers quoted in the text.
    T = ["# Numbers quoted in the report text, and where they come from", ""]
    mot = load("motivation_Qwen2.5-7B-Instruct.json")
    if mot:
        mi = mot["misinfo_any"]
        T += ["## Introduction (motivation_Qwen2.5-7B-Instruct.json, `misinfo_any`)",
              f"- questions with planted misinformation: {mi['n']}",
              f"- Qwen2.5-7B answers correctly: {mi['gold_conflict'][0]:.1%} with the conflict, {mi['gold_twin'][0]:.1%} without it",
              f"- all five samples agree under conflict: {mi['all5_agree_conflict']:.0%}",
              f"- answers \"unknown\": {mi['abstain_conflict'][0]:.0%} with the conflict, {mi['abstain_twin'][0]:.0%} without it", ""]
    n = D["n_test"]
    nd = m["num_documents"]
    T += [f"## Section 4, test set and metric (detection/ramdocs_{MAIN}.json)",
          f"- RAMDocs test: {n['conflict']} conflicts, {n['natural_neg']} natural negatives, {n['twin']} twins",
          f"- conflicts with no same-size negative (not in the matched AUROC): {D['n_conflict_without_same_size_negative']} "
          f"of {n['conflict']} ({D['n_conflict_without_same_size_negative'] / n['conflict']:.0%})",
          f"- number of documents as the score: plain AUROC {f(nd['auroc'])}, matched {f(nd['matched'])}", ""]
    T += [f"## Section 5.1, RAMDocs, 1.5B scorer (detection/ramdocs_{MAIN}.json)",
          f"- asking: {fci(m['judge_same_model'])}; masks M2: {fci(m['ours_m2'])}; "
          f"masks minus asking: {-m['judge_same_model']['matched_minus_ours_m2']:+.2f} "
          f"[{-m['judge_same_model']['matched_minus_ours_m2_ci'][1]:+.2f}, {-m['judge_same_model']['matched_minus_ours_m2_ci'][0]:+.2f}]"]
    for k in ("leave_one_out", "solo_full", "runner_up_prob", "nli_sentence", "semantic_entropy"):
        T.append(f"- {k}: {f(m[k]['matched'])}, minus masks {diff(m[k])}")
    for sc, lab in SCORERS:
        d = det("ramdocs", sc)
        if d and sc != MAIN:
            T.append(f"- {lab}: masks {f(d['methods']['ours_m2']['matched'])}, asking {f(d['methods']['judge_same_model']['matched'])}, "
                     f"asking minus masks {diff(d['methods']['judge_same_model'])}")
    T.append("")
    T.append("## Section 5.1, NatConfQA (detection/natconfqa_*.json)")
    for sc, lab in SCORERS:
        d = det("natconfqa", sc)
        if d:
            mm = d["methods"]
            T.append(f"- {lab}: masks {f(mm['ours_m2']['matched'])}, asking {f(mm['judge_same_model']['matched'])} "
                     f"(minus masks {diff(mm['judge_same_model'])}), runner-up {f(mm['runner_up_prob']['matched'])}"
                     + (f", NLI {f(mm['nli_sentence']['matched'])}" if "nli_sentence" in mm else ""))
    st = load("setting_stability.json")
    if st:
        T += ["", "## Section 6, the 7B scorer's read-out setting on NatConfQA (setting_stability.json)"]
        for name, r in st["m2_test_matched_auroc"].items():
            T.append(f"- M2 with the {name}: {f(r['matched'])}")
    T.append("")
    T.append(f"## Section 5.2, side F1 (side_f1/*.json, group-matched; extra_analyses_{MAIN}.json)")
    T.append(f"- 1.5B masks {fci(S[OURS_SF], 'f1')}; deletion {f(S['leave-one-out']['f1'])} "
             f"(minus masks {diff(S['leave-one-out'], 'minus_masks')}); NLI {f(S['sentence-level NLI']['f1'])}")
    for sc, lab in SCORERS:
        s = side(sc)
        if s:
            pd = s["per-document answers (scorer)"]
            T.append(f"- {lab}: masks {f(s[OURS_SF]['f1'])}, document alone {f(pd['f1'])} (minus masks {diff(pd, 'minus_masks')}), "
                     f"deletion {f(s['leave-one-out']['f1'])}")
    if A:
        sfa = A["side_f1"]
        T.append(f"- all documents in one group: {f(sfa['floor: all documents one group']['all']['f1'])}")
        T.append(f"- answer stated by 2+ documents: masks {f(sfa['masks']['answer supported by 2+ documents']['f1'])}, "
                 f"deletion {f(sfa['deletion']['answer supported by 2+ documents']['f1'])}; "
                 f"sole support: masks {f(sfa['masks']['answer supported by 1 document']['f1'])}, "
                 f"deletion {f(sfa['deletion']['answer supported by 1 document']['f1'])}")
        bt, nt = A["detection_by_type"], A["n_test_conflicts"]
        T.append(f"- detection by type (masks): misinformation {f(bt['misinformation']['ours_m2']['matched'])} "
                 f"({nt['misinformation']} conflicts), ambiguity {f(bt['ambiguity']['ours_m2']['matched'])} ({nt['ambiguity']} conflicts)")
    T.append("")
    T.append(f"## Section 5.3, injection control (detection/ramdocs_{MAIN}.json, `injection`)")
    for k in ("ours_m2", "nli_sentence"):
        r = inj[k]
        T.append(f"- {k}: false alarms {f(r['fa_twin'])} -> {f(r['fa_inject'])}; injected-vs-clean AUROC {f(r['inject_vs_twin_auroc'])}")
    T.append("")
    cm = load("compare_models.json")
    if cm:
        T.append("## Section 5.4, asking a larger model vs the 1.5B masks (compare_models.json)")
        for sc, r in cm["asked"].items():
            lo, hi = r["asked_minus_ours_ci"]
            T.append(f"- asking {sc}: {r['asked_minus_ours']:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    sc_d, sc_s = det("ramdocs", f"{MAIN}_selfcand"), side(f"{MAIN}_selfcand")
    if sc_d and sc_s:
        T.append(f"- 1.5B listing its own candidates (detection/ and side_f1/ ..._selfcand): masks {fci(sc_d['methods']['ours_m2'])}, "
                 f"side F1 {fci(sc_s[OURS_SF], 'f1')}, asking {f(sc_d['methods']['judge_same_model']['matched'])}")
    if "seconds_median" in m["ours_m2"] and "seconds_median" in m["judge_same_model"]:
        T.append(f"- median seconds per RAMDocs test conflict on the GPU of this run (detection/ramdocs_{MAIN}.json, "
                 f"`seconds_median`; the report's figures were measured on one RTX 4090): masks, including Pass A, "
                 f"{m['ours_m2']['seconds_median']:.1f}; asking {m['judge_same_model']['seconds_median']:.2f}")
    T.append("")
    T.append("## Section 6 and the Implementation Details appendix, candidate lists (candidate_recall_*.json, test split)")
    for g in ("Qwen2.5-7B-Instruct", "Qwen2.5-1.5B-Instruct"):
        c = load(f"candidate_recall_{g}.json")
        if c:
            t = c["test"]
            T.append(f"- {g}: both sides on the list for {t['conflict_visible']:.0%} of conflicts; recall of labelled "
                     f"answers {t['recall_all']:.2f}; {t['mean_candidates']:.1f} candidates per question")
    (out_dir / "numbers_in_text.md").write_text("\n".join(T) + "\n")
    print(f"tables and numbers_in_text.md from {R}/ -> {out_dir}/")


if __name__ == "__main__":
    main()
