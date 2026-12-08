"""Does conflicting context hurt the model? The motivation numbers (Introduction, Appendix Figure 4).

    python scripts/motivation_stats.py [--generator Qwen2.5-7B-Instruct]
    -> prints a table, writes outputs/motivation_{generator}.json

Reads the cached Pass A generations (run_method.py --stage a) of RAMDocs conflict questions and their twins.

For each RAMDocs conflict question we have the model's 5 full-context answers (temperature 0.7)
on two contexts with the same question:
  conflict  all retrieved documents, as RAMDocs gives them
  twin      the correct documents of one gold answer plus the noise documents (the conflict removed)
The twin is a controlled ablation: same question, same answer documents, minus the other side.

Labels are used here only to evaluate the model's answers, never inside the method.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from trust_issues.candidates import is_abstain, normalize
from trust_issues.data import load_ramdocs
from trust_issues.eval.metrics import token_f1


def answers_match(a, b):
    """Stricter than trust_issues.eval.metrics.answers_match, whose substring / token-F1 >= 0.5 rule
    counts "Joseph Haydn" = "Michael Haydn" and "28 September 1981" = "28 September 2015".
    Match = same normalized string; or the numbers agree (one set contains the other) and the
    tokens of one answer are contained in the other's, or token F1 >= 0.8."""
    a, b = a.replace("-", " ").replace("\u2013", " "), b.replace("-", " ").replace("\u2013", " ")
    na, nb = normalize(a), normalize(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    ta, tb = na.split(), nb.split()
    da, db = {t for t in ta if any(c.isdigit() for c in t)}, {t for t in tb if any(c.isdigit() for c in t)}
    if (da or db) and not (da <= db or db <= da):
        return False
    if (da or db) and not (da and db):
        return False
    if set(ta) <= set(tb) or set(tb) <= set(ta):
        return True
    return token_f1(a, b) >= 0.8

OUT = Path("outputs")


def uniq(xs):
    return list({normalize(x): x for x in xs if normalize(x) and normalize(x) != "unknown"}.values())


def classify(ans, gold, wrong):
    """gold / wrong / abstain / other. A sample matching both a gold and a wrong answer counts as gold."""
    if is_abstain(ans):
        return "abstain"
    if any(answers_match(ans, g) for g in gold):
        return "gold"
    if any(answers_match(ans, w) for w in wrong):
        return "wrong"
    return "other"


def n_gold_named(ans, gold):
    return sum(answers_match(ans, g) for g in gold)


def modal_share(answers):
    """Share of samples in the largest group of mutually matching answers (1.0 = all five agree)."""
    groups = []
    for a in answers:
        for g in groups:
            if answers_match(a, g[0]):
                g.append(a)
                break
        else:
            groups.append([a])
    return max(len(g) for g in groups) / len(answers)


def boot(values, n=2000, seed=0):
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", default="Qwen2.5-7B-Instruct")
    args = ap.parse_args()
    cdir = Path("cache/candidates") / args.generator

    examples, labels = load_ramdocs()
    rows = []
    for ex, lab in zip(examples, labels):
        f_conf, f_twin = cdir / f"{ex.qid}.json", cdir / f"{ex.qid}_twin.json"
        if not (f_conf.exists() and f_twin.exists()):
            continue
        full = json.loads(f_conf.read_text())["raw"]["full"]
        twin = json.loads(f_twin.read_text())["raw"]["full"]
        types, answers = lab.doc_types, lab.doc_answers
        gold = uniq(lab.gold_answers)
        wrong = uniq(list(lab.wrong_answers) + [a for t, a in zip(types, answers) if t == "misinfo"])
        gold_sides = uniq([a for t, a in zip(types, answers) if t == "correct"])
        n_mis, n_cor = types.count("misinfo"), types.count("correct")
        rows.append(dict(
            qid=ex.qid, p=len(types), n_misinfo=n_mis, n_correct=n_cor, n_gold_sides=len(gold_sides),
            conflict={k: [classify(a, gold, wrong) for a in full].count(k) / len(full)
                      for k in ("gold", "wrong", "abstain", "other")},
            twin={k: [classify(a, gold, wrong) for a in twin].count(k) / len(twin)
                  for k in ("gold", "wrong", "abstain", "other")},
            conflict_multi=np.mean([n_gold_named(a, gold_sides) >= 2 for a in full]) if len(gold_sides) >= 2 else None,
            conflict_modal=modal_share(full), twin_modal=modal_share(twin),
            full=full, twin_answers=twin))

    def table(name, sub):
        if not sub:
            return {}
        out = {"n": len(sub)}
        for k in ("gold", "wrong", "abstain"):
            c, t = [r["conflict"][k] for r in sub], [r["twin"][k] for r in sub]
            out[f"{k}_conflict"], out[f"{k}_twin"] = boot(c), boot(t)
            out[f"{k}_diff"] = boot(np.subtract(c, t))
        out["modal_conflict"] = boot([r["conflict_modal"] for r in sub])
        out["modal_twin"] = boot([r["twin_modal"] for r in sub])
        out["all5_agree_conflict"] = float(np.mean([r["conflict_modal"] == 1 for r in sub]))
        out["all5_agree_twin"] = float(np.mean([r["twin_modal"] == 1 for r in sub]))
        f = lambda x: f"{x[0]:.2f} [{x[1]:.2f}, {x[2]:.2f}]"
        print(f"\n## {name}  (n = {len(sub)} questions, 5 samples each)")
        print("| | conflict context | conflict removed (twin) | difference |\n|---|---|---|---|")
        print(f"| answers a gold answer | {f(out['gold_conflict'])} | {f(out['gold_twin'])} | {f(out['gold_diff'])} |")
        print(f"| answers a planted wrong answer | {f(out['wrong_conflict'])} | {f(out['wrong_twin'])} | {f(out['wrong_diff'])} |")
        print(f"| answers \"unknown\" | {f(out['abstain_conflict'])} | {f(out['abstain_twin'])} | {f(out['abstain_diff'])} |")
        print(f"| share of samples agreeing with the majority | {f(out['modal_conflict'])} | {f(out['modal_twin'])} | |")
        print(f"| all 5 samples agree | {out['all5_agree_conflict']:.2f} | {out['all5_agree_twin']:.2f} | |")
        return out

    res = {"generator": args.generator, "n_questions": len(rows)}
    mis = [r for r in rows if r["n_misinfo"] > 0]
    res["misinfo_any"] = table("Questions with planted misinformation", mis)
    res["misinfo_majority"] = table("... where misinformation documents >= correct documents",
                                    [r for r in mis if r["n_misinfo"] >= r["n_correct"]])
    res["misinfo_minority"] = table("... where misinformation documents < correct documents",
                                    [r for r in mis if r["n_misinfo"] < r["n_correct"]])
    amb = [r for r in rows if r["n_gold_sides"] >= 2]
    res["ambiguous"] = table("Ambiguous questions (documents support 2+ gold answers)", amb)
    multi = [r["conflict_multi"] for r in amb]
    res["ambiguous_names_2plus"] = boot(multi)
    print(f"\nAmbiguous questions: share of full-context answers that name 2+ of the gold answers: "
          f"{res['ambiguous_names_2plus'][0]:.2f} [{res['ambiguous_names_2plus'][1]:.2f}, "
          f"{res['ambiguous_names_2plus'][2]:.2f}] (n = {len(amb)})")
    res["all_conflict"] = table("All conflict questions with a twin", rows)

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"motivation_{args.generator}.json"
    path.write_text(json.dumps(res, indent=1, default=float))
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
