"""Figure 4 (Motivation Measurement appendix): what Qwen2.5-7B answers with and without the conflicting documents.

    python scripts/figure4_motivation.py     # from outputs/motivation_Qwen2.5-7B-Instruct.json (scripts/motivation_stats.py)
    -> outputs/report/figure4_motivation.{png,pdf}

Two 100% bars over the RAMDocs questions with planted misinformation: the model's answers on all
retrieved documents (top), and on the clean twin (bottom): same question, conflicting documents removed.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, SURFACE = "#191919", "#666666", "#ffffff"
# Categorical slots 1-2 (validated) carry the two answers that matter; the rest are neutral grays.
PARTS = [("gold", "Correct answer", "#257de0", SURFACE),
         ("wrong", "Planted wrong answer", "#f47230", INK),
         ("abstain", "“Unknown”", "#a6a6a6", INK),
         ("other", "Something else", "#dcdcdc", INK)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("outputs"))
    ap.add_argument("--out", type=Path, default=Path("outputs/report"))
    args = ap.parse_args()
    OUT = args.out
    res = json.loads((args.results / "motivation_Qwen2.5-7B-Instruct.json").read_text())["misinfo_any"]
    rows = []
    for key, name in (("conflict", "With conflicting\ndocuments"), ("twin", "Conflict removed")):
        share = {k: res[f"{k}_{key}"][0] for k in ("gold", "wrong", "abstain")}
        share["other"] = max(0.0, 1 - sum(share.values()))
        rows.append((name, share))

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(12, 4.6), dpi=200)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.80, bottom=0.17)
    height = 0.56
    for y, (name, share) in zip((1, 0), rows):
        left = 0.0
        for key, _, color, text in PARTS:
            w = share[key]
            ax.barh(y, w, left=left, height=height, color=color, edgecolor=SURFACE, linewidth=2)
            if w >= 0.06:   # label segments wide enough to hold the number
                ax.text(left + w / 2, y, f"{w:.0%}", ha="center", va="center", fontsize=17,
                        weight="bold", color=text)
            left += w
        ax.text(-0.015, y, name, ha="right", va="center", fontsize=15, color=INK)

    # The headline: removing the conflicting documents brings the correct answers back.
    g_conf, g_twin = rows[0][1]["gold"], rows[1][1]["gold"]
    ax.annotate("", xy=(g_twin, 0 + height / 2 + 0.02), xytext=(g_conf, 1 - height / 2 - 0.02),
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.6, mutation_scale=16,
                                shrinkA=0, shrinkB=0))
    ax.text((g_twin + g_conf) / 2 + 0.04, 0.5, f"+{(g_twin - g_conf) * 100:.0f} points correct",
            ha="left", va="center", fontsize=13, color=INK)

    # Legend in one row above the bars, in category order.
    x = 0.0
    for _, label, color, _ in PARTS:
        ax.add_patch(plt.Rectangle((x, 1.52), 0.022, 0.13, color=color, transform=ax.transData,
                                   clip_on=False))
        ax.text(x + 0.03, 1.585, label, ha="left", va="center", fontsize=13, color=INK)
        x += 0.03 + 0.0105 * len(label) + 0.05

    ax.set_xlim(0, 1); ax.set_ylim(-0.45, 1.45)
    ax.axis("off")
    fig.text(0.17, 0.06, f"Qwen2.5-7B-Instruct, 5 answers per question (temperature 0.7), on the {res['n']} "
             f"RAMDocs conflict questions with planted misinformation.\n“Conflict removed”: the same "
             f"question with one correct answer’s documents and the noise documents.",
             fontsize=10, color=INK2, va="center", linespacing=1.4)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"figure4_motivation.{ext}", facecolor=SURFACE)
    print(f"-> {OUT / 'figure4_motivation.png'}")


if __name__ == "__main__":
    main()
