"""Figure 3: asking vs measuring the same model, by model size (RAMDocs and NatConfQA).

    python scripts/figure3_by_size.py        # from the result files in outputs/
    -> outputs/report/figure3_by_size.{png,pdf}

For each scorer: our masks (M2), the same model asked yes/no, and answer probabilities per document,
as matched AUROC on test with 95% bootstrap intervals (detection/{dataset}_{scorer}.json).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
SCORERS = [("Qwen2.5-0.5B-Instruct", "0.5B"), ("Qwen2.5-1.5B-Instruct", "1.5B"), ("Qwen2.5-3B-Instruct", "3B"),
           ("Qwen2.5-7B-Instruct", "7B"), ("Qwen3.5-35B-A3B", "35B-A3B")]
SERIES = [("ours_m2", "Measure: random masks (ours)", "#257de0", "o", 4, 2.0, 9),
          ("judge_same_model", "Ask the same model (yes/no)", "#f47230", "s", 3, 2.0, 9),
          ("solo_full", "Measure: answer probabilities per document", "#8c8c8c", "D", 2, 1.4, 7)]


def load(results, ds, sc):
    p = results / "detection" / f"{ds}_{sc}.json"
    return json.loads(p.read_text()) if p.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("outputs"))
    ap.add_argument("--out", type=Path, default=Path("outputs/report"))
    args = ap.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 3.85), dpi=200, sharey=True)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.82, bottom=0.22, wspace=0.06)
    for ax, (ds, title) in zip(axes, [("ramdocs", "RAMDocs"), ("natconfqa", "NatConfQA")]):
        res = {sc: load(args.results, ds, sc) for sc, _ in SCORERS}
        have = [(sc, lab) for sc, lab in SCORERS if res[sc]]
        ax.axhline(0.5, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(len(have) - 0.45, 0.507, "chance", ha="right", va="bottom", fontsize=11, color=INK2)
        for j, (key, label, color, marker, z, lw, ms) in enumerate(SERIES):
            pts = [(i, res[sc]["methods"][key]) for i, (sc, _) in enumerate(have) if key in res[sc]["methods"]]
            off = (j - 1) * 0.12
            x = [i + off for i, _ in pts]; y = [m["matched"] for _, m in pts]
            lo = [m["matched"] - m["matched_ci"][0] for _, m in pts]; hi = [m["matched_ci"][1] - m["matched"] for _, m in pts]
            ax.errorbar(x, y, yerr=[lo, hi], color=color, lw=lw, marker=marker, ms=ms, mec=SURFACE, mew=1.5,
                        elinewidth=1.1, capsize=0, zorder=z, label=label)
            if key != "solo_full":
                for xi, yi, (i, m) in zip(x, y, pts):
                    other = res[have[i][0]]["methods"].get("judge_same_model" if key == "ours_m2" else "ours_m2")
                    up = other is None or yi >= other["matched"]
                    ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points", xytext=(0, 12 if up else -13),
                                ha="center", va="bottom" if up else "top", fontsize=11.5, color=INK, zorder=6,
                                bbox=dict(boxstyle="round,pad=0.1", fc=SURFACE, ec="none", alpha=0.9))
        n = res[have[0][0]]["n_test"]
        neg = f"{n['natural_neg']} natural + {n['twin']} twin" if "twin" in n else str(n.get("no_conflict", n.get("natural_neg")))
        ax.set_title(title, fontsize=16, color=INK, loc="left", pad=8, weight="bold")
        ax.set_xticks(range(len(have)), [lab for _, lab in have], fontsize=13, color=INK)
        ax.set_xlim(-0.5, len(have) - 0.5); ax.set_ylim(0.25, 1.0); ax.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.tick_params(axis="y", labelsize=12, colors=INK2, length=0); ax.tick_params(axis="x", length=0, pad=6)
        ax.grid(axis="y", color=GRID, lw=1, zorder=0); ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.set_xlabel(f"model size (Qwen2.5, and Qwen3.5-35B-A3B)\n{n['conflict']} conflict vs {neg} no-conflict test questions",
                      fontsize=11.5, color=INK2, labelpad=6, linespacing=1.5)
    axes[0].set_ylabel("AUROC, matched on number of documents", fontsize=12, color=INK2, labelpad=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.06, 1.0), ncol=3, frameon=False, fontsize=12.5,
               handlelength=1.6, columnspacing=1.8, labelcolor=INK)
    args.out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(args.out / f"figure3_by_size.{ext}", facecolor=SURFACE)
    print("->", args.out / "figure3_by_size.png")


if __name__ == "__main__":
    main()
