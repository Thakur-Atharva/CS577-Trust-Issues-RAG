"""Figure 1: which subsets of a three-document question each approach builds prompts from. No data needed.

    python scripts/figure1_what_each_sees.py
    -> outputs/report/figure1_what_each_sees.{png,pdf}
"""
import argparse
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

INK, INK2, LINE, SURFACE = "#191919", "#666666", "#d9d9d9", "#ffffff"
OURS, OTHER = "#257de0", "#8c8c8c"
SUBSETS = [()] + [c for k in (1, 2, 3) for c in combinations((0, 1, 2), k)]
ROWS = [("LLM judge", [(0, 1, 2)], True),
        ("Model uncertainty", [(0, 1, 2)], True),
        ("Pairwise NLI", [(0, 1), (0, 2), (1, 2)], False),
        ("Per-document answers", [(0,), (1,), (2,)], True),
        ("Delete one at a time", [(0, 1, 2), (1, 2), (0, 2), (0, 1)], True),
        ("Ours: random masks", SUBSETS, True)]


def icon(ax, x, y, members, size, gap):
    for j in range(3):
        ax.add_patch(Rectangle((x + j * (size + gap), y), size, size, fc=INK2 if j in members else SURFACE,
                               ec=INK2, lw=0.7))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs/report"))
    OUT = ap.parse_args().out
    plt.rcParams.update({"font.family": "DejaVu Sans", "hatch.linewidth": 1.2})
    fig = plt.figure(figsize=(4.4, 2.35), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 54); ax.axis("off")
    x0, cw = 37.5, 6.15          # first subset column, column width
    qx = x0 + 8 * cw + 6.4       # "sees the question" column centre
    top, rh = 41.5, 6.6
    ax.text(x0 + 4 * cw, 51.3, "Subsets of the 3 documents used", fontsize=9.5, color=INK, ha="center",
            va="center", weight="bold")
    for c, s in enumerate(SUBSETS):
        icon(ax, x0 + c * cw + 0.95, 44.6, s, size=1.35, gap=0.25)
    ax.text(x0 + 0.5 * cw, 42.6, "none", fontsize=6.5, color=INK2, ha="center", va="center")
    ax.text(qx, 46.0, "Sees the\nquestion", fontsize=7.5, color=INK, ha="center", va="center", weight="bold",
            linespacing=1.1)
    for r, (name, used, sees_q) in enumerate(ROWS):
        y = top - (r + 1) * rh
        ours = r == len(ROWS) - 1
        if ours:
            ax.add_patch(FancyBboxPatch((0.8, y + 0.35), 98.4, rh - 0.7, boxstyle="round,pad=0,rounding_size=0.8",
                                        fc="#e3eefb", ec=OURS, lw=1.0))
        ax.text(2.0, y + rh / 2, name, fontsize=8.2, color=INK, va="center", weight="bold" if ours else None)
        for c, s in enumerate(SUBSETS):
            hit = s in used
            fc = (OURS if ours else OTHER) if hit else SURFACE
            hatched = hit and not sees_q
            ax.add_patch(Rectangle((x0 + c * cw + 0.55, y + 1.1), cw - 1.1, rh - 2.2, fc=fc,
                                   ec=SURFACE if hatched else (fc if hit else LINE), lw=0.8,
                                   hatch="////" if hatched else None))
        ax.text(qx, y + rh / 2, "yes" if sees_q else "no", fontsize=8.5, color=INK, ha="center", va="center",
                weight="bold" if not sees_q else None)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"figure1_what_each_sees.{ext}", facecolor=SURFACE)
    print("->", OUT / "figure1_what_each_sees.png")


if __name__ == "__main__":
    main()
