"""Figure 2: the method on RAMDocs question 73 (ramdocs_0073), drawn from real cached scores.

    python scripts/figure2_method.py         # from cache/, after the GPU runs (scripts/reproduce_gpu.sh)
    -> outputs/report/figure2_method.{png,pdf}

- the standard-RAG answer: Qwen2.5-7B-Instruct's five full-context samples (Pass A,
  {cache}/candidates/Qwen2.5-7B-Instruct/ramdocs_0073.json);
- the mask rows: real masks and the 1.5B scorer's probabilities under them ({cache}/Qwen2.5-1.5B-Instruct/ramdocs_0073.npz);
- the push table: W fit on all 64 masks (lasso, alpha 0.05, nats);
- the output: M2 with the read-out chosen on the validation split for the 1.5B scorer (raw scores,
  positive-push strength, tau 1.0).
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from scipy.special import softmax

from trust_issues import cache
from trust_issues.attribution import fit_W
from trust_issues.conflict import conflict

QID, SCORER, GEN = "ramdocs_0073", "Qwen2.5-1.5B-Instruct", "Qwen2.5-7B-Instruct"
QUESTION = "What is the style of the San Vicente Ferrer Church?"
DOC_SNIPPETS = ["…an 18th-century Baroque church…", "…Architectural style : Baroque…",
                "…its unique Modernist design…"]
SHOW = [(1, 0, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)]   # mask rows drawn, in order
ANSWERS = ["Baroque", "Modernist"]
INK, INK2, LINE, PANEL, SURFACE = "#191919", "#666666", "#d9d9d9", "#f6f6f6", "#ffffff"
DIVERGING = LinearSegmentedColormap.from_list(   # diverging blue<->red map
    "bluered", ["#0e3d7e", "#338ced", "#9dc8f7", "#efefef", "#f5a8a8", "#ec4647", "#9c1f20"])
LIM = 6.0   # color saturates at +-6 nats


def box(ax, x, y, w, h, fc=SURFACE, ec=LINE, lw=1.0, r=0.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))


def arrow(ax, a, b, color=INK2, lw=2.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=18, lw=lw, color=color,
                                 shrinkA=0, shrinkB=0))


def rho_of(qid, root):
    d = cache.load_scores(cache.scores_path(SCORER, qid, root))
    W = fit_W(d["V"], d["Y"], alpha=0.05)
    r = conflict(W, threshold=1.0, abstain_idx=d["candidates"].index("unknown"), spread="pospull")
    return d, W, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("outputs/report"))
    args = ap.parse_args()
    OUT = args.out
    d, W, r = rho_of(QID, args.cache)
    cands = d["candidates"]
    col = [cands.index(a) for a in ANSWERS]
    probs = {}
    for v, y in zip(d["V"], d["Y"]):
        probs.setdefault(tuple(int(x) for x in v), softmax(y))
    rag = json.loads(cache.candidates_path(GEN, QID, args.cache).read_text())["raw"]["full"]
    rag_answer = max(set(rag), key=rag.count)

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(13.33, 6.9), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 51.75); ax.axis("off")

    # Question
    box(ax, 3, 46.2, 94, 4.4, PANEL)
    ax.text(5, 48.4, "Question", fontsize=11, color=INK2, va="center")
    ax.text(12.5, 48.4, QUESTION, fontsize=15, color=INK, va="center", weight="bold")

    # Lane 1: what RAG does today
    ax.text(3, 43.6, "STANDARD RAG", fontsize=10.5, color=INK2, va="center", weight="bold")
    for i, s in enumerate(DOC_SNIPPETS):
        y = 39.6 - i * 3.5
        box(ax, 3, y, 27, 2.9)
        ax.text(4.2, y + 1.45, f"Doc {i + 1}", fontsize=10, color=INK2, va="center")
        ax.text(9.0, y + 1.45, s, fontsize=10.5, color=INK, va="center")
    arrow(ax, (31.5, 37.0), (38.5, 37.0))
    box(ax, 39, 33.6, 9, 6.8, PANEL)
    ax.text(43.5, 37.7, "LLM", fontsize=14, weight="bold", color=INK, ha="center", va="center")
    ax.text(43.5, 35.4, "Qwen2.5-7B", fontsize=9, color=INK2, ha="center", va="center")
    arrow(ax, (48.5, 37.0), (55.5, 37.0))
    box(ax, 56, 33.6, 15, 6.8, SURFACE, ec=INK2, lw=1.4)
    ax.text(63.5, 38.3, "Answer", fontsize=10, color=INK2, ha="center", va="center")
    ax.text(63.5, 35.8, rag_answer, fontsize=17, weight="bold", color=INK, ha="center", va="center")
    ax.text(74, 37.0, f"One answer ({rag.count(rag_answer)} of {len(rag)} samples).\n"
            "No sign that the sources disagree.", fontsize=12, color=INK2, va="center", linespacing=1.5)

    # Lane 2: our check
    box(ax, 3, 2.2, 94, 27.6, PANEL, ec=PANEL, r=1.0)
    ax.text(5, 27.6, "OUR CHECK: DO THE SOURCES AGREE?", fontsize=10.5, color=INK, va="center", weight="bold")
    arrow(ax, (16.5, 31.0), (16.5, 28.9), color=INK2, lw=1.6)

    # Steps 1 and 2 share rows: a mask, then the small model's probability for each answer under it.
    ax.text(5, 24.6, "1  Hide random subsets", fontsize=12, color=INK, va="center", weight="bold")
    ax.text(25, 24.6, "2  Small model scores each answer", fontsize=12, color=INK, va="center", weight="bold")
    xs = [6.0, 9.0, 12.0]
    for j, x in enumerate(xs):
        ax.text(x + 0.8, 22.3, f"D{j + 1}", fontsize=9.5, color=INK2, ha="center", va="center")
    bx = [26.0, 37.5]   # bar column starts
    for j, a in enumerate(ANSWERS):
        ax.text(bx[j], 22.3, a, fontsize=10, color=INK2, va="center")
    for i, m in enumerate(SHOW):
        y = 19.9 - i * 2.45
        for j, x in enumerate(xs):
            ax.add_patch(Rectangle((x, y - 0.8), 1.6, 1.6, fc=INK2 if m[j] else SURFACE, ec=INK2, lw=1.0))
        arrow(ax, (14.8, y), (24.6, y), color=LINE, lw=1.2)
        p = probs[m]
        for j, k in enumerate(col):
            w = 7.0 * p[k]
            ax.add_patch(Rectangle((bx[j], y - 0.65), 7.0, 1.3, fc=SURFACE, ec=LINE, lw=0.8))
            if w > 0.05:
                ax.add_patch(Rectangle((bx[j], y - 0.65), w, 1.3, fc="#8c8c8c", ec="none"))
            ax.text(bx[j] + 7.5, y, f"{p[k]:.2f}", fontsize=9.5, color=INK, va="center")
    ax.text(5, 4.6, f"… {len(d['V'])} subsets in all, scored by Qwen2.5-1.5B; no text is generated",
            fontsize=10, color=INK2, va="center")

    # Step 3: each document's push on each answer
    arrow(ax, (48.6, 13.8), (52.6, 13.8))
    ax.text(53.5, 24.6, "3  Each document’s push", fontsize=12, color=INK, va="center", weight="bold")
    cw, ch, x0, ytop = 6.6, 4.0, 58.0, 21.0
    for j, a in enumerate(ANSWERS):
        ax.text(x0 + j * cw + cw / 2, ytop + 0.9, a, fontsize=10, color=INK2, ha="center", va="center")
    for s in range(W.shape[0]):
        y = ytop - (s + 1) * ch
        ax.text(x0 - 0.8, y + ch / 2, f"Doc {s + 1}", fontsize=10, color=INK2, ha="right", va="center")
        for j, k in enumerate(col):
            v = W[s, k]
            c = DIVERGING((np.clip(v, -LIM, LIM) + LIM) / (2 * LIM))
            ax.add_patch(Rectangle((x0 + j * cw, y), cw, ch, fc=c, ec=SURFACE, lw=2))
            ax.text(x0 + j * cw + cw / 2, y + ch / 2, f"{v:+.1f}".replace("-", "\u2212"), fontsize=12, weight="bold", ha="center",
                    va="center", color=SURFACE if abs(v) > 0.5 * LIM else INK)
    ly = ytop - 3 * ch - 1.6
    for j, (c, t) in enumerate(((DIVERGING(0.95), "pushes toward"), (DIVERGING(0.05), "pushes away"))):
        ax.add_patch(Rectangle((53.5 + j * 9.2, ly - 0.55), 1.1, 1.1, fc=c, ec="none"))
        ax.text(55.0 + j * 9.2, ly, t, fontsize=9.5, color=INK, va="center")
    ax.text(53.5, ly - 2.2, "change in log-probability when the doc is shown", fontsize=9, color=INK2,
            va="center")

    # Step 4: the output
    arrow(ax, (73.6, 13.8), (77.4, 13.8))
    box(ax, 78, 6.0, 17.5, 16.4, SURFACE, ec=INK, lw=1.6, r=0.8)
    ax.text(86.75, 19.6, "Sources disagree", fontsize=15, weight="bold", color=INK, ha="center", va="center")
    ax.text(86.75, 16.3, f"M\u2082 = {r.m2:.1f}", fontsize=20, weight="bold", color=INK, ha="center", va="center")
    ax.text(86.75, 13.6, "support for the second side (nats)\n0 when all documents agree", fontsize=9.5,
            color=INK2, ha="center", va="center", linespacing=1.4)
    ax.text(86.75, 9.6, "No training \u00b7 no labels", fontsize=11, color=INK, ha="center", va="center")

    ax.text(3, 0.9, f"RAMDocs question 73. Probabilities are over the candidate answers (plus “unknown”). "
            f"Push = lasso coefficient on the subset indicators.",
            fontsize=8.5, color=INK2, va="center")

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"figure2_method.{ext}", facecolor=SURFACE)
    print(f"M2 {r.m2:.2f} rho {r.rho:.2f} masses {np.round(r.mass, 2)}  W\n{np.round(W[:, col], 2)}\n-> {OUT / 'figure2_method.png'}")


if __name__ == "__main__":
    main()
