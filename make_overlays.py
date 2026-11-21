"""Overlay the generated values on Figure 2A of the article PDF.

Left: the figure as published.  Right: the same crop with
  - every dot that replay.py reproduces circled in red,
  - the generated value (a draw of MATLAB randn after rng('default')) drawn as a black cross at the
    dot's own x position and the y position of the generated value (axis calibration from the tick
    marks, as in extract_figure_points.py),
  - dots that are not reproduced circled in grey (none here),
  - each run of consecutive draws labelled with its draw numbers and constants.

Writes overlays/figure_2_overlay.png and a close-up, overlays/figure_2_zoom_draw_189.png.
Needs PyMuPDF, NumPy and matplotlib.  Run replay.py and extract_figure_points.py first.
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.1038--srep08035.pdf"
DOTS = HERE / "Scientific-Reports-2015-PMC4306129-10.1038--srep08035-mitochondrial-fingerprint-pc1-dots.csv"
OUT = HERE / "overlays"
ZOOM = 6                         # render scale (pixels per pt)
TOL = 0.003                      # as in replay.py
RING, CROSS = "#d62728", "black"
CLIP = fitz.Rect(40, 50, 200, 192)   # panel A with its legend, axes and labels
MARGIN = 62                          # blank space to the right of the crop for the group labels (pt)


def render(page, clip, zoom=ZOOM):
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def main():
    OUT.mkdir(exist_ok=True)
    dots = list(csv.DictReader(open(DOTS, encoding="utf-8")))
    cmp_ = list(csv.DictReader(open(HERE / "compare.csv", encoding="utf-8")))
    assert [r["dot"] for r in dots] == [r["dot"] for r in cmp_]
    ax_ = list(csv.DictReader(open(HERE / "axes.csv", encoding="utf-8")))
    ty = np.array([[float(a["tick_pt"]), float(a["tick_label"])] for a in ax_ if a["axis"] == "y"])
    b, a = np.polyfit(ty[:8, 0], ty[:8, 1], 1)                    # PC1 = a + b * y_pt
    x = np.array([float(r["x_pt"]) for r in dots])
    y = np.array([float(r["y_pt"]) for r in dots])
    gen = np.array([float(r["generated"]) for r in cmp_])
    diff = np.array([float(r["published"]) - float(r["generated"]) for r in cmp_])
    draw = np.array([int(r["draw"]) for r in cmp_])
    y_gen = (gen - a) / b
    ok = np.abs(diff) <= TOL                                       # reproduced, exactly as replay.py counts it

    # runs of consecutive draws, in dot order: (first dot, last dot) 0-based
    runs, start = [], 0
    for i in range(1, len(draw) + 1):
        if i == len(draw) or draw[i] != draw[i - 1] + 1:
            runs.append((start, i - 1))
            start = i
    doc = fitz.open(PDF)
    page = doc[2]
    img = render(page, CLIP)
    ext = [CLIP.x0, CLIP.x1, CLIP.y1, CLIP.y0]
    h_in = 4.3
    w_in = h_in * (CLIP.width + MARGIN) / CLIP.height
    fig, axes = plt.subplots(1, 2, figsize=(2 * w_in + 0.2, h_in + 0.9), dpi=200)
    for ax in axes:
        ax.imshow(img, extent=ext, interpolation="lanczos")
        ax.set_xlim(CLIP.x0, CLIP.x1 + MARGIN)
        ax.set_ylim(CLIP.y1, CLIP.y0)
        ax.axis("off")
    axes[0].set_title("Figure 2A as published", fontsize=10)
    axes[1].set_title(f"Figure 2A: {int(ok.sum())} of {len(ok)} dots reproduced by MATLAB rng('default'); randn",
                      fontsize=9)
    ax = axes[1]
    ax.scatter(x[~ok], y[~ok], s=22, facecolors="none", edgecolors="0.55", linewidths=0.6)
    ax.scatter(x[ok], y[ok], s=22, facecolors="none", edgecolors=RING, linewidths=0.55)
    ax.scatter(x[ok], y_gen[ok], s=9, marker="+", color=CROSS, linewidths=0.5)
    # group labels in the blank margin, each with a leader line to one dot of the run
    names = []
    for k, (i0, i1) in enumerate(runs):
        d0, d1 = draw[i0], draw[i1]
        names.append(f"dots {i0 + 1}-{i1 + 1}: draws {d0}-{d1}" if i1 > i0 else f"dot {i0 + 1}: draw {d0}")
    target = []
    for (i0, i1) in runs:
        target.append(max(range(i0, i1 + 1), key=lambda t: x[t]) if i1 - i0 > 3 else i0)
    slot = {r: k for k, r in enumerate(sorted(range(len(runs)), key=lambda r: y[target[r]]))}   # no crossing leaders
    for r, name in enumerate(names):
        i = target[r]
        ax.annotate(f"{name}\n0 + 1 z", (x[i], y[i]), xytext=(CLIP.x1 + 2, 72 + 17 * slot[r]), textcoords="data",
                    fontsize=5, color=RING, va="center", ha="left",
                    arrowprops=dict(arrowstyle="-", color=RING, lw=0.3, alpha=0.8, shrinkA=0, shrinkB=1.5),
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=RING, lw=0.35))
    handles = [
        Line2D([], [], ls="", marker="o", mfc="none", mec=RING, label="published dot, reproduced"),
        Line2D([], [], ls="", marker="+", color=CROSS, label="generated value (z)"),
        Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", label="published dot, not reproduced"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.text(0.5, 0.045, f"largest |published - generated| in this figure: {np.abs(diff).max():.4f} PC1 axis units "
             f"({np.abs(diff).max() / abs(b):.3f} pt)", ha="center", fontsize=7.5, color="0.3")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.93, bottom=0.1, wspace=0.01)
    fig.savefig(OUT / "figure_2_overlay.png")
    plt.close(fig)

    # close-up around the dot of draw 189 (the first draw the PDF draws out of order)
    c = int(np.where(draw == 189)[0][0])
    zc = fitz.Rect(x[c] - 7, y[c] - 7, x[c] + 7, y[c] + 7)
    near = [i for i in range(len(x)) if zc.x0 < x[i] < zc.x1 and zc.y0 < y[i] < zc.y1]
    zimg = render(page, zc, 40)
    fz, axz = plt.subplots(figsize=(5, 5.5), dpi=200)
    axz.imshow(zimg, extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
    axz.scatter(x[near], y[near], s=1300, facecolors="none", edgecolors=RING, linewidths=0.9)
    axz.scatter(x[near], y_gen[near], s=350, marker="+", color=CROSS, linewidths=1.0)
    axz.annotate("draw 189 (dot 587,\ndrawn after dot 586)", (x[c], y[c]), xytext=(zc.x0 + 0.3, y[c] - 0.1), va="center",
                 fontsize=7, color=RING, arrowprops=dict(arrowstyle="-", color=RING, lw=0.6),
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=RING, lw=0.5))
    axz.set_xlim(zc.x0, zc.x1)
    axz.set_ylim(zc.y1, zc.y0)
    axz.axis("off")
    axz.set_title(f"Figure 2A close-up, {len(near)} dots, all reproduced\n"
                  "red ring = published dot, black + = generated value", fontsize=8)
    fz.tight_layout()
    fz.savefig(OUT / "figure_2_zoom_draw_189.png")
    plt.close(fz)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
