"""Read the plotted dots of Figure 2A out of the article PDF and convert them to axis units.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as
sources/10.1038--srep08035.pdf (open access, not redistributed with this repository).
Writes two CSV files that the other scripts read:

  axes.csv            the tick marks used to calibrate the two axes (PDF coordinate, tick label)
  <name>.csv          one row per plotted dot, in the order in which the PDF draws them: PDF x and y
                      coordinates (pt), fill colour, the "Logistic regression score" (x axis) and
                      "PC1 (a.u.)" (y axis) read off the axes

How it works: every dot of Figure 2A (page 3) is a small filled circle (four Bezier curves, about
1.26 pt wide); its centre is the centre of its bounding box. Axis ticks are the short stroked lines
at the left and bottom edge of the panel. value = a + b * pt is fitted by least squares over the
ticks (the largest tick residual is printed). The legend dots (1.64 pt wide, above the panel) are
not exported. The tick labelled 4 is drawn about 0.3 pt off the regular 11 pt spacing, so it is left
out of the fit of the y axis (its residual is printed).

Run:  python extract_figure_points.py
"""

import csv
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.1038--srep08035.pdf"
OUT = HERE / "Scientific-Reports-2015-PMC4306129-10.1038--srep08035-mitochondrial-fingerprint-pc1-dots.csv"
AXES = HERE / "axes.csv"
PAGE = 3                                   # Figure 2 is on page 3
PANEL = (70.0, 180.0, 190.0, 172.0)        # panel A of Figure 2: x0, y0 (top), x1, y1 (bottom) in pt
COLOURS = {(1.0, 0.0, 0.0): "red", (0.0, 0.65, 0.32): "green", (0.0, 1.0, 1.0): "cyan"}


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    page = fitz.open(str(PDF))[PAGE - 1]
    x0, _, x1, y1 = PANEL
    dots, xt, yt = [], [], []
    order = 0
    for d in page.get_drawings(extended=True):
        if d.get("type") in ("clip", "group"):
            continue
        order += 1
        r, ops = d["rect"], [it[0] for it in d["items"]]
        if (d.get("type") == "f" and ops == ["c"] * 4 and abs(r.width - 1.26) < 0.1
                and abs(r.width - r.height) < 0.05 and x0 < r.x0 < x1 and 75 < r.y0 < y1):
            fill = tuple(round(float(v), 2) for v in d["fill"])
            dots.append({"order": order, "x": (r.x0 + r.x1) / 2, "y": (r.y0 + r.y1) / 2,
                         "colour": COLOURS[fill]})
        elif d.get("type") == "s" and ops == ["l"] and x0 < r.x0 < x1 and 75 < r.y0 < y1 + 1:
            if r.width == 0 and 1.0 < r.height < 1.3 and abs(r.y0 - 167.158) < 0.01:
                xt.append(r.x0)
            elif r.height == 0 and 1.0 < r.width < 1.3 and abs(r.x0 - 76.681) < 0.01:
                yt.append(r.y0)
    xt.sort()
    yt.sort(reverse=True)                  # from the bottom of the panel (-4) to the top (4)
    assert len(xt) == 6 and len(yt) == 9, (len(xt), len(yt))
    xval = np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    yval = np.arange(-4, 5, dtype=float)
    bx, ax_ = np.polyfit(xt, xval, 1)
    by, ay = np.polyfit(yt[:8], yval[:8], 1)
    print(f"x axis: score = {ax_:.5f} + {bx:.7f} * x_pt, largest tick residual "
          f"{np.abs(ax_ + bx * np.array(xt) - xval).max():.5f}")
    print(f"y axis: PC1 = {ay:.5f} + {by:.7f} * y_pt, largest tick residual (ticks -4..3) "
          f"{np.abs(ay + by * np.array(yt[:8]) - yval[:8]).max():.5f}; tick 4 sits "
          f"{ay + by * yt[8] - 4:+.4f} units off")
    with open(AXES, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["axis", "tick_pt", "tick_label"])
        for p, v in zip(xt, xval):
            w.writerow(["x", f"{p:.3f}", f"{v:g}"])
        for p, v in zip(yt, yval):
            w.writerow(["y", f"{p:.3f}", f"{v:g}"])
    rows = []
    for i, d in enumerate(dots, 1):
        rows.append({"dot": i, "draw_order": d["order"], "colour": d["colour"], "x_pt": f"{d['x']:.4f}",
                     "y_pt": f"{d['y']:.4f}", "Logistic regression score": f"{ax_ + bx * d['x']:.5f}",
                     "PC1 (a.u.)": f"{ay + by * d['y']:.5f}"})
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n = {c: sum(r["colour"] == c for r in rows) for c in COLOURS.values()}
    print(f"wrote {OUT.name}: {len(rows)} dots {n}; wrote {AXES.name}")


if __name__ == "__main__":
    main()
