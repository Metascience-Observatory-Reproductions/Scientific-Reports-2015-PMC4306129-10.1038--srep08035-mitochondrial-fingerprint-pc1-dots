"""Regenerate the PC1 value of every dot of Figure 2A from MATLAB's default random stream.

Paper: "Quantifying small molecule phenotypic effects using mitochondrial morpho-functional
fingerprinting and machine learning", Scientific Reports 5: 8035 (2015).
https://doi.org/10.1038/srep08035

The values are the heights of the 589 dots of Figure 2A ("PC1 (a.u.)" against "Logistic regression
score"), read from the vector graphics of the article PDF by extract_figure_points.py and written to
the CSV next to this script, in the order in which the PDF draws the dots.  This script regenerates
them with NumPy only:

    rng('default'); z = randn(589, 1);          % MATLAB: Mersenne Twister, seed 5489
    PC1 of dot k = z(order(k)),  order = [setdiff(1:589, [189 296 501]) 189 296 501]

i.e. the dots are the 589 draws in order, except that draws 189, 296 and 501 are drawn last.

A dot position in a PDF has no printed digits: the coordinates are stored to 0.001 pt, and the
dots of this figure sit on a grid that leaves residuals of up to about 0.015 pt (0.0014 axis units)
against a straight line.  The comparison therefore uses a tolerance of TOL = 0.003 axis units
(0.033 pt) instead of a printed rounding step.

MATLAB's randn (ziggurat on the Mersenne Twister) is rebuilt here from its algorithm on the raw
32-bit words of NumPy's MT19937; `octave --no-gui --quiet replay.m` gives the same numbers from
the same recipe in MATLAB code.

Run:  python replay.py      (needs only numpy; writes compare.csv; exits non-zero on any mismatch)
"""

import csv
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "Scientific-Reports-2015-PMC4306129-10.1038--srep08035-mitochondrial-fingerprint-pc1-dots.csv"
TOL = 0.003            # axis units of PC1; see the docstring
N_DRAWS = 589
LAST = (189, 296, 501)  # 1-based draws that are plotted after all the others

R_TAIL = 3.6541528853610088        # start of the tail (Marsaglia & Tsang, 256 layers)


def _ziggurat_tables():
    M = 2.0 ** 52
    v = R_TAIL * math.exp(-R_TAIL ** 2 / 2) + math.sqrt(math.pi / 2) * math.erfc(R_TAIL / math.sqrt(2))
    w, k, f = [0.0] * 256, [0.0] * 256, [0.0] * 256
    x1 = R_TAIL
    w[255], f[255] = x1 / M, math.exp(-0.5 * x1 * x1)
    k[0], w[0], f[0] = int(x1 * f[255] / v * M), v / f[255] / M, 1.0
    for i in range(254, 0, -1):
        x = math.sqrt(-2 * math.log(v / x1 + f[i + 1]))
        k[i + 1], w[i], f[i] = int(x / x1 * M), x / M, math.exp(-0.5 * x * x)
        x1 = x
    k[1] = 0.0
    return w, k, f


def matlab_randn(n, seed=5489):
    """n draws of MATLAB's randn after rng('default') (Mersenne Twister seed 5489).  Per draw: two
    32-bit words a, b; layer = (b >> 24) + 1 mod 256; mantissa = ((a >> 3) << 24 | b & 0xFFFFFF) - 2**52
    (53 bits, signed); accepted when below the layer's bound, else a wedge test with one 53-bit
    uniform (two words) or, in the base layer, the tail algorithm (two uniforms per try)."""
    w, k, f = _ziggurat_tables()
    words = np.random.RandomState(seed).randint(0, 2 ** 32, size=int(n * 2.4) + 400, dtype=np.uint32)
    words = [int(x) for x in words]
    pos = 0

    def nxt():
        nonlocal pos
        pos += 1
        return words[pos - 1]

    def u53():
        a, b = nxt() >> 5, nxt() >> 6
        return (a * 67108864.0 + b) / 9007199254740992.0

    out = np.empty(n)
    for j in range(n):
        while True:
            a, b = nxt(), nxt()
            layer = ((b >> 24) + 1) & 255
            q = (((a >> 3) << 24) | (b & 0xFFFFFF)) - 2 ** 52
            x = q * w[layer]
            if abs(q) < k[layer]:
                break
            if layer == 0:                                   # tail
                while True:
                    xx, yy = -math.log(u53()) / R_TAIL, -math.log(u53())
                    if yy + yy >= xx * xx:
                        break
                x = (R_TAIL + xx) if q > 0 else -(R_TAIL + xx)
                break
            if f[layer] + u53() * (f[layer - 1] - f[layer]) < math.exp(-0.5 * x * x):
                break
        out[j] = x
    return out


def plotting_order(n=N_DRAWS, last=LAST):
    """0-based stream position behind each dot, in the PDF's drawing order."""
    skip = [d - 1 for d in last]
    return [i for i in range(n) if i not in skip] + skip


def main():
    rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
    assert len(rows) == N_DRAWS, len(rows)
    z = matlab_randn(N_DRAWS)
    order = plotting_order()
    out, bad, worst = [], 0, 0.0
    for r, pos in zip(rows, order):
        pub, gen = float(r["PC1 (a.u.)"]), float(z[pos])
        d = pub - gen
        worst = max(worst, abs(d))
        bad += abs(d) > TOL
        out.append({"dot": r["dot"], "draw": pos + 1, "colour": r["colour"], "published": r["PC1 (a.u.)"],
                    "generated": repr(gen), "diff": "0" if d == 0 else f"{d:.2e}"})
    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    n = len(rows)
    print(f"largest |published - generated| = {worst:.5f} axis units (tolerance {TOL})")
    print(f"{n - bad} of {n} dots reproduced within {TOL} axis units by randn(589,1) after rng('default')")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
