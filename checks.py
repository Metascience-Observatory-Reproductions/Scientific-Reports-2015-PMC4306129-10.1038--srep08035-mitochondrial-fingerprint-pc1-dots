"""Consistency checks on the plotted dots of Figure 2A; they need no generator beyond replay.py's
MATLAB randn port.

Run:  python checks.py        (needs numpy and scipy; reads the CSV files written by
                               extract_figure_points.py)
"""

import csv
from collections import Counter

import numpy as np
from scipy import stats

from replay import DATA, HERE, LAST, N_DRAWS, TOL, matlab_randn, plotting_order

rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
pc1 = np.array([float(r["PC1 (a.u.)"]) for r in rows])
score = np.array([float(r["Logistic regression score"]) for r in rows])
colour = np.array([r["colour"] for r in rows])
z = matlab_randn(N_DRAWS + 400)                      # rng('default'); randn(989, 1)
order = np.array(plotting_order())

print("1. What was read from the PDF")
c = Counter(colour)
print(f"   {len(rows)} dots in the panel: {c['red']} red, {c['green']} green, {c['cyan']} cyan "
      f"(the cyan ones lie almost completely under green dots); the two legend dots are not counted")
print("   Figure 2 caption: 356 control images (green) + 235 patient images (red) = 591; "
      f"the PDF draws {len(rows)}, {591 - len(rows)} fewer")
ax = list(csv.DictReader(open(HERE / "axes.csv", encoding="utf-8")))
ty = np.array([[float(a["tick_pt"]), float(a["tick_label"])] for a in ax if a["axis"] == "y"])
b, a = np.polyfit(ty[:8, 0], ty[:8, 1], 1)
print(f"   y axis: PC1 = {a:.5f} + {b:.7f} * y_pt; ticks -4..3 are {-1 / b:.4f} pt per unit apart, "
      f"largest residual {np.abs(a + b * ty[:8, 0] - ty[:8, 1]).max():.5f}; "
      f"the tick labelled 4 is {a + b * ty[8, 0] - 4:+.4f} units off the regular spacing")

print("\n2. Which draw is behind each dot, found from the data (no assumed order)")
j, skipped, unmatched = 0, [], []
for i, v in enumerate(pc1):
    k = next((k for k in range(j, j + 8) if abs(v - z[k]) <= TOL), None)
    if k is None:
        unmatched.append(i + 1)
        continue
    skipped += list(range(j, k))
    j = k + 1
print(f"   walking along the dots, each one equals the next draw of the stream, except that draws "
      f"{[s + 1 for s in skipped]} (1-based) are skipped;")
print(f"   dots {unmatched} (the last {len(unmatched)}) are then the three skipped draws: "
      f"{[round(float(z[s]), 4) for s in skipped]} vs published {[float(pc1[u - 1]) for u in unmatched]}")
print(f"   dots matched in sequence: {len(rows) - len(unmatched)}; draws used: 1-{N_DRAWS}, every one exactly once")
print(f"   skipped draws agree with LAST in replay.py: {[s + 1 for s in skipped] == list(LAST)}")

print("\n3. Size of the differences")
gen = z[order]
d = pc1 - gen
print(f"   published - generated: mean {d.mean():+.5f}, SD {d.std():.5f}, largest {np.abs(d).max():.5f} axis units "
      f"({np.abs(d).max() / abs(b):.4f} pt); tolerance {TOL}")
print(f"   least-squares line PC1 = a + b * z over the 589 dots: a = {np.polyfit(gen, pc1, 1)[1]:+.5f}, "
      f"b = {np.polyfit(gen, pc1, 1)[0]:.5f}")
print(f"   sample mean {pc1.mean():+.4f}, SD {pc1.std(ddof=1):.4f} of the plotted PC1 values; "
      f"of the 589 generated draws: {gen.mean():+.4f}, {gen.std(ddof=1):.4f}")

print("\n4. Controls: how many dots does a wrong stream reproduce within the same tolerance?")
hits = [int((np.abs(pc1 - z[np.arange(N_DRAWS)[order] + s]) <= TOL).sum()) for s in range(1, 401)]
print(f"   the same draws shifted by 1..400 positions: most dots reproduced {max(hits)} of 589 "
      f"(median {int(np.median(hits))})")
seed_hits = [int((np.abs(pc1 - matlab_randn(N_DRAWS, s)[order]) <= TOL).sum()) for s in range(1, 101)]
print(f"   MT19937 seeds 1..100 with the same transform and dot order: most dots reproduced {max(seed_hits)} of 589 "
      f"(median {int(np.median(seed_hits))})")
print(f"   a draw lands within +-{TOL} of a given dot with probability about "
      f"{2 * TOL * stats.norm.pdf(0):.4f}, so 589 of 589 in a fixed order is not a coincidence")

print("\n5. Draw order and class colour")
col_by_draw = np.empty(N_DRAWS, dtype=object)
col_by_draw[order] = colour
first_green = next(i for i, cc in enumerate(col_by_draw) if cc != "red") + 1
last_red = max(i for i, cc in enumerate(col_by_draw) if cc == "red") + 1
reds = [i + 1 for i, cc in enumerate(col_by_draw) if cc == "red"]
print(f"   by draw number: red dots are draws {reds[0]}-{last_red} ({len(reds)} red); other colours in that range: "
      f"draws {[i + 1 for i in range(last_red) if col_by_draw[i] != 'red']}; "
      f"after draw {last_red} every dot is green or cyan: {all(cc != 'red' for cc in col_by_draw[last_red:])}")

print("\n6. PC1 against the class and the logistic regression score (the paper: 'no separation is observed along the PC1 axis')")
red = pc1[colour == "red"]
grn = pc1[colour != "red"]
u = stats.mannwhitneyu(red, grn)
print(f"   mean PC1 red {red.mean():+.3f}, green+cyan {grn.mean():+.3f}; Mann-Whitney U p = {u.pvalue:.3f}")
rho = stats.spearmanr(pc1, score)
print(f"   Spearman correlation of PC1 with the logistic regression score: rho = {rho.statistic:+.3f} (p = {rho.pvalue:.3f})")
t = stats.mannwhitneyu(score[colour == "red"], score[colour != "red"])
print(f"   mean score red {score[colour == 'red'].mean():.3f}, green+cyan {score[colour != 'red'].mean():.3f}; "
      f"Mann-Whitney U p = {t.pvalue:.2e}")
