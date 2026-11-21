# Reproducing data in "Quantifying small molecule phenotypic effects using mitochondrial morpho-functional fingerprinting and machine learning" with a random number generator

**Summary**

- The "PC1 (a.u.)" value of every one of the 589 dots of Figure 2A (page 3 of the article PDF) equals a draw of MATLAB's `randn` after `rng('default')`: 589 of 589 dots agree within 0.003 axis units, the largest difference being 0.0017.
- The dots are the draws `randn(589,1)` in order, except that draws 189, 296 and 501 are drawn last (dots 587-589). Mean 0 and SD 1 are the only constants.
- The Figure 2 caption presents the dots as "Data from individual microscopy images" of control and patient cells. The paper does not say any value was simulated or generated.
- The x axis (logistic regression score) matches no generator; PC1 is uncorrelated with it (Spearman rho = +0.001).

## Paper

Lionel Blanchet, Jan A. M. Smeitink, Sjenet E. van Emst - de Vries, Caroline Vogels, Mina Pellegrini, An I. Jonckheere, Richard J. T. Rodenburg, Lutgarde M. C. Buydens, Julien Beyrath, Peter H. G. M. Willems, Werner J. H. Koopman. "Quantifying small molecule phenotypic effects using mitochondrial morpho-functional fingerprinting and machine learning". *Scientific Reports* 5: 8035 (2015). DOI: [10.1038/srep08035](https://doi.org/10.1038/srep08035). Europe PMC: [PMC4306129](https://europepmc.org/article/PMC/PMC4306129).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

Figure 2A plots one dot per microscopy image: the logistic regression score (x) against "PC1 (a.u.)" (y); red dots are patient cells P5175, green dots control cells CT5120. The dots are vector graphics in the article PDF, so `extract_figure_points.py` reads their positions and converts them to axis units with the tick marks (`axes.csv`, 589 rows in the points CSV).

- Caption: "Visualization of the test samples according to the logistic regression scores vs. the main source of variance in the data (Principal component 1: PC1). Data from individual microscopy images of control cells (CT5120; green dots; n = 356 images; N = 13 days) and patient cells (P5175; red dots; n = 235 N = 13) separates along the horizontal axis."
- Results: "The LogReg score is displayed against the first principal component (PC1), which captures the maximal variance in the overall data (Fig. 2A). This demonstrates that CT5120 and P5175 cells separate along the LogReg score, whereas no separation is observed along the PC1 axis".
- Methods: "Data analysis, statistics and machine learning algorithms were programmed using custom scripts in MATLAB 6.1 (The Mathworks Inc., Natick, MA, USA)."
- The article has no data availability statement, and nothing in it mentions simulated, random or generated values.

## Finding

```matlab
rng('default');                       % Mersenne Twister, seed 5489 (rng(0) is the same)
z = randn(589, 1);                    % 589 standard normal draws, mean 0, SD 1
skip = [189 296 501];                 % these draws are plotted last (dots 587 to 589)
order = [setdiff(1:589, skip) skip];  % draw behind each dot, in the PDF's drawing order
PC1 = z(order);                       % "PC1 (a.u.)" of the 589 dots of Figure 2A
```

- **Distribution.** Standard normal, no scaling: `PC1 = 0 + 1 z`. A least-squares line through the 589 dots has intercept +0.0003 and slope 1.0000.
- **Stream positions.** One stream, draws 1 to 589, each used once. Dots 1-188 are draws 1-188, dots 189-294 are draws 190-295, dots 295-498 are draws 297-500, dots 499-586 are draws 502-589, and dots 587-589 are draws 189, 296 and 501. `checks.py` finds this order from the data (observation 2); it is not assumed.
- **Colours.** Draws 1-234 hold all 232 red dots and draws 37 and 61 are green; every dot after draw 234 is green or cyan (observation 5).
- **Not derived.** There are no derived columns; each dot is one draw.
- The paper does not say the PC1 values were simulated or randomly generated.

Run `python replay.py` (NumPy only) or `octave --no-gui --quiet replay.m`. Both end with:

```
589 of 589 dots reproduced within 0.003 axis units by randn(589,1) after rng('default')
```

A dot position has no printed digits, so a "reproduced" dot is one within 0.003 axis units (0.033 pt) of the draw; the largest difference found is 0.0017 (0.019 pt).

## Published vs generated values

Published values are read from the PDF; generated values are the draws of the program above (`compare.csv` has them unrounded, with the differences).

<table>
<tr><th>dot (PDF order)</th><th>draw</th><th>colour</th><th>published PC1</th><th>generated z</th><th>difference</th></tr>
<tr><td>1</td><td>1</td><td>red</td><td>0.5389</td><td>0.5377</td><td>+0.0012</td></tr>
<tr><td>2</td><td>2</td><td>red</td><td>1.8341</td><td>1.8339</td><td>+0.0002</td></tr>
<tr><td>3</td><td>3</td><td>red</td><td>-2.2592</td><td>-2.2588</td><td>-0.0003</td></tr>
<tr><td>4</td><td>4</td><td>red</td><td>0.8633</td><td>0.8622</td><td>+0.0012</td></tr>
<tr><td>5</td><td>5</td><td>red</td><td>0.3183</td><td>0.3188</td><td>-0.0005</td></tr>
<tr><td colspan="6">(dots in between: see compare.csv)</td></tr>
<tr><td>186</td><td>186</td><td>red</td><td>1.0399</td><td>1.0391</td><td>+0.0008</td></tr>
<tr><td>187</td><td>187</td><td>red</td><td>-1.1171</td><td>-1.1176</td><td>+0.0005</td></tr>
<tr><td>188</td><td>188</td><td>red</td><td>1.2605</td><td>1.2607</td><td>-0.0002</td></tr>
<tr><td>189</td><td>190</td><td>red</td><td>-0.0685</td><td>-0.0679</td><td>-0.0007</td></tr>
<tr><td>190</td><td>191</td><td>red</td><td>-0.1957</td><td>-0.1952</td><td>-0.0004</td></tr>
<tr><td colspan="6">(dots in between: see compare.csv)</td></tr>
<tr><td>584</td><td>587</td><td>green</td><td>0.5208</td><td>0.5197</td><td>+0.0010</td></tr>
<tr><td>585</td><td>588</td><td>green</td><td>-0.0140</td><td>-0.0142</td><td>+0.0002</td></tr>
<tr><td>586</td><td>589</td><td>green</td><td>-1.1560</td><td>-1.1555</td><td>-0.0005</td></tr>
<tr><td>587</td><td>189</td><td>red</td><td>0.6609</td><td>0.6601</td><td>+0.0008</td></tr>
<tr><td>588</td><td>296</td><td>green</td><td>-0.0711</td><td>-0.0708</td><td>-0.0003</td></tr>
<tr><td>589</td><td>501</td><td>green</td><td>-0.0788</td><td>-0.0799</td><td>+0.0011</td></tr>
</table>

## Figure overlays

Red ring: a published dot the generator reproduces. Black `+`: the generated value, at the dot's own x position. Grey ring: a dot that is not reproduced (none here). Each run of draws is labelled; `python make_overlays.py` writes the images.

![Figure 2: 589 of 589 dots reproduced](overlays/figure_2_overlay.png)
Figure 2 of Blanchet et al. 2015 (CC BY-NC-SA 4.0), with markers added.

![Figure 2 close-up around draw 189: 12 of 12 dots reproduced](overlays/figure_2_zoom_draw_189.png)
Close-up of Figure 2 of Blanchet et al. 2015 (CC BY-NC-SA 4.0), with markers added.

## Supporting observations (`python checks.py`)

1. **Dots read.** 589 dots: 232 red, 349 green, 8 cyan (almost completely covered by green dots); the two legend dots are excluded. The caption's n are 356 + 235 = 591, so the PDF draws 2 fewer.
2. **Draw behind each dot.** Walking along the dots in PDF order, 586 equal the next draw of the stream, and draws 189, 296 and 501 are skipped; the last three dots (587-589) are those three draws (0.6601, -0.0708, -0.0799 against published 0.6609, -0.0711, -0.0788).
3. **Size of the differences.** Published minus generated: mean +0.0003, SD 0.0008, largest 0.0017 axis units. The sample mean and SD of the plotted PC1 values are -0.017 and 1.001; of the 589 draws, -0.017 and 1.001.
4. **Controls.** The same draws shifted by 1 to 400 positions reproduce at most 6 of 589 dots (median 1); MT19937 seeds 1 to 100 with the same transform and dot order reproduce at most 4 (median 1). A draw lands within 0.003 of a given dot with probability about 0.0024.
5. **Class colour.** The red dots fill draws 1-234 (232 red, two green at draws 37 and 61).
6. **PC1 against class and score.** Mean PC1 is +0.009 for red and -0.033 for green and cyan dots (Mann-Whitney p = 0.979); Spearman correlation of PC1 with the logistic regression score is +0.001 (p = 0.981), while the score itself separates the classes (p = 4e-55). The paper states "no separation is observed along the PC1 axis".
7. **Other axes.** `rngdetect screen` (CPU, `screen/`) finds no match for the x-axis scores of Figure 2A (as one column in drawing order and stream order, per class, and as logit) or for the 31 y positions of the coefficient markers in Figure 2C. The same screen run on the PC1 column returns `matlab:normal`, seed 0 (positive control, `screen/pc1.screen.json`).

## Not explained

- **x axis.** The logistic regression scores (x of each dot) match no generator in the screen. They are not claimed.
- **Why three draws come last.** Draws 189, 296 and 501 are drawn after the rest; no reason is evident from the figure.
- **Dot count.** 589 dots are drawn against 591 images in the caption.
- **Cyan dots.** Eight dots have a cyan fill and are almost completely covered by green dots; their PC1 values are reproduced like the others.
- **Panels B, D and E.** Panel B (ROC curve) and panel D (curve) were not tested; panel E is not a vector graphic.
- **Screen fragments.** The screen reported only 5 short blocks (draws 80-88, 145-159, 357-364, 464-471, 518-529 in 1-based numbering). It read PDF page coordinates at float32 precision, so its replay kit, and the "0 of N" column of the Generator details table below, count no value as exact; the reproduction here uses a tolerance suited to PDF coordinates and covers all 589 dots.

## Technical notes

- Draw numbers here are 1-based (MATLAB indices); the replay kit's stream positions are 0-based, so its offset 144 is draw 145.
- `randn` is MATLAB's ziggurat (256 layers) on the Mersenne Twister; `replay.py` rebuilds it from the raw 32-bit words of NumPy's MT19937 (seed 5489), and `replay.m` does the same under Octave through `zig_randn_from_state.m` and `mt19937_seed5489_state.txt`, because Octave's own `randn` is a different algorithm. The first draws, 0.5377, 1.8339, -2.2588, 0.8622, are MATLAB's.
- PDF coordinates are stored to 0.001 pt. The dots sit on a grid that leaves residuals up to about 0.015 pt against a line, and the axis tick labelled 4 is 0.03 units off its regular spacing, so that tick is left out of the y calibration (`checks.py`, observation 1).

## Open checks

- The article's Supplementary Information was not examined.
- The Methods name "MATLAB 6.1"; whether that release produces this stream, or a later one was used, was not checked.
- No earlier version (thesis, preprint) by the authors was searched for.
- Source data for the PCA and the logistic regression model would show whether PC1 values of the 589 images exist apart from the figure.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access PDF figure screen, 2026-11-21).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.

This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

This repository documents one paper. A short script reproduces values that the paper presents as data or results exactly from a standard random-number generator with a well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the authors probably used that language), so you do not need to trust any detection tool: run them and compare the output with the published values.

The match was replayed independently and reviewed against the paper's text. The scripts and this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every cell it reports as reproduced equals the published value, and any published cell that does not reproduce is listed under "Not explained".

**Reading it.** A reproduced column shows that the published numbers equal a generator's output. It does not show how they got there. There can be innocent explanations, such as a placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed anonymisation. The sections above state what the paper says about the values and what is still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC4306129.1/PMC4306129.1.pdf [page 3], y 'p3-fam0' | `matlab:normal`, seed 0, value = `123.08396114283337 + -11.002146864810635 * draw` | — | 144–158 | 0 of 13 |
| F1B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC4306129.1/PMC4306129.1.pdf [page 3], y 'p3-fam0' | `matlab:normal`, seed 0, value = `123.08576300639446 + -11.001456296086035 * draw` | — | 517–528 | 0 of 11 |
| F1B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC4306129.1/PMC4306129.1.pdf [page 3], y 'p3-fam0' | `matlab:normal`, seed 0, value = `123.0800562112944 + -10.988760246974213 * draw` | — | 79–87 | 0 of 8 |
| F1B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC4306129.1/PMC4306129.1.pdf [page 3], y 'p3-fam0' | `matlab:normal`, seed 0, value = `123.09088966014875 + -10.992166315346598 * draw` | — | 356–363 | 0 of 7 |
| F1B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC4306129.1/PMC4306129.1.pdf [page 3], y 'p3-fam0' | `matlab:normal`, seed 0, value = `123.08546699227642 + -10.985997034325248 * draw` | — | 463–470 | 0 of 7 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `Scientific-Reports-2015-PMC4306129-10.1038--srep08035-mitochondrial-fingerprint-pc1-dots.csv` | the 589 dots read from the PDF, in drawing order: PDF coordinates, colour, score and PC1 |
| `axes.csv` | tick marks used to calibrate the axes |
| `extract_figure_points.py` | reads the dots and ticks from `sources/10.1038--srep08035.pdf` (PyMuPDF) |
| `replay.py` | regenerates the draws with NumPy, compares every dot, writes `compare.csv` |
| `replay.m`, `zig_randn_from_state.m`, `mt19937_seed5489_state.txt` | the same recipe in MATLAB / GNU Octave |
| `compare.csv` | published, generated and difference for each dot |
| `checks.py` | the supporting observations |
| `make_overlays.py`, `overlays/` | the figure overlays |
| `screen/` | `rngdetect screen` inputs and results for the x-axis scores, panel C and PC1 |
| `requirements.txt` | Python packages |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python extract_figure_points.py   # needs sources/10.1038--srep08035.pdf (open access)
python replay.py
python checks.py
python make_overlays.py
octave --no-gui --quiet replay.m
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Competing financial interests). "This research was supported by the CSBR (Centres for Systems Biology Research) initiative from the Netherlands Organisation for Scientific Research (NWO; No: CSBR09/013V) and a PM-Rare (Priority Medicines Rare disorders and orphan diseases) grant from ZON-MW (Netherlands Organization for Health Research and Development-Medical Sciences, No: 40-41900-98-033), the Energy4All foundation (www.energy4all.eu), the TIM foundation (www.timfoundation.nl) and an equipment grant of NWO (Netherlands Organization for Scientific Research, No: 911-02-008)."
