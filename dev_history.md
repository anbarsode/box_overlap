# Development of box overlap for GW event pairs

Full Posterior Overlap 2.0 (PO2.0) evaluates a Bayes factor for the hypothesis
that two GW detections are lensed images of the same source, relative to the
hypothesis that they are unrelated. A catalogue of $N$ detections contains
$N(N-1)/2$ unordered pairs. The first use of boxes was to ask how many of
those pairs can be rejected cheaply. The second was to obtain a fast
approximation to the Bayes factor for the pairs that pass.

The dates below are in local time (IST). File creation dates help place
uncommitted experiments, and modification dates show when their records were
last edited. Git records when code was committed. For example,
`validation/report.md` was created on 6 October 2026 and last modified on
28 November, while the comparison results it describes were written on
6–7 October. The October measurements in that report use the October box
model and settings.

## 5–6 October 2026 — From samples to boxes and a pair integral

The first saved experiment used synthetic five-dimensional posteriors. An
**ARAK** is an anchored residual-autoregressive kernel. It starts with a
Gaussian and uses a triangular nonlinear transformation and an affine
transformation to control shape, scale and orientation. Mixtures of these
kernels give one or more modes. The random factory draws the parameters of
each realization. The ARAK sample generator made each event from an
independent product of a 3D intrinsic density with one component and a 2D
sky density with four components. The intrinsic coordinates stand for
$\log_{10}\mathcal M$, $\log_{10}q$ and $\chi_{\rm eff}$, where
$\mathcal M$ is detector-frame chirp mass, $q=m_2/m_1$ is the mass ratio
and $\chi_{\rm eff}$ is the mass-weighted spin along the orbital angular
momentum. The sky coordinates are right ascension (RA), $\alpha$, and
the sine of declination, $\sin\delta$. These were controlled examples
of posterior shapes. A separate random-box generator drew boxes directly
for geometry checks and pictures.
[ARAK generator](validation/create_ARAK_samples.py) ·
[Distribution factory](validation/RandomDistributions.py) ·
[Random-box generator](validation/generate_random_boxes.py)

The box representation entered `bo` in `9f710cb`. For each block and trial,
draw sample rows without replacement. In each coordinate, sort the distinct
values of those rows, which the code calls **centers**, and place separators
at adjacent midpoints. The Cartesian product of the intervals defines a
grid. Only occupied cells are constructed. Each occupied cell is shrunk
to the coordinate-wise minima and maxima of the samples assigned to it.
The retained boxes have disjoint interiors because the original cells do.
If a box of volume $V_B$ contains $n_B$ of the original $N_s$ samples
in the block, its density is $p_B=n_B/(N_s V_B)$. The integral of this
density over the box is $n_B/N_s$. The product of the two block masses
is the **joint retained probability**. Discarded mass is left out of the
integral.

For a pair, the integral in a block is the sum over intersecting box pairs.
Each term is the intersection volume $v_{AB}$ times the two box densities.
The product of the two block integrals is the raw posterior overlap. It is
exact for the piecewise-constant, independent-block model. The fitted boxes
approximate the sampled posteriors and lose any dependence between the two
blocks. The early API also supported constant box weights $w_A,w_B$.
It used the weights' mean with coefficients proportional to
$1/V_A$ and $1/V_B$, obtained by cancelling $v_{AB}$ from the
intersection fractions $v_{AB}/V_A$ and $v_{AB}/V_B$.

Commit `cb289d8` added the serial C++ overlap loops and pair finder. The
**sorted sweep** orders boxes by a lower coordinate. It skips a prefix of
boxes whose upper bounds are already behind the current lower bound and
stops once subsequent lower bounds are beyond the current upper bound.
Only a prefix can be skipped permanently because sorting lower bounds does
not sort upper bounds. The pair finder first uses an event-level
**bounding-volume hierarchy** (BVH), a tree of enclosing boxes, to rule out
events whose bounds are disjoint. It then checks the actual density boxes
for an intersection of positive volume in both blocks. Touching at a
boundary contributes zero. The separation between a cheap bound, an exact
geometry check and a score is still part of the production calculation.
[Original tests and benchmark record](validation/report.md) ·
[Current overlap kernel](bo/overlap_core.cpp)

## 6–7 October — How much did the geometric checks save?

The recorded benchmark used a regenerated set of 10,000 independent ARAK
events with 10,000 posterior samples per event, one CPU thread, center counts
of $(4,8)$, and $(5,10)$ trials. The benchmark then measured the effect of
using more than one enclosing bound per event. At each **subdivision** level,
a group of whole density boxes is split into two groups. The candidate cuts
are between boxes sorted by their centers along each coordinate. The chosen
cut minimizes the sum of the two new enclosing volumes. The density boxes
themselves are unchanged. At depth three the index can use up to eight
groups for a block. The two blocks' enclosing groups are combined in the
index, so the same pair can be found more than once and is consolidated
before the exact check.

For $M$ requested pairs, $C$ unique candidates from the tree and $G$
exact geometry hits, the two rejection fractions are $1-C/M$ and
$1-G/M$. Direct integration of all 49,995,000 pairs gave 1,806,638 positive
and 48,188,362 zero integrals. There were no negative or nonfinite results.
Every subdivision setting gave the same positive pair identities as direct
integration, checked by count and by a digest of the ordered pair list.
The zero-integral fraction, 96.386%, is the most these positive unit-weight
boxes can reject without dropping a positive pair.

| Maximum sky groups | Unique candidates | Bound rejection | Build and find time |
| ---: | ---: | ---: | ---: |
| 1 | 4,529,681 | 90.94% | 8.39 s |
| 2 | 3,293,425 | 93.41% | 8.10 s |
| 4 | 2,713,543 | 94.57% | 7.59 s |
| 8 | 2,430,600 | 95.14% | 9.35 s |

Four groups were fastest in this measurement. Eight groups removed more
candidates but spent more time building and querying the index. A separate
1,000-event study tried one trial per block versus $(5,10)$ and tried
both intrinsic-first and sky-first checks at every depth. Multiple trials
reduced the median summed box volume to 93% of the single-trial value in
3D and 85% in 2D. Exact rejection rose from 95.76% to 96.41% because the
density boxes changed. Changing subdivision depth or check order on the
same boxes left the exact pairs unchanged. The repeated-trial generation
job took 24.34 s compared with 5.54 s for one trial. Smaller total box
volume was the selection objective. These measurements link it to support
size and geometric rejection without measuring density error.
[All-pair benchmark](validation/comparison_results/comparison.json) ·
[Trial and check-order study](validation/pair_finder_results/rejection_study.json)

The scaling experiment separated box generation, preparation of the reusable
C++ objects, tree construction, finding and integration. For 10,000 events,
these took about 265.4, 0.73, 0.67, 9.77 and 20.37 s, respectively, with the
eight-group sky index. Once the catalogue and index existed, one query
against that catalogue took about 1.76 ms to find 425 matches excluding
itself, and 5.34 ms to integrate them. The notebook also recorded 100-vs-1
and 100-vs-5 searches and showed the box boundaries, trial choices, enclosing
groups and projected two-event intersections. The October API also tried
using selected density boxes to find pairs and the full boxes to score
them. Such a selection can miss pairs the full boxes would accept.

Commit `e4923de` added a cost comparison with PO2.0. It assumed 600 s of
PO2.0 preprocessing per event and 1 s per pair. The hybrid estimate kept
preprocessing for every event, added the box cost and ran PO2.0 only on the
$S$ pairs surviving geometry. Each box timing component was fitted
separately with a quadratic in $\log_{10} N$ for
$\log_{10}(\mathrm{seconds})$ over $100\le N\le10{,}000$. The study held
the largest measured rejection fraction fixed when extending the hybrid
curve past 10,000 events. Those curves extend to 100 million events and
are extrapolations under these assumptions. Output writing and the cost of
PO2.0 itself were outside the measured box timings.
[Scaling and cost model](validation/pair_finder_results/cost_extrapolation.json) ·
[Notebook](validation/playground.ipynb)

## 7 October — Checking the approximation with histograms and connected pairs

The direct all-pair integral checked the implementation against the same
box model. A second check changed the density estimate. For each pair,
both sets of samples were counted on the same uniform grid within each
block, with 24 bins per coordinate in the reported comparison. A serial
C++ histogram helper was checked against NumPy, including the treatment
of bin edges. If the occupied bin ranges are disjoint there can be no
histogram overlap. This rule avoided explicit counts for 450,828 of the
499,500 ARAK pairs. The remaining 48,672 required counting.

There were 4,492 pairs positive only with boxes and 1,505 positive only
with histograms. A uniform box can fill gaps between samples, and the
finite histogram can be sparse or merge nearby features. Both estimates
depend on the resolution of the fitted density. For the 13,430 pairs
positive in both estimates, a log–log fit of the box integral $y$ against
the histogram integral $x$ gave $y=10^{0.02024}x^{0.5900}$ with an RMS
residual of 0.584 dex. A **dex** is a unit in base-10 logarithm. For
example, a difference of 1 dex is a factor of ten.

The **CAMP** experiment made a connected pair by drawing two anchors
from a shared reference product distribution and building a new random
ARAK mixture product around each anchor. The two posteriors are related
without being copies. The 1,000 connected pairs each had 10,000 samples
per event. There were 718 positive box scores, 729 positive histogram
scores and 710 positive in both. The fitted slope was 0.635 and the
RMS residual was 0.349 dex. The empirical fits were diagnostics and did
not enter the production score. Commit `84f82a6` added matching-pair
geometry and integration. When the pairing is already known, each row
is checked only against the corresponding row of the second list, using
the same exact intersection and integration routines as the tree-based
job.
[Histogram comparison](validation/pair_finder_results/histogram_comparison_fits.json) ·
[CAMP generator](validation/create_CAMP_samples.py) ·
[CAMP results](validation/CAMP_results/comparison.json)

The October test and rerun scripts checked grid construction against an
explicit Cartesian grid, binary round trips, singleton removal, trial
selection, empty inputs, nonmonotone upper bounds, boundary contact,
weights, geometry and scoring interfaces, and sample streaming. The
recorded run passed the tests listed in the report. `review_checks.json`
and `analysis_logs/` retain the original checks and timings. The
respective sample directories hold the draws and corner plots. The
comparison, pair-finder, CAMP and notebook result directories hold the
saved tables, settings and figures. `rerun_analysis.py` coordinated the
experiments and `update_results.py` brought the saved results into the
report and notebook. Some of those scripts exercise historical interfaces.
[Recorded checks](validation/review_checks.json) ·
[Analysis driver](validation/rerun_analysis.py) ·
[Result refresh](validation/update_results.py)

## Late October–28 November — From synthetic overlap to a lensing score

The working-tree notebook dates to 26 October. Commit `a3ba15f` from
that day added the saved comparison figures and numerical results. The
late-October Feather work (`87f0be5`, dated 28 October in UTC and
29 October in IST) added checks with posterior tables. The validation
scripts tried a joint 2D mass box calculation and a five-coordinate
two-block calculation, and checked geometry and serialization on
different input sources. Degenerate-volume tests were updated in
`3771c79`. Several of these scripts were restored or edited on
28 November, which accounts for newer file dates in the working tree.
The current reader is in `bo/priors.py`. It reads NumPy arrays, selected
Feather V2 columns or Bilby posterior results, including derived
coordinates when the required stored columns are available.
[Joint 2D Feather check](validation/test_joint_2d_feather.py) ·
[Five-coordinate Feather check](validation/test_5d_feather.py) ·
[Multi-source validation](validation/test_event_boxes_multisource.py)

With a posterior density $p_i(x)$ from parameter estimation (PE), the
intrinsic likelihood is proportional to
$Q_i(x)=p_i(x)/\pi_{{\rm PE},i}(x)$. The event-wide constant cancels in the
intrinsic overlap factor. The code evaluates the PE density at the center
of each intrinsic box. Its mass factor is the Jacobian from uniform
detector-frame component masses to
$(\log_{10}\mathcal M,\log_{10}q)$. Its spin factor is the convolution
of the two projected spins, assuming isotropic spin directions and
uniform magnitudes up to a specified limit.

Let $h_L$ and $h_U$ be the intrinsic population densities under the
lensed and unlensed hypotheses, and let $s_i$ be the sky posterior in
$(\alpha,\sin\delta)$. In the current convention,
$$
IO=\frac{\int Q_1Q_2h_L\,dx}{(\int Q_1h_U\,dx)(\int Q_2h_U\,dx)},
\qquad SO=4\pi\int s_1s_2\,d\alpha\,d(\sin\delta).
$$
**IO** is intrinsic overlap, **SO** is sky overlap, and **BO** is their
product. **RLU** is the ratio of the lensed to unlensed probability
density for the observed delay, estimated using the absolute difference
of the median PE arrival times. **BLU** is the lensed-to-unlensed Bayes
factor approximation $IO\,SO\,RLU$. Dividing by the isotropic sky prior
density $1/(4\pi)$ makes SO equal to one for uniform sky posteriors.

The November implementation (`681740e`) fitted both intrinsic priors on a
common rectangular histogram grid, smoothed the counts with a Gaussian
and added one count to each bin. It stored each prior at the center and
eight vertices of every intrinsic box. From those values it reconstructed
a local interpolant for each box. The mean of that interpolant supplied
each unlensed denominator term. For the numerator it averaged the two
box-specific lensed interpolants evaluated at the intersection midpoint.
The box format gained fields for those prior values, PE-corrected density
and arrival times. The delay model tried an empirical background, obtained
by autocorrelating the observed arrival distribution, and a homogeneous
Poisson option, for which two times uniformly distributed in a window
of duration $T$ give the triangular density $2(T-d)/T^2$.

This was also when CSV lists of named events replaced the assumption that
the input was a folder of numbered files. `b90e780` removed the old
directory-oriented CLI, and `6c26a00` merged the branch. The November
validation checks used simple known volumes and prior values, compared the
PE and delay formulas against independent calculations, and exercised
catalogue pairing modes and box round trips.
[Catalogue tests](validation/test_catalog.py) ·
[PE and delay tests](validation/test_likelihood_delay.py) ·
[Current score equations](bo/README.md)

## 10 December — What the O4 comparisons changed

The first December experiment (`box_experiments.py`, created at 13:16)
compared subdivisions on a roughly block-sized subset and tried a single
global interpolator for each population. It estimated each unlensed
event integral with 27 quadrature points per box, from three
Gauss–Legendre points per coordinate, and evaluated the lensed grid at
intersection midpoints. It compared the intrinsic scores and ranks with
the per-box prior method. Later that afternoon, `o4_box_roc.py` compared
the old and shared-grid estimates on the 984 matching lensed pairs and
all 1,103,355 unordered unlensed pairs. The two subdivision settings
returned exactly the same pair identities and scores. For that experiment
the IO, BO and BLU scores were set to zero for geometric rejections.
[Subset experiment](validation/box_experiments.py) ·
[O4 ROC calculation](validation/o4_box_roc.py) ·
[Saved figure](validation/o4_box_roc.jpg)

A **receiver operating characteristic** (ROC) curve varies the score
threshold and plots the fraction of lensed pairs accepted against the
fraction of unlensed pairs accepted. The latter is the false positive
probability (**FPP**) in these pair samples. **AUC** is the area under
the ROC curve. Both prior methods gave a BLU AUC of about 0.99972. At
FPP $10^{-4}$, the lensed acceptance was 78.3% for the per-box priors
and 78.6% for the shared-grid prototype. This tested the 27-point
unlensed quadrature prototype, which differs from the empirical counting
used in the eventual production implementation.

On the same O4 boxes, three sky subdivision levels reduced the unlensed
candidate count from 539,849 to 384,316, leaving 336,494 exact hits.
The tree query time increased from 0.303 to 0.766 s and the median
combined scoring-job time increased from 9.31 to 9.83 s. The smaller
candidate list did not pay for extra subdivision work at this job size.
This is the measured trade-off behind the choice of a single enclosing
bound as the production default. Box preparation alone took about
180 s, much longer than pair scoring.
[O4 measurements and settings](validation/o4_box_roc.json)

Commit `465264f` at 18:53 replaced per-box population interpolants with
a shared population file. The lensed grid uses trilinear interpolation
between neighboring grid centers and is evaluated once per box
intersection. The unlensed denominator is calculated once while
generating each event's boxes. A median-split tree counts the unlensed
population samples inside each intrinsic box. If $C_B$ samples are
inside $B$, the probability is
$$
P_U(B)=\frac{C_B+K\,\mathrm{Vol}(B\cap D)/\mathrm{Vol}(D)}{N_U+K}.
$$
Here $N_U$ is the total number of unlensed population samples, $D$
is the rectangle spanning both population samples, and $K$ is the
number of cells in the lensed grid. The second term adds a uniform
component with the same total weight as the old pseudocounts.
Pair jobs reuse the stored event integrals and load the lensed grid
without loading the unlensed samples. The same commit corrected the
sky factor from division by $4\pi$ to multiplication by $4\pi$,
and changed the delay ratio to use regularized lensed and unlensed
probability masses in the same delay bins. The bin width thereby
cancels. It also made the loss threshold part of trial selection.
The normal run uses $(4,4)$ centers, qualifies trials losing less
than 0.1% per block, and tries a second round if the first produces
no qualifying trial. The two blocks have independent random streams.
[Population fit](bo/priors.py) · [Delay model](bo/time_delay.py)

## Standalone O4 run and the current RA treatment

The standalone run built `bo` in `gw` and used the README commands on
the O4 event lists with the supplied `O4_MD_SDSS_SIE_lensed_pairs.feather`
and `O4_MD_SDSS_SIE_unlensed.feather` population files. They also supplied
the lensed delays and unlensed arrival times for the empirical delay
model. It used $(5,15)$ trials for each lensed list and $(5,30)$
for the unlensed list. The ROC comparison matched the full PO2.0
reference by event names. It evaluated IO, SO and RLU on the requested
pairs, including individual factors for pairs the geometry check
rejected. A pair can have a nonzero IO or SO on its own even when
their product is zero. The box BLU AUC was 0.999725 and the full
PO2.0 BLU AUC was 0.999859. At FPP $10^{-4}$, lensed acceptance
was 77.7% with box BLU and 85.2% with full PO2.0. At $10^{-3}$,
it was 95.1% and 97.3%, respectively.
[Standalone ROC metrics](comparison/o4-portability-zw7qsJ/roc_metrics.csv)

Those ROC measurements predate the periodic RA change in the current
working tree. A synthetic check showed that fitting RA on a fixed
linear $[0,2\pi)$ interval can give a compact sky posterior near
zero a box that spans almost the entire circle. The new trial
draws a uniform random phase $u$, sets the origin to
$(\alpha_{\rm first}+u)\bmod 2\pi$, and applies the usual minimum-area
selection. Referencing the first sample preserves the uniform choice
and lets a fixed seed give the same trial grids under a common
rotation. The winning boxes are rotated back, with a box crossing
zero split into two pieces of the same density. Synthetic checks
confirmed that this removes the false overlap and conserves area and
probability in the split. The current `overlap_1v1` Python function also
takes a shared population prior for weighted boxes directly. The O4
CLI completed both pair sets again after these changes. The earlier
ROC values describe the pre-RA fit.
[Current trial code](bo/event_boxes.py) · [Weighted Python API](bo/overlap.py)

The production workflow now fits the shared population file once,
generates an event catalogue of compact boxes, and reads those boxes in
bounded pair jobs. `find-pairs` writes geometric hits and `overlaps` scores
them. The row indices identify pairs even when names repeat. The CLI can
run an unordered catalogue search, a cross search or matching rows, and
`create-pair-blocks` divides a large unordered search into independent
blocks. The current run commands and file conventions are in the
[main README](README.md).
