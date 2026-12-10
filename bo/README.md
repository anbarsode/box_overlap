# From posterior samples to pair scores

## File guide

| File | What it does |
| --- | --- |
| `run.py` | Reads the job settings for prior fitting, box generation, geometry checks, scoring and planning pair blocks. |
| `catalog.py` | Reads named catalogue rows, counts unlensed population samples in event boxes, converts posteriors into boxes one event at a time, and publishes the catalogue and box directory. |
| `event_boxes.py` | Draws candidate grids, selects a trial for each block, and reads and writes packed box rows. |
| `priors.py` | Reads NumPy, Feather and Bilby inputs. Derives coordinates from stored samples and fits the lensed grid and saves the unlensed population samples. |
| `pe_prior.py` | Evaluates the intrinsic PE prior and divides the posterior density by it at each box center. |
| `pair_jobs.py` | Resolves the requested row pairs and processes them in bounded blocks. Writes the pair list, scores when requested, and timing and count summaries. |
| `overlap.py` | Prepares boxes for C++ and exposes the Python geometry and scoring operations. |
| `overlap_core.cpp` | Validates and copies packed rows, counts samples in boxes, builds the pair index, and integrates exact intersections. |
| `time_delay.py` | Builds the lensed and unlensed delay distributions on a shared grid and evaluates their ratio. |
| `build_overlap.py` | Builds the Python extension with the active interpreter's headers. |
| `__init__.py` | Sets numerical-library thread defaults and exposes the Python API. |

## Boxes and pair geometry

Split each posterior sample into the intrinsic and sky blocks. For each block
and trial, draw rows without replacement. Midpoints between consecutive distinct
selected coordinates define the grid separators. Assign all samples to cells,
then shrink each occupied cell to the minimum and maximum of the samples
assigned to it. This preserves disjoint interiors. Discard cells containing
one sample or having zero volume. A retained box with volume \(V_B\) and
\(n_B\) of the \(N\) input samples has density \(p_B=n_B/(NV_B)\).

Choose the trial with the smallest sum of retained box volumes among those
discarding less than 0.1% of the block's samples. If no trial qualifies,
draw a second set of trials with the same settings. If that also fails, stop
with an error. This cutoff is applied to each
block separately. The joint retained probability is the product of the two
retained fractions, and the remaining densities keep their original
normalization. Independent random streams keep the trial settings for one
block from changing the grid draws for the other.

For a block containing right ascension, draw an origin from a uniform phase
relative to the first posterior sample in each trial. Fit the boxes in
$\alpha'=(\alpha-\phi)\bmod 2\pi$ and use the same minimum-volume criterion
(minimum area for the sky block). After choosing the winning trial, rotate its
boxes back to the common RA frame. Split a box that crosses zero at the boundary
between $0$ and $2\pi$ and keep the original density in both pieces. Their
volumes sum to the original volume, so the split preserves the retained
probability. The CLI applies this to the coordinate named `ra`. In Python, pass
`ra_index` to `make_event_boxes` or `ra_axis` to `make_box_trials`.

Only the winning boxes are packed and sorted. In the binary file, the header
stores coordinate names, block sizes, order, retained probability, the scoring
model identity, the unlensed intrinsic integral, and the median arrival time when supplied. The header is an
eight-byte magic value, a little-endian 32-bit JSON byte count, and the JSON
bytes. Two blocks of little-endian float64 rows follow. A row contains lower
coordinates, upper coordinates, density, and weight. The separate population file is loaded
once per weighted scoring job. Its identity is checked against the boxes, and
scoring loads the lensed grid without loading the unlensed sample array.

Cross and within-list jobs build a bounding-volume hierarchy over the right
block of events. By default, the index uses one enclosing bound per block.
With subdivisions, each event block is split into groups of
whole boxes. Each split tries center-ordered cuts and chooses the one that
minimizes the sum of the two enclosing volumes. The index stores enclosing
bounds for the combinations of groups from both blocks. After an index
query, C++ checks each unique candidate for a positive-width intersection in
every coordinate of each block. Contact at a boundary is insufficient. Dot
pairing directly checks each corresponding pair. Candidate counts are returned
with the hits from the same call.

## Intrinsic and sky factors

For raw posterior overlaps, integrate the two piecewise-constant densities in
each block and multiply the results. A box intersection contributes its
volume times the product of its densities. The Python functions
`find_1vN`, `find_NvN_batches`, and `find_paired` expose the geometry check.
`overlap_scores(a, b)` returns both component values and their product even
when one component is zero. The production pair table lists the geometry hits, so
every row with a component score contains a calculated value.

For Bayes-factor boxes define \(q_i(x)=p_i(x)/\pi_{\rm PE,i}(x)\) for the
intrinsic coordinates \(x\). The mass prior is uniform in detector-frame
component masses inside their bounds. If \(q=m_2/m_1\) and \(\mathcal M\)
is chirp mass, the Jacobian in \((\log_{10}\mathcal M,\log_{10}q)\) is
\((\ln 10)^2 q m_1^2\). The spin prior is the convolution of the two
isotropic spin projections. For a magnitude uniform on \([0,A]\), the
projection has density \(\ln(A/|z|)/(2A)\) for \(|z|<A\). Use the PE
density at the box center. The event-wide normalization cancels in the
intrinsic factor.

With intrinsic population densities \(h_L,h_U\) and sky posterior densities
\(s_i\) in \(r=(\alpha,\sin\delta)\), the factors are

\[
IO=\frac{\int q_1q_2h_L\,d^3x}
          {(\int q_1h_U\,d^3x)(\int q_2h_U\,d^3x)},\qquad
SO=4\pi\int s_1s_2\,d^2r,\qquad BO=IO\,SO .
\]

The sky factor divides by the isotropic density \(1/(4\pi)\). For two
uniform sky posteriors it is one. See
[Haris et al. (2018), posterior overlap](https://arxiv.org/abs/1807.07062) and
[Barsode et al., PO2.0](https://arxiv.org/abs/2412.01278).

The lensed fit smooths counts on a rectangular grid with a Gaussian, adds one
count to each bin, and normalizes the density on the grid. Between bin centers,
the scorer uses trilinear interpolation. The terminal values extend to the grid
edges, and the scorer uses the count floor beyond the grid. For each pair,
evaluate the lensed density at the midpoint of each box intersection.

The unlensed calculation counts population samples inside each event's
intrinsic boxes. Let \(C_B\) be the number inside box \(B\), \(N_U\) the total
number of unlensed samples, and \(D\) the rectangle spanning both population
samples. A uniform component over \(D\) keeps the previous pseudocount weight
\(K\), equal to the number of bins in the lensed grid. The unlensed probability
of the box is

\[
P_U(B)=\frac{C_B+K\,\operatorname{Vol}(B\cap D)/\operatorname{Vol}(D)}
             {N_U+K}.
\]

The denominator includes every unlensed sample, even those outside all the
event's boxes. Those samples have zero event likelihood in the approximation.
The event stores \(\sum_B q_B P_U(B)\), where \(q_B\) is the likelihood density in
the box. A median-split tree over the unlensed samples counts points in each
box. It skips disjoint nodes and counts all the points in an enclosed node
without checking them individually. A box catalogue with no positive unlensed
integral for an event cannot yield a finite Bayes factor and exits with an error.

To score weighted boxes through Python, load one population file with
`PopulationPrior` from `bo.priors`. Pass it as `population_prior` to
`overlap_scores` for the individual factors or `overlap_1v1` for their
product. For repeated calculations, prepare the boxes once with the shared
prior using `prepare_event` or `prepare_events`.

## Delay factor

Use the absolute difference of the two median PE arrival times. The lensed
histogram uses log-spaced bins over the sampled lensed range and is smoothed
there. The two models share a grid extending from zero to the longer of the
lensed and unlensed ranges. The code adds bins outside the fitted lensed range
as needed. If the extra range is much wider than the lensed range, the extra
bins can be coarser.

The empirical background autocorrelates the smoothed arrival-time histogram.
For a uniform observing window of duration \(T\), the Poisson background
conditional on two draws is \(2(T-d)/T^2\) for \(0\le d\le T\). Integrate either
background model over each shared bin. Scale the resulting masses to the number
of empirical arrival samples, or to the number of lensed delay samples for the
analytic Poisson model. Add one count per bin to both models and normalize.
Within a bin the common bin width cancels in the ratio \(RLU\). Delays beyond
the shared grid use the last bin's ratio. The resulting `BLU = BO * RLU` uses
the intrinsic, sky, and delay factors modeled by the box calculation.
