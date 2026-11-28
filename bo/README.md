# Probability boxes and overlaps

The reusable implementation is in `bo`; demonstrations and tests are in
`validation`. See [RUNNING.md](../RUNNING.md) for complete commands and parameter
examples, and [the consolidated report](../validation/report.md) for measurements,
validation and scope. All demonstrations are in `validation/playground.ipynb`.

## Density construction

`make_event_boxes(samples, n_centers=(4,8), rng=None, sort_dimensions=(0,0),
block_dimensions=(3,2), ntrial=None)` splits consecutive sample columns into two
independent blocks. A trial picks sample rows without replacement. Each coordinate
uses sorted unique selected values and midpoint separators. Assigning samples to
cells requires only the interior separators. Bounds come from the samples in each
occupied cell, including those at the outer edges.
The Cartesian grid is represented by occupied cells only. Cells with zero or one
sample are discarded; every other cell shrinks to its contained samples' bounds.

For a box containing `n_B` of the original `N` samples and volume `V_B`,

$$p_B=\frac{n_B}{N V_B},\qquad
P_{\rm block}=\sum_B p_B V_B=\frac{N_{\rm retained}}{N}.$$

The event attribute `retained_probability` is the product of block probabilities.
Loss above 0.1% emits a warning. Mass is never renormalized. Zero-volume retained
boxes produce inf/NaN deliberately; no volume floor or singleton merger is used.
Final boxes have disjoint interiors because they remain inside separate grid cells.
Their lower-dimensional projections can overlap.

`make_box_trials(samples, n_centers, ntrial=None, rng=None, sort_dimension=0,
weight_function=None)` selects the trial minimizing the sum of shrunken box volumes.
Defaults depend on dimension: five in 3D, ten in 2D, one otherwise. Ties keep the
first trial. `BoxTrials` exposes `boxes`, selected sample `centers`, one scalar
`hypervolumes` value per trial and zero-based `selected_trial`.

`make_boxes(samples, centers, weight_function=None, sort_dimension=0)` constructs
one grid from explicit centers. Optional weights accept an `(n_boxes,d)` array of
final geometric centers and return one value per box. Trials evaluate weights only
on the winner. Box generation uses weights of one in the legacy weight column.

## Stored objects

| Object or parameter | Meaning |
| --- | --- |
| `BoxSet.lower`, `.upper` | Float64 arrays `(n_boxes,d)`; bounds of one block. |
| `.density`, `.weight` | Float64 arrays `(n_boxes,)`; constant density and center weight. |
| `.sort_dimension` | Local zero-based coordinate for lower-bound sorting; default 0. |
| `.dimension`, `.n_boxes` | Coordinate count and retained box count. |
| `.retained_probability` | Sum of density times volume for this block. |
| `.rows()` | New packed array `[lower[d], upper[d], density, weight]`. |
| `EventBoxes.blocks` | Two BoxSets, in the same order as consecutive sample blocks. |
| `EventBoxes.retained_probability` | Saved joint retained probability; does not include weights. |

`BoxSet` orders bounds, densities and weights together. All events in a calculation
must have the same dimensions and sorting coordinates. `prepare_event(event)` owns
a C++ snapshot, inverse volumes and global bounds. `prepare_events(events)` makes
a reusable collection. Already prepared inputs pass through. Reprepare after editing
Python arrays; snapshots do not track those edits.

## Exact integral over the box model

For boxes A and B, let

$$v=\prod_k\max(0,\min(u_{Ak},u_{Bk})-\max(l_{Ak},l_{Bk})).$$

For positive v, the effective weight prescribed by volume fractions is

$$w_{AB}=\frac{(v/V_A)w_A+(v/V_B)w_B}{v/V_A+v/V_B}
=\frac{w_A/V_A+w_B/V_B}{1/V_A+1/V_B}.$$

Sum `v*p_A*p_B*w_AB` over intersecting boxes to get a block integral. The full
event integral is the product of its two block integrals. This implements unit or
separable block weights; a general weight coupling both blocks is not represented.
Touching boundaries contribute zero. No normalization by retained probability occurs.

The C++ loops sweep boxes sorted by one lower-bound coordinate, reject disjoint
overall bounds, skip a rejected prefix and stop at a sorted lower bound beyond the
current upper bound. Other coordinates reject immediately on nonpositive width.
Upper bounds need not be sorted; the loop does not skip arbitrary boxes permanently.
No individual-box BVH is used. Worst-case box work remains quadratic in box counts.
The usual 2D and 3D blocks sorted on their first axis use the same sweep with the
dimension and axis fixed at compile time. Other layouts use the general sweep.

| Function | Inputs and result |
| --- | --- |
| `overlap_1v1(a,b)` | Events or prepared events; one float. |
| `overlap_1vN(event,others)` | Caller-filtered events; vector in `others` order. |
| `overlap_NvN_pairs(events,pairs)` | Integer `(K,2)` zero-based indices; K integrals, preserves order/duplicates. |
| `overlap_NvN(events)` | Dense symmetric `(N,N)` matrix including self integrals; use only small sets. |

Integration always checks block 0 first and skips block 1 when its integral is zero.

## Geometry selection and enclosing partitions

`build_index(events, subdivisions=(0,3), block_order=(0,1))` builds a balanced
bounding-volume tree over enclosing partitions. Each subdivision level bisects every
splittable group of **whole boxes**. For each coordinate, sort box centers and examine
all cuts, minimizing the sum of the two children's enclosing hypervolumes. This is
a local greedy criterion. The final groups shrink to tight bounds of their complete
member boxes. Enclosing bounds may overlap, while original density boxes stay intact.

Zero levels uses one global block bound; L levels gives at most `2**L` groups.
When both blocks are split, their group combinations multiply tree entries.
Duplicate event hits are sorted and consolidated before exact geometry checks.
The default checks the first (normally 3D) block first in tree coordinates and exact
checks. `block_order=(1,0)` reverses detection order, preserving exact results.

| Function or setting | Meaning |
| --- | --- |
| `find_1vN(event,index)` | Sorted event positions intersecting in both blocks; can include the indexed query itself. |
| `find_NvN(index)` | Unique `(i,j)` pairs, `i<j`, sorted; excludes self pairs. |
| `find_NvN_batches(index,batch_events=64)` | Successive first-index ranges; consume before the next batch. |
| `find_candidate_1vN(event,index)` | Unique coarse candidates before exact box tests. |
| `partition_bounds(event,block=1,subdivisions=3)` | Inspection rows `[lower,upper]`; original density boxes are unchanged. |
| `index.entry_count` | Number of enclosing combinations stored in the tree. |
| `index.last_candidate_count` | Unique candidate count in the latest within-set call/batch. |

Finders can also take event collections and build the default index. Supply an explicit
index to reuse it or control parameters. Passing an existing index to `build_index`
returns it with its original settings; rebuild from events to change settings.
Pair finding uses geometry, not weights/density: zero/signed weights can make a
selected pair's integral zero. Use separate detection and full collections in identical
order to select high-density subsets, then integrate all full boxes of selected events.
Cached within-list CSV jobs reuse the enclosing partitions already stored in the
index. Each row sends the selected pairs to the C++ calculator in one call.

The C++ code is serial and releases Python's interpreter lock. Reuse an index
sequentially: its latest-call counter is mutable and shared concurrent calls are not
supported. Empty results have shapes `(0,)` or `(0,2)` as appropriate.

## Binary format

`save_event_boxes(path,event)` writes BXOV2, without Python serialization.
`load_event_boxes(path,sort_dimensions=(0,0))` restores and sorts it. Sorting coordinates
are **not** saved in the binary format; preserve them in job settings.

The 32-byte little-endian header is `struct <8sIIIId`:

| Field | Type |
| --- | --- |
| `BXOV2` followed by three zero bytes | `char[8]` |
| `d0,n0,d1,n1` | four `uint32_t` |
| event retained probability | `float64` |

It is followed by `n0` rows of `2*d0+2` float64 values and `n1` rows of `2*d1+2`
values. Rows contain lower coordinates, upper coordinates, density, weight, in that
order. Total size is `32 + 8*(n0*(2*d0+2)+n1*(2*d1+2))` bytes. C++ readers must
interpret the byte layout rather than assuming a native padded struct.

## Prior-weighted integrals

The intrinsic coordinates are `log10_chirp_mass`, `log10_mass_ratio` and `chi_eff`.
The sky coordinates are `ra` and `sin_dec`. For intrinsic density $p_i$, sky
density $s_i$, and prior densities $h_L$ and $h_U$, the scores are

$$
IO = \frac{\int p_1 p_2 h_L\,d^3x}
          {(\int p_1 h_U\,d^3x)(\int p_2 h_U\,d^3x)},\qquad
SO = \frac{\int s_1 s_2\,d^2r}{4\pi},\qquad BO=IO\,SO.
$$

Both prior histograms use a common rectangular grid spanning their sample extrema.
Convolve the counts with a Gaussian of width one bin, add one count per bin, then
divide by the total count times the bin volume. Interpolate linearly between bin
centers along each coordinate and extend the terminal bins to the grid edges. Prior
lookups outside the grid use its floor as a numerical approximation in that region.

For each box, let $t$ be the normalized coordinate of a point relative to the
center, with the box corners at $t_k=\pm1$. Let `r = max(abs(t))`. Interpolate the
four face values bilinearly at `t/r`, then take a linear blend of that value and the
center value with weights `r` and `1-r`. The mean of this interpolant across the
whole box is one quarter of the center value plus three quarters of the mean of the
eight vertex values. Multiply this mean for $h_U$ by the posterior probability in
each box to obtain each denominator.

For intersecting boxes, evaluate both $h_L$ interpolants at the center of their
intersection. Average these two values with the same inverse-volume weights as
in the original integral. Multiply by the intersection volume and both posterior
densities and sum over intersections for the numerator.

`overlap_scores(a, b)` returns `(IO, SO, BO)`. With the unit-prior setting, or
explicit prior arrays of ones, the two block integrals use the original convention
without denominator or sky normalization, reproducing the original overlap as their
product. The CSV pair jobs run the geometry check first and calculate these integrals
only when both blocks intersect.

For a comparison on the same boxes, `overlap_scores(a, b, unit_intrinsic=True)`
sets the intrinsic intersection weight to one and omits the two HU integrals.
It still divides the sky overlap by $4\pi$. The CLI option is
`--unit-intrinsic-priors`.

Files with bundled priors have magic `BXOV3` followed by three zero bytes. Their
header and ordinary rows match BXOV2. After both blocks, each intrinsic box stores
18 little-endian float64 values, first for $h_L$, then $h_U$. For each prior, the
first entry is the box center and the next eight are vertices in the order defined
by the bit mask for upper coordinates, with coordinate zero in the least significant
bit. An intrinsic row and its prior values are reordered together if loaded with a
different sort coordinate.

### PE prior correction

Write $q=m_2/m_1$ and $\mathcal M=m_1q^{3/5}(1+q)^{-1/5}$. At fixed $q$,
$\partial m_1/\partial\mathcal M=m_1/\mathcal M$. The determinant for
$(\mathcal M,q)\mapsto(m_1,m_2)$ is therefore $m_1^2/\mathcal M$.
For $x=\log_{10}\mathcal M$ and $y=\log_{10}q$, the uniform component-mass
prior gives a density proportional to $(\ln 10)^2 q m_1^2$ in $(x,y)$.
This holds inside the PE mass bounds. The overall normalization cancels
from IO.

For a spin magnitude uniform on $[0,A]$, with an isotropic direction, the
aligned projection $z$ has conditional density $1/(2a)$ on $[-a,a]$ at
fixed magnitude $a$. Averaging over $a$ gives
$f_A(z)=\ln(A/|z|)/(2A)$ for $|z|<A$. Let $a_q=1/(1+q)$ and $b_q=q/(1+q)$.
The conditional effective spin density is

$$
f(\chi_{\rm eff}\mid q)=\frac{1}{a_q}
\int_{-A}^{A} f_A(z_2) f_A\left(\frac{\chi_{\rm eff}-b_qz_2}{a_q}\right)\,dz_2 .
$$

The quadrature splits at the projected-spin singularities and clips to
the common support of the two factors. Multiplying this density by the
mass Jacobian gives the intrinsic PE density up to a constant. The spin
bound affects this marginal throughout its support and defaults to $A=1$.

The likelihood value for an intrinsic box is its posterior density divided
by the PE density at its center. The event evidence and the mass-prior
normalization cancel between the numerator and the two denominators. To
calculate likelihood IO, use these preweighted values in the density slots
of the existing overlap calculator. The geometry, sky block and population
prior interpolation use their original box data.

`BXOV4` keeps the BXOV2 header and ordinary rows, followed by any BXOV3
population prior values and the optional likelihood values (one float64
per intrinsic box). Its final three float64 values mark whether population
priors and likelihood values are present and give the median arrival time in
GPS seconds. A NaN arrival time represents a box file with no saved time.

### Time-delay ratio

For two median PE arrival times, let $d=|t_2-t_1|$. Smooth the histogram of
lensed $\log_{10}d$ with a one-bin Gaussian, add one count per bin and normalize.
The grid extends through the observing window if it exceeds the largest sampled
lensed delay, so long delays use the smoothed tail or the count floor.
Convert the interpolated histogram density to a density in seconds by
dividing by $d\ln 10$. The lensed density is zero outside its histogram edges.

For the empirical unlensed model, smooth and normalize the arrival-time
histogram and take its autocorrelation. The absolute delay density is
$2\int p(t)p(t+d)\,dt$ for $d\ge0$. For a piecewise constant arrival density
with bin spacing $h$ and bin probabilities $p_i$, this is
$2\sum_i p_i p_{i+k}/h$ at $d=kh$, with linear interpolation between grid lags.
The homogeneous Poisson option conditions on two events in a window of duration
$T$ and gives the triangle $2(T-d)/T^2$ for $0\le d\le T$.
RLU divides the lensed density by the unlensed density in the same units.
A positive lensed density at an impossible background delay gives an infinite ratio.

## Connected or otherwise known matching pairs

`find_paired(events1, events2)` returns a Boolean array: element i checks only
`events1[i]` against `events2[i]`. `overlap_paired(events1, events2)` returns the
corresponding weighted integral array, including zero values. Both sets must
have equal lengths. Lists of `EventBoxes` or reusable `PreparedEvents` work.
These methods perform N comparisons for N pairs; they do not generate a cross
product and do not build a BVH or partition index.

The final geometry rule is identical to indexed finding: at least one
positive-volume box intersection in **each** block. Wall contact is excluded.
The first block is checked first. Densities and weights do not affect detection;
a pair with zero weights can pass detection but have a zero integral. Integral
calculation reuses the existing effective-weight equation and sorted box sweep.
Detection and integration stay separate so that selected detection boxes can be
used for finding, with full density boxes used for integrals.

```python
from bo import find_paired, overlap_paired, prepare_events
left = prepare_events(events1)
right = prepare_events(events2)
mask = find_paired(left, right)
values = overlap_paired(left, right)
```

For very large collections, call these functions on successive equal-length
batches. Neither function loads raw sample files.
