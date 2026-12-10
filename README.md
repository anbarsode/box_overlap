# Box overlap for pairs of GW events

A posterior is represented by two independent blocks of disjoint boxes. The pair
search returns rows whose boxes have a positive-volume intersection in both
blocks. A scoring job also calculates the intrinsic and sky overlap factors on
those rows. With population priors and a delay model, their product gives the
box approximation to the lensing Bayes factor. See the
[algorithm and file guide](bo/README.md) for the equations and code layout.

## Build

Run these commands from the repository root. The build uses a C++17 compiler
and pybind11 from the active Python environment. The run commands use NumPy,
SciPy and tqdm. Feather inputs also use PyArrow, and Bilby inputs use Bilby.

~~~bash
micromamba run -n gw python -m bo.build_overlap
micromamba run -n gw python -m bo.run --help
~~~

The C++ code is serial. The package defaults numerical-library thread counts
to one and respects environment settings supplied before launch. No CPU
affinity or memory limit is needed. Run the build command again after changing
the C++ source or Python environment.

## Generate boxes from raw posteriors

Make a CSV with columns `event_name,posterior_path`. A relative posterior path
is relative to that CSV. CSV row numbers distinguish events with the same name.
For Feather or Bilby, supply the named coordinates or the columns from which
they are derived. A NumPy `.npy` file must already contain the listed coordinates
in order, with `geocent_time` in the final column if `--arrival-time` is supplied.

~~~csv
event_name,posterior_path
event_a,posteriors/event_a.feather
event_b,posteriors/event_b.feather
~~~

For Bayes-factor boxes, prepare the population file once from the two
population-sample files. It holds the lensed interpolation grid and all the
unlensed samples. Each population needs the three intrinsic coordinates
in their standard order if supplied as a NumPy array. The lensed delay samples
and unlensed arrival samples can be columns of these same files or in separate
files.

~~~bash
micromamba run -n gw python -m bo.run fit-priors \
    --prior-lensed /path/to/lensed_population.feather \
    --prior-unlensed /path/to/unlensed_population.feather \
    --output results/population_prior.npz

micromamba run -n gw python -m bo.run boxes \
    --input /path/to/posterior/list.csv \
    --output results/events_boxes.csv \
    --outdir results/events \
    --population-prior results/population_prior.npz \
    --arrival-time
~~~

The intrinsic coordinates are log-base-10 chirp mass, log-base-10 mass ratio,
and effective spin. The sky coordinates are right ascension in radians and
the sine of declination. Each trial for a block containing RA draws a random
phase. The winning boxes are stored in the common RA frame, splitting any box
that crosses zero. Regenerate any existing box catalogue to use the periodic
fit. Use the same population grid for each catalogue and weighted pair job.

The PE correction assumes uniform detector-frame component masses within
their PE bounds, isotropic spin directions, and a uniform spin magnitude up to
`--pe-spin-max` (default 1). Use `--no-pe-prior` to assume the intrinsic PE prior
is constant within each posterior. Omit `--population-prior` to calculate raw
posterior overlaps. A job that compares catalogues must use identical coordinate
and population settings on both sides.

`--n-centers 4 4` is the default. Each posterior needs at least four rows to draw
these centers and a nonzero range in every fitted coordinate. The default
numbers of trials are five for a 3D block and ten for a 2D block. If none of
those trials discards less than 0.1% of the block’s samples, the code draws one
fresh set of trials and stops with an error if they also fail. Use
`--params` with `--block-dimensions` for a different raw-overlap layout. A box
catalogue needs new output paths. If generation encounters an invalid posterior
after writing earlier boxes, it discards the staged files so the same command
can be retried after correcting the input. For the O4 catalogues in `test_data`,
use `--ntrial 5 15` for the two lensed lists and `--ntrial 5 30` for the unlensed list.
These settings passed the 0.1% box-selection check with four centers per block.

## Find or score pairs

Use `find-pairs` for the geometric check or `overlaps` for the same pairs with
scores. Both jobs read the generated catalogue and boxes. Weighted scoring also
reads the population grid used during box generation.

~~~bash
micromamba run -n gw python -m bo.run find-pairs \
    --event-list results/events_boxes.csv \
    --output-file results/intersecting_pairs.csv

micromamba run -n gw python -m bo.run overlaps \
    --event-list results/events_boxes.csv \
    --output-file results/overlaps.csv \
    --population-prior results/population_prior.npz \
    --lensed-delay-prior /path/to/lensed_delays.feather \
    --unlensed-arrival-prior /path/to/unlensed_arrivals.feather
~~~

The inputs select the pair set as follows.

| Input | Pairs |
| --- | --- |
| `--event-list LIST` | Each unordered pair of distinct rows once, \(i<j\) |
| `--event-list LIST --pairing-mode cross` | Every ordered row pair, including the diagonal |
| `--event-list-1 A --event-list-2 B` | Every row of A against every row of B |
| `--event-list-1 A --event-list-2 B --pairing-mode dot` | Corresponding rows of equally long lists |
| `--event BOX --event-list LIST` | The event against every row of the list |
| `--event BOX --event-2 BOX` | One pair of box files |

Use `--index I` to score or find pairs for one zero-based first row in a cross
or within-list job. A pair table contains `event1,event2,row1,row2` with row
numbers relative to the input lists. Scored rows add `IO,SO,BO`, where
`BO = IO * SO`. Supplying a delay model adds `delay_s,RLU,BLU`, where
`BLU = BO * RLU`. Select CSV or Feather with the output filename suffix. Both formats have one
row per geometric hit and keep the column names when there are no hits. Use the requested pair set and the row numbers to
identify geometric rejections. Output order follows the processing blocks.

For the empirical delay model, use the `geocent_time` column of the unlensed
arrival sample file. For a homogeneous Poisson model, replace
`--unlensed-arrival-prior` with `--poisson-unlensed TOBS_YEARS`. The two options
are exclusive. The lensed delay file contains `log10_deltaT`, where the delay
is in seconds. A NumPy file for either delay input has one column. Both models
require boxes generated with `--arrival-time` and population priors.

## Split larger jobs

Pair jobs use blocks of 100 rows per side by default. Set `--block-size` to
change the number of loaded rows. The default index uses one enclosing bound
per event. The experimental `--subdivisions` setting changes the candidate
counts and timing. The exact geometric check defines the output pairs. The settings
JSON beside each pair table records the requested pairs, index candidates, and hits.

To run one upper-triangle block at a time, use the same block size for planning
and scoring.

~~~bash
micromamba run -n gw python -m bo.run create-pair-blocks \
    --event-list results/events_boxes.csv --block-size 100 \
    --output-file results/pair_blocks.csv

micromamba run -n gw python -m bo.run overlaps \
    --event-list results/events_boxes.csv --block-size 100 --block-index 0 \
    --output-file results/overlaps_block_0.csv \
    --population-prior results/population_prior.npz
~~~

The planner writes `pair_blocks.inputs`, with one comma-separated transfer
list per block, and `pair_blocks.files`, with the unique input paths. For a
worker that receives files by basename, pass the staged CSV as the event list
and use `--box-root /path/to/staged/boxes`. Unique box basenames are required
when different source files are staged together. Without flattened transfers,
each box path is resolved relative to its catalogue. For weighted scoring, also
stage the shared population grid and pass its staged path with `--population-prior`.
