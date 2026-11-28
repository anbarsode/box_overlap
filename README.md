# Probability overlap calculator

Approximate two independent blocks of a GW posterior with disjoint boxes,
find intersecting event pairs, and integrate their box densities in C++.

Run commands from the project root. For sampled PE results, prepare a CSV with
`event_name,posterior_path`. Relative input paths are resolved from the CSV directory.
The default split treats the first three and final two parameters as independent densities.

## Environment and build

```bash
micromamba activate gw
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
python -m bo.build_overlap
```

If activation is unavailable, replace `python` with
`/home/ankur/micromamba/envs/gw/bin/python`. The build uses installed pybind11 and
an installed C++17 compiler. Rebuild after changing C++ source or the Python environment.
The implementation defaults to one thread; these exports also cover programs importing
NumPy before `bo`. The `gw` environment supplies NumPy and tqdm for the CLI,
PyArrow for Feather, Bilby for Bilby results and SciPy for prior estimation.

## Generate boxes from a CSV

```bash
python -m bo.run boxes \
    --input test_data/O4_unlensed.csv \
    --output unlensed_boxes.csv \
    --outdir event_boxes \
    --params log10_chirp_mass,log10_mass_ratio,chi_eff,ra,sin_dec \
    --prior-lensed test_data/O4_MD_SDSS_SIE_lensed_pairs.feather \
    --prior-unlensed test_data/O4_MD_SDSS_SIE_unlensed.feather
```

The ordered `--params` list defines the consecutive coordinates in the two blocks.
Use the same coordinate order when preparing lists to compare. Two generated
catalogues are checked for compatible layouts when both settings files are present.
Feather and Bilby result files can contain stored transforms or their untransformed columns. Use
`.npy` for arrays already in the requested column order. The job reads one posterior
at a time and writes a CSV with `event_name,posterior_path,box_path` plus a settings
JSON with the generation time. Use a fresh box directory and output CSV.

With both prior files, the intrinsic prior fields are stored inside each box file.
The defaults are `--prior-bins 32` per coordinate and `--prior-sigma 1` bin. Omit
both prior paths to reproduce the original unit-weight overlap. See the
[equations and binary layout](bo/README.md#prior-weighted-integrals).

## Calculate overlaps

```bash
# Two box files
python -m bo.run overlaps --event a.boxes --event-2 b.boxes --output-file pair.csv

# One box file against a list
python -m bo.run overlaps --event a.boxes --event-list other_boxes.csv --output-file pairs.csv

# Corresponding rows of two disjoint lists (use cross for the full product)
python -m bo.run overlaps --event-list-1 first_boxes.csv --event-list-2 second_boxes.csv \
    --pairing-mode dot --output-file pairs.csv

# First-list row 0 against every event in the second list
python -m bo.run overlaps --event-list-1 first_boxes.csv --event-list-2 second_boxes.csv \
    --index 0 --output-file row_0.csv

# Each unordered pair in a list
python -m bo.run overlaps --event-list unlensed_boxes.csv --output-file pairs.csv

# Pairs (0, j) with j > 0 in a list
python -m bo.run overlaps --event-list unlensed_boxes.csv --index 0 \
    --pairing-mode cross --output-file row_0.csv
```

Use zero-based indices. One-list cross mode requires an index or a block selection.
By default, pair jobs release each second event after its pair and the first event
after its row. Add `--cache-events` if the boxes fit in memory. With caching, cross
and within-list jobs build a geometry index for the second list. The CSV records
`event1,event2,intersects,IO,SO,BO`. Pairs rejected by the geometry check have zero
scores. Add `--hits-only` to omit these rows. The settings JSON gives wall time and
separate box loading, index construction, geometry and integration times.
For a box file passed directly, the output uses the filename stem as its event name.
An output CSV is published after the job completes. If a calculation fails,
any previous CSV at that destination is kept.
Add `--unit-intrinsic-priors` to use the original unit-weight intrinsic integral
for IO while keeping the sky normalization used by the prior-weighted calculation.
This works with the same saved boxes.

To save likelihood values, add `--pe-prior` when generating boxes. The PE
model assumes uniform component masses and independent isotropic spins
whose magnitudes are uniform from zero to `--pe-spin-max` (default 1).
Pass `--likelihood-io` to the overlap command to use the saved likelihood values.
The same files also give the posterior-based IO with the default overlap command.

To include RLU, generate boxes with `--arrival-time` to store the median
`geocent_time` from each posterior. Add these options to any CSV pair job
or direct two-box pair job:

```bash
--lensed-delay-prior test_data/O4_MD_SDSS_SIE_lensed_pairs.feather \
--unlensed-arrival-prior test_data/O4_MD_SDSS_SIE_unlensed.feather
```

With the lensed prior supplied, replace the unlensed arrival file with
`--poisson_unlensed TOBS_YEARS` to select the triangular delay density.
In either mode the pair CSV adds `delay_s,RLU,BOxRLU`. Omit `--hits-only`
when RLU is needed for pairs that fail the geometry check.

For a large list, plan the upper triangle in blocks and run one job per `block_index`.
Diagonal blocks use the unique pairs within their row range.

```bash
python -m bo.run create-pair-blocks --event-list unlensed_boxes.csv \
    --block-size 60 --output-file pair_blocks.csv
python -m bo.run overlaps --event-list unlensed_boxes.csv --block-size 60 \
    --block-index 0 --pairing-mode cross --cache-events --output-file block_0.csv
```

`pair_blocks.inputs` contains one comma-separated HTCondor transfer list per job,
in block order. Each includes the catalogue and up to twice the block size in box files.
`pair_blocks.files` lists the distinct local files. With HTCondor's default flattened
transfer layout, pass the transferred catalogue basename as `--event-list` and
`--box-root .` to resolve box paths by basename. The planner checks that names are
unique before writing the lists.

## Algorithms and validation

- [Overlap equations, Python API and binary formats](bo/README.md)
- [O4 ROC curves, timings and reproduction commands](comparison/O4.md)
- [Independent validation and synthetic experiments](validation/report.md)
- [Validation notebook](validation/playground.ipynb)

Run the CSV workflow checks in the `gw` environment after building the extension.

```bash
python validation/test_run.py
python -m validation.test_catalog
python -m validation.test_likelihood_delay
```
