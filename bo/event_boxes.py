r"""Approximate a sampled probability density with disjoint constant-density boxes.

For each coordinate, selected sample values are sorted and separators are put
at adjacent midpoints. The minimum and maximum of all samples provide the two
outer separators. Their Cartesian product defines a regular grid in index
space. The implementation creates only occupied cells, which is equivalent to
creating the full grid and immediately deleting empty cells.

Cells containing one sample or having zero volume are discarded. Every remaining cell is
shrunk to the bounding box of its assigned samples. If box :math:`B` contains
``n_B`` of the original ``N`` samples and has hypervolume ``V_B``, its density
is

.. math::

    p_B = \frac{n_B}{N V_B}.

Therefore the integral of all retained boxes is

.. math::

    \sum_B p_B V_B = \frac{N_\mathrm{retained}}{N}.

Discarded probability is recorded and is neither moved nor renormalized.
Shrinking cannot make boxes overlap because every final box is contained in
one preliminary grid cell. Two-dimensional projections of different 3D boxes
can overlap even though their 3D interiors are disjoint.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from math import prod
import struct
from typing import Callable

import numpy as np
import numpy.typing as npt


_HEADER = struct.Struct('<8sI')
_MAGIC = b'BOXES02\0'
WeightFunction = Callable[[np.ndarray], npt.ArrayLike]
DEFAULT_N_CENTERS = (4, 4)
_RA_PERIOD = 2 * np.pi


class BoxSet:
    """Contiguous rows of lower bounds, upper bounds, density and weight."""

    __slots__ = ('_rows', 'dimension', 'sort_dimension')

    def __init__(self, lower, upper=None, density=None, weight=None, sort_dimension=0):
        self._rows = np.ascontiguousarray(
            lower if upper is None else np.column_stack((lower, upper, density, weight)),
            dtype=np.float64,
        )
        if self._rows.ndim != 2 or self._rows.shape[1] < 4 or self._rows.shape[1] % 2:
            raise ValueError('Box rows need paired coordinates, density and weight')
        self.dimension = (self._rows.shape[1] - 2)//2
        self.sort_dimension = sort_dimension
        if not 0 <= sort_dimension < self.dimension:
            raise ValueError('Sort axis is outside the box coordinates')
        if upper is not None:
            order = np.argsort(self._rows[:, sort_dimension], kind='stable')
            self._rows = self._rows[order]

    @property
    def lower(self):
        return self._rows[:, :self.dimension]

    @property
    def upper(self):
        return self._rows[:, self.dimension:2*self.dimension]

    @property
    def density(self):
        return self._rows[:, -2]

    @property
    def weight(self):
        return self._rows[:, -1]

    @property
    def n_boxes(self):
        return len(self._rows)

    @property
    def retained_probability(self):
        """Integrate the density before any PE prior correction."""
        return float(np.sum(self.density * np.prod(self.upper - self.lower, axis=1)))

    def rows(self):
        """Return contiguous box rows in sweep order."""
        return self._rows


@dataclass(slots=True)
class EventBoxes:
    """The two block densities and their total retained probability mass.

    Since the block densities are independent, the integrated joint
    density is the product of their two integrals.
    The optional unlensed integral uses the shared population prior.
    """

    blocks: tuple[BoxSet, BoxSet]
    retained_probability: float
    unlensed_mass: float | None = None
    arrival_time: float | None = None
    params: tuple[str, ...] | None = None
    model: str | None = None

    def __iter__(self):
        """Allow ``first, second = event`` when working with the blocks."""
        return iter(self.blocks)


def pick_centers(
    samples: npt.ArrayLike,
    n_centers: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Choose ``n_centers`` rows without replacement from ``samples``.

    ``samples`` has shape (N,d); 1 <= n_centers <= N. ``rng`` controls reproducibility.
    Selected coordinates set midpoint separators; they are not generally the
    geometric centers of the final, shrunken boxes.
    """
    samples = np.asarray(samples)
    if not 1 <= n_centers <= len(samples):
        raise ValueError(f'Center count must lie in [1, {len(samples)}]')
    return samples[rng.choice(len(samples), size=n_centers, replace=False)]


def _grid_separators(centers: np.ndarray) -> tuple[np.ndarray, ...]:
    """Return the interior grid separators for every coordinate.

    Duplicate selected coordinates define the same separator and are removed.
    Midpoints use ``a + (b - a) / 2`` to avoid overflow for large coordinates.
    """
    separators = []
    for column in centers.T:
        selected = np.unique(column)
        separators.append(selected[:-1] + (selected[1:] - selected[:-1]) / 2)
    return tuple(separators)


def _occupied_cell_bounds(
    samples: np.ndarray,
    separators: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return sample counts and bounds for occupied preliminary grid cells.

    Sorting flat cell numbers puts samples from the same cell next to each
    other. ``minimum.reduceat`` and ``maximum.reduceat`` then calculate every
    occupied cell's sample bounds in one vectorized pass. Empty cells are never
    allocated, which is essential when many separators are used.
    """
    cell_index = [
        np.searchsorted(axis, column, side='right')
        for axis, column in zip(separators, samples.T)
    ]
    # Sort coordinate tuples directly when a flat grid index would overflow.
    grid_shape = tuple(len(axis) + 1 for axis in separators)
    if prod(grid_shape) <= np.iinfo(np.intp).max:
        flat_index = np.ravel_multi_index(cell_index, grid_shape)
        order = np.argsort(flat_index, kind='stable')
        indices = flat_index[order, None]
    else:
        order = np.lexsort(cell_index[::-1])
        indices = np.stack(cell_index, axis=1)[order]
    starts = np.flatnonzero(np.r_[True, np.any(indices[1:] != indices[:-1], axis=1)])
    counts = np.diff(np.r_[starts, len(samples)])
    sorted_samples = samples[order]
    lower = np.minimum.reduceat(sorted_samples, starts, axis=0)
    upper = np.maximum.reduceat(sorted_samples, starts, axis=0)
    return counts, lower, upper


def make_boxes(
    samples: npt.ArrayLike,
    centers: npt.ArrayLike,
    weight_function: WeightFunction | None = None,
    sort_dimension: int = 0,
) -> BoxSet:
    """Keep occupied cells with two or more samples and positive volume."""
    samples = np.asarray(samples, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)
    if (samples.ndim != 2 or centers.ndim != 2 or centers.shape[1] != samples.shape[1]
            or not len(samples) or not len(centers) or not 0 <= sort_dimension < samples.shape[1]):
        raise ValueError('Supply nonempty samples and centers with matching coordinates and a valid sort axis')
    if not np.isfinite(samples).all() or not np.isfinite(centers).all():
        raise ValueError('Samples and centers must be finite')

    # Count samples and shrink occupied cells before testing their volumes.
    counts, lower, upper = _occupied_cell_bounds(samples, _grid_separators(centers))
    volume = np.prod(upper - lower, axis=1)
    keep = (counts > 1) & (volume > 0) & np.isfinite(volume)
    counts, lower, upper, volume = counts[keep], lower[keep], upper[keep], volume[keep]

    density = counts / (len(samples) * volume)
    if weight_function is None:
        weight = np.ones(len(lower))
    else:
        box_centers = lower + (upper - lower) / 2
        weight = np.asarray(weight_function(box_centers), dtype=np.float64)
    return BoxSet(lower, upper, density, weight, sort_dimension)


@dataclass(slots=True)
class BoxTrials:
    """Winning realisation and the information needed to inspect trial selection.

    ``boxes`` contains the winning density boxes; ``centers`` contains the
    selected sample rows that defined its grid. ``hypervolumes[t]`` is the sum
    of retained box volumes in trial t. ``selected_trial`` is a zero-based index.
    For RA trials, ``ra_phase`` is the origin subtracted from the centers before
    building the grid. Returned centers and box bounds use the common RA frame.
    """

    boxes: BoxSet
    centers: np.ndarray
    hypervolumes: np.ndarray
    selected_trial: int
    ra_phase: float | None = None


def make_box_trials(
    samples: npt.ArrayLike,
    n_centers: int,
    ntrial: int | None = None,
    rng: np.random.Generator | None = None,
    sort_dimension: int = 0,
    weight_function: WeightFunction | None = None,
    *,
    ra_axis: int | None = None,
) -> BoxTrials:
    """Choose the smallest-volume trial that discards less than 0.1% of samples.

    Draw one fresh set of trials if the first set fails the cutoff.
    ``ra_axis`` gives the index of the RA column in this block. If supplied,
    fit each trial in a randomly shifted RA coordinate.
    """
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 2 or not len(samples) or not np.isfinite(samples).all():
        raise ValueError('Box trials require a nonempty, finite sample array')
    if not 1 <= n_centers <= len(samples):
        raise ValueError(f'Center count must lie in [1, {len(samples)}]')
    # Put equivalent angles in the same convention before checking the range.
    if ra_axis is not None:
        if not 0 <= ra_axis < samples.shape[1]:
            raise ValueError('RA axis is outside the samples')
        samples = samples.copy()
        samples[:, ra_axis] %= _RA_PERIOD
        shifted_samples = samples.copy()
    if not 0 <= sort_dimension < samples.shape[1] or np.any(np.ptp(samples, axis=0) == 0):
        raise ValueError('Each box coordinate needs a nonzero sample range and a valid sort axis')
    ntrial = {3: 5, 2: 10}.get(samples.shape[1], 1) if ntrial is None else ntrial
    if ntrial < 1:
        raise ValueError('ntrial must be positive')
    rng = np.random.default_rng() if rng is None else rng
    volumes = np.empty(2*ntrial)
    best = None
    least_lost = len(samples)
    phase = None
    # Run a second full round only when no grid in the first round qualifies.
    for trial in range(2*ntrial):
        if trial == ntrial and best is not None:
            break
        centers = pick_centers(samples, n_centers, rng)
        grid_samples, grid_centers = samples, centers
        if ra_axis is not None:
            # Anchor the random origin to the first sample so a common rotation
            # gives the same trial grid, up to rounding, with the same seed.
            phase = (samples[0, ra_axis] + rng.uniform(0, _RA_PERIOD)) % _RA_PERIOD
            shifted_samples[:, ra_axis] = (samples[:, ra_axis] - phase) % _RA_PERIOD
            grid_samples, grid_centers = shifted_samples, centers.copy()
            grid_centers[:, ra_axis] = (centers[:, ra_axis] - phase) % _RA_PERIOD

        # Compare occupied-cell counts and volumes without packing each trial.
        counts, lower, upper = _occupied_cell_bounds(grid_samples, _grid_separators(grid_centers))
        volume = np.prod(upper - lower, axis=1)
        keep = (counts > 1) & (volume > 0) & np.isfinite(volume)
        total_volume = volume[keep].sum()
        volumes[trial] = total_volume
        attempts = trial + 1
        lost = len(samples) - int(counts[keep].sum())
        least_lost = min(least_lost, lost)
        if 1000*lost < len(samples) and (best is None or total_volume < best_volume):
            best = lower[keep], upper[keep], counts[keep] / (len(samples) * volume[keep])
            best_volume, best_centers, selected, best_phase = total_volume, centers, trial, phase

    if best is None:
        raise ValueError(f'No grid with {n_centers} centers discarded less than 0.1% '
                         f'in two rounds of {ntrial} trials. The best discarded '
                         f'{least_lost}/{len(samples)} samples')
    lower, upper, density = best
    best = BoxSet(lower, upper, density, np.ones(len(density)), sort_dimension)
    if weight_function is not None:
        centers = best.lower + (best.upper - best.lower) / 2
        if ra_axis is not None:
            centers[:, ra_axis] = (centers[:, ra_axis] + best_phase) % _RA_PERIOD
        best.weight[:] = weight_function(centers)

    # Restore a common RA origin. Split boxes crossing zero into two disjoint
    # pieces whose RA widths sum to the original width.
    if ra_axis is not None:
        rows = best.rows()
        upper_ra = best.dimension + ra_axis
        width = rows[:, upper_ra] - rows[:, ra_axis]
        rows[:, ra_axis] = (rows[:, ra_axis] + best_phase) % _RA_PERIOD
        rows[:, upper_ra] = rows[:, ra_axis] + width
        wraps = rows[:, upper_ra] > _RA_PERIOD
        extra = rows[wraps]
        extra[:, ra_axis] = 0
        extra[:, upper_ra] -= _RA_PERIOD
        rows[wraps, upper_ra] = _RA_PERIOD
        rows = np.concatenate((rows, extra))
        best = BoxSet(rows[np.argsort(rows[:, sort_dimension], kind='stable')],
                      sort_dimension=sort_dimension)
    return BoxTrials(best, best_centers, volumes[:attempts], selected, best_phase)


def make_event_boxes(
    samples: npt.ArrayLike,
    n_centers: tuple[int, int] = DEFAULT_N_CENTERS,
    rng: np.random.Generator | None = None,
    sort_dimensions: tuple[int, int] = (0, 0),
    block_dimensions: tuple[int, int] = (3, 2),
    ntrial: tuple[int, int] | None = None,
    *,
    ra_index: int | None = None,
) -> EventBoxes:
    """Choose one grid per block, treating column ``ra_index`` as periodic if given."""
    samples = np.asarray(samples)
    rng = np.random.default_rng() if rng is None else rng
    d0, d1 = block_dimensions
    if samples.ndim != 2 or d0 <= 0 or d1 <= 0 or d0+d1 != samples.shape[1]:
        raise ValueError('Two positive block dimensions must sum to the sample column count')
    if len(n_centers) != 2 or len(sort_dimensions) != 2 or (ntrial is not None and len(ntrial) != 2):
        raise ValueError('Supply one setting for each of the two blocks')

    if ra_index is not None and not 0 <= ra_index < d0 + d1:
        raise ValueError('RA index is outside the samples')

    # Separate random streams keep one block independent of the other trial count.
    trials = (None, None) if ntrial is None else ntrial
    seeds = rng.integers(0, 2**63, size=2)
    ra_axes = (None, None)
    if ra_index is not None:
        ra_axes = (ra_index, None) if ra_index < d0 else (None, ra_index - d0)
    blocks = tuple(make_box_trials(block, count, trial, np.random.default_rng(seed), axis,
                                   ra_axis=ra_axis).boxes
                   for block, count, trial, seed, axis, ra_axis in
                   zip((samples[:, :d0], samples[:, d0:]), n_centers, trials, seeds,
                       sort_dimensions, ra_axes))
    return EventBoxes(blocks, blocks[0].retained_probability * blocks[1].retained_probability)


def save_event_boxes(path: str | Path, event: EventBoxes) -> None:
    """Save one header and two packed blocks."""
    meta = dict(blocks=[(b.dimension, b.n_boxes, b.sort_dimension) for b in event.blocks],
                retained_probability=event.retained_probability, params=event.params,
                model=event.model, arrival_time=event.arrival_time,
                unlensed_mass=event.unlensed_mass)
    header = json.dumps(meta, allow_nan=False, separators=(',', ':')).encode()
    with open(path, 'wb') as output:
        output.write(_HEADER.pack(_MAGIC, len(header)))
        output.write(header)

        # The rows are already in sweep order.
        for block in event.blocks:
            block.rows().astype('<f8', copy=False).tofile(output)


def load_event_boxes(path: str | Path) -> EventBoxes:
    """Read packed rows in their saved sweep order."""
    with open(path, 'rb') as source:
        prefix = source.read(_HEADER.size)
        if len(prefix) != _HEADER.size:
            raise ValueError(f'Truncated box header in {path}')
        magic, length = _HEADER.unpack(prefix)
        if magic != _MAGIC:
            raise ValueError(f'Unsupported box format in {path}; generate boxes from samples')
        meta = json.loads(source.read(length))

        if len(meta['blocks']) != 2:
            raise ValueError(f'Expected two blocks in {path}')
        blocks = []
        for d, n, axis in meta['blocks']:
            if d < 1 or n < 0:
                raise ValueError(f'Invalid box block dimensions in {path}')
            rows = np.fromfile(source, dtype='<f8', count=n * (2*d + 2)).reshape(n, 2*d + 2)
            blocks.append(BoxSet(rows, sort_dimension=axis))
        if source.read(1):
            raise ValueError(f'Unexpected data after box rows in {path}')
    params = tuple(meta['params']) if meta['params'] is not None else None
    if params is not None and len(params) != sum(b.dimension for b in blocks):
        raise ValueError(f'Coordinate names do not match the block dimensions in {path}')
    return EventBoxes(tuple(blocks), meta['retained_probability'], meta['unlensed_mass'],
                      meta['arrival_time'], params, meta['model'])
