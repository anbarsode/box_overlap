"""Posterior sample readers and smoothed intrinsic prior densities."""
import hashlib
from functools import cached_property
from pathlib import Path

import numpy as np

PARAMS = ('log10_chirp_mass', 'log10_mass_ratio', 'chi_eff', 'ra', 'sin_dec')


def read_samples(path, params):
    """Read a Bilby result, Feather table or ordered NumPy sample array."""
    path = Path(path)
    if path.suffix == '.npy':
        return np.load(path, mmap_mode='r')
    if path.suffix == '.feather':
        columns = _feather_columns(path, params)
    else:
        from bilby.core.result import read_in_result

        frame = read_in_result(filename=str(path)).posterior
        keys = _stored_columns(params, frame.columns)
        columns = {key: frame[key].to_numpy() for key in keys}

    return np.column_stack([_sample_column(param, columns) for param in params])


def _sample_column(name, columns):
    """Compute a missing column once and keep its value for other transforms."""
    if name in columns:
        return columns[name]
    if name.startswith('log10_'):
        values = np.log10(_sample_column(name[6:], columns))
    elif name == 'sin_dec':
        values = np.sin(columns['dec'])
    else:
        m1, m2 = columns['mass_1'], columns['mass_2']
        if name == 'mass_ratio':
            values = m2 / m1
        elif name == 'chirp_mass':
            values = (m1 * m2)**0.6 / (m1 + m2)**0.2
        else:
            if 'spin_1z' in columns and 'spin_2z' in columns:
                z1, z2 = columns['spin_1z'], columns['spin_2z']
            else:
                z1 = columns['a_1'] * np.cos(columns['tilt_1'])
                z2 = columns['a_2'] * np.cos(columns['tilt_2'])
            values = (m1*z1 + m2*z2) / (m1+m2)
    columns[name] = values
    return values


def _stored_columns(params, names):
    names = set(names)
    return {key for param in params for key in dependencies(param, names)}


def _feather_columns(path, params):
    """Read selected columns without copying unrelated Feather V2 data."""
    from pyarrow import ipc, memory_map

    with memory_map(str(path)) as source:
        schema = ipc.open_file(source).schema
        keys = _stored_columns(params, schema.names)
        fields = sorted(schema.get_field_index(key) for key in keys)
        options = ipc.IpcReadOptions(use_threads=False, included_fields=fields)
        table = ipc.open_file(source, options=options).read_all()
        return {key: table[key].to_numpy() for key in keys}


def dependencies(name, names):
    """Resolve stored columns for a requested parameter."""
    if name in names:
        return (name,)
    if name.startswith('log10_'):
        return dependencies(name[6:], names)
    spin = ('spin_1z', 'spin_2z')
    mass = ('mass_1', 'mass_2')
    derived = {'sin_dec': ('dec',), 'mass_ratio': mass, 'chirp_mass': mass,
               'chi_eff': mass + (spin if set(spin) <= names
                                  else ('a_1', 'a_2', 'tilt_1', 'tilt_2'))}
    if name not in derived or not set(derived[name]) <= names:
        raise ValueError(f'Missing columns needed to calculate {name}')
    return derived[name]


class PopulationPrior:
    """Load the lensed grid and, when needed, index the unlensed samples."""

    def __init__(self, path):
        self.path = Path(path)
        digest = hashlib.sha256()
        with self.path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024**2), b''):
                digest.update(chunk)
            self.identity = digest.hexdigest()
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as source:
                fields = {'lower', 'upper', 'lensed_density', 'lensed_floor',
                          'unlensed_samples', 'unlensed_count'}
                if not fields <= set(source.files):
                    raise ValueError(f'{path} is missing population data. Run fit-priors again')
                self.lower = source['lower']
                self.upper = source['upper']
                self.density = source['lensed_density']
                self.floor = float(source['lensed_floor'])
                self.unlensed_count = int(source['unlensed_count'])
        if (self.lower.shape != (3,) or self.upper.shape != (3,)
                or self.density.ndim != 3 or len(set(self.density.shape)) != 1
                or self.density.shape[0] < 2 or not np.isfinite(self.lower).all()
                or not np.isfinite(self.upper).all() or np.any(self.upper <= self.lower)
                or not np.all(np.isfinite(self.density) & (self.density > 0))
                or not np.isfinite(self.floor) or self.floor <= 0 or self.unlensed_count < 1):
            raise ValueError(f'Invalid population prior in {path}')

    @cached_property
    def lensed_grid(self):
        """Create the native grid once when a scorer first needs it."""
        from .overlap import _core

        return _core().PriorGrid(self.lower, self.upper, self.density, self.floor)

    @cached_property
    def unlensed_index(self):
        """Build the box-counting index once per box generation job."""
        from .overlap import _core

        with np.load(self.path, allow_pickle=False) as source:
            samples = source['unlensed_samples']
        if samples.shape != (self.unlensed_count, 3):
            raise ValueError(f'Invalid unlensed samples in {self.path}')
        return _core().SampleIndex(samples)


def fit_population_prior(args):
    """Save the smoothed lensed histogram and the full unlensed sample set."""
    from scipy.ndimage import gaussian_filter

    bins, sigma = args.prior_bins, args.prior_sigma
    if bins < 2 or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError('Use at least two prior bins and a finite positive smoothing width')
    paths = (args.prior_lensed, args.prior_unlensed)
    output = args.output.resolve()
    if output.suffix != '.npz' or output in {path.resolve() for path in paths}:
        raise ValueError('Choose a new .npz file for the population prior')
    if output.exists():
        raise FileExistsError(f'Population prior already exists: {output}')

    # Set a common finite support from both populations before adding the uniform floor.
    lensed, unlensed = (read_samples(path, PARAMS[:3]) for path in paths)
    if any(s.ndim != 2 or s.shape[1] != 3 or not len(s) or not np.isfinite(s).all()
           for s in (lensed, unlensed)):
        raise ValueError('Intrinsic priors require nonempty, finite three-column samples')
    lower = np.minimum(lensed.min(axis=0), unlensed.min(axis=0))
    upper = np.maximum(lensed.max(axis=0), unlensed.max(axis=0))
    volume = np.prod((upper - lower) / bins)
    if np.any(upper <= lower) or not np.isfinite(volume) or volume <= 0:
        raise ValueError('Intrinsic prior samples must span a positive finite volume')

    # Smooth the lensed counts and normalize the density with one pseudocount per bin.
    edges = np.linspace(lower, upper, bins + 1).T
    counts = gaussian_filter(np.histogramdd(lensed, bins=edges)[0], sigma=sigma) + 1
    floor = 1 / (counts.sum() * volume)

    from .catalog import atomic_output

    with atomic_output(output, 'wb') as stream:
        np.savez(stream, lower=lower, upper=upper, lensed_density=counts * floor,
                 lensed_floor=floor, unlensed_samples=unlensed, unlensed_count=len(unlensed))
