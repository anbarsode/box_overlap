"""Posterior sample readers and smoothed intrinsic prior densities."""
from pathlib import Path

import numpy as np

PARAMS = ('log10_chirp_mass', 'log10_mass_ratio', 'chi_eff', 'ra', 'sin_dec')
VERTICES = (np.arange(8)[:, None] >> np.arange(3)) & 1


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
    from pyarrow import ArrowInvalid, ipc, memory_map

    with memory_map(str(path)) as source:
        try:
            schema = ipc.open_file(source).schema
        except ArrowInvalid:
            # Feather V1 lacks an Arrow IPC schema.
            from pyarrow.feather import read_table

            table = read_table(path, use_threads=False)
            keys = _stored_columns(params, table.column_names)
        else:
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


def make_priors(lensed, unlensed, params, bins=32, sigma=1.0):
    """Return a callable that evaluates HL and HU at box centers and vertices."""
    from scipy.interpolate import RegularGridInterpolator
    from scipy.ndimage import gaussian_filter

    samples = [read_samples(path, params) for path in (lensed, unlensed)]
    if any(sample.ndim != 2 or sample.shape[1] != 3 or not len(sample)
           or not np.isfinite(sample).all() for sample in samples):
        raise ValueError('Intrinsic priors require nonempty, finite three-column samples')
    lower = np.minimum(*(sample.min(axis=0) for sample in samples))
    upper = np.maximum(*(sample.max(axis=0) for sample in samples))
    if np.any(upper <= lower):
        raise ValueError('Intrinsic prior samples must span every coordinate')
    edges = np.linspace(lower, upper, bins + 1).T
    centers = (edges[:, :-1] + edges[:, 1:]) / 2
    bin_volume = np.prod((upper - lower) / bins)
    interpolators = []
    # Smooth counts before adding one sample per bin, then normalize the density.
    for sample in samples:
        counts = gaussian_filter(np.histogramdd(sample, bins=edges)[0], sigma=sigma) + 1
        floor = 1 / (counts.sum() * bin_volume)
        interpolators.append((RegularGridInterpolator(tuple(centers), counts*floor), floor))

    def evaluate(block):
        mid = (block.lower + block.upper)[:, None, :] / 2
        vertices = np.where(VERTICES, block.upper[:, None, :], block.lower[:, None, :])
        points = np.concatenate((mid, vertices), axis=1)
        clipped = np.clip(points, centers[:, 0], centers[:, -1])
        outside = np.any((points < lower) | (points > upper), axis=-1)
        return np.stack([np.where(outside, floor, interp(clipped))
                         for interp, floor in interpolators], axis=1)

    return evaluate
