"""Create box catalogues and resolve file paths relative to their CSV."""
import csv
import json
from os.path import relpath
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

import numpy as np
from tqdm import tqdm

from .event_boxes import make_event_boxes, save_event_boxes
from .priors import PARAMS, PopulationPrior, read_samples


@contextmanager
def atomic_output(path, mode):
    """Write a file beside its destination and publish it on success."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode=mode, newline='' if mode == 'w' else None,
                            dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            yield output
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def read_catalog(path, column):
    """Read named rows in CSV order, resolving paths relative to the CSV."""
    with path.open(newline='') as source:
        reader = csv.DictReader(source)
        if not {'event_name', column} <= set(reader.fieldnames or ()):
            raise ValueError(f'{path} requires event_name and {column} columns')
        rows = []
        for row in reader:
            if not row['event_name'] or not row[column]:
                raise ValueError(f'{path} row {reader.line_num} has an empty name or path')
            rows.append((row['event_name'], (path.parent / row[column]).resolve()))
    return rows


def generate_catalog(args):
    """Read one posterior at a time and publish a complete box catalogue."""
    started = perf_counter()
    params = tuple(key.strip() for key in args.params.split(','))
    dimensions = tuple(args.block_dimensions)
    if (min(dimensions) < 1 or len(params) != sum(dimensions)
            or not all(params) or len(params) != len(set(params))):
        raise ValueError('--params requires one unique name per coordinate in two positive blocks')
    if min(args.n_centers) < 1 or (args.ntrial is not None and min(args.ntrial) < 1):
        raise ValueError('Center and trial counts must be positive')
    if args.seed < 0 or not np.isfinite(args.pe_spin_max) or not 0 < args.pe_spin_max <= 1:
        raise ValueError('Use a nonnegative seed and a PE spin bound in (0, 1]')
    if args.no_pe_prior and args.population_prior is None:
        raise ValueError('--no-pe-prior applies to boxes with a population prior')
    paths = read_catalog(args.input, 'posterior_path')
    if not paths:
        raise ValueError('The posterior catalogue is empty')

    # Refuse output paths that could replace inputs or overlap one another.
    output, outdir = args.output.resolve(), args.outdir.resolve()
    settings_path = output.with_suffix('.settings.json')
    inputs = {p.resolve() for p in (args.input, args.population_prior) if p is not None}
    inputs.update(path for _, path in paths)
    destinations = {output, settings_path, outdir}
    if len(destinations) != 3 or destinations & inputs or any(
            path.is_relative_to(outdir) for path in (*inputs, output, settings_path)):
        raise ValueError('The box directory, catalogue, settings and input files must be separate')
    if output.exists() or settings_path.exists() or outdir.exists():
        raise FileExistsError('Choose a new box directory and catalogue/settings filenames')

    # Use the same uniform pseudocount component for every event.
    population = model = None
    if args.population_prior is not None:
        if dimensions != (3, 2) or params[:3] != PARAMS[:3] or set(params[3:]) != set(PARAMS[3:]):
            raise ValueError('Bayes-factor boxes require the standard intrinsic and sky coordinates')
        population = PopulationPrior(args.population_prior)
        unlensed_index = population.unlensed_index
        pe = 'constant' if args.no_pe_prior else float(args.pe_spin_max).hex()
        model = f'{population.identity}:{pe}'
        pseudo_count = population.density.size
        pseudo_density = pseudo_count / np.prod(population.upper - population.lower)
        total_count = population.unlensed_count + pseudo_count

    # Keep partial boxes beside their destination so publication uses a rename.
    outdir.parent.mkdir(parents=True, exist_ok=True)
    columns = params if not args.arrival_time or 'geocent_time' in params else (*params, 'geocent_time')
    ra_index = params.index('ra') if 'ra' in params else None
    with TemporaryDirectory(dir=outdir.parent, prefix=f'.{outdir.name}-') as temp:
        stage = Path(temp) / 'boxes'
        stage.mkdir()
        published = False
        try:
            with atomic_output(output, 'w') as stream:
                writer = csv.writer(stream)
                writer.writerow(['event_name', 'posterior_path', 'box_path'])
                for i, (name, path) in enumerate(tqdm(paths, desc='Creating event boxes')):
                    samples = read_samples(path, columns)
                    if (samples.ndim != 2 or samples.shape[1] != len(columns)
                            or not np.isfinite(samples).all()):
                        raise ValueError(f'{path} requires finite samples in {len(columns)} columns')
                    if len(samples) < max(args.n_centers):
                        raise ValueError(f'{path} has {len(samples)} rows, fewer than --n-centers')
                    try:
                        event = make_event_boxes(samples[:, :len(params)], n_centers=args.n_centers,
                                                 ntrial=args.ntrial, block_dimensions=dimensions,
                                                 rng=np.random.default_rng([args.seed, i]),
                                                 ra_index=ra_index)
                    except ValueError as error:
                        raise ValueError(f'{path}: {error}') from error
                    event.params, event.model = params, model
                    if args.arrival_time:
                        event.arrival_time = float(np.median(samples[:, columns.index('geocent_time')]))
                    if population is not None:
                        if not args.no_pe_prior:
                            from .pe_prior import likelihood_weights

                            try:
                                likelihood_weights(event, params, args.pe_spin_max)
                            except ValueError as error:
                                raise ValueError(f'{path}: {error}') from error
                        # Count in these boxes but normalize by the full population.
                        block = event.blocks[0]
                        counts = unlensed_index.count(block.rows())
                        lo = np.maximum(block.lower, population.lower)
                        hi = np.minimum(block.upper, population.upper)
                        volume = np.prod(np.maximum(hi - lo, 0), axis=1)
                        probabilities = (counts + pseudo_density*volume)/total_count
                        event.unlensed_mass = float(block.density @ probabilities)
                        if not np.isfinite(event.unlensed_mass) or event.unlensed_mass <= 0:
                            raise ValueError(f'{path}: the unlensed integral must be positive and finite')
                    filename = f'event_{i}.boxes'
                    save_event_boxes(stage / filename, event)
                    writer.writerow([name, relpath(path, output.parent),
                                     relpath(outdir / filename, output.parent)])

                settings = {k: v for k, v in vars(args).items() if k != 'action'}
                settings.update(event_count=len(paths), wall_s=perf_counter() - started)
                with settings_path.open('x') as stream:
                    try:
                        stream.write(json.dumps(settings, default=str, indent=2) + '\n')
                        stage.rename(outdir)
                        published = True
                    except BaseException:
                        settings_path.unlink()
                        raise
        except BaseException:
            if published:
                outdir.rename(stage)
                settings_path.unlink()
            raise
