"""Create box catalogues and resolve file paths relative to their CSV."""
import csv
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from tqdm import tqdm

from .event_boxes import make_event_boxes, save_event_boxes
from .priors import PARAMS, make_priors, read_samples


@contextmanager
def atomic_csv(path):
    """Write a complete CSV beside its destination and publish it on success."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', newline='', dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            yield csv.writer(output)
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def read_catalog(path, column):
    """Read a path column keyed by unique event names."""
    with path.open(newline='') as source:
        reader = csv.DictReader(source)
        if not {'event_name', column} <= set(reader.fieldnames or ()):
            raise ValueError(f'{path} requires event_name and {column} columns')
        rows = []
        for row in reader:
            if not row['event_name'] or not row[column]:
                raise ValueError(f'{path} row {reader.line_num} has an empty name or path')
            rows.append((row['event_name'], (path.parent / row[column]).resolve()))
    names = {name for name, _ in rows}
    if len(names) != len(rows):
        raise ValueError(f'{path} requires unique event names')
    return rows


def generate_catalog(args):
    """Save boxes for each input row, with both prior fields when requested."""
    started = perf_counter()
    params = tuple(key.strip() for key in args.params.split(','))
    dimensions = tuple(args.block_dimensions)
    if len(params) != sum(dimensions) or len(params) != len(set(params)):
        raise ValueError('--params requires one unique name per coordinate')
    if bool(args.prior_lensed) != bool(args.prior_unlensed):
        raise ValueError('Supply both prior paths to use prior weighting')
    if args.pe_prior and not 0 < args.pe_spin_max <= 1:
        raise ValueError('--pe-spin-max must lie in (0, 1]')
    prior = None
    if args.prior_lensed or args.pe_prior:
        if dimensions != (3, 2) or set(params[:3]) != set(PARAMS[:3]) or (
            set(params[3:]) != set(PARAMS[3:])
        ):
            raise ValueError('Prior weighting requires the intrinsic and sky coordinate blocks')
    if args.prior_lensed:
        if args.prior_bins < 2 or args.prior_sigma <= 0:
            raise ValueError('Use at least two prior bins and a positive smoothing width')
        prior = make_priors(args.prior_lensed, args.prior_unlensed, params[:3],
                            args.prior_bins, args.prior_sigma)
    paths = read_catalog(args.input, 'posterior_path')
    args.outdir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() or next(args.outdir.glob('*.boxes'), None):
        raise FileExistsError('Use a new output CSV and a directory without box files')

    # Publish the CSV once all of the referenced products exist.
    columns = (*params, 'geocent_time') if args.arrival_time else params
    with atomic_csv(args.output) as writer:
        writer.writerow(['event_name', 'posterior_path', 'box_path'])
        for i, (name, path) in enumerate(tqdm(paths, desc='Creating event boxes')):
            samples = read_samples(path, columns)
            if (samples.ndim != 2 or samples.shape[1] != len(columns)
                    or not np.isfinite(samples).all()):
                raise ValueError(f'{path} requires finite samples in {len(columns)} columns')
            event = make_event_boxes(samples[:, :len(params)], n_centers=args.n_centers,
                                     ntrial=args.ntrial,
                                     block_dimensions=dimensions,
                                     sort_dimensions=args.sort_dimensions,
                                     rng=np.random.default_rng(args.seed + i))
            if args.arrival_time:
                event.arrival_time = float(np.median(samples[:, -1]))
            del samples
            if prior is not None:
                event.prior = prior(event.blocks[0])
            if args.pe_prior:
                from .pe_prior import likelihood_weights

                likelihood_weights(event, params, args.pe_spin_max)
            box_path = args.outdir / f'event_{i}.boxes'
            save_event_boxes(box_path, event)
            writer.writerow([name, path, box_path.resolve()])
    settings = {key: value for key, value in vars(args).items() if key != 'action'}
    settings.update(event_count=len(paths), wall_s=perf_counter() - started)
    settings_path = args.output.with_suffix('.settings.json')
    settings_path.write_text(json.dumps(settings, default=str, indent=2) + '\n')
