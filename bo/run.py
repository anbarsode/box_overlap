r"""Save event boxes and calculate pairwise overlaps.

Run ``python -m bo.run --help`` from the project root. ``boxes`` reads one
sample file at a time. ``overlaps`` reads saved boxes, never raw samples.
    python -m bo.run boxes --input events.csv --output events_boxes.csv --outdir boxes \
        --params log10_chirp_mass,log10_mass_ratio,chi_eff,ra,sin_dec

The params list is ordered. Consecutive parameters define the block structure.
See README.md for all parameters and pairing modes.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .catalog import generate_catalog
from .pair_jobs import calculate_pairs, plan_blocks
from .priors import PARAMS


def main(argv=None):
    """Parse the documented job parameters; argv=None reads the command line."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    boxes = commands.add_parser('boxes', help='Read sample files and save event boxes')
    boxes.add_argument('--input', type=Path, required=True,
                       help='Input CSV with event_name and posterior_path')
    boxes.add_argument('--output', type=Path, required=True, help='Output box catalogue CSV')
    boxes.add_argument('--outdir', type=Path, required=True, help='Directory for individual boxes')
    boxes.add_argument('--params', default=','.join(PARAMS),
                       help='Ordered comma-separated parameters, split by --block-dimensions')
    boxes.add_argument('--prior-lensed', type=Path, help='Lensed prior samples')
    boxes.add_argument('--prior-unlensed', type=Path, help='Unlensed prior samples')
    boxes.add_argument('--prior-bins', type=int, default=32)
    boxes.add_argument('--prior-sigma', type=float, default=1, help='Gaussian width in bins')
    boxes.add_argument('--pe-prior', action='store_true', help='Save PE likelihood box values')
    boxes.add_argument('--pe-spin-max', type=float, default=1.,
                       help='Upper bound for the uniform spin magnitudes (default: 1)')
    boxes.add_argument('--arrival-time', action='store_true', help='Save median geocent_time')
    boxes.add_argument('--n-centers', type=int, nargs=2, default=(4, 8),
                       help='Random center counts per block (default: 4 8)')
    boxes.add_argument('--ntrial', type=int, nargs=2, default=None,
                       help='Trials per block (default: 5 for 3D, 10 for 2D, 1 otherwise)')
    boxes.add_argument('--block-dimensions', type=int, nargs=2, default=(3, 2),
                       help='Consecutive sample column counts per independent block')
    boxes.add_argument('--seed', type=int, default=91,
                       help='Event seed is this value plus the zero-based CSV row index')
    boxes.set_defaults(action=generate_catalog)
    overlaps = commands.add_parser('overlaps', help='Read saved boxes and save filtered integrals')
    for option in ('event', 'event-2', 'event-list', 'event-list-1', 'event-list-2',
                   'box-root'):
        overlaps.add_argument(f'--{option}', type=Path)
    overlaps.add_argument('--output-file', type=Path, required=True, help='Output pair CSV')
    overlaps.add_argument('--pairing-mode', choices=('dot', 'cross'))
    overlaps.add_argument('--index', type=int, help='Select a row in the first list')
    overlaps.add_argument('--block-size', type=int)
    overlaps.add_argument('--block-index', type=int)
    overlaps.add_argument('--cache-events', action='store_true',
                          help='Keep prepared boxes in memory')
    overlaps.add_argument('--hits-only', action='store_true', help='Write only geometric hits')
    overlaps.add_argument('--unit-intrinsic-priors', action='store_true',
                          help='Use the original unit-weight intrinsic overlap for IO')
    overlaps.add_argument('--likelihood-io', action='store_true',
                          help='Use saved likelihood weights for the intrinsic boxes')
    overlaps.add_argument('--lensed-delay-prior', type=Path, help='Lensed log-delay samples')
    overlaps.add_argument('--unlensed-arrival-prior', type=Path, help='Unlensed arrival samples')
    overlaps.add_argument('--poisson_unlensed', type=float, metavar='TOBS_YEARS',
                          help='Use a homogeneous Poisson arrival model')
    overlaps.add_argument('--subdivisions', type=int, nargs=2, default=(0, 3),
                          help='Binary subdivision levels per block: 0 1 2 3 give 1 2 4 8 groups')
    overlaps.add_argument('--block-order', type=int, nargs=2, default=(0, 1),
                          help='Detection order; default checks first (3D) block first')
    overlaps.set_defaults(action=calculate_pairs)
    planner = commands.add_parser('create-pair-blocks', help='Plan upper-triangle pair blocks')
    planner.add_argument('--event-list', type=Path, required=True)
    planner.add_argument('--block-size', type=int, required=True)
    planner.add_argument('--output-file', type=Path, required=True)
    planner.set_defaults(action=plan_blocks)
    for job in (boxes, overlaps):
        job.add_argument('--sort-dimensions', type=int, nargs=2, default=(0, 0),
                         help='Zero-based ordering coordinate local to each block')
    args = parser.parse_args(argv)
    if args.command == 'overlaps' and sorted(args.block_order) != [0, 1]:
        parser.error('--block-order must contain 0 and 1')
    args.action(args)


if __name__ == '__main__':
    main()
