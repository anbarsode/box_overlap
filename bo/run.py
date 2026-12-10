"""Generate box catalogues, find intersecting pairs, or score those pairs."""
import argparse
from pathlib import Path

from .catalog import generate_catalog
from .event_boxes import DEFAULT_N_CENTERS
from .pair_jobs import calculate_pairs, plan_blocks
from .priors import PARAMS, fit_population_prior


def main(argv=None):
    """Read one production job from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    priors = commands.add_parser('fit-priors', help='Prepare the lensed grid and unlensed population samples')
    priors.add_argument('--prior-lensed', type=Path, required=True)
    priors.add_argument('--prior-unlensed', type=Path, required=True)
    priors.add_argument('--output', type=Path, required=True)
    priors.add_argument('--prior-bins', type=int, default=32)
    priors.add_argument('--prior-sigma', type=float, default=1., help='Lensed smoothing width in bins')
    priors.set_defaults(action=fit_population_prior)

    boxes = commands.add_parser('boxes', help='Read raw posteriors and write a box catalogue')
    boxes.add_argument('--input', type=Path, required=True, help='CSV: event_name,posterior_path')
    boxes.add_argument('--output', type=Path, required=True, help='New box catalogue CSV')
    boxes.add_argument('--outdir', type=Path, required=True, help='New directory for box files')
    boxes.add_argument('--params', default=','.join(PARAMS),
                       help='Ordered coordinates, split by --block-dimensions')
    boxes.add_argument('--population-prior', type=Path, help='Shared .npz from fit-priors')
    boxes.add_argument('--no-pe-prior', action='store_true',
                       help='Assume a constant intrinsic PE prior within each event')
    boxes.add_argument('--pe-spin-max', type=float, default=1.,
                       help='Upper bound of the uniform spin magnitude distribution')
    boxes.add_argument('--arrival-time', action='store_true', help='Save median geocent_time')
    boxes.add_argument('--n-centers', type=int, nargs=2, default=DEFAULT_N_CENTERS,
                       help='Random centers per block (default: 4 4)')
    boxes.add_argument('--ntrial', type=int, nargs=2,
                       help='Number of trials per block (default: 5 for 3D, 10 for 2D, 1 otherwise)')
    boxes.add_argument('--block-dimensions', type=int, nargs=2, default=(3, 2))
    boxes.add_argument('--seed', type=int, default=91)
    boxes.set_defaults(action=generate_catalog)

    # The two pair commands use exactly the same selection and geometry.
    for name, help_text in (('find-pairs', 'Write geometrically intersecting pairs'),
                            ('overlaps', 'Write intersecting pairs and calculate their overlaps')):
        pairs = commands.add_parser(name, help=help_text)
        for option in ('event', 'event-2', 'event-list', 'event-list-1', 'event-list-2', 'box-root'):
            pairs.add_argument(f'--{option}', type=Path)
        pairs.add_argument('--output-file', type=Path, required=True, help='Output pair CSV or Feather table')
        pairs.add_argument('--pairing-mode', choices=('dot', 'cross'),
                           help='Choose row-wise pairing or all Cartesian pairs')
        pairs.add_argument('--index', type=int, help='Select a zero-based first row')
        pairs.add_argument('--block-size', type=int, default=100, help='Rows per side (default 100)')
        pairs.add_argument('--block-index', type=int, help='Select one block in the upper triangle')
        pairs.add_argument('--subdivisions', type=int, nargs=2, help='Index levels (default 0 0)')
        pairs.add_argument('--block-order', type=int, nargs=2, default=(0, 1))
        if name == 'overlaps':
            pairs.add_argument('--population-prior', type=Path, help='Shared .npz from fit-priors')
            pairs.add_argument('--lensed-delay-prior', type=Path, help='Lensed log-delay samples')
            background = pairs.add_mutually_exclusive_group()
            background.add_argument('--unlensed-arrival-prior', type=Path,
                                    help='Unlensed arrival-time samples')
            background.add_argument('--poisson-unlensed', type=float, metavar='TOBS_YEARS',
                                    help='Duration of the homogeneous Poisson observing window')
        pairs.set_defaults(action=calculate_pairs, lensed_delay_prior=None,
                           unlensed_arrival_prior=None, poisson_unlensed=None, population_prior=None)

    planner = commands.add_parser('create-pair-blocks', help='Plan upper-triangle pair jobs')
    planner.add_argument('--event-list', type=Path, required=True)
    planner.add_argument('--block-size', type=int, default=100)
    planner.add_argument('--output-file', type=Path, required=True)
    planner.set_defaults(action=plan_blocks)
    args = parser.parse_args(argv)
    try:
        args.action(args)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
