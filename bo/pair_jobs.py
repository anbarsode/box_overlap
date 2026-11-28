"""Plan pair jobs from CSV lists and score the pairs whose boxes intersect."""
import csv
import json
from bisect import bisect_right
from functools import cache
from itertools import chain, combinations_with_replacement
from time import perf_counter

import numpy as np
from tqdm import tqdm

from .catalog import atomic_csv, read_catalog
from .event_boxes import load_event_boxes
from .overlap import _core, build_index, prepare_event, prepare_events


def pair_blocks(count, size):
    """Yield row ranges for each block in the upper triangle, in row order."""
    ranges = [range(i, min(i + size, count)) for i in range(0, count, size)]
    return combinations_with_replacement(ranges, 2)


def block_at(count, size, index):
    """Find a pair block by ID without walking through the earlier blocks."""
    groups = (count + size - 1) // size
    if not 0 <= index < groups * (groups + 1) // 2:
        raise ValueError('--block-index is outside the pair plan')

    def first_in_row(row):
        return row * (2*groups - row + 1) // 2

    left = bisect_right(range(groups), index, key=first_in_row) - 1
    right = left + index - first_in_row(left)
    return (range(left*size, min((left + 1)*size, count)),
            range(right*size, min((right + 1)*size, count)))


def plan_blocks(args):
    """Write block IDs, per-job transfer paths and the unique local files."""
    if args.block_size < 1:
        raise ValueError('--block-size must be positive')
    events = read_catalog(args.event_list, 'box_path')
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    catalogue = args.event_list.resolve()
    paths = [path for _, path in events]
    outputs = [args.output_file.with_suffix(suffix).resolve() for suffix in ('.inputs', '.files')]
    outputs.append(args.output_file.resolve())
    if len(set(outputs)) != 3 or set(outputs).intersection([catalogue, *paths]):
        raise ValueError('Pair plan outputs must be distinct from each other and from the inputs')
    # HTCondor transfers each input by basename into the job's working directory.
    if len({path.name for path in [catalogue, *paths]}) != 1 + len(paths):
        raise ValueError('Pair block transfers require unique input basenames')
    if any(any(char in str(path) for char in ',\n\r') for path in [catalogue, *paths]):
        raise ValueError('Transfer paths cannot contain commas or newlines')
    with (args.output_file.open('w', newline='') as output,
          args.output_file.with_suffix('.inputs').open('w') as inputs):
        writer = csv.writer(output)
        writer.writerow(['block_index', 'left_start', 'left_stop', 'right_start', 'right_stop'])
        for index, (left, right) in enumerate(pair_blocks(len(events), args.block_size)):
            writer.writerow([index, left.start, left.stop, right.start, right.stop])
            files = paths[left.start:left.stop]
            if left != right:
                files += paths[right.start:right.stop]
            inputs.write(','.join(map(str, [catalogue, *files])) + '\n')
    args.output_file.with_suffix('.files').write_text(
        ''.join(f'{path}\n' for path in [catalogue, *paths]))


def pairing(args):
    """Resolve the selected pair mode and reduce the lists to this job's rows."""
    single = args.event_list
    two = args.event_list_1 and args.event_list_2
    direct = args.event and args.event_2
    if bool(args.event_list_1) != bool(args.event_list_2):
        raise ValueError('Supply both --event-list-1 and --event-list-2')
    if args.event_2 and (not args.event or single or two):
        raise ValueError('--event-2 requires --event and cannot be combined with lists')
    if two and (single or args.event):
        raise ValueError('Choose one pairing interface')
    if not (single or two or direct):
        raise ValueError('Supply two events, one event and a list, or one or two lists')

    def one(path):
        return [(path.stem, path.resolve())]

    within = bool(single and not args.event)
    if within:
        left = right = read_catalog(single, 'box_path')
    elif two:
        left = read_catalog(args.event_list_1, 'box_path')
        right = read_catalog(args.event_list_2, 'box_path')
        # Generated catalogues record the parameter order and block dimensions.
        layouts = []
        for path in (args.event_list_1, args.event_list_2):
            settings = path.with_suffix('.settings.json')
            if settings.is_file():
                job = json.loads(settings.read_text())
                if 'params' in job and 'block_dimensions' in job:
                    params = tuple(p.strip() for p in job['params'].split(','))
                    layouts.append((params, tuple(job['block_dimensions'])))
        if len(layouts) == 2 and layouts[0] != layouts[1]:
            raise ValueError('Catalogues use different parameter orders or block dimensions')
    else:
        left = one(args.event)
        right = one(args.event_2) if direct else read_catalog(single, 'box_path')
    shared_names = two and {n for n, _ in left} & {n for n, _ in right}
    if not within and (shared_names or {p for _, p in left} & {p for _, p in right}):
        raise ValueError('The two event sets must be disjoint')
    if direct and left[0][0] == right[0][0]:
        left, right = [(str(left[0][1]), left[0][1])], [(str(right[0][1]), right[0][1])]

    mode = args.pairing_mode
    if mode == 'dot' and not two:
        raise ValueError('Dot pairing requires two lists')
    if args.block_size is not None or args.block_index is not None:
        if not within or args.index is not None or args.block_index is None or (
            args.block_size is None or args.block_size < 1 or args.block_index < 0
        ):
            raise ValueError('Use one list, a positive block size and a nonnegative block index')
        a, b = block_at(len(left), args.block_size, args.block_index)
        block_mode = 'upper' if a == b else 'cross'
        return left[a.start:a.stop], right[b.start:b.stop], block_mode
    if args.index is not None:
        i = args.index
        if not (two or within) or not 0 <= i < len(left) or mode == 'dot':
            raise ValueError('--index requires a valid first-list row in a cross-pair job')
        if within and i == len(left) - 1:
            raise ValueError('The final row has no later events')
        return left[i:i+1], right[i+1:] if within else right, 'cross'
    if within and mode == 'cross':
        raise ValueError('One-list cross pairing requires --index or --block-index')
    if mode == 'dot' and len(left) != len(right):
        raise ValueError('Dot pairing requires equal list lengths')
    return left, right, 'upper' if within else mode or 'cross'


def calculate_pairs(args):
    """Write named pair scores and separate timings for geometry and integration."""
    started = perf_counter()
    left, right, mode = pairing(args)
    # An output or its settings file must not overwrite a catalogue or a box.
    path = args.output_file
    sources = [args.event_list, args.event_list_1, args.event_list_2,
               args.lensed_delay_prior, args.unlensed_arrival_prior]
    inputs = {p.resolve() for p in sources if p is not None}
    inputs.update(p if args.box_root is None else (args.box_root / p.name).resolve()
                  for _, p in chain(left, right))
    if {path.resolve(), path.with_suffix('.settings.json').resolve()} & inputs:
        raise ValueError('Pair output would overwrite an input')
    core = _core()
    if args.likelihood_io and args.unit_intrinsic_priors:
        raise ValueError('Select either likelihood IO or unit intrinsic priors')
    stats = dict(pairs=0, hits=0, load_s=0., index_s=0., find_s=0., overlap_s=0.,
                 unit_intrinsic_priors=args.unit_intrinsic_priors, likelihood_io=args.likelihood_io)
    delay = None
    if args.lensed_delay_prior is not None:
        from .time_delay import delay_ratio

        delay = delay_ratio(args.lensed_delay_prior, args.unlensed_arrival_prior,
                            args.poisson_unlensed)
    elif args.unlensed_arrival_prior is not None or args.poisson_unlensed is not None:
        raise ValueError('RLU requires --lensed-delay-prior')

    def load(path):
        tick = perf_counter()
        # Optional staging directory for HTCondor's flattened file transfers.
        if args.box_root is not None:
            path = args.box_root / path.name
        saved = load_event_boxes(path, tuple(args.sort_dimensions))
        if delay is not None and saved.arrival_time is None:
            raise ValueError(f'{path} has no arrival time. Generate it with --arrival-time')
        if args.likelihood_io and saved.prior is None:
            raise ValueError(f'{path} has no population priors for likelihood IO')
        event = prepare_event(saved, likelihood=args.likelihood_io)
        stats['load_s'] += perf_counter() - tick
        return event, saved.arrival_time

    get = cache(load) if args.cache_events else load
    index = None
    if args.cache_events and mode != 'dot' and len(right) > 1:
        events, times = zip(*(get(path) for _, path in right))
        events = prepare_events(events)
        tick = perf_counter()
        index = build_index(events, tuple(args.subdivisions), tuple(args.block_order))
        stats['index_s'] = perf_counter() - tick
        if delay is not None:
            times = np.asarray(times)

    # Keep the old output intact until the entire CSV has been calculated.
    with atomic_csv(path) as writer:
        header = ['event1', 'event2', 'intersects', 'IO', 'SO', 'BO']
        writer.writerow(header if delay is None else [*header, 'delay_s', 'RLU', 'BOxRLU'])
        for i, (name_a, path_a) in enumerate(tqdm(left, desc='Checking event pairs')):
            start = i + 1 if mode == 'upper' else i if mode == 'dot' else 0
            end = i + 1 if mode == 'dot' else len(right)
            stats['pairs'] += end - start
            if start == end:
                continue
            a, time_a = get(path_a)
            if index is not None:
                tick = perf_counter()
                hits = (core.find_indexed_row(index, i) if mode == 'upper'
                        else core.find_1vN(a, index))
                stats['find_s'] += perf_counter() - tick
                tick = perf_counter()
                hit_scores = core.overlap_score_row(a, events, hits, args.unit_intrinsic_priors)
                stats['overlap_s'] += perf_counter() - tick
                stats['hits'] += len(hits)

                # Fill rejected rows only if requested, preserving catalogue order.
                if args.hits_only:
                    indices = hits
                    intersects = np.ones(len(hits), dtype=bool)
                    row_scores = hit_scores
                else:
                    indices = slice(start, end)
                    intersects = np.zeros(end - start, dtype=bool)
                    row_scores = np.zeros((end - start, 3))
                    intersects[hits - start] = True
                    row_scores[hits - start] = hit_scores
                numbers = hits.tolist() if args.hits_only else range(start, end)
                if delay is not None:
                    lag = abs(time_a - times[indices])
                    ratios = delay(lag)
                for k, (j, hit, scores) in enumerate(zip(numbers, intersects, row_scores.tolist())):
                    row = [name_a, right[j][0], int(hit), *scores]
                    if delay is not None:
                        row.extend((lag[k], ratios[k], scores[2]*ratios[k] if scores[2] else 0.))
                    writer.writerow(row)
                continue

            for j in range(start, end):
                name_b, path_b = right[j]
                b, time_b = get(path_b)
                tick = perf_counter()
                hit = core.intersects(a, b, tuple(args.block_order))
                stats['find_s'] += perf_counter() - tick
                if hit:
                    tick = perf_counter()
                    scores = core.overlap_scores(a, b, args.unit_intrinsic_priors)
                    stats['overlap_s'] += perf_counter() - tick
                    stats['hits'] += 1
                else:
                    scores = (0., 0., 0.)
                del b
                if hit or not args.hits_only:
                    row = [name_a, name_b, int(hit), *scores]
                    if delay is not None:
                        gap = abs(time_a - time_b)
                        rlu = float(delay(gap))
                        row.extend((gap, rlu, scores[2]*rlu if scores[2] else 0.))
                    writer.writerow(row)
            del a
    stats['wall_s'] = perf_counter() - started
    path.with_suffix('.settings.json').write_text(json.dumps(stats, indent=2) + '\n')
