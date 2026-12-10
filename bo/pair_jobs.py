"""Plan pair jobs from CSV lists and score the pairs whose boxes intersect."""
import csv
import json
from contextlib import ExitStack
from bisect import bisect_right
from itertools import combinations_with_replacement, product
from time import perf_counter

import numpy as np
from tqdm import tqdm

from .catalog import atomic_output, read_catalog
from .event_boxes import load_event_boxes
from .overlap import _core, build_index, prepare_event, prepare_events
from .priors import PopulationPrior


def pair_blocks(count, size):
    """Yield row ranges for each block in the upper triangle, in row order."""
    ranges = [range(i, min(i + size, count)) for i in range(0, count, size)]
    return combinations_with_replacement(ranges, 2)


def block_at(count, size, index):
    """Find a pair block by ID without walking through the earlier blocks."""
    groups = (count + size - 1) // size
    if not 0 <= index < groups * (groups + 1) // 2:
        raise ValueError('--block-index is outside the pair plan')

    left = bisect_right(range(groups), index, key=lambda i: i*(2*groups - i + 1)//2) - 1
    right = left + index - left*(2*groups - left + 1)//2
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
    if len({path.name for path in {catalogue, *paths}}) != len({catalogue, *paths}):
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
            inputs.write(','.join(map(str, dict.fromkeys([catalogue, *files]))) + '\n')
    args.output_file.with_suffix('.files').write_text(
        ''.join(f'{path}\n' for path in dict.fromkeys([catalogue, *paths])))


def calculate_pairs(args):
    """Find geometric hits in bounded blocks and optionally score those hits."""
    started = perf_counter()
    subdivisions = tuple(args.subdivisions) if args.subdivisions is not None else (0, 0)
    if args.block_size < 1 or min(subdivisions) < 0 or sorted(args.block_order) != [0, 1]:
        raise ValueError('Use a positive block size, nonnegative subdivisions and block order 0 1 or 1 0')
    lists = (args.event_list_1, args.event_list_2)
    if bool(lists[0]) != bool(lists[1]):
        raise ValueError('Supply both event lists')
    if lists[0] and (args.event_list or args.event or args.event_2):
        raise ValueError('Use one form of pair input')
    if args.event_2 and (not args.event or args.event_list):
        raise ValueError('--event-2 requires --event and cannot be combined with a list')

    # Preserve row identity. Names and paths may repeat in any requested pair set.
    if lists[0]:
        left, right = (read_catalog(path, 'box_path') for path in lists)
    elif args.event_list:
        right = read_catalog(args.event_list, 'box_path')
        left = [(args.event.stem, args.event.resolve())] if args.event else right
    elif args.event and args.event_2:
        left, right = ([(p.stem, p.resolve())] for p in (args.event, args.event_2))
    else:
        raise ValueError('Supply one or two lists, one event and a list, or two events')
    within = left is right
    mode = args.pairing_mode or ('upper' if within else 'cross')
    if mode == 'dot' and (not lists[0] or len(left) != len(right)):
        raise ValueError('Dot pairing requires two lists of equal length')
    if mode == 'dot' and args.subdivisions is not None:
        raise ValueError('Dot pairing does not build an index. Omit --subdivisions')

    # Resolve staging once over the entire input, including rows outside this job.
    settings = args.output_file.with_suffix('.settings.json')
    inputs = {p.resolve() for p in (*lists, args.event_list, args.lensed_delay_prior,
                                   args.unlensed_arrival_prior, args.population_prior)
              if p is not None}
    original = {path for _, path in left} | {path for _, path in right}
    inputs.update(original)
    direct_paths = {p.resolve() for p in (args.event, args.event_2) if p is not None}
    effective = {}
    staged = {}
    for path in original:
        target = path
        if args.box_root is not None and path not in direct_paths:
            target = (args.box_root / path.name).resolve()
        if target in staged and staged[target] != path:
            raise ValueError(f'Box staging maps {path} and {staged[target]} to {target}')
        effective[path] = target
        staged[target] = path
    inputs.update(staged)
    if (settings.resolve() == args.output_file.resolve()
            or {settings.resolve(), args.output_file.resolve()} & inputs):
        raise ValueError('Pair outputs must be distinct from each other and the inputs')

    # Pair a single row, select one planned block, or walk the complete pair set.
    size = args.block_size
    if args.index is not None:
        if args.block_index is not None or mode == 'dot' or not 0 <= args.index < len(left):
            raise ValueError('--index requires a valid first row in an upper or cross job')
        i = args.index
        blocks = ((range(i, i+1), range(j, min(j+size, len(right))))
                  for j in range(i+1 if mode == 'upper' else 0, len(right), size))
    elif args.block_index is not None:
        if mode != 'upper':
            raise ValueError('--block-index selects a block of the one-list upper triangle')
        blocks = [block_at(len(left), size, args.block_index)]
    elif mode == 'upper':
        # Keep the right block and its index resident while streaming left blocks.
        blocks = ((range(i, min(i+size, len(left))), range(j, min(j+size, len(right))))
                  for j in range(0, len(right), size) for i in range(0, j+1, size))
    elif mode == 'dot':
        blocks = ((range(i, min(i+size, len(left))), range(i, min(i+size, len(right))))
                  for i in range(0, len(left), size))
    else:
        blocks = ((range(i, min(i+size, len(left))), range(j, min(j+size, len(right))))
                  for j, i in product(range(0, len(right), size), range(0, len(left), size)))

    # Fit the delay model once and use its ratios only for scored geometry hits.
    score = args.command == 'overlaps'
    delay = None
    if args.lensed_delay_prior is not None:
        from .time_delay import delay_ratio

        delay = delay_ratio(args.lensed_delay_prior, args.unlensed_arrival_prior,
                            args.poisson_unlensed)
    elif args.unlensed_arrival_prior is not None or args.poisson_unlensed is not None:
        raise ValueError('RLU requires --lensed-delay-prior')

    core = _core()
    population = PopulationPrior(args.population_prior) if args.population_prior else None
    layout = None
    stats = dict(pairs=0, candidates=0, hits=0, load_s=0., index_s=0., find_s=0., overlap_s=0.)
    # Reuse the common box reader for either side and check embedded metadata.
    def load(path):
        nonlocal layout
        tick = perf_counter()
        path = effective[path]
        saved = load_event_boxes(path)
        if saved.params is None:
            raise ValueError(f'{path} is missing its coordinate names')
        weighted = saved.unlensed_mass is not None
        if weighted != (saved.model is not None):
            raise ValueError(f'{path} has incompatible population metadata')
        if score and weighted != (population is not None):
            raise ValueError(f'{path}: use --population-prior only for weighted boxes')
        if delay is not None and (saved.arrival_time is None or saved.model is None):
            raise ValueError(f'{path} requires an arrival time and a population model for RLU')
        key = (saved.params, saved.model, tuple(b.dimension for b in saved.blocks),
               tuple(b.sort_dimension for b in saved.blocks), weighted)
        if layout is None:
            layout = key
        elif key != layout:
            raise ValueError(f'{path} has different box coordinates or a different scoring model')
        try:
            event = prepare_event(saved, population)
        except ValueError as error:
            raise ValueError(f'{path}: {error}') from error
        stats['load_s'] += perf_counter() - tick
        return event, saved.arrival_time

    # CSV and Feather use the same named columns. Flush Feather one block at a time.
    names = ['event1', 'event2', 'row1', 'row2']
    if score:
        names.extend(('IO', 'SO', 'BO'))
    if delay is not None:
        names.extend(('delay_s', 'RLU', 'BLU'))
    suffix = args.output_file.suffix
    if suffix not in ('.csv', '.feather'):
        raise ValueError('Use a .csv or .feather pair output')
    feather = suffix == '.feather'
    with atomic_output(args.output_file, 'wb' if feather else 'w') as stream, ExitStack() as stack:
        if feather:
            import pyarrow as pa

            types = [pa.string()] * 2 + [pa.int64()] * 2 + [pa.float64()] * (len(names)-4)
            schema = pa.schema(zip(names, types))
            arrow = stack.enter_context(pa.ipc.new_file(stream, schema))
        else:
            writer = csv.writer(stream)
            writer.writerow(names)

        previous_right = None
        for a_rows, b_rows in tqdm(blocks, desc='Checking pair blocks', unit='block'):
            diagonal = mode == 'upper' and a_rows == b_rows
            if b_rows != previous_right:
                b_data = [load(right[j][1]) for j in b_rows]
                events = prepare_events([item[0] for item in b_data]) if mode != 'dot' else None
                tick = perf_counter()
                index = build_index(events, subdivisions, tuple(args.block_order)) if (
                    events is not None) else None
                stats['index_s'] += perf_counter() - tick
                previous_right = b_rows
            a_data = b_data if within and a_rows == b_rows else [load(left[i][1]) for i in a_rows]

            rows = []
            for k, (i, (a, time_a)) in enumerate(zip(a_rows, a_data)):
                tick = perf_counter()
                if mode == 'dot':
                    hit = core.intersects(a, b_data[k][0], tuple(args.block_order))
                    hits, candidates, possible = ([k] if hit else []), 1, 1
                elif diagonal:
                    hits, candidates = core.find_indexed_row(index, k)
                    possible = len(b_rows) - k - 1
                else:
                    hits, candidates = core.find_cross_row(a, index)
                    possible = len(b_rows)
                stats['find_s'] += perf_counter() - tick
                stats['pairs'] += possible
                stats['candidates'] += candidates
                stats['hits'] += len(hits)
                if not len(hits):
                    continue

                # Reuse the exact hit list for a single row-wise integration call.
                tick = perf_counter()
                if not score:
                    values = [[]] * len(hits)
                elif mode == 'dot':
                    values = [core.overlap_scores(a, b_data[k][0])]
                else:
                    values = core.overlap_score_row(a, events, hits).tolist()
                stats['overlap_s'] += perf_counter() - tick
                if delay is not None:
                    gaps = np.abs(time_a - np.array([b_data[j][1] for j in hits]))
                    ratios = delay(gaps)
                for m, (j, scores) in enumerate(zip(hits, values)):
                    row = [left[i][0], right[b_rows[j]][0], i, b_rows[j], *scores]
                    if delay is not None:
                        row.extend((gaps[m], ratios[m], scores[2]*ratios[m]))
                    if feather:
                        rows.append(row)
                    else:
                        writer.writerow(row)
            if feather and rows:
                arrow.write_batch(pa.record_batch(list(zip(*rows)), schema=schema))
    stats.update(wall_s=perf_counter() - started, mode=mode, block_size=size,
                 subdivisions=None if mode == 'dot' else subdivisions)
    with atomic_output(settings, 'w') as stream:
        stream.write(json.dumps(stats, indent=2) + '\n')
