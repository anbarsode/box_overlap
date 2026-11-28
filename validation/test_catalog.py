"""Check the prior-weighted equations, file round trips and catalogue pair modes."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bo import BoxSet, EventBoxes, load_event_boxes, overlap_1v1, overlap_scores, save_event_boxes
from bo.pair_jobs import block_at, pair_blocks
from bo.overlap import _core, prepare_event
from bo.priors import VERTICES
from bo.run import main


def event(offset):
    """Construct unit-volume boxes of known density with affine intrinsic priors."""
    blocks = tuple(BoxSet(np.full((1, d), offset), np.full((1, d), offset + 1),
                          np.array([.75]), np.ones(1)) for d in (3, 2))
    prior = np.full((1, 2, 9), 2.)
    prior[0, 0] = 1 + offset + np.r_[.5, VERTICES[:, 0]]
    return EventBoxes(blocks, .75**2, prior)


def test_prior_weights(folder):
    a, b = event(0), event(.5)
    path = folder / 'affine.boxes'
    save_event_boxes(path, b)
    restored = load_event_boxes(path, (2, 1))
    np.testing.assert_array_equal(b.prior, restored.prior)
    # The intersection has intrinsic volume 1/8 and sky area 1/4.
    # HL at its center is 1.75 and each HU-weighted posterior integral is 1.5.
    expected_io = .75**2 * 1.75 / (8 * 1.5**2)
    expected_so = .75**2 / (4 * 4 * np.pi)
    expected = (expected_io, expected_so, expected_io*expected_so)
    np.testing.assert_allclose(overlap_scores(a, b), expected, rtol=1e-15)
    np.testing.assert_allclose(overlap_scores(b, a), expected, rtol=1e-15)
    assert overlap_1v1(a, b) == overlap_scores(a, b)[2]
    np.testing.assert_allclose(overlap_scores(a, b, unit_intrinsic=True),
                               (.75**2 / 8, expected_so, .75**2 / 8 * expected_so),
                               rtol=1e-15)

    a.prior[:] = b.prior[:] = 1
    ones = overlap_scores(a, b)
    a.prior = b.prior = None
    assert ones[2] == overlap_1v1(a, b)
    assert ones == overlap_scores(a, b)


def test_unsorted_prior_rows():
    """Sorting raw C++ input rows must carry their corresponding priors."""
    box = event(0.)
    low = np.array([[0., 0., 0.], [.5, 0., 0.]])
    high = np.array([[.5, 1., 1.], [1., 1., 1.]])
    first = BoxSet(low, high, np.array([1., .5]), np.ones(2))
    prior = np.ones((2, 2, 9))
    prior[0, :, :] = [[2.], [3.]]
    prior[1, :, :] = [[5.], [7.]]
    second = box.blocks[1]
    sorted_event = prepare_event(EventBoxes((first, second), .75, prior))
    unsorted = _core().PreparedEvent(first.rows()[::-1], second.rows(), 0, 0, prior[::-1])
    assert overlap_scores(sorted_event, sorted_event) == overlap_scores(unsorted, sorted_event)


def test_pair_modes(folder):
    def catalogue(filename, names):
        path = folder / filename
        with path.open('w') as output:
            writer = csv.writer(output)
            writer.writerow(['event_name', 'box_path'])
            for i, name in enumerate(names):
                box_path = folder / f'{name}.boxes'
                save_event_boxes(box_path, event(i*.6))
                writer.writerow([name, box_path.name])
        return str(path)

    left = catalogue('left.csv', 'abc')
    right = catalogue('right.csv', 'def')
    output = folder / 'scores.csv'

    def pairs(*options):
        main(['overlaps', '--output-file', str(output), *options])
        with output.open() as source:
            return {(row['event1'], row['event2']) for row in csv.DictReader(source)}

    assert pairs('--event', str(folder / 'a.boxes'), '--event-2', str(folder / 'd.boxes')) == {
        ('a', 'd')}
    assert pairs('--event', str(folder / 'a.boxes'), '--event-list', right) == {
        ('a', n) for n in 'def'}
    lists = ('--event-list-1', left, '--event-list-2', right)
    assert pairs(*lists, '--pairing-mode', 'dot') == set(zip('abc', 'def'))
    assert pairs(*lists, '--pairing-mode', 'cross', '--cache-events') == {
        (a, b) for a in 'abc' for b in 'def'}
    assert pairs(*lists, '--index', '1') == {('b', n) for n in 'def'}
    within = ('--event-list', left)
    expected = {('a', 'b'), ('a', 'c'), ('b', 'c')}
    assert pairs(*within) == expected
    original = output.read_bytes()
    assert pairs(*within, '--cache-events') == expected
    assert output.read_bytes() == original
    assert pairs(*within, '--cache-events', '--hits-only') == {('a', 'b'), ('b', 'c')}
    assert pairs(*within, '--index', '1', '--pairing-mode', 'cross') == {('b', 'c')}
    plan = folder / 'plan.csv'
    main(['create-pair-blocks', *within, '--block-size', '2', '--output-file', str(plan)])
    assert len(plan.with_suffix('.inputs').read_text().splitlines()) == 3
    blocks = [pairs(*within, '--block-size', '2', '--block-index', str(i), '--cache-events')
              for i in range(3)]
    assert set.union(*blocks) == expected and sum(map(len, blocks)) == len(expected)
    for i, block in enumerate(pair_blocks(26, 4)):
        assert block_at(26, 4, i) == block
    try:
        pairs(*within, '--pairing-mode', 'cross')
    except ValueError as error:
        assert 'requires --index or --block-index' in str(error)
    else:
        raise AssertionError('Unindexed one-list cross pairing was accepted')


if __name__ == '__main__':
    with TemporaryDirectory() as temporary:
        folder = Path(temporary)
        test_prior_weights(folder)
        test_pair_modes(folder)
    test_unsorted_prior_rows()
    print('Prior weights and catalogue pair modes passed')
