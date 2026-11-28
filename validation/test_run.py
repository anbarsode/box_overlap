"""Verify CSV jobs end to end, bounded samples, and original event names.

Run in gw: python validation/test_run.py. Expected integrals use the independent
exhaustive NumPy reference, not the pair finder or calculator under test.
"""
from pathlib import Path
import csv
import json
import os
import sys
import tempfile
import weakref
from unittest.mock import patch

for setting in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(setting, '1')
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bo import load_event_boxes
from bo.run import main
from test_overlap import reference_event


def test_saved_jobs():
    rng = np.random.default_rng(739)
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        samples, boxes = folder / 'samples', folder / 'boxes'
        samples.mkdir()
        names = ['event-7', 'event-10', 'event-8', 'event-9', 'event-11', 'isolated']
        catalogue = folder / 'posteriors.csv'
        entries = []
        for number, name in enumerate(names):
            # Intersections among the first five; the last is wholly isolated.
            offset = .2 * number if number < 5 else 30.
            path = samples / f'{name}.npy'
            np.save(path, rng.normal(size=(1200, 5)) + offset)
            entries.append((name, path.relative_to(folder)))
        with catalogue.open('w', newline='') as output:
            writer = csv.writer(output)
            writer.writerow(['event_name', 'posterior_path'])
            writer.writerows(entries)
        box_list = folder / 'boxes.csv'
        real_load, references, peak = np.load, [], 0
        def track_load(*args, **kwargs):
            nonlocal peak
            assert kwargs['mmap_mode'] == 'r'
            array = real_load(*args, **kwargs)
            references.append(weakref.ref(array))
            peak = max(peak, sum(ref() is not None for ref in references))
            return array
        with patch('bo.priors.np.load', side_effect=track_load):
            main(['boxes', '--input', str(catalogue), '--output', str(box_list),
                  '--outdir', str(boxes), '--n-centers', '2', '3',
                  '--ntrial', '2', '3', '--sort-dimensions', '2', '1', '--seed', '95'])
        assert peak == 1 and all(ref() is None for ref in references)
        with box_list.open(newline='') as source:
            rows = list(csv.DictReader(source))
        assert [row['event_name'] for row in rows] == names
        assert [Path(row['posterior_path']) for row in rows] == [folder / p for _, p in entries]
        events = [load_event_boxes(row['box_path'], (2, 1)) for row in rows]
        expected_pairs, expected_values = [], []
        for i in range(len(events)):
            for j in range(i + 1, len(events)):
                value = reference_event(events[i], events[j])
                if value > 0:
                    expected_pairs.append((names[i], names[j]))
                    expected_values.append(value)
        assert len(expected_pairs) > 0
        for levels in (0, 1, 2, 3):
            output = folder / f'overlap_{levels}.csv'
            # Pair calculations need only the box catalogue and its products.
            with patch('bo.priors.np.load', side_effect=AssertionError('Unexpected sample loading')):
                main(['overlaps', '--event-list', str(box_list), '--output-file', str(output),
                      '--sort-dimensions', '2', '1', '--subdivisions', '0', str(levels),
                      '--cache-events', '--hits-only'])
            with output.open(newline='') as source:
                pairs = list(csv.DictReader(source))
            assert [(row['event1'], row['event2']) for row in pairs] == expected_pairs
            np.testing.assert_allclose([float(row['BO']) for row in pairs], expected_values,
                                       rtol=1e-12)
            stats = json.loads(output.with_suffix('.settings.json').read_text())
            assert stats['pairs'] == len(names)*(len(names) - 1)//2
            assert stats['hits'] == len(expected_pairs)
    print('CSV jobs passed: one sample map, saved-box-only overlap and exact named pairs')


if __name__ == '__main__':
    test_saved_jobs()
