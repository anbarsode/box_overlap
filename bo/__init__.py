"""Disjoint probability boxes, indexed pair finding, and weighted C++ overlaps."""

import os

# Set thread defaults before loading NumPy, Arrow or SciPy.
for setting in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(setting, '1')


_BOX_API = {
    'BoxSet',
    'BoxTrials',
    'EventBoxes',
    'load_event_boxes',
    'make_box_trials',
    'make_boxes',
    'make_event_boxes',
    'pick_centers',
    'save_event_boxes',
}
_OVERLAP_API = {
    'find_paired',
    'overlap_paired',
    'overlap_scores',
    'build_index',
    'find_1vN',
    'find_NvN',
    'find_NvN_batches',
    'find_candidate_1vN',
    'overlap_1v1',
    'overlap_1vN',
    'overlap_NvN',
    'overlap_NvN_pairs',
    'partition_bounds',
    'prepare_event',
    'prepare_events',
}
__all__ = sorted(_BOX_API | _OVERLAP_API)


def __getattr__(name):
    """Load the numerical library only when its public API is requested."""
    from importlib import import_module

    if name not in _BOX_API | _OVERLAP_API:
        raise AttributeError(f'{__name__!r} has no attribute {name!r}')
    module = '.event_boxes' if name in _BOX_API else '.overlap'
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value
