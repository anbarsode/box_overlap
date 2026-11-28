"""Time-delay prior ratio for two arrival times, in seconds."""
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import correlate

from .priors import read_samples

YEAR = 365.25 * 86400


def poisson_delay_pdf(delay, duration):
    """Absolute difference density for events uniform over a duration in seconds."""
    delay = np.asarray(delay)
    return np.where(delay >= 0, 2*np.maximum(1 - delay/duration, 0)/duration, 0)


def empirical_delay_pdf(arrivals, bins=4096, sigma=2.):
    """Autocorrelate a normalized arrival histogram to get the delay density."""
    if np.ptp(arrivals) <= 0:
        raise ValueError('Arrival times must span a nonzero interval')
    counts, edges = np.histogram(arrivals, bins=bins)
    width = (edges[-1] - edges[0])/bins
    weights = gaussian_filter1d(counts.astype(float), sigma)
    weights /= weights.sum()
    ac = correlate(weights, weights, method='fft')[bins - 1:]
    lags = np.arange(bins + 1)*width
    density = np.r_[2*np.maximum(ac, 0)/width, 0.]

    def evaluate(delay):
        # This is the exact linear interpolation for a piecewise-constant arrival PDF.
        return np.interp(delay, lags, density, left=0., right=0.)

    return evaluate


def delay_ratio(lensed, unlensed=None, poisson_unlensed=None, bins=96, sigma=1.):
    """Fit RLU from a lensed log-delay sample and an unlensed arrival model.

    Supply either unlensed arrival samples (default) or the duration in years
    for a homogeneous Poisson process observed over a fixed interval.
    """
    if poisson_unlensed is not None:
        if not np.isfinite(poisson_unlensed) or poisson_unlensed <= 0:
            raise ValueError('--poisson_unlensed must be a positive duration in years')

        duration = poisson_unlensed*YEAR

        def background(delay):
            return poisson_delay_pdf(delay, duration)
    else:
        if unlensed is None:
            raise ValueError('Empirical RLU requires --unlensed-arrival-prior')
        arrival = read_samples(Path(unlensed), ('geocent_time',))[:, 0]
        duration = np.ptp(arrival)
        background = empirical_delay_pdf(arrival)

    log_delay = read_samples(Path(lensed), ('log10_deltaT',))[:, 0]
    lower, upper = log_delay.min(), log_delay.max()
    if upper <= lower:
        raise ValueError('Lensed log delays must span a nonzero interval')
    width = (upper - lower)/bins
    # Keep the fitted grid resolution and cover the full observable delay
    # range. Long delays can then use the smoothed tail or the histogram floor.
    extension = max(0, int(np.ceil((np.log10(duration) - upper)/width)))
    edges = np.linspace(lower, upper + extension*width, bins + extension + 1)
    counts = np.histogram(log_delay, bins=edges)[0]
    centers = (edges[1:] + edges[:-1])/2
    counts = gaussian_filter1d(counts.astype(float), sigma) + 1
    density = counts/(counts.sum() * (edges[1] - edges[0]))

    def evaluate(delay):
        # Convert the lensed PDF to density in seconds before taking the ratio.
        delay = np.asarray(delay, dtype=float)
        safe = np.where(delay > 0, delay, 1.)
        log = np.log10(safe)
        foreground = np.interp(log, centers, density)/(safe*np.log(10))
        foreground = np.where((delay > 0) & (log >= edges[0]) & (log <= edges[-1]),
                              foreground, 0.)
        bg = background(delay)
        ratio = np.zeros_like(foreground)
        np.divide(foreground, bg, out=ratio, where=bg > 0)
        return np.where((bg == 0) & (foreground > 0), np.inf, ratio)

    return evaluate
