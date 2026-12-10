"""Estimate the lensed to unlensed delay density ratio on a shared grid."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import correlate

from .priors import read_samples

YEAR = 365.25 * 86400


def poisson_delay_pdf(delay, duration):
    """Absolute difference density of two uniform times on a window of length T."""
    delay = np.asarray(delay)
    return np.where(delay >= 0, 2*np.maximum(1 - delay/duration, 0)/duration, 0)


def empirical_delay_pdf(arrivals, bins=4096, sigma=2.):
    """Autocorrelate a normalized, piecewise-constant arrival density."""
    if len(arrivals) < 2 or not np.isfinite(arrivals).all() or np.ptp(arrivals) <= 0:
        raise ValueError('Arrival times must be finite and span a positive interval')
    counts, edges = np.histogram(arrivals, bins=bins)
    width = (edges[-1] - edges[0])/bins
    weights = gaussian_filter1d(counts.astype(float), sigma)
    weights /= weights.sum()
    ac = correlate(weights, weights, method='fft')[bins - 1:]
    lags = np.arange(bins + 1)*width
    density = np.r_[2*np.maximum(ac, 0)/width, 0.]

    def evaluate(delay):
        return np.interp(delay, lags, density, left=0., right=0.)

    return evaluate


def delay_ratio(lensed, unlensed=None, poisson_unlensed=None, bins=96, sigma=1.):
    """Return the ratio of regularized delay probabilities within each shared bin."""
    if (unlensed is None) == (poisson_unlensed is None):
        raise ValueError('Supply one of the unlensed arrival catalogue and Poisson duration')
    log_delay = read_samples(lensed, ('log10_deltaT',))[:, 0]
    if len(log_delay) < 2 or not np.isfinite(log_delay).all() or np.ptp(log_delay) <= 0:
        raise ValueError('Lensed log delays must be finite and span a positive interval')

    # Convert the background PDF to bin probabilities below. A Poisson model
    # has no sample count, so give it the same count as the lensed catalogue.
    if poisson_unlensed is not None:
        duration = poisson_unlensed * YEAR
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError('Poisson observing duration must be finite and positive')
        background_count = len(log_delay)
        grid = np.array([0., duration])
        pdf = poisson_delay_pdf(grid, duration)
    else:
        arrivals = read_samples(unlensed, ('geocent_time',))[:, 0]
        empirical = empirical_delay_pdf(arrivals)
        duration = np.ptp(arrivals)
        background_count = len(arrivals)
        grid = np.linspace(0, duration, 4097)
        pdf = empirical(grid)

    # Keep the lensed log-bin resolution over the sampled range. Add a bin
    # down to zero and extend the grid if the background has a longer range.
    log_edges = np.linspace(log_delay.min(), log_delay.max(), bins + 1)
    counts = gaussian_filter1d(np.histogram(log_delay, bins=log_edges)[0].astype(float), sigma)
    extra = 0
    if np.log10(duration) > log_edges[-1]:
        log_span = np.log10(duration) - log_edges[-1]
        extra = int(np.ceil(min(bins, log_span / (log_edges[1] - log_edges[0]))))
        log_edges = np.r_[log_edges, np.linspace(log_edges[-1], np.log10(duration), extra + 1)[1:]]
    edges = np.r_[0., 10**log_edges]
    if not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise ValueError('Lensed log delays do not define a finite increasing grid in seconds')

    # Integrate the piecewise linear background PDF exactly at each bin edge.
    cdf = np.r_[0., np.cumsum(np.diff(grid) * (pdf[1:] + pdf[:-1])/2)]
    x = np.minimum(edges, duration)
    i = np.clip(np.searchsorted(grid, x, side='right') - 1, 0, len(grid) - 2)
    cdf_at_edges = cdf[i] + (x - grid[i]) * (pdf[i] + np.interp(x, grid, pdf))/2
    bg = np.maximum(np.diff(cdf_at_edges), 0)
    bg = 1 + background_count * (bg / bg.sum())
    fg = 1 + np.r_[0., counts, np.zeros(extra)]
    ratios = (fg / fg.sum()) / (bg / bg.sum())

    def evaluate(delay):
        # The outer bins supply the boundary ratio beyond the fitted grid.
        index = np.searchsorted(edges, abs(np.asarray(delay)), side='right') - 1
        return ratios[np.clip(index, 0, len(ratios) - 1)]

    return evaluate
