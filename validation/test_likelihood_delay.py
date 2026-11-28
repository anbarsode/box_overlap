"""Check center likelihood weights and delay densities against independent references."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.integrate import quad

from bo import load_event_boxes, overlap_scores, prepare_event, save_event_boxes
from bo.pe_prior import effective_spin_pdf, intrinsic_pe_prior, likelihood_weights
from bo.priors import PARAMS
from bo.time_delay import empirical_delay_pdf, poisson_delay_pdf
from validation.test_catalog import event


def test_spin_and_mass():
    q, chi = .34, .12
    a, b = 1/(1 + q), q/(1 + q)
    lo, hi = max(-1., (chi-a)/b), min(1., (chi+a)/b)

    def projected(s):
        return np.log(abs(s))*np.log(abs((chi-b*s)/a))/(4*a)

    cuts = [s for s in (0., chi/b) if lo < s < hi]
    expected = quad(projected, lo, hi, points=cuts)[0]
    np.testing.assert_allclose(effective_spin_pdf(q, chi), expected, rtol=6e-4)
    np.testing.assert_allclose(effective_spin_pdf(q, -chi), expected, rtol=6e-4)
    x, y = 1.5, np.log10(q)

    def masses(x, y):
        q = 10**y
        m1 = 10**x*(1 + q)**.2/q**.6
        return np.array([m1, q*m1])

    h = 1e-5
    dx = (masses(x+h, y) - masses(x-h, y))/(2*h)
    dy = (masses(x, y+h) - masses(x, y-h))/(2*h)
    jacobian = np.linalg.det(np.stack([dx, dy], axis=1))
    np.testing.assert_allclose(intrinsic_pe_prior(x, y, chi), jacobian*expected, rtol=6e-4)


def test_likelihood_product():
    a, b = event(0.), event(.25)
    # The synthetic boxes carry constant HU. Rescaling an entire event's
    # intrinsic box density cancels in likelihood IO and leaves SO intact.
    likelihood_weights(a, PARAMS)
    likelihood_weights(b, PARAMS)
    a.arrival_time = 1234567890.123
    with TemporaryDirectory() as folder:
        path = Path(folder) / 'weighted.boxes'
        save_event_boxes(path, a)
        restored = load_event_boxes(path)
    np.testing.assert_array_equal(restored.blocks[0].density, a.blocks[0].density)
    np.testing.assert_array_equal(restored.likelihood, a.likelihood)
    assert restored.arrival_time == a.arrival_time
    actual = overlap_scores(prepare_event(restored, likelihood=True),
                            prepare_event(b, likelihood=True))
    np.testing.assert_allclose(actual, overlap_scores(a, b), rtol=1e-15)


def test_delay_densities():
    # Equal arrival-bin masses give the triangle exactly.
    arrivals = np.r_[0., np.arange(1, 7) + .5, 8.]
    delay = np.linspace(0., 8., 161)
    empirical = empirical_delay_pdf(arrivals, bins=8)
    np.testing.assert_allclose(empirical(delay), poisson_delay_pdf(delay, 8.), atol=1e-15)


if __name__ == '__main__':
    test_spin_and_mass()
    test_likelihood_product()
    test_delay_densities()
    print('PE Jacobian, spin marginal, likelihood boxes and delay densities passed')
