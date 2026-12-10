"""Interior PE prior in log chirp mass, log mass ratio and effective spin."""
import numpy as np
from scipy.special import roots_legendre

_NODES, _WEIGHTS = roots_legendre(64)


def effective_spin_pdf(q, chi):
    """Convolve the two isotropic uniform-magnitude spin projections."""
    q, chi = np.broadcast_arrays(q, chi)
    a, b = 1/(1 + q), q/(1 + q)
    lo = np.maximum(-1, (chi - a)/b)
    hi = np.maximum(lo, np.minimum(1, (chi + a)/b))
    # Split at the two logarithmic singularities before applying quadrature.
    cuts = np.sort(np.stack([lo, np.clip(0, lo, hi), np.clip(chi/b, lo, hi), hi]), axis=0)
    mid = (cuts[1:] + cuts[:-1])/2
    half = (cuts[1:] - cuts[:-1])/2
    z2 = mid[..., None] + half[..., None]*_NODES
    z1 = (chi[None, ..., None] - b[None, ..., None]*z2)/a[None, ..., None]
    tiny = np.finfo(float).tiny
    log1 = np.log(np.clip(np.abs(z1), tiny, 1))
    log2 = np.log(np.clip(np.abs(z2), tiny, 1))
    density = np.sum(half * ((log1*log2) @ _WEIGHTS), axis=0)/(4*a)
    return np.where(np.abs(chi) < 1, density, 0.)


def intrinsic_pe_prior(log_chirp, log_ratio, chi, spin_max=1.):
    """Return the PE density up to the constant mass-prior normalization."""
    chirp, q = 10**log_chirp, 10**log_ratio
    mass_1 = chirp*(1 + q)**.2/q**.6
    jacobian = np.log(10)**2 * q * mass_1**2
    return jacobian * effective_spin_pdf(q, chi/spin_max)/spin_max


def likelihood_weights(event, params, spin_max=1.):
    """Attach p(box)/pi_PE(center), up to an event-wide constant."""
    block = event.blocks[0]
    center = (block.lower + block.upper)/2
    mass, ratio, spin = (center[:, params.index(key)] for key in
                         ('log10_chirp_mass', 'log10_mass_ratio', 'chi_eff'))
    prior = intrinsic_pe_prior(mass, ratio, spin, spin_max)
    if np.any(~np.isfinite(prior) | (prior <= 0)):
        raise ValueError('Intrinsic box centers must be inside the PE prior')
    density = block.density / prior
    if not np.isfinite(density).all() or np.any(density <= 0):
        raise ValueError('The PE correction produced an invalid intrinsic box density')
    block.density[:] = density
