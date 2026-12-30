"""Paired equivalence of externally measured outcomes at predeclared conditions.

One independent unit per row. Inference is joint over means and the fraction
of units within all margins, conditional on the sampled readout and schedule.
The function does not accept a molecular resemblance as evidence of function.
"""
from math import log, sqrt
import numpy as np
from . import __version__
from scipy.stats import beta, t


def _array(x, name):
    z = np.asarray(x)
    if z.dtype.kind not in 'iuf' or not np.isfinite(z).all():
        raise ValueError(name + ' must be finite, real and numeric')
    return z.astype(float)


def _field(x, shape, name):
    z = _array(x, name)
    c, k = shape
    if z.shape == (c,) and k == 1:
        z = z[:, None]
    if z.shape not in ((), (k,), (c, 1), (1, k), (c, k)):
        raise ValueError(name + ' requires a scalar, endpoint vector or condition x endpoint table')
    return np.broadcast_to(z, shape)


def _rate(x, name):
    z = _array(x, name)
    if z.ndim or not 0 < float(z) < 1:
        raise ValueError(name + ' must be strictly between 0 and 1')
    return float(z)


def _lower_count(hits, n, tail):
    return float(beta.ppf(tail, hits, n - hits + 1)) if hits else 0.


def _decision(inside, outside):
    return 'equivalent' if inside else 'different' if outside else 'undetermined'


def analyze(data, options=None):
    """Compare test_output to reference_output, both [unit,condition,endpoint].

    [unit,endpoint] means one condition. unit_ids names independent pairs.
    margin and systematic_error are in units of the paired difference.
    The optional error envelope must bound each unit's bias, not just its mean.
    method='bounded' requires a known range of observed paired differences.
    """
    s = dict(options or {})
    if set(s) - {'alpha', 'required_fraction', 'method'}:
        raise ValueError('unknown function option')
    alpha = _rate(s.get('alpha', .05), 'alpha')
    rho = _rate(s.get('required_fraction', .8), 'required_fraction')
    method = s.get('method', 't')
    if method not in ('t', 'bounded') or not 1.e-12 <= alpha < .5:
        raise ValueError('method must be t or bounded, and 1e-12 <= alpha < .5')
    a = _array(data['reference_output'], 'reference_output')
    b = _array(data['test_output'], 'test_output')
    if a.ndim not in (2, 3) or a.shape != b.shape or not a.size:
        raise ValueError('matched outcome tables [unit,condition,readout] or [unit,readout] required')
    with np.errstate(over='raise', invalid='raise'):
        try:
            d = (b - a) if a.ndim == 3 else (b - a)[:, None, :]
            mu = d.mean(0)
        except FloatingPointError as err:
            raise ValueError('rescale outcome units before inference') from err
    n, c, k = d.shape
    ids = np.asarray(data['unit_ids'])
    if (ids.shape != (n,) or ids.dtype.kind not in 'USiu' or
            len(set(str(v).strip() for v in ids)) != n or
            any(not str(v).strip() for v in ids)):
        raise ValueError('unique independent unit_ids required')
    flag = np.asarray(data.get('independent_units', True))
    if flag.ndim or flag.dtype.kind != 'b':
        raise ValueError('independent_units must be a boolean')
    shape = (c, k)
    e = _field(data.get('systematic_error', 0.), shape, 'systematic_error')
    if (e < 0).any():
        raise ValueError('systematic_error must be nonnegative')
    margin = None
    if 'margin' in data:
        margin = _field(data['margin'], shape, 'margin')
        if (margin <= 0).any():
            raise ValueError('pre-specified margins must be strictly positive')
    if method == 'bounded':
        limits = _array(data.get('difference_range'), 'difference_range')
        if not limits.ndim or limits.shape[0] != 2:
            raise ValueError('specify known lower and upper difference bounds')
        L, H = [_field(z, shape, 'difference_range') for z in limits]
        if (L >= H).any() or (d < L).any() or (d > H).any():
            raise ValueError('invalid bounds or observed difference outside range')
    out = dict(analysis='function', version=__version__, n=n, conditions=c, endpoints=k,
               alpha=alpha, required_fraction=rho, method=method, independent_units=bool(flag),
               paired_mean=mu.tolist(), lower=None, upper=None, sampling_halfwidth=None,
               systematic_error=e.tolist(), error_declared='systematic_error' in data,
               margin=None if margin is None else margin.tolist(),
               fraction_bounds=None, counts=None, decision='undetermined',
               cancellation_warning=None, mean_component=None,
               mean_decision='undetermined', fraction_decision='undetermined',
               scope='Paired external outputs on the supplied conditions only. Individual agreement '
                     'includes random measurement error. No causal or untested-load inference.')
    if not flag or n < 2:
        out['reason'] = 'independent_pairs_required'
        return out
    # Allocate alpha/2 across all mean intervals and alpha/2 across two
    # exact one-sided proportion bounds. Correlation across endpoints is allowed.
    tail = alpha / (4 * c * k)
    if method == 't':
        width = d.std(0, ddof=1) * t.isf(tail, n-1) / sqrt(n)
        lo, hi = mu - width, mu + width
    else:
        width = (H-L) * sqrt(log(1./tail)/(2*n))
        lo, hi = np.maximum(mu-width, L), np.minimum(mu+width, H)
        out['difference_range'] = [L.tolist(), H.tolist()]
    lo, hi = lo - e, hi + e
    if not np.isfinite([lo, hi, width]).all():
        raise ValueError('rescale outcomes and error bounds before inference')
    out.update(lower=lo.tolist(), upper=hi.tolist(), sampling_halfwidth=width.tolist())
    if margin is None:
        out['reason'] = 'margin_required'
        return out
    # Use strict inequalities and leave numerical boundary ties unresolved.
    scale = np.maximum.reduce([margin, np.abs(lo), np.abs(hi)])
    tol = 32 * np.finfo(float).eps * scale
    inside = ((lo > -margin+tol) & (hi < margin-tol))
    outside = ((lo > margin+tol) | (hi < -margin-tol))
    md = _decision(inside.all(), outside.any())
    tol = 32 * np.finfo(float).eps * margin
    yes = int((np.abs(d)+e < margin-tol).all((1,2)).sum())
    no = int((np.abs(d)-e > margin+tol).any((1,2)).sum())
    low = _lower_count(yes, n, alpha/4)
    high = 1.-_lower_count(no, n, alpha/4)
    fd = _decision(low > rho, high < rho)
    final = _decision(md == fd == 'equivalent', 'different' in (md, fd))
    out.update(counts=dict(within=yes, outside=no, unresolved=n-yes-no),
               fraction_bounds=[low,high], mean_decision=md, fraction_decision=fd,
               decision=final, cancellation_warning=md=='equivalent' and fd=='different',
               mean_component=np.where(inside,'within',np.where(outside,'outside','unresolved')).tolist())
    return out
