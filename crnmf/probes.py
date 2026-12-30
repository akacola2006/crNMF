"""Deterministic identification of the worst post-pulse residual on a subspace.

X and Y denote matched displacement and residual columns in the derivation.
The public API takes one pair per ROW. The horizon and the coordinate metric
are fixed upstream. This module does not infer the effect of an intervention
from an observational time series. See docs/probes_ja.md.
"""
import numpy as np


def _norm(m):
    return float(np.linalg.norm(m, 2)) if m.size else 0.


def _rows(data, key, d=None):
    a = np.asarray(data[key])
    if a.dtype.kind not in 'iuf' or a.ndim != 2 or not a.size or not np.isfinite(a).all():
        raise ValueError(f'{key} must be a finite nonempty real matrix')
    if d is not None and a.shape[1] != d:
        raise ValueError(f'{key} must have {d} columns')
    return np.asarray(a, float)


def _number(x, name):
    if (isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating))
            or not np.isfinite(x) or x < 0):
        raise ValueError(f'{name} must be a finite nonnegative number')
    return float(x)


def _span(a):
    u, s, _ = np.linalg.svd(a, full_matrices=False)
    return u[:, s > (1.e-12 * s[0] if len(s) else 0.)]


def _target(data, d):
    """Return dimension, projector action and diagonal. Avoid an ambient identity."""
    if 'target' not in data:
        q = _span(_rows(data, 'current', d).T) if 'current' in data else np.empty((d, 0))
        return d - q.shape[1], lambda a: a - q @ (q.T @ a), 1. - (q*q).sum(1)
    z = _span(_rows(data, 'target', d).T)
    if 'current' in data and z.shape[1]:
        c = _span(_rows(data, 'current', d).T)
        m = c.T @ z
        _, sv, vt = np.linalg.svd(m, full_matrices=m.shape[0] < m.shape[1])
        z = z @ vt[int((sv > 1.e-12).sum()):].T
    return z.shape[1], lambda a: z @ (z.T @ a), (z*z).sum(1)


def _geometry(u, k, project, diagonal):
    # Effective target directions are the left singular vectors of P_target U.
    # Any remaining target direction is orthogonal to every measured pulse.
    w, s, _ = np.linalg.svd(project(u), full_matrices=False)
    w = w[:, :min(k, int((s > 1.e-12).sum()))]
    # Restore target membership before comparing nearly orthogonal subspaces.
    if w.shape[1]:
        w, _ = np.linalg.qr(project(w), mode='reduced')
    gap = w - u @ (u.T @ w)
    if w.shape[1]:
        _, angles, vt = np.linalg.svd(gap, full_matrices=False)
        covered = int((angles < 1.e-10).sum())
        w = w @ vt.T
    else:
        covered = 0
    if w.shape[1] < k:
        e = np.zeros(len(diagonal))
        e[np.argmax(diagonal - (w*w).sum(1))] = 1.
        v = project(e) - w @ (w.T @ e)
        v /= np.linalg.norm(v)
        return w, 1., covered, v
    return w, float(angles[0]), covered, w[:, 0] if angles[0] > 1.e-10 else None


def analyze(data, options=None):
    """Bound ||T restricted to target||_2 for ||T||_2<=B and ||TX-Y||_2<=eta.

    Required arrays are pulses [probe, input], residuals [probe, output].
    target optionally spans the subspace by rows. current optionally restricts
    that span to directions invisible to the known instantaneous readout.
    norm_bound is mandatory and must be justified independently of these data.
    """
    options = {} if options is None else dict(options)
    if set(options) - {'norm_bound', 'error_bound', 'limit'}:
        raise ValueError('unknown probe option')
    b = _number(options.get('norm_bound'), 'norm_bound')
    eta = _number(options.get('error_bound', 0.), 'error_bound')
    limit = _number(options.get('limit', .25), 'limit')
    x = _rows(data, 'pulses').T
    y = _rows(data, 'residuals').T
    d, n = x.shape
    if y.shape[1] != n:
        raise ValueError('each pulse must have one matched residual')
    k, project, diag = _target(data, d)
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    r = int((s > s[0] * 1.e-12).sum())
    u, v = u[:, :r], vt[:r].T
    out = dict(analysis='probes', n_probes=n, input_dim=d, output_dim=y.shape[0],
               probe_rank=r, target_dim=k, current_restricted='current' in data,
               norm_bound=b, error_bound=eta, limit=limit, decision='indeterminate',
               lower=None, upper=None, compatibility='unverified', suggested_direction=None,
               covered_dim=None, uncovered_norm=None)
    # A concrete feasible extension proves compatibility. A failed witness is
    # NOT an infeasibility test. A separate necessary inequality is used below.
    coef = (y @ v) / s[:r]
    a, values, h = np.linalg.svd(coef, full_matrices=False)
    trial = (a * np.minimum(values, b)) @ h
    witness_error = _norm(y - trial @ (u.T @ x))
    yn = _norm(y)
    tol = 1.e-10 * max(yn, b * s[0], eta, np.finfo(float).tiny)
    min_error = max(0., yn - b*s[0],
                    _norm(y - (y @ v) @ v.T) - b*_norm(x - (x @ v) @ v.T),
                    float(np.max(np.linalg.norm(y, axis=0) - b*np.linalg.norm(x, axis=0))))
    if r:
        min_error = max(min_error, (values[0] - b)*s[r-1])
    out.update(witness_error=witness_error, error_lower_bound=float(min_error))
    if min_error > eta + tol:
        out.update(compatibility='incompatible', decision='incompatible')
        return out
    if witness_error <= eta + tol:
        out['compatibility'] = 'witness'
    if not k:
        out.update(decision='no_target', covered_dim=0)
        return out
    w, gap, covered, next_v = _geometry(u, k, project, diag)
    out.update(covered_dim=covered, uncovered_norm=gap,
               suggested_direction=None if next_v is None else next_v.tolist())
    # On observed directions, errors amplify by inverse singular values.
    # Orthogonal directions compete for the SAME output norm budget.
    delta = eta / s[r-1] if r else 0.
    floor = max(0., float(values[-1]) - delta) if r >= y.shape[0] else 0.
    spare = np.sqrt(max(0., b*b - floor*floor))
    lo, hi = 0., b
    if w.shape[1]:
        proj = u.T @ w
        pred = coef @ proj
        noise = eta * _norm(proj / s[:r, None])
        if w.shape[1] == k:
            hi = min(b, _norm(pred) + noise + spare*gap)
        # Probe the leading output direction on all, then covered directions.
        # Recompute the actual orthogonal gap even on near-covered directions.
        for start in {0, w.shape[1] - covered}:
            if start == w.shape[1]:
                continue
            left, gain, right = np.linalg.svd(pred[:, start:], full_matrices=False)
            e, f = left[:, 0], right[0]
            model = proj[:, start:] @ f
            miss = np.linalg.norm(w[:, start:] @ f - u @ model)
            known = max(0., np.linalg.norm(e @ coef) - delta)
            radius = np.sqrt(max(0., b*b - known*known))
            lo = max(lo, gain[0] - eta*np.linalg.norm(model/s[:r]) - radius*miss)
    # A second lower bound bypasses nearly singular reconstruction entirely.
    xp = project(x)
    if _norm(xp) > 0:
        lo = max(lo, (yn - eta - b*_norm(x - xp)) / _norm(xp))
    numeric = 1.e-9 * max(b, limit, np.finfo(float).tiny)
    if lo > hi + numeric or not np.isfinite([lo, hi, delta]).all():
        out.update(compatibility='unverified', warning='ill-conditioned bounds')
        return out
    out.update(lower=float(min(lo, hi)), upper=float(hi),
               error_amplification=float(1./s[r-1]) if r else None)
    if out['compatibility'] == 'witness':
        if hi < limit - numeric:
            out['decision'] = 'below_limit'
        elif lo > limit + numeric:
            out['decision'] = 'above_limit'
    return out


def compare(before, after, options, margin):
    """Enclose change in worst residual under a common metric and horizon."""
    margin = _number(margin, 'margin')
    for key in ('current', 'target'):
        if (key in before) != (key in after) or (
                key in before and not np.array_equal(before[key], after[key])):
            raise ValueError(f'use the same {key} definition in both conditions')
    pre, post = analyze(before, options), analyze(after, options)
    if any(pre[f] != post[f] for f in ('input_dim','output_dim')):
        raise ValueError('initial and residual dimensions must match across conditions')
    out = dict(analysis='probe_change', before=pre, after=post, margin=margin,
               lower=None, upper=None, decision='indeterminate')
    if any(r['compatibility'] != 'witness' or r['lower'] is None for r in (pre, post)):
        return out
    lower, upper = post['lower'] - pre['upper'], post['upper'] - pre['lower']
    out.update(lower=lower, upper=upper)
    tol = 1.e-9 * max(pre['norm_bound'], margin, np.finfo(float).tiny)
    if lower > margin + tol:
        out['decision'] = 'larger_residual'
    elif upper < -margin - tol:
        out['decision'] = 'smaller_residual'
    elif max(abs(lower), abs(upper)) < margin - tol:
        out['decision'] = 'within_margin'
    return out
