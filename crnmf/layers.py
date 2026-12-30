"""What kind of change is it?  Four numbers from two sets of repeated tables, pooled over independent units.

axes.structure of 1.4 answers "is it the same table"; parts that are exchanged while the relation stays, a pure change of size,
a reversal and a new relation all come out as 'different'.  Here they are told apart:

    relation        rows against rows          <XX', YY'>
    carriers        columns against columns    <X'X, Y'Y> = ||XY'||^2
    correspondence  the signed link of both    <XX', XY'>   (+1 same, -1 reversed, never beyond)
    amplitude       size                       (||YY'|| / ||XX'||)^(1/2)

Every product pairs DIFFERENT assays (r != s), so noise that is independent between assays drops out on average.  The self
terms <X'X, X'X> still hold the noise of the column geometry; it is known from the spread between assays and is taken out in
closed form.  No split of genes, no random choice."""
import numpy as np
from scipy.stats import t as student

NAMES = {'same': '同じ', 'rescaled': '大きさが変化、正規化した形は許容範囲内', 'inverted': '対応が反転した（行と列の幾何は許容範囲内）', 'rewired': '対応の一部が変わった（行と列の幾何は許容範囲内）',
         'carried_over': '行の関係は許容範囲内、列の幾何が変化（担い手の交代は未確認）', 'relation_changed': '関係が変わった', 'undetermined': '保留'}


def moments(x, y):
    """x, y: [unit, assay, row, column]; row and column means are removed here. Per unit: aa, bb (relation norms), ca, cb (carrier norms), relation, carriers, ax, bx.
    The relation lives in {Q : Q1 = 0, diag Q = 0}: what two unrelated tables share by having rows at all is not counted."""
    x, y = (v - v.mean(-1, keepdims=True) - v.mean(-2, keepdims=True) + v.mean((-2, -1), keepdims=True) for v in (x, y))
    n, R, m, p = x.shape
    if R < 2:
        raise ValueError('two assays per unit are needed')
    free = max(m - 1, 1)
    pairs = [(r, s) for r in range(R) for s in range(R) if r != s]
    P = np.eye(m) - 1 / m
    S = np.linalg.pinv(P * P, hermitian=True) if m > 3 else np.zeros((m, m))   # three rows or fewer: the plain geometry
    M, rank = S * P, (m if m > 3 else 0)
    diag = lambda g: np.einsum('...ii->...i', g)
    c = (R - 1) * free / ((R - 1) * free + 2)                              # a squared variance estimate runs high by 1/c

    def own(v):
        """E<X'X, X'X> over two assays is ||H + N||^2, N = (m-1) Q D Q: D the columns' noise variances (from the spread between
        assays), Q the removal of row means. The same for the diagonal that the projection takes away."""
        T, d2 = np.zeros((2, n))
        for r, s in pairs:
            g = v[:, r] @ v[:, s].swapaxes(1, 2)
            d = diag(g)
            T += (g ** 2).sum((1, 2)) / len(pairs)
            d2 += np.einsum('nk,kl,nl->n', d, S, d) / len(pairs)
        z = v.mean(1)
        V = ((v - z[:, None]) ** 2).sum((1, 2)) / ((R - 1) * free)
        total = V.sum(1, keepdims=True) * p / (p - 1)
        D = (V - total / p ** 2) * p / (p - 2) if p > 2 else V
        cross = free * (D * (z ** 2).sum(1) - free * c * V * D / R).sum(1)
        square = free ** 2 * ((1 - 2 / p) * c * (D ** 2).sum(1) + total[:, 0] ** 2 / p ** 2)
        whole = T - 2 * cross - square
        noise = (2 * (D * np.einsum('nki,kl,nli->ni', z, M, z) - c * D * V * rank / R) + c * D ** 2 * rank).sum(1)
        return whole, whole - (d2 - noise), D

    ca, aa, nx = own(x)
    cb, bb, ny = own(y)
    rel, car, ax, bx = np.zeros((4, n))
    xm, ym = x.mean(1), y.mean(1)
    for r, s in pairs:
        gx, gy = x[:, r] @ x[:, s].swapaxes(1, 2), y[:, r] @ y[:, s].swapaxes(1, 2)
        rel += ((gx * gy).sum((1, 2)) - np.einsum('nk,kl,nl->n', diag(gx), S, diag(gy))) / len(pairs)
        car += ((x[:, r] @ y[:, r].swapaxes(1, 2)) * (x[:, s] @ y[:, s].swapaxes(1, 2))).sum((1, 2)) / len(pairs)
        for v, w, g, noise, out in ((x, ym, gx, nx, ax), (y, xm, gy, ny, bx)):
            rest = [t for t in range(R) if t not in (r, s)]
            last = v[:, rest].mean(1) if rest else v[:, r]                 # a third assay carries the last factor, if there is one
            h = last @ w.swapaxes(1, 2)
            got = (g * h.swapaxes(1, 2)).sum((1, 2))                       # plain geometry: only there is the link bounded by 1
            if not rest:                                                   # two assays: one is used twice, its noise is taken out
                got -= (noise * (v[:, s] * w).sum(1)).sum(1)
            out += got / len(pairs)
    return dict(aa=aa, bb=bb, ca=ca, cb=cb, relation=rel, carriers=car, ax=ax, bx=bx)


def _values(q):
    S = {k: v.sum(-1) for k, v in q.items()}
    ok = np.all([S[k] > 0 for k in ('aa', 'bb', 'ca', 'cb')], axis=0)
    a, b, u, v = (np.where(ok, S[k], 1.) for k in ('aa', 'bb', 'ca', 'cb'))
    f = lambda z: np.where(ok, z, np.nan)
    valid = (S['xx'] > 0) & (S['yy'] > 0)
    denom = np.sqrt(np.where(valid, S['xx']*S['yy'], 1.))
    return dict(signed=np.where(valid, S['xy']/denom, np.nan), relation=f(S['relation'] / np.sqrt(a * b)), carriers=f(S['carriers'] / np.sqrt(u * v)),
                correspondence=f((S['ax'] / u ** .75 / v ** .25 + S['bx'] / v ** .75 / u ** .25) / 2), log_amplitude=f(np.log(v / u) / 4))


def describe(x, y, alpha, limit=.8, margin=.25, slack=0.):
    """Intervals by leaving one unit out; each layer is called only when its whole interval is on one side of the limit.
    slack widens the three similarities for a declared systematic error."""
    if not 0 < limit < 1 or not 0 < margin or not 0 < alpha < 1 or not slack >= 0:
        raise ValueError('invalid layer bounds')
    q = moments(x, y)
    # A fourth moment misses sign changes confined to low-energy modes.
    def centered(u):
        u = u-u.mean(-1, keepdims=True)
        return u-u.mean(-2, keepdims=True)
    x,y = centered(x),centered(y)
    def product(u,v):
        return ((u.sum(1)*v.sum(1)).sum((1,2))-(u*v).sum((1,2,3)))/(u.shape[1]*(u.shape[1]-1))
    q.update(xx=product(x,x), yy=product(y,y), xy=product(x,y))
    n = len(x)
    full = _values(q)
    drop = _values({k: np.array([np.delete(v, i) for i in range(n)]) for k, v in q.items()})
    c = float(student.isf(alpha / 10, n - 1))                              # five layers, two sides
    strength = min(q[k].sum() / max(np.sqrt(n) * q[k].std(ddof=1), 1e-300) for k in ('aa', 'bb'))
    readable = bool(strength > max(c, 3.))                                 # a relation that is itself not seen cannot be kept or lost
    out = {}
    for k, v in full.items():
        d = drop[k]
        se = np.sqrt((n - 1) / n * ((d - d.mean()) ** 2).sum()) if np.isfinite(d).all() else np.inf
        w = c * se + slack
        out[k] = dict(value=float(v) if np.isfinite(v) else None, se=float(se) if np.isfinite(se) else None,
                      interval=[float(v - w), float(v + w)] if np.isfinite(v) and np.isfinite(w) else None)

    def side(k):
        i = out[k]['interval']
        return 'undetermined' if i is None or not readable else 'kept' if i[0] > limit else 'left' if i[1] < limit else 'undetermined'
    state = {k: side(k) for k in ('relation', 'carriers', 'correspondence', 'signed')}
    a, g = out['log_amplitude']['interval'], np.log1p(margin)
    state['amplitude'] = 'undetermined' if a is None else 'kept' if -g < a[0] and a[1] < g else 'left' if a[0] > g or a[1] < -g else 'undetermined'
    c = out['correspondence']['interval']
    kind = 'undetermined'
    if state['relation'] == 'left':
        kind = 'relation_changed'
    elif state['relation'] == 'kept' and state['carriers'] == 'left':
        kind = 'carried_over'
    elif state['relation'] == 'kept' and state['correspondence'] == 'left' and state['carriers'] == 'kept':
        kind = 'inverted' if c[1] < -limit else 'rewired' if c[0] > -limit else 'undetermined'
    elif state['relation'] == 'kept' and state['carriers'] == 'kept' and state['correspondence'] == 'kept' and state['signed'] == 'kept':
        if out['signed']['interval'][0] > 1 - .5*margin**2:
            kind = {'left': 'rescaled', 'kept': 'same', 'undetermined': 'undetermined'}[state['amplitude']]
    if kind == 'inverted' and (out['signed']['interval'] is None or out['signed']['interval'][1] >= -limit):
        kind = 'undetermined'
    return dict(kind=kind, label=NAMES[kind], carrier_identity="not_identifiable_from_geometry", readable=readable, strength=float(strength), state=state, layers=out, limit=limit, amplitude_margin=margin)
