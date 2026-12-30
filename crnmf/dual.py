"""Relation and carriers, read by one computation and its transpose.

A frame is a table: rows = things that are related (lines, regions, cell types, programs),
columns = what carries the relation (genes, features).

    relation : agreement of row-by-row geometry, from products of two DIFFERENT columns (pairs.py)
    carriers : agreement of column-by-column geometry, from pairs of rows that share NO row
    correspondence : which carrier goes with which row, and with which sign. The first two do not see it (pairs.py)

Both use budgets Q with QN = 0 and diag(Q) = 0. The first makes them blind to declared nuisances N
(always the constant; optionally strata and quality), the second to noise that is independent
between rows. With N = 1 this is the U-centred geometry of 1.1 and the space spanned by its
four-term ratios, and it is the part of the 1.0 budgets that never touches a program's own variance.
"""
from statistics import NormalDist
import zlib
import numpy as np

STATES = ('kept', 'returned', 'left')
UNREADABLE, UNDECIDED = 'unreadable', 'undecided'
NAMES = {('kept', 'kept'): 'stable', ('kept', 'returned'): 'absorbed', ('kept', 'left'): 'carried_over',
         ('returned', 'kept'): 'lapse', ('returned', 'returned'): 'restored', ('returned', 'left'): 'reorganized',
         ('left', 'kept'): 'hidden_loss', ('left', 'returned'): 'apparent_recovery', ('left', 'left'): 'persistent_change'}


class Blind:
    """Projection of symmetric m x m matrices onto {Q : QN = 0, diag Q = 0}, applied through factors A of AA'."""

    def __init__(self, m, nuisance=None, exact=None):
        N = exact if exact is not None else np.ones((m, 1)) if nuisance is None else np.column_stack([np.ones(m), nuisance])
        u, s, _ = np.linalg.svd(N, full_matrices=False)
        self.U = u[:, s > 1e-9 * s[0]]
        self.free = m - self.U.shape[1]
        if self.free * (self.free + 1) // 2 <= m:
            raise ValueError('too few rows for this many nuisance directions')
        self.dense = None
        if m <= 1500:
            P = np.eye(m) - self.U @ self.U.T
            self.dense = np.linalg.pinv(P * P, hermitian=True)
        else:                                                    # Woodbury: P*P = diag(a) + KK'
            q = self.U.shape[1]
            self.a = 1 - 2 * (self.U ** 2).sum(1)
            self.K = (self.U[:, :, None] * self.U[:, None, :]).reshape(m, -1)
            self.C = np.linalg.inv(np.eye(q * q) + self.K.T @ (self.K / self.a[:, None]))

    def clean(self, A):
        return A - self.U @ (self.U.T @ A)

    def solve(self, d):
        if self.dense is not None:
            return self.dense @ d
        y = d / (self.a if d.ndim == 1 else self.a[:, None])
        z = self.K @ (self.C @ (self.K.T @ y))
        return y - z / (self.a if d.ndim == 1 else self.a[:, None])

    def matrix(self, G):
        """Explicit projection, for matrices (..., m, m)."""
        P = np.eye(len(self.U)) - self.U @ self.U.T
        A = P @ G @ P
        return A - (P * (np.einsum('...ii->...i', A) @ np.linalg.pinv(P * P, hermitian=True))[..., None, :]) @ P


def canonical_features(frames, names):
    """Sort by unique feature identities. Both a shared vector and one
    vector per time are supported. A mismatch must be declared separately."""
    if names is None:
        return list(frames)
    keys=np.asarray(names)
    if keys.ndim==1:
        keys=np.broadcast_to(keys,(len(frames),len(keys)))
    if keys.ndim!=2 or len(keys)!=len(frames):
        raise ValueError('feature_names must be one vector or one vector per frame')
    out=[]
    for frame,k in zip(frames,keys):
        k=np.char.strip(k.astype(str))
        if frame.shape[1]!=len(k) or np.any(k=='') or len(np.unique(k))!=len(k):
            raise ValueError('one unique, nonempty feature name per column required')
        idx=np.argsort(k,kind='stable')
        if out and not np.array_equal(k[idx],first):
            raise ValueError('aligned feature names differ, use aligned=False')
        first=k[idx]
        out.append(frame[:,idx])
    return out


def column_folds(p, folds, seed=0, names=None):
    """The same named column falls in the same fold at every time, whatever its position."""
    if names is not None:
        return np.array([zlib.crc32(f'{seed}:{v}'.encode()) for v in names]) % folds
    return np.random.default_rng(seed).permutation(np.arange(p) % folds)


def _ratio(ab, aa, bb):
    ok = (aa > 0) & (bb > 0)
    return np.where(ok, ab / np.sqrt(np.where(ok, aa * bb, 1)), np.nan)


def _jack(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    n = len(v)
    return float(np.sqrt((n - 1) / n * ((v - v.mean()) ** 2).sum())) if n > 2 else np.inf


def _entry(full, parts):
    """full: (ab, aa, bb); parts: the same with one block left out in turn."""
    ab, aa, bb = parts
    s = float(_ratio(np.array(full[0]), np.array(full[1]), np.array(full[2])))
    z = [full[k] / max(_jack(parts[k]), 1e-300) for k in (1, 2)]
    return dict(similarity=s, se=_jack(_ratio(ab, aa, bb)), strength=min(z))


def _row_scale(va, vb):
    """One scale per row, shared by both times, from its mean square at each (relative to that frame).
    A badly measured row then weighs little, and equally little on both sides."""
    v = np.maximum(va / max(va.mean(), 1e-300), vb / max(vb.mean(), 1e-300))
    return np.sqrt(np.maximum(v, 1e-12))


def _noise_scale(Xa, Xb):
    return _row_scale(*(((x - x.mean(1, keepdims=True) - x.mean(0) + x.mean()) ** 2).mean(1) for x in (Xa, Xb)))


def carrier_pairs(n, strata=None, usable=None, most=800, seed=0):
    """Every pair of rows inside a stratum. Two pairs are compared only when they share no row."""
    strata = np.zeros(n, int) if strata is None else np.unique(strata, return_inverse=True)[1]
    ok = np.ones(n, bool) if usable is None else usable
    i, j = np.triu_indices(n, 1)
    k = np.flatnonzero((strata[i] == strata[j]) & ok[i] & ok[j])
    if len(k) > most:
        k = np.sort(np.random.default_rng(seed).choice(k, most, replace=False))
    pr = np.column_stack([i[k], j[k]])
    apart = (pr[:, None, :, None] != pr[None, :, None, :]).all((2, 3))
    if not apart.any():
        raise ValueError('carriers need at least two pairs of rows without a common row')
    return pr, apart


def carrier_similarity(xa, xb, pairs, labels, resample='columns', scale=None):
    """The transpose: agreement of column geometry, disjoint rows on both sides (all such pairs, no random split)."""
    n, p = xa.shape
    pr, apart = pairs
    b, J = Blind(p), int(labels.max()) + 1
    v = np.ones(n) if scale is None else scale ** 2
    w = 1 / np.sqrt(v[pr[:, 0]] + v[pr[:, 1]])
    D = [b.clean((x[pr[:, 0]] - x[pr[:, 1]]).T * w) for x in (xa, xb)]
    sq = [d ** 2 for d in D]
    so = [b.solve(d) for d in sq]
    tot, part = [], []
    for i, j in ((0, 1), (0, 0), (1, 1)):
        if resample == 'columns':
            P = np.array([D[i][labels == f].T @ D[j][labels == f] for f in range(J)])
            H = np.array([sq[i][labels == f].T @ so[j][labels == f] for f in range(J)])
            tot.append(((P.sum(0) ** 2 - H.sum(0)) * apart).sum())
            part.append([(((P.sum(0) - P[f]) ** 2 - (H.sum(0) - H[f])) * apart).sum() for f in range(J)])
        else:
            M = ((D[i].T @ D[j]) ** 2 - sq[i].T @ so[j]) * apart
            tot.append(M.sum())
            rows = [(pr == r).any(1) for r in np.unique(pr)]
            part.append([M[~r][:, ~r].sum() for r in rows])
    return _entry(tot, np.array(part))


# relation and carriers are back where they started: then the link between them decides
LINKS = {'kept': None, 'returned': 'link_lapse', 'reversed': 'reversed', 'left': 'rewired'}


def verdict(relation, carriers, link, link_end=None):
    """One word for one unit. link: state of the correspondence over the whole path, link_end: at the end alone; None if columns
    are not matched. Between two times whose carriers differ there is no link to read, so a path that left is judged at its end."""
    if relation not in STATES:
        return relation
    if carriers not in STATES:
        return 'relation_' + relation
    name = NAMES[relation, carriers]
    if 'left' in (relation, carriers) or link is None:
        return name
    state = link if name == 'stable' else link_end
    return LINKS[state] or name if state in LINKS else UNDECIDED


def judge(path, limit=.8, alpha=.05):
    """path: entries at every later time; the last one is the end point.
    kept      every time is credibly above the limit
    returned  some earlier time is credibly below it (Bonferroni), the end credibly above
    left      the end is credibly below"""
    if any(not e['strength'] > 2.33 or not np.isfinite(e['se']) for e in path):
        return UNREADABLE
    z1 = NormalDist().inv_cdf(1 - alpha)
    above = [e['similarity'] - z1 * e['se'] > limit for e in path]
    z2 = NormalDist().inv_cdf(1 - alpha / max(len(path) - 1, 1))
    below = [e['similarity'] + z2 * e['se'] < limit for e in path[:-1]]
    end = path[-1]
    if end['similarity'] + z1 * end['se'] < -limit:              # only a signed similarity gets there
        return 'reversed'
    if end['similarity'] + z1 * end['se'] < limit:
        return 'left'
    if all(above):
        return 'kept'
    if any(below) and above[-1]:
        return 'returned'
    return UNDECIDED


def outlying(q, strata=None, cut=5.):
    """time x rows: is the quality of this row at this time far from what it should be?  (robust z above cut)
    Compared with the usual level of its stratum and with its own usual level, both over all times and after
    the shift shared by all rows at that time is taken out. So it still works when most of a stratum is
    measured badly at once."""
    q = np.asarray(q, float)
    q = q.reshape(q.shape[0], q.shape[1], -1)
    T, m, _ = q.shape
    strata = np.zeros(m, int) if strata is None else np.asarray(strata)
    floor = 1e-9 + 1e-3 * np.abs(np.median(q, (0, 1)))
    q = q - np.median(q - np.median(q, 0), 1, keepdims=True)

    def far(d):
        return (np.abs(d) / np.maximum(1.4826 * np.median(np.abs(d), (0, 1)), floor) > cut).any(2)
    d = q.copy()
    for s in np.unique(strata):
        d[:, strata == s] -= np.median(q[:, strata == s], (0, 1))
    return far(d) | (far(q - np.median(q, 0)) if T > 2 else False)


def read_unit(frames, *, base=0, end=None, strata=None, quality=None, names=None, aligned=True, folds=12,
              limit=.8, alpha=.05, resample='columns', seed=0):
    """One unit: list over time of rows x columns. quality: time x rows (x covariates), made invisible pair by pair."""
    F = [np.asarray(x, float) for x in frames]
    T, m = len(F), len(F[0])
    if T < 2 or any(x.ndim != 2 or len(x) != m or not np.isfinite(x).all() for x in F):
        raise ValueError('frames must be finite tables with the same rows')
    if aligned and len({x.shape[1] for x in F}) > 1:
        raise ValueError('columns differ between times: pass aligned=False, or name them')
    end = T - 1 if end is None else end
    if not 0 <= base < end < T:
        raise ValueError('need base < end')
    if aligned:
        F=canonical_features(F,names)
    # Default 1.5 grouping, held fixed for inference. Historical split
    # estimators still call column_folds directly with a variable seed.
    seed=0
    if names is not None and not isinstance(names[0], (list, tuple, np.ndarray)):
        names = [names] * T
    if min(x.shape[1] for x in F) < 3:
        raise ValueError('at least three columns are needed to read a relation from different columns')
    from .pairs import compare
    folds = min(folds, min(x.shape[1] for x in F))
    N = None if strata is None else (np.asarray(strata)[:, None] == np.unique(strata)[None, 1:]).astype(float)
    if quality is not None:
        quality = np.asarray(quality, float).reshape(T, m, -1)
    steps = [t for t in range(base + 1, end + 1)]

    def nui(t):
        if quality is None:
            return N
        q = np.column_stack([quality[base], quality[t]])
        q = (q - q.mean(0)) / np.maximum(q.std(0), 1e-12)
        return q if N is None else np.column_stack([N, q])

    def both(t):
        """Relation and correspondence of time t with the start, and the row scale used."""
        A, B, kw = F[base], F[t], dict(nuisance=nui(t), resample=resample, blocks=folds, seed=seed)
        if aligned:
            v = _noise_scale(A, B)
            r = compare(A, B, scale=v, **kw)
            return r['relation'], r['correspondence'], v, r['symmetry']
        v = _row_scale(*(((x - x.mean(1, keepdims=True)) ** 2).mean(1) for x in (A, B)))
        if names is None:
            return compare(A, B, scale=v, aligned=False, **kw)['relation'], None, v, None
        a, b = (np.asarray(names[u]).astype(str) for u in (base, t))
        if len(np.unique(a)) < len(a) or len(np.unique(b)) < len(b):
            raise ValueError('column names must be unique')
        every = np.union1d(a, b)                                 # one axis of names: a gene never meets itself
        Z = [np.zeros((m, len(every))) for _ in range(2)]
        for z, x, n in zip(Z, (A, B), (a, b)):
            z[:, np.searchsorted(every, n)] = x - x.mean(1, keepdims=True)
        same = np.intersect1d(a, b, return_indices=True)
        link = symmetry = None
        if len(same[0]) >= 3 * folds:                            # the link is read where both times have the same carrier
            partial = compare(A[:, same[1]], B[:, same[2]], scale=v, **kw)
            link, symmetry = partial['correspondence'], partial['symmetry']
        return compare(*Z, scale=v, centred=True, **kw)['relation'], link, v, symmetry
    got = {t: both(t) for t in steps}
    scale = {t: v[2] for t, v in got.items()}
    out = dict(steps=steps, relation=[got[t][0] for t in steps])
    out['relation_state'] = judge(out['relation'], limit, alpha)
    out['correspondence'] = [got[t][1] for t in steps] if all(got[t][1] is not None for t in steps) else None
    out['symmetry'] = [got[t][3] for t in steps] if out['correspondence'] else None
    out['symmetry_limit'] = limit**2
    out['carrier_identity']='not_identifiable_from_geometry'
    def combined(which):
        if not out['correspondence']:
            return None,None,None
        link=judge(out['correspondence'][which],limit,alpha/2)
        sym=judge(out['symmetry'][which],limit**2,alpha/2)
        # A low symmetric fraction rules out a stable or reversed link,
        # including a quarter-turn for which the signed part vanishes.
        if sym in ('left','reversed'):
            final='left'
        elif link=='left':
            final='left'
        elif sym=='kept':
            final=link
        elif sym=='returned':
            # At exactly 90 degrees the intermediate normalized symmetric
            # link is undefined. Its absence need not hide a clear return.
            last=judge(out['correspondence'][-1:],limit,alpha/2)
            final='returned' if last=='kept' else last
        elif sym=='unreadable' or link=='unreadable':
            final=UNREADABLE
        else:
            final=UNDECIDED
        return final,link,sym
    out['correspondence_state'],out['symmetric_link_state'],out['symmetry_state']=combined(slice(None))
    out['correspondence_end'],out['symmetric_link_end'],out['symmetry_end']=combined(slice(-1,None))
    lab = None if not aligned else column_folds(F[0].shape[1], folds, seed)
    if aligned:
        try:
            far = np.zeros((T, m), bool) if quality is None else outlying(quality, strata)
            bad = {t: far[base] | far[t] for t in steps}
            out['carriers'] = [carrier_similarity(F[base], F[t], carrier_pairs(m, strata, ~bad[t], seed=seed), lab, resample, scale[t])
                               for t in steps]
            out['rows_set_aside'] = [np.flatnonzero(bad[t]).tolist() for t in steps]
            out['carrier_state'] = judge(out['carriers'], limit, alpha)
        except ValueError as err:
            out['carrier_state'], out['carrier_note'] = UNREADABLE, str(err)
    else:
        out['carrier_state'], out['carrier_note'] = UNREADABLE, 'columns are not matched between times'
    out['verdict'] = verdict(out['relation_state'], out['carrier_state'], out['correspondence_state'], out['correspondence_end'])
    return out
