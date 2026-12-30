"""Find one relation that several groups share while different features carry it. Feature identity but not annotation is used.

Input: for every group (cell type, region, assay, species ...) a table of counts, samples x features. The samples (donors,
conditions, times) are common to the groups; the features need not be. A relation is a pattern over the samples.

Search      largest w of   sum_{a != b} sum_{i != j} w_ai w_bj cov(x_ai, x_bj)
            Only products of DIFFERENT groups and DIFFERENT features count. What a feature owes to its own genotype, its own
            leakage or its own error gives nothing. The level that every direction has by noise alone is taken off first.
Reading     two non-negative programmes per group, log(up) - log(down). Sums of counts: pooled cells give the same reading,
            depth cancels, and no feature is read in two groups.
Check       exploratory aligned folds, or another cohort: does the reading of one group follow the
            reading of the others?
Parts       the same or different between groups, corrected for the error of the loadings; what is left when the strongest
            carriers are taken away; what is left when features are poured at random into few bins, other bins in each group
"""
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.optimize import linear_sum_assignment
from scipy.stats import t as student, ttest_ind
from . import __version__

DEFAULT = dict(relations=8, carriers=100, folds=5, repeats=3, alpha=.05, min_count=10., min_share=.75, seed=0,
               bins=(1000, 300, 100, 30), halves=20, lookalikes=200)
LABELS = {'different': '符号付き寄与が非類似', 'same': '符号付き寄与が類似',
          'partly': '閾値をまたぐ', 'reversed': '符号付き寄与が逆方向',
          'leak': '他の群の RNA の混じり込みでも説明できる', 'unread': '部品の異同は読み取れない'}


def _s(v):
    return np.asarray(v).astype(str)


def _out(Z, y):
    """Residuals of least squares on Z."""
    return y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]


def _varimax(L, steps=200):
    """Rotation to loadings that are large or absent."""
    R, last = np.eye(L.shape[1]), 0.
    for _ in range(steps):
        A = L @ R
        u, s, v = np.linalg.svd(L.T @ (A ** 3 - A * (A ** 2).mean(0)))
        R = u @ v
        if s.sum() < last * (1 + 1e-9):
            break
        last = s.sum()
    return R


def _signal(x):
    """The table without the level that each direction over the samples has by noise alone (median of the spectrum)."""
    size = np.linalg.norm(x)
    if not np.isfinite(size) or size < 1.e-10:raise ValueError('no variable features')
    x = x / size
    K = x @ x.T
    l, U = np.linalg.eigh(K)
    on = l > 1e-9
    base = np.median(l[on])
    f = np.where(on, np.sqrt(np.maximum(l - base, 0) / np.where(on, l, 1)), 0.)
    x = (U * f) @ (U.T @ x)
    return x / max(np.sqrt((x ** 2).sum()), 1e-12)


def search(X, ids, K, seed=0):
    """X: standardized tables [samples of the search, features], rows aligned; a missing sample is a row of zeros.
    ids: feature numbers. Returns the loadings of each group [features, K] and the strengths."""
    X = [_signal(x) for x in X]
    G = len(X)
    cut = np.cumsum([0] + [x.shape[1] for x in X])
    same = {}
    for a in range(G):
        for b in range(a + 1, G):
            _, i, j = np.intersect1d(ids[a], ids[b], return_indices=True)
            same[a, b] = i, j, (X[a][:, i] * X[b][:, j]).sum(0)[:, None]

    def mul(w):
        w = w.reshape(cut[-1], -1)
        part = [w[cut[a]:cut[a + 1]] for a in range(G)]
        s = [x @ v for x, v in zip(X, part)]
        S = sum(s)
        out = [x.T @ (S - u) for x, u in zip(X, s)]
        for (a, b), (i, j, d) in same.items():
            out[a][i] -= d * part[b][j]
            out[b][j] -= d * part[a][i]
        return np.concatenate(out)
    n = cut[-1]
    op = LinearOperator((n, n), matvec=lambda w: mul(w)[:, 0], matmat=mul, dtype=float)
    val, vec = eigsh(op, k=K, which='LA', v0=np.random.default_rng(seed).normal(size=n), tol=1e-5)
    o = np.argsort(-val)
    val, vec = np.maximum(val[o], 0), vec[:, o]
    if K > 1:
        vec = vec * np.sqrt(val)
        vec = vec @ _varimax(vec)
        vec = vec[:, np.argsort(-(vec ** 2).sum(0))]
    return [vec[cut[a]:cut[a + 1]] for a in range(G)]


def programmes(W, ids, n_features, m, skip=0):
    """W: loadings of ONE relation, per group. Two non-negative weight vectors per group. A feature serves in one group only:
    the one where it ranks highest. skip: the strongest `skip` of each side are taken away first."""
    rank = np.full((len(W), n_features), np.inf)
    for g, (w, i) in enumerate(zip(W, ids)):
        rank[g, i] = np.argsort(np.argsort(-np.abs(w))) / len(w)
    home = rank.argmin(0)
    out = []
    for g, (w, i) in enumerate(zip(W, ids)):
        mine, sides = home[i] == g, []
        for v in (w, -w):
            k = np.flatnonzero(mine & (v > 0))
            k = k[np.argsort(-v[k])][skip:skip + m]
            side = np.zeros(len(w))
            side[k] = v[k]
            sides.append(side)
        out.append(sides)
    return out


def read(c, mean, up, down):
    """log(up) - log(down), each feature relative to its own mean level."""
    return np.log(c @ (up / mean) + .5 * up.max()) - np.log(c @ (down / mean) + .5 * down.max())


def follow(S, weight, lost=1):
    """S: readings [samples, groups], centred, nan = missing. How well does each group follow the weighted mean of the others?
    lost: degrees of freedom spent on covariates and fold means."""
    G = S.shape[1]
    seen = np.isfinite(S)
    sd = np.sqrt((np.nan_to_num(S) ** 2).sum(0) / np.maximum(seen.sum(0), 1))
    Z = S / np.where(sd > 0, sd, np.nan)
    r, p, n = np.full(G, np.nan), np.ones(G), np.zeros(G, int)
    for a in range(G):
        w = np.where(np.isfinite(Z), weight, 0.)
        w[:, a] = 0
        ok = np.isfinite(Z[:, a]) & (w.sum(1) > 0)
        n[a] = ok.sum()
        df = ok.sum() - lost - 1
        if df < 5:
            continue
        rest = (np.nan_to_num(Z) * w)[ok].sum(1) / np.sqrt((w[ok] ** 2).sum(1))
        r[a] = np.corrcoef(Z[ok, a], rest)[0, 1]
        p[a] = student.sf(r[a] * np.sqrt(df / max(1 - r[a] ** 2, 1e-12)), df)
    return r, p, n


def holm(p):
    p = np.asarray(p, float)
    o, out, last = np.argsort(p, axis=None), np.empty(p.size), 0.
    for k, i in enumerate(o):
        last = max(last, min(1., p.flat[i] * (p.size - k)))
        out[i] = last
    return out.reshape(p.shape)


class Data:
    """Tables of all groups, one numbering for samples and one for features."""

    def __init__(self, tables, samples, features, covariates, o):
        self.groups = [str(g) for g in tables]
        self.samples = np.unique(np.concatenate([_s(samples[g]) for g in tables]))
        kept = []
        self.c, self.y, self.mean, self.at, self.Z = [], [], [], [], []
        for g in tables:
            s, f, c = _s(samples[g]), _s(features[g]), np.asarray(tables[g], float)
            if c.shape != (len(s), len(f)) or len(set(s)) < len(s) or len(set(f)) < len(f):
                raise ValueError('one row per sample and one column per feature, each named once, in every group')
            depth = c.sum(1)
            if not np.isfinite(c).all() or (c < 0).any() or (depth <= 0).any():
                raise ValueError('counts must be finite, not negative, and no sample may be empty')
            k = np.flatnonzero((c >= o['min_count']).mean(0) >= o['min_share'])
            if len(k) < 50:
                raise ValueError(f'fewer than 50 readable features in group {g}')
            c = c[:, k]
            z = np.ones((len(s), 1))
            if covariates is not None and covariates.get(g) is not None:
                u = np.asarray(covariates[g], float).reshape(len(s), -1)
                if not np.isfinite(u).all():
                    raise ValueError('covariates must be finite')
                z = np.column_stack([z, (u - u.mean(0)) / np.maximum(u.std(0), 1e-12)])
            kept.append(f[k])
            self.c.append(c), self.y.append(np.log((c + .5) / depth[:, None])), self.Z.append(z)
            self.mean.append(np.maximum((c / depth[:, None]).mean(0), 1e-15))
            self.at.append(np.searchsorted(self.samples, s))
        self.features = np.unique(np.concatenate(kept))
        self.ids = [np.searchsorted(self.features, f) for f in kept]
        if len(self.c) < 2 or len(self.samples) < 12:
            raise ValueError('at least two groups and twelve samples are needed')

    def scaled(self, rows):
        """Standardized residuals of the samples `rows` (boolean), aligned over all samples."""
        out = []
        for y, at, z in zip(self.y, self.at, self.Z):
            k = np.flatnonzero(rows[at])
            if len(k) < z.shape[1] + 5:
                raise ValueError('too few samples of a group')
            r = _out(z[k], y[k])
            sd = np.sqrt((r ** 2).sum(0) / (len(k) - np.linalg.matrix_rank(z[k])))
            x = np.zeros((len(rows), y.shape[1]))
            x[at[k]] = r / np.maximum(sd + np.quantile(sd, .25),1.e-12)
            out.append(x)
        return out

    def readings(self, P, rows):
        S = np.full((len(self.samples), len(self.c)), np.nan)
        for g, (c, m, at, (up, down)) in enumerate(zip(self.c, self.mean, self.at, P)):
            i = np.flatnonzero(rows[at])
            if (up > 0).any() and (down > 0).any() and len(i):
                S[at[i], g] = read(c[i], m, up, down)
        return S

    def clean(self, S, fold=None):
        """Covariates and fold means out of the readings; how many degrees of freedom that took."""
        out, lost = np.full_like(S, np.nan), 1
        for g, (at, z) in enumerate(zip(self.at, self.Z)):
            v = S[at, g]
            i = np.flatnonzero(np.isfinite(v))
            q = z[i]
            if fold is not None:
                q = np.column_stack([q[:, 1:], (fold[at[i], None] == np.unique(fold)).astype(float)])
            if len(i) > q.shape[1] + 4:
                out[at[i], g] = _out(q, v[i])
                lost = max(lost, np.linalg.matrix_rank(q))
        return out, lost


def _folds(n, k, rng):
    return rng.permutation(np.arange(n) % k)


def _norms(W):
    return np.array([np.linalg.norm(w, axis=0) for w in W])


def _match(A, B):
    """Relations of B in the order and with the sign of A."""
    a, b = np.concatenate(A), np.concatenate(B)
    s = (a / np.maximum(np.linalg.norm(a, axis=0), 1e-12)).T @ (b / np.maximum(np.linalg.norm(b, axis=0), 1e-12))
    j = linear_sum_assignment(-np.abs(s))[1]
    sign = np.where(s[np.arange(len(j)), j] < 0, -1., 1.)
    return [v[:, j] * sign for v in B]


def _bin(d, B, rng):
    """Every group pours its features at random into B bins of its own."""
    out = []
    for c in d.c:
        order = rng.permutation(c.shape[1]) % min(B, c.shape[1])
        M = np.zeros((c.shape[1], order.max() + 1))
        M[np.arange(c.shape[1]), order] = 1
        b = c @ M
        out.append(np.log((b + .5) / c.sum(1)[:, None]))
    return out


def _coarse(d, target, y, train, test):
    """Readings of the samples `test` with loadings of the bins on `target`, learned in the samples `train`."""
    S = np.full((len(d.samples), len(y)), np.nan)
    for g, (v, at, z) in enumerate(zip(y, d.at, d.Z)):
        i, j = np.flatnonzero(train[at]), np.flatnonzero(test[at])
        t = target[at[i]]
        ok = np.isfinite(t)
        i, t = i[ok], t[ok]
        b = np.linalg.lstsq(z[i], v[i], rcond=None)[0]
        r = v[i] - z[i] @ b
        sd = r.std(0) + 1e-9
        x = r / sd                                                                 # ridge, in the space of the samples
        K = x @ x.T / x.shape[1]
        u = np.linalg.solve(K + np.trace(K) / len(K) * np.eye(len(K)), _out(z[i], t))
        w = x.T @ u
        S[at[j], g] = (v[j] - z[j] @ b) / sd @ w
    return S


def _parts(X, mean, ids, S, weight, on, halves, rng):
    """Similarity of the loadings of two groups. Each loading is learned against the OTHER groups' readings, the two sides of a
    product in different samples; the error of the loadings is divided out. Three patterns are held against each other: the
    loadings as they are, and what a few per cent of the RNA of one group inside the other would draw there."""
    G, n = len(X), len(S)
    Z = S / np.sqrt(np.nanmean(S ** 2, 0))
    T = []
    for a in range(G):
        w = np.where(np.isfinite(Z), weight, 0.) * on
        w[:, a] = 0
        T.append((np.nan_to_num(Z) * w).sum(1))
    pair = [(a, b) for a in range(G) for b in range(a + 1, G) if on[a] and on[b]]
    common, leak = {}, {}
    for a, b in pair:
        _, i, j = np.intersect1d(ids[a], ids[b], return_indices=True)
        q = .05 * mean[a][i] / mean[b][j]
        u = .05 * mean[b][j] / mean[a][i]
        common[a, b], leak[a, b] = (i, j), (q / (1 + q), u / (1 + u))

    def value(keep):
        top = {q: np.zeros((3, 3)) for q in pair}
        for h in half:
            L = [[X[a][k].T @ T[a][k] if on[a] else None for a in range(G)] for k in (h & keep, ~h & keep)]
            for a, b in pair:
                (i, j), (q, u) = common[a, b], leak[a, b]
                for t, (fa, fb) in zip(top[a, b], ((1., 1.), (q, 1.), (1., u))):
                    f = [L[0][a][i] * fa, L[1][a][i] * fa, L[0][b][j] * fb, L[1][b][j] * fb]
                    f = [v - v.mean() for v in f]
                    t += (f[0] @ f[3] + f[1] @ f[2]) / 2, f[0] @ f[1], f[2] @ f[3]
        return np.array([[t[0] / np.sqrt(t[1] * t[2]) if min(t[1], t[2]) > 0 else np.nan for t in q] for q in top.values()])
    half = [rng.permutation(n) % 2 == 0 for _ in range(halves)]
    full = value(np.ones(n, bool))
    B = 10
    block = rng.permutation(n) % B
    jack = np.array([value(block != b) for b in range(B)])
    se = np.sqrt((B - 1) / B * ((jack - jack.mean(0)) ** 2).sum(0))
    out = []
    for q, c, e in zip(pair, full, se):
        lo, hi = c - 2 * e, c + 2 * e
        if len(common[q][0]) < 50:
            kind = 'unread'
        elif not np.isfinite(lo[0]) or hi[0] - lo[0] > 1.2:
            kind = 'unread'
        elif lo[0] > .5 or hi[0] < -.5:
            kind = 'same' if lo[0] > 0 else 'reversed'
        elif hi[0] < .5 and lo[0] > -.5:
            kind = 'leak' if (np.nan_to_num(hi[1:], nan=1.) > .7).any() and (np.nan_to_num(c[1:]) > .4).any() else 'different'
        else:
            kind = 'partly'
        out.append(dict(a=q[0], b=q[1], similarity=_f(c[0]), lo=_f(lo[0]), hi=_f(hi[0]), leak=[_f(v) for v in c[1:]], kind=kind))
    return out


def analyze(tables, samples, features, covariates=None, options=None, case=None):
    """tables, samples, features, covariates: one entry per group. case: {sample: bool}, optional; it is taken out during search
    and check, so that no relation rests on a common difference of the two classes, and compared afterwards."""
    o = {**DEFAULT, **(options or {})}
    if set(o) - set(DEFAULT):
        raise ValueError('unknown option')
    covariates = _with_class(tables, samples, covariates, case)
    d = Data(tables, samples, features, covariates, o)
    rng = np.random.default_rng(o['seed'])
    n, G, K, m = len(d.samples), len(d.c), o['relations'], o['carriers']
    XX = d.scaled(np.ones(n, bool))
    W = search(XX, d.ids, K, o['seed'])
    weight = _norms(W)
    folds, learned = [], []
    for _ in range(o['repeats']):
        fold = _folds(n, o['folds'], rng)
        folds.append(fold)
        learned.append([_match(W, search([x[fold != f] for x in d.scaled(fold != f)], d.ids, K, o['seed'])) for f in range(o['folds'])])

    def left_out(k, reader):
        """Readings of every sample by loadings that have not seen it, one table per repeat."""
        out = []
        for fold, w in zip(folds, learned):
            S = np.full((n, G), np.nan)
            for f in range(o['folds']):
                S[fold == f] = reader([v[:, k] for v in w[f]], fold != f, fold == f)[fold == f]
            out.append(S)
        return out

    def genes(skip):
        return lambda w, train, test: d.readings(programmes(w, d.ids, len(d.features), m, skip), test)

    def summary(tables, k, on=None):
        """Median over the repeats of the folds: one random split must not decide."""
        w = weight[:, k] if on is None else weight[:, k] * on
        r, p = [], []
        for fold, S in zip(folds, tables):
            v, lost = d.clean(S if on is None else np.where(on, S, np.nan), fold)
            a, b, c = follow(v, w, lost)
            r.append(a), p.append(b)
        r = np.array(r)
        return np.where(np.isfinite(r).all(0), np.median(np.nan_to_num(r), 0), np.nan), np.median(p, 0), c
    plain = [left_out(k, genes(0)) for k in range(K)]
    first = [summary(plain[k], k) for k in range(K)]
    P = holm(np.array([f[1] for f in first]))
    out = []
    for k in range(K):
        on = P[k] < o['alpha']
        row = dict(id=k + 1, found=bool(on.sum() >= 2), different_parts=False,
                   groups=[dict(name=g, r=_f(first[k][0][i]), p=float(first[k][1][i]), p_holm=float(P[k][i]), n=int(first[k][2][i]), shares=bool(on[i]))
                           for i, g in enumerate(d.groups)])
        prog = programmes([v[:, k] for v in W], d.ids, len(d.features), m)
        row['programme'] = {g: dict(up=_top(prog[i][0], d.features[d.ids[i]]), down=_top(prog[i][1], d.features[d.ids[i]])) for i, g in enumerate(d.groups)}
        row['weight'] = {g: float(weight[i, k]) for i, g in enumerate(d.groups)}
        if row['found']:
            row['parts'] = [dict(q, a=d.groups[q['a']], b=d.groups[q['b']], meaning=LABELS[q['kind']])
                            for q in _parts(XX, d.mean, d.ids, d.clean(plain[k][0], folds[0])[0], weight[:, k], on, o['halves'], rng)]
            row['different_parts'] = any(q['kind'] == 'different' for q in row['parts'])
            row['without_strongest'] = [_level(summary(left_out(k, genes(v)) if v else plain[k], k, on), on, int(v)) for v in (0, m // 4, m // 2, m, 3 * m)]
            row['poured'] = []
            for B in o['bins']:
                y = _bin(d, B, rng)

                def pooled(w, train, test):
                    t, _ = d.clean(d.readings(programmes(w, d.ids, len(d.features), m), train))
                    t = t / np.sqrt(np.nanmean(t ** 2, 0)) * weight[:, k]
                    return _coarse(d, np.where(np.isfinite(t).any(1), np.nansum(t, 1), np.nan), y, train, test)
                row['poured'].append(_level(summary(left_out(k, pooled), k, on), on, int(B)))
        out.append(row)
    return dict(analysis='find', evidence='exploratory_aligned_folds', version=__version__, groups=d.groups, samples=int(n), readable={g: len(i) for g, i in zip(d.groups, d.ids)},
                options={k: (list(v) if isinstance(v, tuple) else v) for k, v in o.items()}, relations=out,
                found=int(sum(r['found'] for r in out)), different_parts=int(sum(r['different_parts'] for r in out)))


def _f(x):
    return float(x) if np.isfinite(x) else None


def _top(w, names):
    k = np.flatnonzero(w)
    k = k[np.argsort(-w[k])]
    return [[str(names[i]), float(w[i])] for i in k]


def _level(q, on, size):
    r, p, _ = q
    return dict(level=size, r=_f(np.nanmean(r[on])) if np.isfinite(r[on]).any() else None, p_worst=float(p[on].max()))


def confirm(model, tables, samples, features, covariates=None, options=None, case=None, blocks=None):
    """Another cohort: the frozen programmes of the relations that were found. Nothing is learned here. Beside the test against no
    relation, every relation is held against look-alikes: programmes of other features with the same levels and weights, which follow
    whatever else the groups have in common."""
    o = {**DEFAULT, **(options or {}), 'min_count': 0., 'min_share': 0.}
    rng = np.random.default_rng(o['seed'])
    use = [g for g in model['groups'] if g in tables]
    d = Data({g: tables[g] for g in use}, samples, features, _with_class(use, samples, covariates, case), o)
    where = [dict(zip(d.features[i], range(len(i)))) for i in d.ids]
    all_ = np.ones(len(d.samples), bool)
    near = [np.argsort(np.where(c.mean(0) >= 1, c.mean(0), -1.)) for c in d.c]          # readable features in order of level
    near = [k[c.mean(0)[k] >= 1] for k, c in zip(near, d.c)]
    out, ps = [], []
    for r in model['relations']:
        if not r['found']:
            continue
        P, cover = [], []
        for i, g in enumerate(use):
            sides = []
            for side in ('up', 'down'):
                w = np.zeros(len(d.ids[i]))
                for f, v in r['programme'][g][side]:
                    j = where[i].get(f, -1)
                    if j >= 0 and d.c[i][:, j].mean() >= 1:
                        w[j] = v
                sides.append(w)
                cover.append((w > 0).sum() / max(len(r['programme'][g][side]), 1))
            P.append(sides)
        S = d.readings(P, all_)
        on = np.array([next(q['shares'] for q in r['groups'] if q['name'] == g) for g in use])
        w = np.array([r['weight'][g] for g in use]) * on
        v, lost = d.clean(np.where(on, S, np.nan))
        a, p, n = follow(v, w, lost)
        out.append(dict(id=r['id'], coverage=float(min(np.array(cover).reshape(-1, 2)[on].min(1))),
                        groups=[dict(name=g, r=_f(a[i]), p=float(p[i]), n=int(n[i])) for i, g in enumerate(use) if on[i]]))
        out[-1]['mean_r'] = _f(np.nanmean(a[on]))
        fake = [np.nanmean(follow(d.clean(np.where(on, d.readings(_alike(d, P, near, rng), all_), np.nan))[0], w, lost)[0][on])
                for _ in range(o['lookalikes'])]
        out[-1]['lookalike_r'] = [_f(v) for v in np.quantile(fake, [.05, .5, .95])] if fake else None
        out[-1]['p_lookalike'] = float((1 + np.sum(np.array(fake) >= np.nanmean(a[on]))) / (1 + len(fake))) if fake else None
        if case is not None:
            out[-1]['class'] = _classes(d, S, w, on, np.array([bool(case[s]) for s in d.samples]), None if blocks is None else np.array([blocks[s] for s in d.samples]))
        ps += [float(p[i]) for i in range(len(use)) if on[i]]
    adj = iter(holm(ps)) if ps else iter(())
    for row in out:
        for g in row['groups']:
            g['p_holm'] = float(next(adj))
        row['holds_in'] = [g['name'] for g in row['groups'] if g['p_holm'] < o['alpha']]
        row['confirmed'] = len(row['holds_in']) >= 2 and (row['p_lookalike'] is None or row['p_lookalike'] < o['alpha'])
    if case is not None and out:
        adjusted=holm([r['class']['p'] if r['class']['p'] is not None else 1. for r in out])
        for r,p0 in zip(out,adjusted):
            r['class']['p_holm']=float(p0) if r['class']['p'] is not None else None
    return dict(analysis='confirm', evidence='target_recalibrated', version=__version__, groups=use, samples=len(d.samples), relations=out, confirmed=int(sum(r['confirmed'] for r in out)))


def _alike(d, P, near, rng, reach=50):
    """Every feature of the programmes replaced by a neighbour in level; the weights stay."""
    out = []
    for g, sides in enumerate(P):
        order = near[g]
        place = np.full(len(d.ids[g]), -1)
        place[order] = np.arange(len(order))
        new = []
        for w in sides:
            k = np.flatnonzero(w)
            j = place[k] + rng.integers(1, reach + 1, len(k)) * rng.choice([-1, 1], len(k))
            j = np.where((j < 0) | (j >= len(order)), 2 * place[k] - j, j)
            v = np.zeros(len(w))
            np.add.at(v, order[np.clip(j, 0, len(order) - 1)], w[k])
            new.append(v)
        out.append(new)
    return out


def _with_class(use, samples, covariates, case):
    if case is None:
        return covariates
    out = {}
    for g in use:
        c = np.array([float(case[s]) for s in _s(samples[g])])[:, None]
        more = None if covariates is None else covariates.get(g)
        out[g] = c if more is None else np.column_stack([c, np.asarray(more, float).reshape(len(c), -1)])
    return out


def _classes(d, S, w, on, y, blocks=None):
    """Level of the relation (weighted mean of the readings) and its tightness in the two classes, other covariates out."""
    v = np.full_like(S, np.nan)
    for g in np.flatnonzero(on):
        i = d.at[g]
        z, t = d.Z[g][:, 2:], S[i, g]                                              # constant and class are the first two
        if z.shape[1]:
            t = t - z @ np.linalg.lstsq(np.column_stack([np.ones(len(i)), y[i], z]), t, rcond=None)[0][2:]
        v[i, g] = (t - t.mean()) / t.std()
    q = np.where(np.isfinite(v), w, 0.)
    ok = q.sum(1) > 0
    score = (np.nan_to_num(v) * q).sum(1)[ok] / q[ok].sum(1)
    c, tight = y[ok], []
    for s in (False, True):
        u = np.where((y == s)[:, None], v, np.nan)
        u[:, on] -= np.nanmean(u[y == s][:, on], 0)
        tight.append([_f(x) for x in follow(u, w, d.Z[0].shape[1] - 1)[0][on]])
    # Regress the unadjusted readout on diagnosis and nuisance columns in one pass.
    from .group21 import estimate
    raw=np.full_like(S,np.nan)
    cols=[]
    for g in np.flatnonzero(on):
        i=d.at[g]
        if not np.isfinite(S[i,g]).any():continue
        raw[i,g]=(S[i,g]-np.nanmean(S[i,g]))/max(np.nanstd(S[i,g]),1.e-10)
        z=d.Z[g][:,2:]
        arr=np.full((len(y),z.shape[1]),np.nan);arr[i]=z;cols.append(arr)
    den=np.isfinite(raw)@w
    level=np.divide(np.nan_to_num(raw)@w,den,out=np.full(len(y),np.nan),where=den>0)
    if cols and len({x.shape[1] for x in cols})==1:
        Z=np.nanmean(np.stack(cols),0)
    elif cols:
        Z=np.column_stack([np.nan_to_num(a) for a in cols])
    else:Z=np.empty((len(y),0))
    contrast=estimate(level,y,np.c_[Z,np.isfinite(raw).sum(1)],blocks)
    return dict(difference=contrast['estimate'],p=contrast['p'],contrast=contrast,
                n=[int((~c).sum()), int(c.sum())], groups=[g for g,x in zip(d.groups,on) if x],r_control=tight[0],r_case=tight[1])


def bulk_h5ad(path, donor, kind, feature=None, kind_map=None, covariates=(), group=None, case=None, control=None, require=None, min_cells=20,
              block=5000, max_cells=None, seed=None, compact_counts=None, raw=False, min_donors=12):
    """Counts summed over all nuclei of a donor and kind, from an H5AD file read in blocks. Nothing is written.
    The keys are those of the other H5AD settings. donor, kind, covariates, group: columns of obs. feature: column of var.
    group with case: marks the cases; with control as well, only these two are kept. require: {column: value}.
    max_cells, seed and compact_counts are accepted and not used: no nucleus is left out here."""
    import h5py
    from scipy import sparse
    from .h5 import _column

    def number(v):
        try:
            return v.astype(float)[:, None]
        except ValueError:
            return np.column_stack([(v == u).astype(float) for u in np.unique(v)[1:]] or [np.zeros(len(v))])
    with h5py.File(path, 'r') as f:
        container = f['raw'] if raw else f
        obs, X = f['obs'], container['X']
        if X.attrs.get('encoding-type','csr_matrix')!='csr_matrix':
            raise ValueError('expected CSR count data')
        m = len(X['indptr']) - 1
        who, what = _column(obs, donor, m), _column(obs, kind, m)
        if kind_map:
            what = np.array([kind_map.get(k, '') for k in what])
        use = what != ''
        for k, v in (require or {}).items():
            use &= _column(obs, k, m) == str(v)
        flag = None if group is None or case is None else _column(obs, group, m)
        if control is not None and flag is not None:
            use &= np.isin(flag, [str(case), str(control)])
        if not use.any():
            raise ValueError('no nucleus is left')
        lab, code = np.unique(np.char.add(np.char.add(what[use].astype(str), '\t'), who[use].astype(str)), return_inverse=True)
        at = np.full(m, -1)
        at[use] = code
        names = _column(container['var'], feature or container['var'].attrs.get('_index', '_index'), int(X.attrs['shape'][1]))
        C = np.zeros((len(lab), len(names)))
        ptr = X['indptr'][:].astype(np.int64)
        for a in range(0, m, block):
            b = min(a + block, m)
            k = np.flatnonzero(at[a:b] >= 0)
            if not len(k):
                continue
            v = X['data'][ptr[a]:ptr[b]]
            if (v < 0).any() or (v != np.round(v)).any():
                raise ValueError('X must hold counts')
            x = sparse.csr_matrix((v.astype(float), X['indices'][ptr[a]:ptr[b]], ptr[a:b + 1] - ptr[a]), shape=(b - a, len(names)))
            C += (sparse.csr_matrix((np.ones(len(k)), (at[a:b][k], k)), shape=(len(lab), b - a)) @ x).toarray()
        n = np.bincount(code)
        first = np.full(len(lab), -1)
        first[at[::-1][at[::-1] >= 0]] = np.arange(m)[::-1][at[::-1] >= 0]
        side = [_column(obs, c, m) for c in covariates]
    u, c = np.unique(names, return_counts=True)
    fine = np.isin(names, u[c == 1]) & (names != '')
    out = dict(tables={}, samples={}, features={}, covariates={})
    for g in sorted({v.split('\t')[0] for v in lab}):
        i = np.array([k for k, v in enumerate(lab) if v.split('\t')[0] == g and n[k] >= min_cells], int)
        if len(i) < min_donors:
            continue
        z = [np.log(n[i]), np.log(C[i].sum(1) / n[i])] + [number(v[first[i]]) for v in side]          # nuclei, counts per nucleus
        out['tables'][g], out['samples'][g] = C[i][:, fine], np.array([lab[k].split('\t')[1] for k in i])
        out['features'][g], out['covariates'][g] = names[fine], np.column_stack(z)
    if flag is not None:
        out['case'] = {str(w): bool(c == str(case)) for w, c in zip(who[use], flag[use])}
    return out
