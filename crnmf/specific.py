"""Is a change of coupling special to these genes, or do all genes of the same kind change with them?

Two gene sets look more tightly coupled in disease. That is a finding about the two sets only if comparable genes do not show
the same. Here every gene is read against one anchor (for example mitochondrial RNA), in every donor:

    elasticity e_g = rel.cov(gene g, anchor) / rel.var(anchor)
                     how many per cent gene g moves when the anchor moves by one per cent, from nucleus to nucleus

The noise of counting drops out: gene g and the anchor are counted separately, and the anchor's own counting noise is subtracted.
Fine cell type and depth are regressed out. Names are not used, except to say which genes are the anchor and which the target.

Then: comparison genes with the same mean level and the same elasticity, learned in donors that are NOT compared
(another cohort's controls, or the other half of the controls). Learning them in the compared controls would pull the two
apart by regression to the mean and invent a difference.

    change of the target = change of its look-alikes (shared) + the rest (specific)

The rest has to pass two tests: donors (is it larger than its error from donor to donor?) and genes (is it larger than what sets
drawn from the look-alikes show? Any thirty genes differ a little from any other thirty).
"""
import numpy as np
from scipy.stats import t as student
from . import __version__

DEFAULT = dict(neighbours=20, sets=400, min_cells=100, min_mean=.02, permutations=4999, alpha=.05, seed=0, depth=True, shared_margin=.10)
LABELS = {'specific': 'この遺伝子群に固有の変化', 'shared': '比較群と同方向の変化、残差は許容範囲内', 'not_seen': '変化は確かめられない',
          'undetermined': '変化はあるが、固有か共通かは決まらない'}


def weigh(a, size, stratum=None, depth=True):
    """a, size: anchor and total counts of every nucleus of one group. The two weights every gene is then summed with: gene counts
    times `num` give its covariance with the anchor, times `den` what that is relative to. Nothing else about a gene is needed,
    so any number of genes can be read in one pass over the file."""
    a, s = np.asarray(a, float), np.asarray(size, float) - a               # the anchor never enters its own size
    if (s <= 0).any() or a.sum() <= 0:
        raise ValueError('a nucleus without counts, or no anchor counts in a group')
    k = np.zeros(len(a), int) if stratum is None else np.unique(stratum, return_inverse=True)[1]
    root = np.sqrt(s)
    D = np.eye(k.max() + 1)[k]
    if depth:
        z = np.log(s) - np.log(s).mean()
        D = np.column_stack([D, z, z * z])
    Q, R = np.linalg.qr(D * root[:, None])
    Q = Q[:, np.abs(np.diag(R)) > 1e-9 * np.abs(np.diag(R)).max()]
    v = a / root
    v = v - Q @ (Q.T @ v)                                                  # the anchor without cell type and depth
    lever = 1 - (Q ** 2).sum(1)
    free = lever.sum() / len(a)
    rate = (np.bincount(k, a) / np.bincount(k, s))[k]
    return v / root / free, rate, dict(var=float(((v ** 2).sum() - (lever * a / s).sum()) / free), var_den=float((s * rate ** 2).sum()),
                                       n=len(a), depth=float(np.log(s).mean()), level=float(np.log(a.sum() / s.sum())))


def read_group(X, anchor, stratum=None, depth=True):
    """One group of nuclei (counts, nuclei x genes; dense or scipy.sparse). anchor: boolean over genes.
    num and den add up over genes and groups."""
    flat = lambda v: np.asarray(v, float).ravel()
    num, den, rest = weigh(flat(X[:, np.flatnonzero(anchor)].sum(1)), flat(X.sum(1)), stratum, depth)
    return dict(num=flat(X.T @ num), den=flat(X.T @ den), mean=flat(X.sum(0)) / rest['n'], **rest)


def pool(groups):
    """Average elasticity over groups: sums of covariance over sums of variance."""
    V = sum(g['var'] for g in groups) / sum(g['var_den'] for g in groups)
    N, M = (np.sum([g[k] / g['var_den'] for g in groups], 0) for k in ('num', 'den'))
    return np.where(M > 0, N / np.where(M > 0, M, 1), np.nan) / V


def look_alikes(e, mean, target, usable, n):
    """For every target gene its n nearest other genes in (log mean, elasticity), each measured in robust spreads."""
    F = np.column_stack([np.log(np.maximum(mean, 1e-12)), e])
    pool_ = np.flatnonzero(usable & ~target)
    want = np.flatnonzero(usable & target)
    if len(pool_) < 5 * n or not len(want):
        raise ValueError('too few comparison genes')
    F = F / np.maximum(1.4826 * np.median(np.abs(F[pool_] - np.median(F[pool_], 0)), 0), 1e-9)
    d = ((F[want][:, None] - F[pool_][None]) ** 2).sum(2)
    near = np.argpartition(d, n, axis=1)[:, :n]
    return want, pool_[near], float(np.median(np.sqrt(np.take_along_axis(d, near, 1))))


def _set(g, idx, weight=None):
    """Elasticity numerator over denominator of a set of genes in one group (the anchor's variance is divided out later)."""
    w = 1. if weight is None else weight
    return (g['num'][idx] * w).sum() / max((g['den'][idx] * w).sum(), 1e-300)


def _slope(g, idx, known):
    """How strongly one group follows the known pattern: regression of its own elasticities on the learned ones, weighted by expression."""
    ok = g['den'][idx] > 0
    N, D, k = g['num'][idx][ok], g['den'][idx][ok], known[ok]
    w = np.minimum(D, np.quantile(D, .9))
    k = k - np.average(k, weights=w)
    return (w * k * N / D).sum() / (w * k ** 2).sum()


def _contrast(x, y, part, r, draws, alpha):
    """Case minus control inside every cohort, cohorts weighted by donor numbers. Welch range, permutation of donors for p."""
    est, var, w, dof = [], [], [], []
    for p in np.unique(part):
        a, b = x[(part == p) & y], x[(part == p) & ~y]
        if min(len(a), len(b)) < 3:
            continue
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        est.append(a.mean() - b.mean()), var.append(va + vb), w.append(len(a) * len(b) / (len(a) + len(b)))
        dof.append((va + vb) ** 2 / max(va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1), 1e-300))
    if not est:
        raise ValueError('at least three cases and three controls are needed')
    w = np.array(w) / np.sum(w)
    d, se, f = float(w @ est), float(np.sqrt(w ** 2 @ var)), float(min(dof))
    h = student.isf(alpha / 2, f) * se
    ids, hit = [np.flatnonzero(part == p) for p in np.unique(part)], 1

    def stat(lab):
        out = 0.
        for p, q in zip([i for i in ids if min(y[i].sum(), (~y[i]).sum()) >= 3], w):
            u, v = x[p][lab[p]], x[p][~lab[p]]
            out += q * (u.mean() - v.mean())
        return abs(out)
    top = stat(y) * (1 - 1e-9)
    for _ in range(draws):
        lab = y.copy()
        for i in ids:
            lab[i] = y[r.permutation(i)]
        hit += stat(lab) >= top
    return dict(difference=d, interval=[d - h, d + h], p=hit / (draws + 1))


def _adjusted(x, y, part, Z):
    """The same change at equal depth, number of nuclei and amount of anchor (one straight line for each)."""
    D = np.column_stack([y.astype(float), *[(part == p).astype(float) for p in np.unique(part)], (Z - Z.mean(0)) / np.maximum(Z.std(0), 1e-9)])
    free = len(x) - np.linalg.matrix_rank(D)
    if free < 5:
        return None
    b = np.linalg.lstsq(D, x, rcond=None)[0]
    H = np.linalg.pinv(D)
    e = x - D @ b
    se = np.sqrt((H[0] ** 2 * (e / np.maximum(1 - np.einsum('ij,ji->i', D, H), .05)) ** 2).sum())          # uneven spread allowed (HC3)
    return dict(difference=float(b[0]), p=float(2 * student.sf(abs(b[0]) / max(se, 1e-300), free)))


def _beyond(T, A, y, part, alpha):
    """Change of the target beyond a proportional share in the change of its look-alikes: T1 - A1 T0/A0 (1 case, 0 control).
    The ratio T0/A0 is estimated too; leaving out one donor at a time carries its error along."""
    est, var, w, dof = 0., 0., 0., np.inf
    for p in np.unique(part):
        a, b = np.flatnonzero((part == p) & y), np.flatnonzero((part == p) & ~y)
        if min(len(a), len(b)) < 3:
            continue
        f = lambda i, j: T[i].mean() - A[i].mean() * T[j].mean() / A[j].mean()
        q, v = len(a) * len(b) / (len(a) + len(b)), 0.
        for drop, n in (([f(np.delete(a, k), b) for k in range(len(a))], len(a)), ([f(a, np.delete(b, k)) for k in range(len(b))], len(b))):
            v += (n - 1) / n * ((np.array(drop) - np.mean(drop)) ** 2).sum()
        est, var, w, dof = est + q * f(a, b), var + q * q * v, w + q, min(dof, len(a) - 1, len(b) - 1)
    d, se = est / w, np.sqrt(var) / w
    h = student.isf(alpha / 2, dof) * se
    return dict(difference=float(d), interval=[float(d - h), float(d + h)], p=float(2 * student.sf(abs(d) / max(se, 1e-300), dof)))


def compare(groups, donor, case, target, kind=None, cohort=None, options=None):
    """groups: read_group results; donor, case, kind (region and cell type): one per group; target: boolean over genes.
    A donor's value is an average over kinds, each against the controls of the same kind, so a missing kind does not shift it.
    cohort (one per group): look-alikes are learned in the controls of the OTHER cohorts. Without it the controls are halved,
    and every control is compared with look-alikes learned in the half that does not hold it."""
    o = {**DEFAULT, **(options or {})}
    if not np.isfinite(o['shared_margin']) or o['shared_margin'] <= 0:
        raise ValueError('positive shared_margin required')
    donor, case = np.asarray(donor).astype(str), np.asarray(case, bool)
    cohort = np.zeros(len(donor), int).astype(str) if cohort is None else np.asarray(cohort).astype(str)
    kind = np.zeros(len(donor), int).astype(str) if kind is None else np.asarray(kind).astype(str)
    kind = np.char.add(np.char.add(cohort, '|'), kind)
    name = np.char.add(np.char.add(cohort, '|'), donor)
    ids, first = np.unique(name, return_index=True)
    y, part = case[first], cohort[first]
    r = np.random.default_rng(o['seed'])
    member = [np.flatnonzero(name == i) for i in ids]
    if any(len(set(case[m])) > 1 for m in member):
        raise ValueError('a donor is both case and control')
    plans = []                                                             # (donors that teach, donors that are read)
    if len(np.unique(part)) > 1:
        plans = [((part != p) & ~y, part == p) for p in np.unique(part)]
    else:
        half = np.zeros(len(ids), int)
        half[r.permutation(np.flatnonzero(~y))[::2]] = 1
        plans = [((half == h) & ~y, y | (half != h)) for h in (0, 1)]
    out = {k: [[] for _ in ids] for k in ('target', 'alike', 'pattern', 'sets')}
    fit, dist, genes = [], [], []
    for teach, read in plans:
        G = [groups[j] for i in np.flatnonzero(teach) for j in member[i]]
        if len(G) < 3:
            raise ValueError('too few controls to learn from')
        e, mean = pool(G), np.mean([g['mean'] for g in G], 0)
        ok = np.isfinite(e) & (mean > o['min_mean'])
        want, near, far = look_alikes(e, mean, target, ok, o['neighbours'])
        dist.append(far), genes.append([int(ok.sum()), len(want)])
        flat, share = near.ravel(), np.repeat(mean[want] / o['neighbours'], o['neighbours']) / mean[near.ravel()]
        pick = near[np.arange(len(want)), r.integers(near.shape[1], size=(o['sets'], len(want)))]      # sets that could have been the target
        heft = mean[want] / mean[pick]
        rest = np.flatnonzero(ok & ~target)
        J = np.concatenate([member[i] for i in np.flatnonzero(read)])
        v, n = (np.array([f(groups[j]) for j in J]) for f in (lambda g: g['var'] / g['var_den'], lambda g: g['n']))
        rows = dict(target=lambda g: _set(g, want), alike=lambda g: _set(g, flat, share),
                    sets=lambda g: (g['num'][pick] * heft).sum(1) / np.maximum((g['den'][pick] * heft).sum(1), 1e-300),
                    pattern=lambda g: _slope(g, rest, e[rest]))
        for key, f in rows.items():
            F = np.array([f(groups[j]) for j in J]).reshape(len(J), -1)
            usual = np.zeros_like(F)                                       # what controls of this kind show, per unit of anchor variance
            for q in np.unique(kind[J]):
                m = kind[J] == q
                c = m & ~case[J]
                if c.any():
                    usual[m] = (n[c, None] * F[c]).sum(0) / (n[c] * v[c]).sum()
                else:
                    usual[m] = np.nan
            for i in np.flatnonzero(read):
                m = np.isin(J, member[i]) & np.isfinite(usual[:, 0])
                V = (n[m] * v[m]).sum()
                if V > 0:
                    c = (cohort[J] == part[i]) & ~case[J] & np.isfinite(usual[:, 0])
                    centre = (n[c, None] * F[c]).sum(0) / (n[c] * v[c]).sum()
                    got = (n[m, None] * (F[m] - usual[m] * v[m, None])).sum(0) / V + centre
                    out[key][i].append(got if key == 'sets' else float(got[0]))
        C = [groups[j] for i in np.flatnonzero(read & ~y) for j in member[i]]
        again = pool(C)[rest]
        good = np.isfinite(again)
        fit.append(float(np.corrcoef(again[good], e[rest][good])[0, 1]))
    use = np.array([len(v) > 0 for v in out['target']])
    val = {k: np.array([np.mean(v) if v else np.nan for v in vs])[use] for k, vs in out.items() if k != 'sets'}
    sets = np.array([np.mean(v, 0) for v in out['sets'] if v])
    y, part = y[use], part[use]
    cond = np.array([[np.average([g['depth'] for g in S], weights=[g['n'] for g in S]), np.log(sum(g['n'] for g in S)),
                      np.average([g['level'] for g in S], weights=[g['n'] for g in S])]
                     for S in ([groups[j] for j in member[i]] for i in np.flatnonzero(use))])
    level = np.ones(len(y))
    for q in np.unique(part):                                              # look-alikes chosen by a noisy value sit a little nearer the average
        c = (part == q) & ~y
        level[part == q] = val['target'][c].mean() / val['alike'][c].mean()   # so a proportional change is compared as a proportion
    val['alike'] = val['alike'] * level
    val['specific'] = val['target'] - val['alike']

    def read_off(m):
        T, A, c, q = val['target'][m], val['alike'][m], y[m], part[m]
        res = {k: dict(control=float(v[m][~c].mean()), case=float(v[m][c].mean()),
                       **(_beyond(T, A, c, q, o['alpha']) if k == 'specific' else _contrast(v[m], c, q, r, o['permutations'], o['alpha'])),
                       same_conditions=_adjusted(v[m], c, q, cond[m])) for k, v in val.items()}
        stray, weight = 0., 0.                                             # every drawn set takes the target's place
        for p in np.unique(q):
            a, b = (q == p) & c, (q == p) & ~c
            if min(a.sum(), b.sum()) >= 3:
                w = a.sum() * b.sum() / (a.sum() + b.sum())
                stray, weight = stray + w * (sets[m][a].mean(0) - A[a].mean() / A[b].mean() * sets[m][b].mean(0)), weight + w
        stray = stray / weight - np.mean(stray / weight)
        T, A, S = res['target'], res['alike'], res['specific']
        S['p_genes'] = float((1 + (np.abs(stray) >= abs(S['difference'])).sum()) / (1 + len(stray)))
        S['stray_of_comparable_sets'] = float(stray.std())
        clear = lambda v: v['p'] <= o['alpha'] and v['interval'][0] * v['interval'][1] > 0
        if clear(T) and clear(S) and S['p_genes'] <= o['alpha']:
            call = 'specific'
        elif (clear(T) and clear(A) and T['difference']*A['difference'] > 0 and
              max(np.abs(S['interval'])) < o['shared_margin']):
            call = 'shared'
        else:
            call = 'undetermined' if clear(T) else 'not_seen'
        return dict(decision=call, label=LABELS[call], donors=dict(case=int(c.sum()), control=int((~c).sum())), change=res)
    many = [p for p in np.unique(part) if min((y & (part == p)).sum(), (~y & (part == p)).sum()) >= 3]
    return dict(analysis='specific', version=__version__, **read_off(np.ones(len(y), bool)),
                by_cohort={str(p): read_off(part == p) for p in many} if len(many) > 1 else None,
                genes_read=genes, match_distance=dist, level_correction=sorted(set(level.round(4).tolist())), pattern_agreement=fit, options=o,
                learned_in='other cohorts' if len(np.unique(cohort)) > 1 else 'other controls',
                interpretation='A coupling between nuclei of one sample. It is not a rate, a function or a cause.')


def analyze(d, options=None):
    """d: X (counts), donor, case, anchor and target (gene names or boolean), feature_names; optional kind, stratum, cohort."""
    o = {**DEFAULT, **(options or {})}
    if o.keys() != DEFAULT.keys():
        raise ValueError('unknown options: ' + ', '.join(sorted(o.keys() - DEFAULT.keys())))
    X = d['X']
    if hasattr(X, 'tocsr'):
        X = X.tocsr()
        low = X.data
    else:
        X = low = np.asarray(X, float)
    if not np.isfinite(low).all() or (low < 0).any() or (np.floor(low) != low).any():
        raise ValueError('X must hold counts')
    p = X.shape[1]

    def genes(key):
        v = np.asarray(d[key])
        if v.dtype.kind == 'b':
            m = v
        else:
            names = np.asarray(d['feature_names']).astype(str)
            lost = sorted(set(v.astype(str)) - set(names))
            if lost:
                raise ValueError(f'{key}: not among the genes: ' + ', '.join(lost[:5]))
            m = np.isin(names, v.astype(str))
        if m.shape != (p,) or not m.any():
            raise ValueError(f'{key}: one flag per gene, or names')
        return m
    anchor, target = genes('anchor'), genes('target')
    if (anchor & target).any():
        raise ValueError('anchor and target share genes')
    col = lambda k: np.zeros(len(X) if not hasattr(X, 'tocsr') else X.shape[0], int).astype(str) if d.get(k) is None else np.asarray(d[k]).astype(str)
    donor, kind, stratum, cohort, case = col('donor'), col('kind'), col('stratum'), col('cohort'), np.asarray(d['case'], bool)
    n = X.shape[0]
    if any(v.shape != (n,) for v in (donor, kind, stratum, cohort, case)):
        raise ValueError('one annotation per nucleus is needed')
    key = np.unique(np.column_stack([cohort, donor, kind]), axis=0, return_inverse=True)[1].ravel()
    got = []
    for k in range(key.max() + 1):
        i = np.flatnonzero(key == k)
        if len(i) >= o['min_cells']:
            if len(set(case[i])) > 1:
                raise ValueError('a donor is both case and control')
            got.append((read_group(X[i], anchor, stratum[i], o['depth']), donor[i[0]], case[i[0]], kind[i[0]], cohort[i[0]]))
    if len(got) < 8:
        raise ValueError('too few groups with enough nuclei')
    g, u, y, k, c = zip(*got)
    return compare(g, u, y, target & ~anchor, kind=k, cohort=None if d.get('cohort') is None else c, options=o)
