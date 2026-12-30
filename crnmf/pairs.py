"""Every pair of columns at once: relation and correspondence without splitting the genes.

1.0-1.4 read a relation from disjoint gene halves or folds, so the answer depended on which gene went where
(1.2.1 averaged ten splits, 1.4 asked seven splits to agree). A split is only a way to keep a gene's own noise
from being multiplied by itself. The same is obtained exactly by using all products of two DIFFERENT genes:
the limit of infinitely many splits, in closed form, with nothing random left in the estimate.

With a_i = P w x_i (row effects, nuisances N and row scale taken out) and Pi the projection onto
{Q : QN = 0, diag Q = 0},

    sum_{i != j} <Pi(a_i a_i'), Pi(b_j b_j')> = <Pi AA', Pi BB'> - sum_i <Pi(a_i a_i'), Pi(b_i b_i')>,
    <Pi uu', Pi vv'> = (u.v)^2 - (u*u)' S (v*v),   S = (P*P)^+ .

relation        <AA', BB'> / sqrt(<AA', AA'> <BB', BB'>)
correspondence  <AA', C> / sqrt(<AA', AA'> <C, C>),  C = (AB' + BA') / 2, averaged over the two directions.
                +1 same link, -1 reversed. Given both row and column geometry (distinct strengths), a table is fixed up to one
                sign per component; those signs are what this number reads. It is read only where relation and carriers are
                both kept: elsewhere C may vanish.
symmetry        distinct-column energy of sym(AB') divided by that of AB', with no
                diagonal projection in either energy. Retains the antisymmetric contribution
                that the normalized correspondence cannot see. It is not a rotation angle
                for a heterogeneous or anisotropically scaled table.
"""
import numpy as np
from .dual import Blind, _entry, _jack, canonical_features


def _prepare(A, B, nuisance, scale, keep, centred=False):
    m = len(A)
    w = np.ones(m) if scale is None else 1 / np.asarray(scale, float)
    N = np.ones((m, 1)) if nuisance is None else np.column_stack([np.ones(m), nuisance])
    b = Blind(len(keep), exact=(N * w[:, None])[keep])
    out = [b.clean((x[keep] - (0 if centred else x[keep].mean(1, keepdims=True))) * w[keep, None]) for x in (A, B)]
    return b, out[0], out[1]


def _sums(b, a, c, lab, J, aligned):
    """Sums (ab, aa, bb, and with C: ax, bx, xx) over pairs of different columns: total and with each block of columns left out."""
    def gram(x, y):
        return np.array([x[:, lab == f] @ y[:, lab == f].T for f in range(J)])
    A2, C2 = a * a, c * c
    SA, SC = b.solve(A2), b.solve(C2)
    Gaa, Gcc = gram(a, a), gram(c, c)
    own = dict(aa=(A2.sum(0) ** 2 - (A2 * SA).sum(0)), bb=(C2.sum(0) ** 2 - (C2 * SC).sum(0)))
    pair = dict(aa=(Gaa, Gaa), bb=(Gcc, Gcc), ab=(Gaa, Gcc))
    if aligned:
        cross = gram(a, c)
        X = (cross + cross.transpose(0, 2, 1)) / 2
        t, ac = (a * c).sum(0), a * c
        own.update(ab=t ** 2 - (A2 * SC).sum(0), ax=A2.sum(0) * t - (SA * ac).sum(0), bx=C2.sum(0) * t - (SC * ac).sum(0),
                   xx=(A2.sum(0) * C2.sum(0) + t ** 2) / 2 - (ac * b.solve(ac)).sum(0))
        pair.update(ax=(Gaa, X), bx=(Gcc, X), xx=(X, X))
        prod = A2.sum(0) * C2.sum(0)
        own.update(total=prod, sym=(prod+t**2)/2)
        pair.update(total=(cross,cross), sym=(X,X))
    else:
        own['ab'] = np.zeros(a.shape[1])

    def value(G, H, o, key):
        if key in ('total','sym'):
            return (G * H).sum() - o
        return (G * H).sum() - np.diag(G) @ b.solve(np.diag(H)) - o
    full, parts = {}, {}
    for k, (G, H) in pair.items():
        g, h, o = G.sum(0), H.sum(0), own[k]
        full[k] = value(g, h, o.sum(), k)
        parts[k] = np.array([value(g - G[f], h - H[f], o.sum() - o[lab == f].sum(), k) for f in range(J)])
    return full, parts


def _signed(v):
    aa, bb, xx = (np.asarray(v[k], float) for k in ('aa', 'bb', 'xx'))
    ok = (aa > 0) & (bb > 0) & (xx > 0)
    aa, bb, xx = (np.where(ok, z, 1) for z in (aa, bb, xx))
    return np.where(ok, (v['ax'] / np.sqrt(aa * xx) + v['bx'] / np.sqrt(bb * xx)) / 2, np.nan)


def compare(A, B, nuisance=None, scale=None, resample='columns', blocks=12, seed=0, aligned=True, centred=False, feature_names=None):
    """Two tables with the same rows (and, if aligned, the same columns). Returns relation and correspondence entries.
    centred: rows are centred already (0 = not measured). resample: what was sampled from a population, 'columns' (jackknife over blocks of columns) or 'rows'."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    if A.ndim!=2 or B.ndim!=2 or len(A)!=len(B) or not np.isfinite(A).all() or not np.isfinite(B).all():
        raise ValueError('two finite tables on the same rows required')
    if feature_names is not None:
        if not aligned:
            raise ValueError('use dual.read_unit for partly matched features')
        A,B=canonical_features([A,B],feature_names)
    m, p = A.shape
    if aligned and B.shape[1] != p:
        raise ValueError('aligned tables need the same columns')
    if not aligned:                                              # put both on one column axis; no column is shared
        q = B.shape[1]
        A, B = (x - x.mean(1, keepdims=True) for x in (A, B))
        A, B = np.column_stack([A, np.zeros((m, q))]), np.column_stack([np.zeros((m, p)), B])
        p, centred = p + q, True
    # Keep the estimator and the original seed-0 allocation. A user's seed
    # can no longer make the same observed table pass or fail via its SE.
    seed = 0
    J = min(blocks, p)
    lab = np.random.default_rng(seed).permutation(np.arange(p) % J)
    if not aligned:                                              # every block must hold columns of both tables
        r = np.random.default_rng(seed)
        lab = np.concatenate([r.permutation(np.arange(n) % J) for n in (p - q, q)])

    def run(keep):
        b, a, c = _prepare(A, B, nuisance, scale, keep, centred)
        return _sums(b, a, c, lab, J, aligned)
    full, parts = run(np.arange(m))
    if resample == 'rows':
        got = [run(np.delete(np.arange(m), i))[0] for i in range(m)]
        parts = {k: np.array([g[k] for g in got]) for k in full}
    keys = ('ab', 'aa', 'bb')
    out = dict(relation=_entry([full[k] for k in keys], [parts[k] for k in keys]))
    if aligned:
        s = float(_signed({k: np.array(v) for k, v in full.items()}))
        out['correspondence'] = dict(similarity=s, se=_jack(_signed(parts)),
                                     strength=min(out['relation']['strength'], full['xx'] / max(_jack(parts['xx']), 1e-300)))
        # Estimate both energies on exactly the same pairs and jackknife
        # the ratio, retaining their covariance. Ratios can leave [0,1].
        def sym(z):
            den = np.asarray(z['total'])
            return np.divide(z['sym'],den,out=np.full_like(den,np.nan,dtype=float),where=den>0.)
        part=sym(parts)
        se=_jack(part) if np.isfinite(part).all() else np.inf
        strength=full['total']/max(_jack(parts['total']),1e-300)
        out['symmetry']=dict(similarity=float(sym(full)),se=se,strength=float(strength))
    return out
