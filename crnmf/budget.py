"""Budgets of log-ratio variances: relations between non-negative programs that survive coarse-graining (1.0, refined).

Tradition kept : non-negative programs, KL (Poisson) multiplicative updates, consensus over restarts,
                 program = gene list, donor as the statistical unit.
Added          : a budget of log-ratio variances that stays the same in every kind of part (donor x cell type),
                 a donor-level test for its loss that allows for a change of the parts, and its transport to a
                 system that shares no genes.
1.2 searches four-term relations only (zero diagonal): the same space that U-centring uses for trajectories. They never touch a
program's own variance, so there is less to search and less to get wrong. tetrad=False restores the wider search of 1.0.
Needs numpy and scipy only.
"""
import itertools
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
EPS = 1e-12

# ---------- 1. tradition: KL-NMF with consensus ----------
def nmf_kl(X, K, iters=150, seed=0, W=None):
    X = np.asarray(X, float); r = np.random.default_rng(seed)
    if W is None:
        W = X[r.choice(len(X), K, replace=False)] + X.mean(0) * .5 + EPS
    W = W / W.sum(1, keepdims=True); H = np.full((len(X), K), 1. / K) * X.sum(1, keepdims=True)
    for _ in range(iters):
        H *= (X / (H @ W + EPS)) @ W.T
        W *= H.T @ (X / (H @ W + EPS)); W /= W.sum(1, keepdims=True) + EPS
    R = H @ W + EPS
    return W, H, float((R - X * np.log(R)).sum() / X.sum())

def consensus(X, K, restarts=5, iters=150, seed=0, max_cells=2000):
    """Best run is the anchor; other runs are matched to it, medians taken, then refined."""
    r = np.random.default_rng(seed); X = np.asarray(X, float)
    if len(X) > max_cells: X = X[r.choice(len(X), max_cells, replace=False)]
    runs = sorted((nmf_kl(X, K, iters, seed * 1000 + s) for s in range(restarts)), key=lambda t: t[2])
    ref = runs[0][0]; n = lambda A: A / np.linalg.norm(A, axis=1, keepdims=True); stack = [ref]; sim = []
    for W, _, _ in runs[1:]:
        C = n(ref) @ n(W).T; i, j = linear_sum_assignment(-C); stack.append(W[j]); sim.append(C[i, j])
    W = np.median(stack, 0) + EPS
    W, _, loss = nmf_kl(X, K, 30, seed, W / W.sum(1, keepdims=True))
    return W, (np.min(sim, 0) if sim else np.ones(K)), loss      # stability per program

def choose_K(X, Ks, restarts=5, seed=0, floor=.8):
    """Classic reproducibility rule: the largest K whose least stable program is still found again in every run."""
    table = [(K, float(consensus(X, K, restarts, seed=seed)[1].min())) for K in Ks]
    ok = [K for K, v in table if v >= floor]; return (max(ok) if ok else min(Ks)), table

# ---------- 2. closure defect, its two factors read from disjoint genes ----------
def split_genes(W, seed=0):
    """Two disjoint gene halves, balanced inside every program."""
    W = W / W.sum(1, keepdims=True); top = W.argmax(0); half = np.zeros(W.shape[1], bool); r = np.random.default_rng(seed)
    for k in range(len(W)):
        i = np.where(top == k)[0]; i = i[np.argsort(-W[k, i])]; o = r.integers(2); half[i[o::2]] = True
    return half

def _reader(W, mean, keep):
    V = 1. / np.maximum(mean, mean[mean > 0].min()); A = np.where(keep, W, 0.); G = (A * V) @ A.T
    return np.linalg.solve(G, A * V)

def pair_basis(K):
    """One matrix per program pair: <E_ab, L> = L_aa + L_bb - 2 L_ab, the variance of log(h_a/h_b).
    Every budget whose rows sum to 0 is a weighting of these, so scale of programs, cell size and depth never enter."""
    out = []
    for a, b in itertools.combinations(range(K), 2):
        v = np.zeros(K); v[a], v[b] = 1, -1; out.append(np.outer(v, v))
    return np.array(out)

def readers(W, mean, seed=0, splits=10):
    """Pairs of readouts from disjoint gene halves, for several random halvings."""
    return [tuple(_reader(W, mean, h) for h in (half, ~half)) for half in (split_genes(W, seed if s == 0 else [seed, s]) for s in range(splits))]

def read_group(x, pairs, basis):
    """One group of cells (rows sum to 1): budgets d, their sampling covariance S and the mean usage; None if a program is absent.
    Products of the two halves are averaged over the halvings, so no single halving decides the answer."""
    Y = [(x @ A.T, x @ B.T) for A, B in pairs]; m = np.mean([(a.mean(0) + b.mean(0)) / 2 for a, b in Y], 0)
    Z = np.mean([np.einsum('ca,cb->cab', a, b) for a, b in Y], 0); Z = (Z + Z.transpose(0, 2, 1)) / 2; M = Z.mean(0)
    if (m <= 0).any() or (M <= 0).any(): return None
    y = np.mean([(a + b) / 2 for a, b in Y], 0) / m; inf = Z / M - y[:, :, None] - y[:, None, :] + 1; p = np.einsum('jab,cab->cj', basis, inf)
    return np.einsum('jab,ab->j', basis, np.log(M / np.outer(m, m))), np.cov(p.T) / len(x), m

def defects(X, group, W, seed=0, min_cells=30, splits=10, pairs=None):
    """d[g] = <E_j, L_g>, L_ab = log E[h_a h_b]/(E h_a E h_b); the two factors come from disjoint genes,
    so any noise that is independent between genes drops out.  S[g] = sampling covariance of d[g].
    pairs: readouts fixed elsewhere (see readers), to read a new cohort exactly as the first one was read."""
    X = np.asarray(X, float); X = X / np.maximum(X.sum(1, keepdims=True), EPS); pairs = readers(W, X.mean(0), seed, splits) if pairs is None else pairs
    E = pair_basis(len(W)); names, d, S, use, dropped = [], [], [], [], []
    for g in np.unique(group):
        i = group == g; r = read_group(X[i], pairs, E) if i.sum() >= min_cells else None
        if r is None: dropped.append(g); continue
        names.append(g); d.append(r[0]); S.append(r[1]); use.append(r[2])
    names, d, S, use = np.array(names), np.array(d), np.array(S), np.array(use)
    err = np.einsum('gaa->g', S); ok = err < 20 * np.median(err); dropped += list(names[~ok])                       # a program is nearly absent here
    return dict(group=names[ok], d=d[ok], S=S[ok], usage=use[ok], basis=E, dropped=dropped, pairs=pairs)

# ---------- 3. relations that survive ----------
def _effects(d, donor, kind):
    """Crossed split of the budgets: donor part, kind-of-part part, remainder (sampling error included)."""
    d = d - d.mean(0); iu = np.unique(donor, return_inverse=True)[1]
    it = np.unique(kind, return_inverse=True)[1]; nu, nt = iu.max() + 1, it.max() + 1
    A = np.c_[np.eye(nu)[iu], np.eye(nt)[it]]; C = np.vstack([A, np.r_[np.ones(nu), np.zeros(nt)], np.r_[np.zeros(nu), np.ones(nt)]])
    F = np.linalg.lstsq(C, np.vstack([d, np.zeros((2, d.shape[1]))]), rcond=None)[0]; e = d - A @ F
    return iu, it, F[:nu], F[nu:], e, max(len(d) - nu - nt + 1, 1)

def find_relations(d, S, donor, kind, delta=.05, kappa0=.1, alpha=.05, n_null=400, seed=0, max_rel=None, tetrad=True):
    """A relation is a budget direction q whose uncancelled share kappa = q'(R-S)q / q'diag(R-S)q is small in every
    kind of part.  kappa0 = .1 asks that nine tenths of the change cancel; looser values let in budgets that are quiet only because
    their terms share a program.  Tested one at a time against data in which that share is lifted to kappa0 (donor and kind
    structure kept), with the direction searched again in every null draw, so the search itself is paid for."""
    M = d.shape[1]; K = int(round((1 + np.sqrt(1 + 8 * M)) / 2)); ia, ib = np.triu_indices(K, 1); A = np.zeros((K, M)); A[ia, np.arange(M)] = 1; A[ib, np.arange(M)] = 1
    C = np.linalg.svd(A)[2][K:].T if tetrad and K > 3 else np.eye(M); M = C.shape[1]           # weights whose budget has a zero diagonal
    if len(d) < M + 5: raise ValueError(f'{len(d)} donor x type groups cannot settle {M} budget directions: lower K or add groups')
    r = np.random.default_rng(seed); s = S.mean(0); ds = np.diag(s)
    def solve(x):
        R = np.cov(x.T); B = np.maximum(np.diag(R) - ds, .05 * np.diag(R)); lam, V = eigh(C.T @ R @ C, C.T @ (s + delta * np.diag(B)) @ C); return lam, C @ V, R, B
    lam, V, R, B = solve(d); q = V / np.linalg.norm(V, axis=0); err = np.einsum('aj,ab,bj->j', q, s, q); nat = np.einsum('aj,a,aj->j', q, B, q)
    tot = np.einsum('aj,ab,bj->j', q, R, q); kappa = (tot - err) / nat; tot = np.maximum(tot, 0); lift = np.sqrt(np.maximum((kappa0 * nat + err) / np.maximum(tot, 1e-9 * nat), 1.)); pv = []
    for n in range(M if max_rel is None else max_rel):
        if tot[n] <= 1e-9 * nat[n]: pv.append(1 / (1 + n_null)); continue        # exact, nothing to compare
        if lift[n] <= 1: break
        x = d - d.mean(0); y = x @ q; x0 = x.copy()
        for j in range(n, M): x0 = x0 + np.outer((lift[j] - 1) * y[:, j], R @ q[:, j] / max(tot[j], 1e-9 * nat[j]))
        iu, it, U, T, e, df = _effects(x0, donor, kind); null = []
        for _ in range(n_null):
            z = lambda F, f: r.standard_normal((len(F), len(F))) @ F / np.sqrt(f)
            null.append(solve(z(U, len(U) - 1)[iu] + z(T, len(T) - 1)[it] + z(e, df))[0][n])
        pv.append((1 + (np.array(null) <= lam[n]).sum()) / (1 + n_null))
        if pv[-1] > alpha: break
    n = int(np.sum(np.array(pv) <= alpha)) if pv else 0; ids = np.unique(donor); leak = []
    for _ in range(6 if n else 0):                                           # leak on donors the search did not see
        f = r.permutation(len(ids)) % min(5, len(ids) // 2)
        for k in range(f.max() + 1):
            te = np.isin(donor, ids[f == k]); v = solve(d[~te])[1][:, :n]; y = d[te] - d[~te].mean(0)
            leak.append(((y @ v) ** 2 - np.einsum('aj,gab,bj->gj', v, S[te], v)).sum(0) / np.maximum(((y ** 2 - np.einsum('gaa->ga', S[te])) @ v ** 2).sum(0), 1e-12))
    leak = np.clip(np.quantile(leak, .9, axis=0), .005, 1) if n else np.zeros(0)   # nine unseen donor sets in ten stay below this
    return dict(leak=leak, reference=d.mean(0), q=q[:, :n], n=n, p=np.array(pv), uncancelled=kappa, ratio=lam, all=q, center=(d @ q[:, :n]).mean(0))

def as_matrix(q, basis):
    """Relation as a program x program budget (rows sum to 0)."""
    return np.einsum('j,jab->ab', q, basis)

def describe(Q, names=None, floor=.25):
    """Read a budget in words.  Two eigenvalues of opposite sign: two ratios that move independently (their
    log-covariance stays put).  One eigenvalue: one ratio whose spread stays put.  Otherwise: a general budget."""
    K = len(Q); names = names or [f'P{k + 1}' for k in range(K)]; w, U = np.linalg.eigh((Q + Q.T) / 2); o = np.argsort(-abs(w)); w, U = w[o], U[:, o]; e = np.cumsum(w ** 2) / (w ** 2).sum()
    def ratio(v):
        v = v * np.sign(v[np.argmax(abs(v))]); m = abs(v).max(); side = lambda s: ' + '.join(f'{abs(v[k]) / m:.1f} {names[k]}' for k in np.argsort(-abs(v)) if s * v[k] > floor * m); return f'[{side(1)} : {side(-1)}]'
    if e[0] > .9: return f'the spread of the ratio {ratio(U[:, 0])} stays the same whatever the part ({e[0]:.0%} of the budget)'
    if e[1] > .8 and w[0] * w[1] < 0:
        a, b = np.sqrt(abs(w[0])) * U[:, 0], np.sqrt(abs(w[1])) * U[:, 1]; return f'the link between the ratios {ratio(a + b)} and {ratio(a - b)} stays the same whatever the part ({e[1]:.0%} of the budget)'
    return f'general budget of rank {int((abs(w) > .1 * abs(w[0])).sum())}; see the weights'

# ---------- 4. loss of a relation, donor as the unit ----------
def loss_test(res, donor, case, rel, n=2000, seed=0):
    """res: defects() of donors the search did not see; case: boolean per group.
    A relation is known only up to a leak (share `leak` of any change in the parts), so a change of parts by itself
    must not count as a loss: the leak it would cause is added to the error before labels are permuted.
    Two ways to lose it: the budget shifts, or it scatters (either sign).  Returns p, per-donor table, shares."""
    q, u = rel['q'], rel['leak']; Y = res['d'] - rel['reference']; x = Y @ q; v = np.einsum('aj,gab,bj->gj', q, res['S'], q); part = Y ** 2 @ q ** 2
    ids = np.unique(donor); w = 1 / (v + u * part); X = np.array([(w * x)[donor == i].sum(0) / w[donor == i].sum(0) for i in ids]); e = np.array([(w * x ** 2)[donor == i].mean(0) for i in ids])
    D = np.array([np.einsum('gj,ga->ja', w[donor == i], Y[donor == i]) / w[donor == i].sum(0)[:, None] for i in ids]); c = np.array([case[donor == i][0] for i in ids]); r = np.random.default_rng(seed)
    def stat(c):
        z = (X[c].mean(0) - X[~c].mean(0)) ** 2; se = X[c].var(0, ddof=1) / c.sum() + X[~c].var(0, ddof=1) / (~c).sum(); move = ((D[c].mean(0) - D[~c].mean(0)) ** 2 * q.T ** 2).sum(1)
        return np.r_[(z / (se + u * move + EPS)).sum(), np.log(e[c].mean(0) / e[~c].mean(0)).sum()]
    T = np.array([stat(c)] + [stat(r.permutation(c)) for _ in range(n)]); p = np.array([(T[:, [j]].T >= T[:, [j]] - 1e-12).mean(1) for j in (0, 1)]).min(0)
    share = lambda g: ((x[g] ** 2 - v[g]).sum(0) / np.maximum((part[g] - np.einsum('gaa,aj->gj', res['S'][g], q ** 2)).sum(0), EPS))
    return dict(p=float((p <= p[0] + 1e-12).mean()), donors=ids, case=c, budget=X, scatter=e, share_case=share(case), share_control=share(~case))

def permutation_test(score, case, n=2000, seed=0):
    """Plain donor-level test (shift or scatter, min-p) used for the comparison methods."""
    r = np.random.default_rng(seed); case = np.asarray(case, bool); s = np.asarray(score, float); s = s[:, None] if s.ndim == 1 else s
    def stat(c):
        a, b = s[c], s[~c]; z = (a.mean(0) - b.mean(0)) / np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b) + EPS); e = np.log(((a ** 2).mean(0) + EPS) / ((b ** 2).mean(0) + EPS))
        return np.r_[(z ** 2).sum(), e.sum()]
    T = np.array([stat(case)] + [stat(r.permutation(case)) for _ in range(n)]); p = np.array([(T[:, [j]].T >= T[:, [j]] - 1e-12).mean(1) for j in (0, 1)]).min(0)
    return float((p <= p[0] + 1e-12).mean())

# ---------- 5. the same relation in a system that shares no genes ----------
def transport(Q, res, delta=.05, top=5):
    """Non-negativity leaves only order and positive scale of programs free, and Q1 = 0 removes the scale.
    So a budget Q found elsewhere can be tried on this system under every matching of programs.
    Returns matchings (program k of Q -> program p[k] here) sorted by the uncancelled share kappa."""
    K = len(Q); R = np.cov(res['d'].T); s = res['S'].mean(0); B = np.maximum(np.diag(R) - np.diag(s), .05 * np.diag(R))
    if K > 8: raise ValueError('exact matching is limited to 8 programs; pass the sub-block of programs that carry the relation')
    P = np.array(list(itertools.permutations(range(K)))); inv = np.argsort(P, 1); iu = np.triu_indices(K, 1); q = -Q[inv[:, :, None], inv[:, None, :]][:, iu[0], iu[1]]
    k = np.einsum('pa,ab,pb->p', q, R - s, q) / np.einsum('pa,a,pa->p', q, B, q); out, seen = [], []
    for o in np.argsort(k):
        if any(abs(q[o] @ v) > 1 - 1e-6 for v in seen): continue             # same budget: a symmetry of Q
        seen.append(q[o] / np.linalg.norm(q[o])); out.append((float(k[o]), P[o]))
        if len(out) == top: break
    return out

# ---------- one call ----------
def fit(X, donor, celltype, K, reference, seed=0, delta=.05, restarts=5, kappa0=.1, tetrad=True, splits=10):
    """reference: boolean per cell (e.g. control donors kept for discovery)."""
    X = np.asarray(X); donor = np.asarray(donor).astype(str); g = np.char.add(np.char.add(donor, '\x1f'), np.asarray(celltype).astype(str))
    W, stable, loss = consensus(X, K, restarts, seed=seed); res = defects(X, g, W, seed, splits=splits); gd, gk = np.array([u.split('\x1f') for u in res['group']]).T
    ref = np.isin(gd, np.unique(donor[np.asarray(reference, bool)])); rel = find_relations(res['d'][ref], res['S'][ref], gd[ref], gk[ref], delta, kappa0, seed=seed, tetrad=tetrad)
    return dict(W=W, stability=stable, loss=loss, defects=res, donor=gd, kind=gk, reference=ref, relations=rel)
