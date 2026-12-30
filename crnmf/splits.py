"""The split-based relation of 1.0-1.4 (disjoint column folds). Kept only to replay results of those versions; pairs.py replaces it."""
import numpy as np
from .dual import Blind, _entry


def relation_blocks(frames, labels):
    """Gram matrix of every column fold: list over time of (folds, rows, rows)."""
    out = []
    for x, lab in zip(frames, labels):
        J = int(max(l.max() for l in labels)) + 1
        G = np.zeros((J, len(x), len(x)))
        for j in range(J):
            z = x[:, lab == j]
            if z.shape[1]:
                z = z - z.mean(1, keepdims=True)                 # depth or loading of a row never enters
                G[j] = z @ z.T
        out.append(G)
    return out


def _cross(A, B):
    """Sum over f != k of <A_f, B_k>, and the same without each fold in turn."""
    M = A.reshape(len(A), -1) @ B.reshape(len(B), -1).T
    np.fill_diagonal(M, 0)
    t = M.sum()
    return t, t - M.sum(0) - M.sum(1)


def relation_similarity(Ga, Gb, nuisance=None, resample='columns', scale=None):
    """Similarity of two relations, disjoint columns on both sides. resample = what was sampled."""
    m = Ga.shape[1]
    w = np.ones(m) if scale is None else 1 / scale
    N = np.ones((m, 1)) if nuisance is None else np.column_stack([np.ones(m), nuisance])
    W = np.outer(w, w)

    def three(keep):
        b = Blind(len(keep), exact=(N * w[:, None])[keep])
        a, c = (b.matrix((g * W)[:, keep][:, :, keep]) for g in (Ga, Gb))
        return _cross(a, c), _cross(a, a), _cross(c, c)
    r = three(np.arange(m))
    full = [v[0] for v in r]
    if resample == 'columns':
        return _entry(full, [v[1] for v in r])
    return _entry(full, np.array([[v[0] for v in three(np.delete(np.arange(m), i))] for i in range(m)]).T)
