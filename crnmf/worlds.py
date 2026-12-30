"""Synthetic worlds with a known answer: nine combinations of relation and carriers, plus two decoys."""
import numpy as np

PATHS = {'kept': (0, 0, 0, 0, 0), 'returned': (0, .5, 1, .5, 0), 'left': (0, .5, 1, 1, 1)}


def world(relation='kept', carriers='kept', *, rows=12, columns=600, rank=3, noise=1., signal=.6, bad_rows=0,
          bad_noise=2.5, shared_artifact=0., none=False, uneven=.5, rng=None):
    """times x rows x columns. Signal = scores (rows) x loadings (columns).
    relation path moves the scores to another set, carriers path moves the loadings.
    bad_rows: that many rows are measured badly at the middle time only (noise, and one pattern shared by them).
    uneven: spread of gene-wise noise and of loadings; nothing is homogeneous."""
    rng = np.random.default_rng(rng)
    F0, F1 = rng.normal(size=(2, rows, rank))
    heavy = np.exp(uneven * rng.normal(size=(2, columns, 1)))
    L0, L1 = rng.normal(size=(2, columns, rank)) * heavy
    sd = noise * np.exp(uneven * rng.normal(size=columns))
    X, quality = [], np.zeros((5, rows))
    bad = rng.choice(rows, bad_rows, replace=False)
    pattern = rng.normal(size=columns)
    for t in range(5):
        a, c = PATHS[relation][t], PATHS[carriers][t]
        F = np.sqrt(1 - a) * F0 + np.sqrt(a) * F1
        L = np.sqrt(1 - c) * L0 + np.sqrt(c) * L1
        E = rng.normal(size=(rows, columns)) * sd
        if t == 2 and bad_rows:
            E[bad] *= bad_noise
            E[bad] += shared_artifact * pattern
            quality[t, bad] = 1
        X.append((0 if none else signal) * F @ L.T / np.sqrt(rank) + E)
    return np.array(X), quality
