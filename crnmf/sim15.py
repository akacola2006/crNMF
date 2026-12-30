"""Worlds for what 1.5 added, built on the 1.4 simulator: kinds of change, single units that fail, shared errors, nuclei."""
import numpy as np
from .sim14 import make


def axes(seed=0, change='same', failing=0., controls=False, shared_error=0., **kw):
    """change: same, rescaled, inverted, rewired, carried_over, relation_changed. failing: share of units that do not return the
    second time. controls: readouts that cannot respond, and no declared error. shared_error: an error common to all assays of one
    unit and time, in units of the second impact; it hides a failure and also reaches the controls."""
    r = np.random.default_rng([seed, 15])
    d = make(seed, changed=False, **{'lost': False, **kw})
    n, R, m, p = d['reference_frames'].shape
    noise = kw.get('noise', .16)
    x = r.normal(size=(n, m, p))
    y = {'same': x, 'rescaled': 1.4 * x, 'inverted': -x, 'relation_changed': r.normal(size=x.shape)}.get(change)
    if change == 'carried_over':
        y = x[..., np.roll(np.arange(p), 5)]
    if change == 'rewired':
        u, s, v = np.linalg.svd(x - x.mean(1, keepdims=True), full_matrices=False)
        y = (u * s[:, None] * np.array([-1, 1, 1, 1, 1, 1])) @ v
    d['reference_frames'], d['test_frames'] = (z[:, None] + noise * r.normal(size=(n, R, m, p)) for z in (x, y))
    t = d['trials']
    impact = (t[:, 1, :, 1] - t[:, 1, :, 0]).mean(1)
    lost = r.permutation(n) < round(failing * n)
    t[lost, 1, :, -1] += .69 * impact[lost][:, None]
    if shared_error:
        t[:, 1, :, -1] -= shared_error * impact[:, None]
    if controls:
        q = 12
        level = r.normal(size=(n, 1, 1, 1, q))
        c, s = (level + k * noise * r.normal(size=(*t.shape[:4], q)) for k in (1, .5))
        c[:, 1, :, -1] += (shared_error * np.sqrt((impact ** 2).mean(1, keepdims=True)) * r.normal(size=(n, q)))[:, None]
        d.update(control_trials=c, control_sham=s)
        d.pop('trial_error')
    return d


def nuclei(seed=0, mode='none', donors=(20, 20), cells=150, genes=600, cohorts=1):
    """Counts for specific.py. Ten anchor genes, thirty target genes, the rest lean towards the anchor to different degrees.
    mode: none; amount (more and more variable anchor RNA in cases); shared (every gene follows the anchor more in cases);
    specific (only the target does)."""
    r, still = np.random.default_rng([seed, 1]), np.random.default_rng([seed, 9])
    base, lean = np.exp(r.normal(-.7, 1.1, genes)), 1.2 * r.beta(1.2, 2.5, genes)
    base[:10], lean[:10] = 8., 1.
    target = np.zeros(genes, bool)
    target[10:40] = True
    base[target], lean[target] = np.exp(r.normal(.3, .4, 30)), .75 + .1 * r.normal(size=30)
    shift = .3 * still.normal(size=(3, genes))                             # three fine cell types
    X, donor, case, stratum, cohort = [], [], [], [], []
    for c in range(cohorts):
        own = lean + .05 * r.normal(size=genes)
        for u in range(sum(donors)):
            sick, amount, spread, L = u < donors[0], np.exp(.4 * r.normal()), .45, own * np.exp(.15 * r.normal())
            if sick and mode == 'amount':
                amount, spread = 1.8 * amount, .6
            if sick and mode in ('shared', 'specific'):
                L = np.where(target | (mode == 'shared'), 1.35 * L, L)
            L[:10] = 1.
            k, z = r.integers(3, size=cells), spread * r.normal(size=cells)
            depth = np.exp(.4 * r.normal(size=cells) + .3 * r.normal())
            rate = depth[:, None] * base * np.exp(shift[k] + z[:, None] * L - (spread * L) ** 2 / 2)
            rate[:, :10] *= amount
            X.append(r.poisson(rate * np.exp(.3 * r.normal(size=(cells, genes)) - .045)))
            donor += [f'd{u}'] * cells
            case += [sick] * cells
            stratum.append(k)
            cohort += [f'c{c}'] * cells
    out = dict(X=np.concatenate(X), donor=np.array(donor), case=np.array(case), stratum=np.concatenate(stratum),
               anchor=np.arange(genes) < 10, target=target)
    return dict(out, cohort=np.array(cohort)) if cohorts > 1 else out
