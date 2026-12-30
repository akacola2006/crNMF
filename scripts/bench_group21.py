"""Calibrate donor-level inference on precomputed scores. No biological data."""
import sys
import json
import math
from pathlib import Path
import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from crnmf.group21 import estimate


def result(series, target=0.):
    eligible = [v for v in series if v['status'] == 'estimable']
    n = len(eligible)
    reject = sum(v['p'] < .05 for v in eligible)
    rate = reject/n if n else None
    return dict(trials=len(series), eligible=n, holds=len(series)-n,
                reject=reject, fraction_rejected_among_eligible=rate,
                mcse=math.sqrt(rate*(1-rate)/n) if n else None,
                coverage=sum(v['ci'][0] <= target <= v['ci'][1] for v in eligible)/n if n else None)


def joint(nsim=2000):
    """Fixed-design null using exactly the setup of the 2.0 confounding audit."""
    out = []
    for rho in [0., .4, .6, .8, .98]:
        rng = np.random.default_rng(261230)
        y = np.r_[np.zeros(32), np.ones(30)]
        n = len(y)
        A = np.c_[np.ones(n), y]
        h = rng.normal(size=n)
        h -= A @ np.linalg.lstsq(A, h, rcond=None)[0]
        x = rho*(y-y.mean())/y.std()+np.sqrt(1-rho*rho)*h/h.std()
        X = np.c_[A, x]
        s = 1.5*x[:, None]+rng.normal(size=(n, nsim))
        # _classes formula for six identical score columns, where normalization cancels.
        b = np.linalg.lstsq(X, s, rcond=None)[0]
        r = s-x[:, None]*b[2]
        v1, v0 = r[32:].var(0, ddof=1)/30, r[:32].var(0, ddof=1)/32
        df = (v1+v0)**2/(v1**2/29+v0**2/31)
        p = 2*t.sf(abs(b[1])/np.sqrt(v1+v0), df)
        vals = [estimate(s[:, i], y, x) for i in range(nsim)]
        out.append(dict(rho=rho, overlap=vals[0]['overlap'],
                        two_step_fraction=float((p < .05).mean()), **result(vals)))
    return out


def wells(nsim=500):
    """Gaussian blocks, within-well contrasts, and near-segregation stress."""
    out = []
    rng = np.random.default_rng(98201)
    w = np.repeat(np.arange(12), 6)
    for condition, effect in [('mixed', 0.), ('mixed', .8), ('one_mixed', 0.)]:
        y = np.tile([0., 0., 0., 1., 1., 1.], 12)
        if condition == 'one_mixed':
            y[:36] = 0.
            y[36:] = 1.
            y[35] = 1.
        estimates = []
        for _ in range(nsim):
            # Intercept and diagnosis slope can both fluctuate between wells.
            s = (rng.normal(size=12)[w] + (.4*rng.normal(size=12)[w]+effect)*y
                 + rng.normal(size=len(w)))
            estimates.append(estimate(s, y, blocks=w))
        out.append(dict(condition=condition, effect=effect, **result(estimates, effect)))
    return out


if __name__ == '__main__':
    data = dict(version="2.1", unit="independent simulation conditional on score design",
                fixed_design_null=joint(), by_well=wells())
    text = json.dumps(data, indent=2, allow_nan=False)
    (Path(__file__).resolve().parents[1] / "validation").mkdir(exist_ok=True)
    (ROOT/'validation/group21.json').write_text(text+'\n', encoding='utf8')
    print(text)
