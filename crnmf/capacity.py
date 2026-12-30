"""Capacity identification with a fixed exposure matrix (crNMF 1.1).

Observed responses constrain *feasibility*. Only calibrated maxima constrain
support from above. Scalar responses use a network representation. Multichannel
responses use a second-order cone program, loaded lazily. See docs/capacity_ja.md.
"""
from functools import lru_cache
import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def _matrix(x, label, n=None):
    a = np.asarray(x, dtype=float)
    if n is not None and a.ndim == 1:
        a = a[:, None]
    if (a.ndim != 2 or not a.size or (n is not None and len(a) != n)
            or not np.isfinite(a).all()):
        raise ValueError(f"Invalid {label}: expected a nonempty finite matrix"
                         + (f" with {n} rows" if n is not None else ""))
    return a


def _weights(W):
    w = _matrix(W, "W")
    if len(w) < 2 or np.any(w < 0):
        raise ValueError("W must be nonnegative with at least two states")
    return w


def _response(Y, n):
    y = _matrix(Y, "Y", n)
    if np.linalg.norm(y.sum(0)) > 1e-10 * max(1, np.linalg.norm(y)):
        raise ValueError("Each response column must sum to zero over states")
    return y - y.mean(0)


def _capacities(x, k, label):
    v = np.asarray(x, float)
    if v.shape != (k,) or not np.isfinite(v).all() or (v < 0).any():
        raise ValueError(f"{label} must contain {k} finite nonnegative numbers")
    return v


def _scalar(x, label):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.number)) or not np.isfinite(x) or x < 0:
        raise ValueError(f"{label} must be a finite nonnegative number")
    return float(x)


def _cones():
    try:
        import cvxpy as cp
    except ImportError as exc:
        raise ImportError("Install cvxpy and clarabel for multichannel flows or arbitrary geometries") from exc
    if "CLARABEL" not in cp.installed_solvers():
        raise ImportError("Install clarabel for the capacity cone solver")
    return cp


def _solve_cone(cp, objective, constraints):
    problem = cp.Problem(cp.Maximize(objective), constraints)
    problem.solve(solver="CLARABEL", tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)
    if problem.status == cp.INFEASIBLE:
        raise ValueError("Incompatible observations, calibrations or capacity bounds")
    if problem.status == cp.UNBOUNDED:
        return np.inf
    if problem.status != cp.OPTIMAL or not np.isfinite(problem.value):
        raise RuntimeError(f"Capacity solver could not certify optimum: {problem.status}")
    return float(problem.value)


def measurements(W, P):
    """One coefficient per role: min_q sum_i W[i,k] ||P_i - q||_2."""
    W = _weights(W)
    P = _matrix(P, "P", len(W))
    if P.shape[1] == 1:
        order = np.argsort(P[:, 0])
        s = W[order].cumsum(0)
        return np.diff(P[order, 0]) @ np.minimum(s[:-1], s[-1] - s[:-1])
    sites, group = np.unique(P, axis=0, return_inverse=True)
    masses = np.zeros((len(sites), W.shape[1]))
    np.add.at(masses, group.ravel(), W)
    if len(sites) == 1:
        return np.zeros(W.shape[1])
    if len(sites) == 2:
        return np.min(masses, axis=0) * np.linalg.norm(sites[1] - sites[0])
    if len(sites) == 3:
        lengths = np.linalg.norm(sites - np.roll(sites, 1, axis=0), axis=1)
        if np.ptp(lengths) <= 1e-12 * max(lengths):
            a, b, c = np.sort(masses, axis=0)
            s = (a + b + c) * .5
            area = np.sqrt(np.maximum(0, s * (s - a) * (s - b) * (s - c)))
            interior = np.sqrt((a*a + b*b + c*c) * .5 + 2*np.sqrt(3)*area)
            return lengths.mean() * np.where(c*c >= a*a + b*b + a*b, a + b, interior)
    # Other geometries: compute the weighted geometric median for each role.
    cp = _cones()
    out = np.zeros(W.shape[1])
    for k, mass in enumerate(masses.T):
        live = mass > 0
        if live.sum() > 1:
            q = cp.Variable(P.shape[1])
            cost = mass[live] @ cp.norm(sites[live] - q, axis=1)
            out[k] = max(0., -_solve_cone(cp, -cost, []))
    return out


@lru_cache(maxsize=8)
def _network(n, k):
    # f is vectorized in state-major order. Sum over roles, then over states.
    return sparse.vstack([sparse.kron(sparse.eye(n), np.ones((1, k))),
                          sparse.kron(np.ones((1, n)), sparse.eye(k))], format="csr")


def _solve_lp(c, A, b, E, r, bounds):
    fit = linprog(-c, A_ub=A, b_ub=b, A_eq=E, b_eq=r, bounds=bounds, method="highs")
    if fit.status == 2:
        raise ValueError("Incompatible observations, calibrations or capacity bounds")
    if fit.status == 3:
        return np.inf
    if not fit.success or not np.isfinite(fit.fun):
        raise RuntimeError(fit.message)
    return float(-fit.fun)


def _flow(cp, W, y, rho):
    f = [cp.Variable(y.shape) for _ in W.T]
    c = [sum(f) == y]
    for j, z in enumerate(f):
        c += [cp.sum(z, axis=0) == 0, cp.norm(z, axis=1) <= W[:, j] * rho[j]]
    return c


def attainable(W, Y, rho):
    """Maximum multiplier of one exact centered, nonzero demand at known rho."""
    W = _weights(W)
    n, k = W.shape
    y = _response(Y, n)
    rho = _capacities(rho, k, "rho")
    if np.linalg.norm(y) < 1e-12:
        raise ValueError("Specify a nonzero demand")
    if y.shape[1] == 1:
        E = sparse.hstack([_network(n, k), -np.r_[y[:, 0], np.zeros(k)][:, None]])
        cap = (W * rho).ravel()
        value = _solve_lp(np.r_[np.zeros(n*k), 1.], None, None, E, np.zeros(n+k),
                          list(zip(-cap, cap)) + [(0., None)])
    else:
        cp = _cones()
        r = cp.Variable(nonneg=True)
        value = _solve_cone(cp, r, _flow(cp, W, r * y, rho))
    if not np.isfinite(value):
        raise RuntimeError("Unexpected unbounded result: check demand scaling")
    return max(0., value)


class _Feasible:
    """Optimize one support, or its difference between two admissible worlds."""

    def __init__(self, W, observations, calibration, upper, rho):
        self.W, self.obs, self.cal = W, observations, calibration
        self.upper, self.rho = upper, rho
        self.conic = any(y.shape[1] > 1 for y in observations)

    def optimize(self, a, candidate=None):
        # For a prospective measurement c±eps a reading can be shared iff
        # |c @ (rho1-rho2)| <= 2 eps. No hypothetical outcome is imputed.
        worlds = 1 if candidate is None else 2
        W = self.W
        n, k = W.shape
        if self.conic:
            cp = _cones()
            x = [cp.Variable(k, nonneg=True) for _ in range(worlds)]
            cons = []
            for v in x:
                if self.upper is not None:
                    cons.append(v <= self.upper)
                if self.rho is not None:
                    cons.append(v == self.rho)
                cons.extend(cp.abs(c @ v - val) <= eps for c, val, eps in self.cal)
                for y in self.obs:
                    cons.extend(_flow(cp, W, y, v))
            diff = x[0]
            if candidate is not None:
                diff = diff - x[1]
                cons.append(cp.abs(candidate[0] @ diff) <= 2*candidate[1])
            return _solve_cone(cp, a @ diff, cons)

        m = len(self.obs)
        width = k + m*n*k
        capmat = sparse.csr_matrix((W.ravel(), (np.arange(n*k), np.tile(np.arange(k), n))),
                                   shape=(n*k, k))
        A, b = [], []
        if self.cal:
            c, val, eps = zip(*self.cal)
            A.append(sparse.hstack([np.vstack([np.asarray(c), -np.asarray(c)]), sparse.csr_matrix((2*len(c), m*n*k))]))
            b.extend(np.r_[np.add(val, eps), np.subtract(eps, val)])
        E = r = None
        if m:
            link = sparse.vstack([-capmat] * m)
            identity = sparse.eye(n*k*m)
            A.append(sparse.bmat([[link, identity], [link, -identity]]))
            b.extend(np.zeros(2*n*k*m))
            eq = sparse.hstack([sparse.csr_matrix((m*(n+k), k)),
                                sparse.block_diag([_network(n, k)] * m)])
            E = sparse.block_diag([eq] * worlds)
            r = np.tile(np.concatenate([np.r_[y[:, 0], np.zeros(k)] for y in self.obs]), worlds)
        A = [sparse.block_diag([sparse.vstack(A)] * worlds)] if A else []
        b = b * worlds
        objective = np.r_[a, np.zeros(width-k)]
        if candidate is not None:
            c = np.r_[candidate[0], np.zeros(width-k)]
            A.append(sparse.csr_matrix(np.vstack([np.r_[c, -c], np.r_[-c, c]])))
            b.extend([2*candidate[1]] * 2)
            objective = np.r_[objective, -objective]
        limits = [(0., None if self.upper is None else self.upper[i]) for i in range(k)]
        if self.rho is not None:
            if self.upper is not None and np.any(self.rho > self.upper):
                raise ValueError("rho exceeds upper")
            limits = list(zip(self.rho, self.rho))
        return _solve_lp(objective, sparse.vstack(A) if A else None, b or None, E, r,
                         (limits + [(None, None)] * (width-k)) * worlds)


def _keys(entry, allowed, required=()):
    if not isinstance(entry, dict):
        raise ValueError("Expected a JSON object")
    missing, extra = set(required) - entry.keys(), entry.keys() - set(allowed)
    if missing or extra:
        raise ValueError(f"Missing keys: {sorted(missing)}, unexpected keys: {sorted(extra)}")


def _mask(entry, k):
    active = np.ones(k, dtype=float)
    omit = entry.get("omit", [])
    if not isinstance(omit, list):
        raise ValueError("omit must be a list of zero-based role indices")
    for j in omit:
        if type(j) is not int or not 0 <= j < k:
            raise ValueError("Invalid omitted role")
        active[j] = 0
    return active


def _name(entry, i):
    name = entry.get("name", str(i))
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a nonempty string")
    return name


def analyze(spec):
    """Return JSON-safe sharp support bounds and optional next measurements.

    See examples/capacity.json. 'upper': None on output means unbounded, not
    missing. No subject identifiers or raw matrices are returned.
    """
    _keys(spec, ["W", "observed", "calibrated", "targets", "upper", "rho",
                 "candidates", "demands"], ["W", "targets"])
    W = _weights(spec["W"])
    n, k = W.shape
    for field in ("observed", "calibrated", "targets", "candidates", "demands"):
        if not isinstance(spec.get(field, []), list):
            raise ValueError(f"{field} must be a list")
    if not spec["targets"]:
        raise ValueError("Specify at least one target")
    obs = [_response(y, n) for y in spec.get("observed", [])]
    cal = []
    for row in spec.get("calibrated", []):
        _keys(row, ["P", "value", "epsilon"], ["P", "value"])
        cal.append((measurements(W, row["P"]), _scalar(row["value"], "value"),
                    _scalar(row.get("epsilon", 0), "epsilon")))
    rho = _capacities(spec["rho"], k, "rho") if "rho" in spec else None
    upper = _capacities(spec["upper"], k, "upper") if "upper" in spec else None
    feasible = _Feasible(W, obs, cal, upper, rho)
    rank = int(np.linalg.matrix_rank(np.stack([c for c, _, _ in cal]))) if cal else 0
    candidates = {}
    for i, row in enumerate(spec.get("candidates", [])):
        _keys(row, ["P", "name", "epsilon"], ["P"])
        name = _name(row, i)
        if name in candidates:
            raise ValueError("Duplicate candidate name")
        candidates[name] = (measurements(W, row["P"]), _scalar(row.get("epsilon", 0), "epsilon"))
    results, demands, notes = [], [], []
    if obs:
        notes.append("Observed responses imply feasibility only; saturation is not assumed.")
    if upper is not None:
        notes.append("All bounds are conditional on the specified upper limits.")
    if rho is not None:
        notes.append("Capacities are fixed by input, not inferred.")
    if candidates:
        notes.append("Design assumes one additional calibrated maximum, measured before omissions.")
    for i, row in enumerate(spec["targets"]):
        _keys(row, ["P", "name", "omit"], ["P"])
        coeff = measurements(W, row["P"]) * _mask(row, k)
        lo = max(0., -feasible.optimize(-coeff))
        hi = max(0., feasible.optimize(coeff))
        if hi < lo - 1e-7*max(1., lo):
            raise RuntimeError("Numerically inconsistent bounds; rescale inputs")
        hi = max(hi, lo)
        tol = 1e-7 * max(1., lo)
        status = ("unbounded" if np.isinf(hi) else
                  "point" if hi-lo <= tol else "interval")
        design = []
        for name, candidate in candidates.items():
            width = max(0., feasible.optimize(coeff, candidate))
            design.append({"name": name, "worst_width": width if np.isfinite(width) else None})
        finite = [d for d in design if d["worst_width"] is not None]
        best = min(finite, key=lambda d: d["worst_width"]) if finite else None
        improves = best is not None and best["worst_width"] < hi - lo - tol
        results.append({"name": _name(row, i), "lower": lo, "upper": hi if np.isfinite(hi) else None,
                        "status": status, "candidates": design,
                        "next_measurement": best["name"] if improves else None})
    if any(t["status"] != "point" for t in results):
        notes.append("Some target supports are not identified. A null upper bound means unbounded.")
    for i, row in enumerate(spec.get("demands", [])):
        _keys(row, ["name", "Y", "omit"], ["Y"])
        if rho is None:
            raise ValueError("demands require known rho")
        value = attainable(W, row["Y"], rho * _mask(row, k))
        demands.append({"name": _name(row, i), "max_multiplier": value})
    return {"states": n, "roles": k, "observed_count": len(obs), "calibrated_count": len(cal),
            "calibrated_rank": rank, "targets": results, "demands": demands, "notes": notes}
