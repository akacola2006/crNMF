"""Donor-level contrasts conditional on a frozen, diagnosis-blind score.

Inference is pointwise. All returned information is aggregate. For blocks, use
one assignment per person or counts across wells. Wells enter the regression
by row fractions; the unit for uncertainty is a connected component of the
donor-well graph. Unsupported designs have no primary estimate or p-value.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import t


def _matrix(x, n):
    if x is None:
        return np.empty((n, 0))
    a = np.asarray(x, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or len(a) != n:
        raise ValueError("covariates must have one row per donor")
    return a


def _wells(blocks, n):
    x = np.asarray(blocks, dtype=object)
    if x.ndim not in (1, 2) or len(x) != n:
        raise ValueError("blocks must be n labels or n by wells counts")
    if x.ndim == 1:
        lookup, labels = {}, []
        for v in x:
            if v is None or not str(v).strip() or str(v).strip().lower() in {"nan", "<na>", "nat"}:
                raise ValueError("block labels must be complete")
            labels.append(lookup.setdefault(v, len(lookup)))
        B = np.zeros((n, len(lookup)))
        B[np.arange(n), labels] = 1.
        component = np.asarray(labels, int)
    else:
        B = x.astype(float)
        if (not B.shape[1] or not np.isfinite(B).all() or (B < 0).any()
                or (B.sum(1) <= 0).any() or not np.isfinite(B.sum(1)).all()):
            raise ValueError("well counts must be finite, non-negative with positive row totals")
        seen = csr_matrix(B > 0)
        component = connected_components(seen @ seen.T, directed=False, return_labels=True)[1]
    return B / B.sum(1, keepdims=True), component


def _projection(x):
    """Orthonormal basis for the nuisance span, including an intercept."""
    centered = x - x.mean(0)
    norm = np.linalg.norm(centered, axis=0)
    active = (norm > 0) & (np.ptp(x, axis=0) > 0)
    X = np.c_[np.full(len(x), len(x)**-.5), centered[:, active] / norm[active]]
    u, singular, _ = np.linalg.svd(X, full_matrices=False)
    return u[:, singular > singular[0] * 1.e-10]


def _fit(s, y, x):
    """Single-regression coefficient and HC3 SE via nuisance projection."""
    out = dict(estimate=None, se=None, overlap=0., df=0, max_leverage=None,
               contrast_leverage=None)
    if len(s) < 2 or np.ptp(y) == 0:
        return out
    q = _projection(x)
    dy = y - q @ (q.T @ y)
    length = np.linalg.norm(dy)
    out.update(overlap=min(1., float(length / np.linalg.norm(y-y.mean()))),
               df=int(len(s)-q.shape[1]-1))
    if out["overlap"] < 1.e-8:
        return out
    u = dy / length
    # Center score and use the same joint fit for the coefficient and residuals.
    r = s - s.mean()
    r = r - q @ (q.T @ r)
    beta = (u @ r) / length
    r -= dy * beta
    h = (q*q).sum(1) + u*u
    out.update(estimate=float(beta), max_leverage=float(h.max()),
               contrast_leverage=float((u*u).max()))
    if out["df"] < 1 or np.linalg.norm(r) <= 1.e-12*np.linalg.norm(s-s.mean()):
        return out
    # Singletons with a unique nuisance indicator have zero contrast weight.
    keep = (1-h) > 1.e-10
    if not np.all(keep | (np.abs(u) < 1.e-8)):
        return out
    se = float(np.linalg.norm((u[keep]/length) * r[keep] / (1-h[keep])))
    if np.isfinite(se) and se > 0:
        out["se"] = se
    return out


def _inference(fit, alpha):
    b, se, df = fit["estimate"], fit["se"], fit["df"]
    if b is None or se is None or df <= 0:
        return dict(ci=None, p=None)
    radius = float(t.ppf(1-alpha/2, df)) * se
    return dict(ci=[b-radius, b+radius], p=float(2*t.sf(abs(b/se), df)))


def estimate(score, case, covariates=None, blocks=None, *, alpha=.05,
             min_group=5, min_mixed=6, min_overlap=.25):
    """Difference case minus control for an independently defined score.

    covariates are numeric, no intercept required. A 1-d blocks argument
    contains complete well labels; a 2-d argument contains nonnegative donor
    by well counts. A donor with nonfinite score, case or covariate is omitted.
    The original well graph is retained when a bridging donor is omitted.

    status='estimable' means design diagnostics passed, not significance.
    'reference' is the descriptive HC3 result ignoring blocks. No score fitting,
    feature selection, multiplicity correction or imputation occurs here.
    """
    s = np.asarray(score, dtype=float)
    y = np.asarray(case, dtype=float)
    if s.ndim != 1 or y.shape != s.shape or not len(s):
        raise ValueError("score and case must be nonempty 1-d arrays of the same size")
    if (not 0 < alpha < 1 or not 0 < min_overlap <= 1
            or not isinstance(min_group, (int, np.integer)) or min_group < 2
            or not isinstance(min_mixed, (int, np.integer)) or min_mixed < 2):
        raise ValueError("invalid alpha, min_group, min_mixed or min_overlap")
    if not np.isin(y[np.isfinite(y)], [0, 1]).all():
        raise ValueError("case must use 0/1 labels")
    x = _matrix(covariates, len(s))
    use = np.isfinite(s) & np.isfinite(y) & np.isfinite(x).all(1)
    s, y, x = s[use], y[use], x[use]
    n0, n1 = int((y == 0).sum()), int((y == 1).sum())
    base = _fit(s, y, x)
    reference = dict(**base, **_inference(base, alpha), method="HC3_no_blocks")
    reasons = []
    out = dict(status="hold", reasons=reasons, estimate=None, ci=None, p=None, se=None,
               n=len(y), n_control=n0, n_case=n1, excluded=int((~use).sum()),
               method="HC3" if blocks is None else "component_jackknife",
               alpha=float(alpha), reference=reference, wells=None,
               mixed_wells=None, mixed_components=None, components=None,
               mixed_support=None, delete_range=None,
               limits=dict(min_group=int(min_group), min_mixed=int(min_mixed),
                           min_overlap=float(min_overlap)))
    if min(n0, n1) < min_group:
        reasons.append("insufficient_group_size")
    if blocks is not None:
        B, component = _wells(blocks, len(use))
        B, component = B[use], component[use]
        B = B[:, (B > 0).any(0)]
        shared = (B[y == 0] > 0).any(0) & (B[y == 1] > 0).any(0)
        touched = (B[:, shared] > 0).any(1)
        # Count each person once even if several of their wells are mixed.
        support = [int(((y == a) & touched).sum()) for a in (0, 1)]
        nc = int(np.unique(component).size)
        mixed = int(np.intersect1d(component[y == 0], component[y == 1]).size)
        out.update(wells=B.shape[1], mixed_wells=int(shared.sum()), mixed_support=support,
                   components=nc, mixed_components=mixed)
        if mixed < min_mixed:
            reasons.append("insufficient_mixed_components")
        if min(support) < min_group:
            reasons.append("insufficient_shared_well_support")
        x = np.column_stack([x, B])
    fit = base if blocks is None else _fit(s, y, x)
    out.update(overlap=fit["overlap"], residual_df=fit["df"],
               max_leverage=fit["max_leverage"], contrast_leverage=fit["contrast_leverage"])
    if fit["overlap"] < min_overlap - 1.e-10:
        reasons.append("insufficient_linear_overlap")
    if fit["estimate"] is None:
        reasons.append("contrast_not_identified")
    elif fit["se"] is None:
        reasons.append("unavailable_uncertainty")
    if fit["df"] < 5:
        reasons.append("insufficient_residual_df")
    if fit["contrast_leverage"] is not None and fit["contrast_leverage"] > .5:
        reasons.append("single_donor_dominates_contrast")
    if reasons:
        return out
    if blocks is not None:
        deleted = []
        for j in np.unique(component):
            k = component != j
            fit_k = _fit(s[k], y[k], x[k])
            if fit_k["estimate"] is None or fit_k["df"] < 1:
                reasons.append("component_required_for_identification")
                return out
            deleted.append(fit_k["estimate"])
        spread = float(np.linalg.norm(deleted - np.mean(deleted)) * np.sqrt((nc-1)/nc))
        if not np.isfinite(spread) or spread <= 1.e-12 * np.std(s):
            reasons.append("degenerate_jackknife")
            return out
        fit.update(se=spread, df=min(fit["df"], mixed-1))
        out["delete_range"] = [float(min(deleted)), float(max(deleted))]
    out.update(status="estimable", estimate=fit["estimate"], se=fit["se"],
               df=fit["df"], **_inference(fit, alpha))
    return out
