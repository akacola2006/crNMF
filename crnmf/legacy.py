"""Budget search and loss test with a frozen discovery set by default."""
import numpy as np


def _number(a):
    return float(a) if np.isfinite(a) else None


def _frozen(old, x, group, is_ref, w, seed, splits=1):
    """Freeze the 1.0 gene halves, both readout maps and group trace cutoff."""
    x = x / np.maximum(x.sum(axis=1, keepdims=True), old.EPS)
    mean = x[is_ref].mean(axis=0)
    halves = [old.split_genes(w, seed if s == 0 else [seed, s]) for s in range(splits)]
    pairs = [[old._reader(w, mean, h) for h in (half, ~half)] for half in halves]
    if any(not np.isfinite(m).all() or np.linalg.matrix_rank(m) < len(w) for q in pairs for m in q):
        raise np.linalg.LinAlgError("Rank deficient split readout")
    read = [[x @ m.T for m in q] for q in pairs]
    basis = old.pair_basis(len(w))
    rows = []
    for name in np.unique(group):
        mask = group == name
        n = int(mask.sum())
        if n < 30:
            continue
        part = [(a[mask], b[mask]) for a, b in read]
        center = np.mean([(a.mean(0) + b.mean(0)) / 2 for a, b in part], axis=0)
        z = np.mean([a[:, :, None] * b[:, None, :] for a, b in part], axis=0)
        z = (z + z.transpose(0, 2, 1)) / 2
        moment = z.mean(0)
        if (center <= 0).any() or (moment <= 0).any():
            continue
        lmat = np.log(moment / np.outer(center, center))
        d = np.einsum("jab,ab->j", basis, lmat)
        y = np.mean([(a + b) / 2 for a, b in part], axis=0) / center
        inf = z / moment - y[:, :, None] - y[:, None, :] + 1
        p = np.einsum("jab,cab->cj", basis, inf)
        cov = np.cov(p.T) / n
        if np.isfinite(d).all() and np.isfinite(cov).all():
            rows.append((name, d, cov, np.trace(cov), is_ref[mask][0]))
    traces = [row[3] for row in rows if row[4]]
    if not traces:
        return None, None
    limit = float(20 * np.median(traces))
    keep = [r for r in rows if r[3] < limit]
    if not keep:
        return None, limit
    return {key: np.asarray([r[j] for r in keep])
            for j, key in enumerate(("group", "d", "S"))}, limit


def run(X, donor, kind, case, ref, *, k=6, seed=0, source=None, n_perm=999,
        restarts=3, mode="train", splits=10):
    """Estimate the 1.0 relation and test its loss. Return JSON-compatible aggregates.

    Inputs are dense count rows and per-row annotations. Use a distinct label for
    each biological donor. Structural input errors raise ValueError. Too little
    usable data yields status and reason with p=None.
    """
    if mode not in ("train", "original"):
        raise ValueError("mode must be train or original")
    for name, v, floor in (("k", k, 3), ("seed", seed, 0), ("n_perm", n_perm, 1),
                           ("restarts", restarts, 1), ("splits", splits, 1)):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < floor:
            raise ValueError(f"{name} must be an integer >= {floor}")
    k, seed, n_perm, restarts, splits = map(int, (k, seed, n_perm, restarts, splits))
    out = dict(mode=mode, k=k, seed=seed, n_perm=n_perm, restarts=restarts, gene_splits=splits,
               discovery_draws=400, kappa0=0.1, delta=0.05, p=None,
               n_relations=0, relations=[], usage={}, stability=[])

    def done(status, reason):
        return dict(out, status=status, reason=reason)

    if source is not None:
        raise ValueError("External archives are unsupported. Use the bundled budget module.")
    from . import budget as old
    out["source"] = "bundled"
    x = np.asarray(X)
    if x.ndim != 2 or x.dtype.kind not in "iuf":
        raise ValueError("X must be a dense numeric cells-by-features matrix.")
    x = x.astype(float, copy=False)
    if not np.isfinite(x).all() or (x < 0).any() or (np.floor(x) != x).any():
        raise ValueError("X must contain finite nonnegative integer counts.")
    donor, kind, case, ref = map(np.asarray, (donor, kind, case, ref))
    if any(a.shape != (len(x),) for a in (donor, kind, case, ref)):
        raise ValueError("donor, kind, case and ref must each have one value per row.")
    if case.dtype.kind != "b" or ref.dtype.kind != "b" or (ref & case).any():
        raise ValueError("case and ref must be disjoint boolean masks.")
    donor, kind = donor.astype(str), kind.astype(str)
    for a in (donor, kind):
        if any(not t.strip() or t.lower() in ("nan", "none", "<na>") or "\x1f" in t
               for t in np.unique(a)):
            raise ValueError("Donor and kind labels must be complete and exclude U+001F.")
    groups = np.char.add(np.char.add(donor, "\x1f"), kind)
    labels = np.where(ref, "reference", np.where(case, "case", "control"))
    folds = ("reference", "control", "case")
    mapping = {u: labels[i] for i, u in enumerate(donor)}
    if any(mapping[u] != g for u, g in zip(donor, labels)):
        raise ValueError("A donor cannot span multiple roles.")
    for role in folds:
        m = labels == role
        out["usage"][role] = dict(cells=int(m.sum()), donors=len(np.unique(donor[m])),
                                  groups=len(np.unique(groups[m])), used_groups=0,
                                  used_donors=0, used_cells=0)
    minimum = k * (k - 1) // 2 + 5 if k < 4 else k * (k - 3) // 2 + 5
    out["min_reference_groups"] = minimum
    if (out["usage"]["reference"]["donors"] < 4 or
            any(out["usage"][f]["donors"] < 2 for f in ("control", "case"))):
        return done("insufficient", "Need >=4 reference donors and >=2 evaluation donors per arm.")
    if np.sum(np.unique(groups[ref], return_counts=True)[1] >= 30) < minimum:
        return done("insufficient", f"Need >= {minimum} reference groups with >=30 cells each.")
    fitmask = ref if mode == "train" else np.ones(len(x), dtype=bool)
    if (x.shape[1] < 2 * k or np.count_nonzero(np.any(x[fitmask] > 0, axis=0)) < 2 * k):
        return done("insufficient", "Fewer than 2k expressed features for two independent readouts.")
    try:
        w, stable, loss = old.consensus(x[fitmask], k, restarts, seed=seed)
        out["stability"] = [_number(v) for v in stable]
        out["kl_loss"] = _number(loss)
        out["programs"] = [np.argsort(-row)[:30].tolist() for row in w]
        if mode == "train":
            obs, limit = _frozen(old, x, groups, ref, w, seed, splits)
            out["trace_cutoff"] = _number(limit) if limit is not None else None
        else:
            # The original routine rejects high-variance groups using all donors.
            obs = old.defects(x, groups, w, seed, splits=splits)
    except (np.linalg.LinAlgError, FloatingPointError):
        return done("insufficient", "Cannot estimate the two readout maps reliably.")
    except ValueError as exc:
        # 1.0 attempts an einsum on an empty covariance array if no groups survive.
        if mode == "original" and "einstein sum" in str(exc):
            return done("insufficient", "No usable donor-by-kind groups.")
        raise
    if obs is None or not len(obs["group"]):
        return done("insufficient", "No usable donor-by-kind groups.")
    gd, gk = np.array([name.split("\x1f") for name in obs["group"]]).T
    fold = np.array([mapping[u] for u in gd])
    train = fold == "reference"
    for role in folds:
        m = fold == role
        out["usage"][role].update(used_groups=int(m.sum()), used_donors=len(np.unique(gd[m])),
                                  used_cells=int(np.isin(groups, obs["group"][m]).sum()))
    if train.sum() < minimum or out["usage"]["reference"]["used_donors"] < 4:
        return done("insufficient", f"Need >= {minimum} valid reference groups from >=4 donors.")
    if len(np.unique(gk[train])) < 2:
        return done("insufficient", "The crossed null requires >=2 reference kinds.")
    d, cov = obs["d"], obs["S"]
    try:
        rel = old.find_relations(d[train], cov[train], gd[train], gk[train], seed=seed)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        return done("insufficient", "Reference eigensystem or crossed null could not be fitted.")
    out["discovery_p"] = [_number(v) for v in rel["p"]]
    out["pairs"] = np.column_stack(np.triu_indices(k, 1)).tolist()
    if not rel["n"]:
        return done("no_relation", "No reference direction passed the 1.0 discovery rule.")
    if not all(np.isfinite(rel[key]).all() for key in ("q", "leak", "center")):
        return done("insufficient", "Non-finite reference direction or leakage estimate.")
    out["n_relations"] = int(rel["n"])
    for j in range(rel["n"]):
        out["relations"].append(dict(
            q=rel["q"][:, j].tolist(), center=float(rel["center"][j]),
            kappa=_number(rel["uncancelled"][j]), leak=float(rel["leak"][j]),
            discovery_p=_number(rel["p"][j])))
    if any(out["usage"][f]["used_donors"] < 2 for f in ("control", "case")):
        return done("insufficient", "Too few evaluation donors after group filtering.")
    evaluate = dict(d=d[~train], S=cov[~train])
    try:
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            loss = old.loss_test(evaluate, gd[~train], fold[~train] == "case",
                                 rel, n=n_perm, seed=seed)
    except FloatingPointError:
        return done("insufficient", "Degenerate evaluation variance or scatter.")
    for j, row in enumerate(out["relations"]):
        for key in ("share_case", "share_control"):
            row[key] = _number(loss[key][j])
    out["p"] = _number(loss["p"])
    return done("ok", "Joint 1.0 shift and scatter test on held-out donors.")
