"""Read selected H5AD rows locally. No writes, no backed arrays after return."""
import numpy as np
from scipy import sparse


def _text(x):
    return x.decode("utf8") if isinstance(x, bytes) else str(x)


def _strings(a):
    if a.ndim != 1:
        raise ValueError("expected a one-dimensional metadata field")
    if a.dtype.kind in "OS":
        return a.asstr(encoding="utf-8")[:].astype(str)
    raw = a[:]
    if raw.dtype.kind == "f":
        labels = raw.astype(str)
        labels[~np.isfinite(raw)] = ""
        return labels
    return raw.astype(str)


def _column(table, key, size):
    if not isinstance(key, str) or "/" in key or not key:
        raise ValueError("please provide a column name within obs or var")
    a = table[key]
    if hasattr(a, "dtype"):
        out = _strings(a)
    elif "categories" in a and "codes" in a:
        levels = _strings(a["categories"])
        codes = a["codes"][:]
        if codes.dtype.kind not in "iu" or np.any(codes < -1) or np.any(codes >= len(levels)):
            raise ValueError("invalid categorical codes")
        out = np.append(levels, "")[codes]
    elif "values" in a and "mask" in a:
        out = _strings(a["values"])
        out[a["mask"][:].astype(bool)] = ""
    else:
        raise ValueError("unsupported H5AD metadata encoding")
    if out.shape != (size,):
        raise ValueError("metadata length does not match matrix")
    return out


def _missing(a):
    return np.isin(np.char.lower(np.char.strip(a)), ["", "nan", "none", "<na>"])


def _features(var, key, size):
    index = _text(var.attrs.get("_index", "_index"))
    names = _column(var, key or index, size)
    absent = _missing(names)
    if absent.any():
        ids = _column(var, index, size)
        if _missing(ids[absent]).any():
            raise ValueError("missing feature identifier")
        names = np.where(absent, ids, names)
    reserved = set(names)
    seen = {}
    unique = []
    for name in names:
        if name not in seen:
            seen[name] = 0
            unique.append(name)
            continue
        while True:
            seen[name] += 1
            new = f"{name}__{seen[name]}"
            if new not in reserved:
                unique.append(new)
                break
    return np.array(unique, dtype=str), int(absent.sum()), int(size - len(reserved))


def _positive(value, key):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _select(obs, n, config):
    """Match per-donor and per-kind sampling without touching expression data."""
    d, t, status = (_column(obs, config[k], n) for k in ("donor", "kind", "group"))
    ctrl, case = (str(config[k]) for k in ("control", "case"))
    if ctrl == case or _missing(np.array([ctrl, case])).any():
        raise ValueError("expected two distinct group labels")
    keep = np.isin(status, [ctrl, case])
    y = status == case
    for key, expected in config.get("require", {}).items():
        if np.any(_column(obs, key, n)[keep] != str(expected)):
            raise ValueError(f"cohort check failed for {key}")
    if _missing(d[keep]).any():
        raise ValueError("missing donor identifier in selected groups")
    if np.intersect1d(d[y], d[status == ctrl]).size:
        raise ValueError("a donor belongs to both groups")
    mapping = config.get("kind_map")
    if mapping is None:
        mapping = {k: k for k in np.unique(t[keep & ~_missing(t)])}
    if not isinstance(mapping, dict) or any(not isinstance(v, str) or not v.strip()
                                            for v in mapping.values()):
        raise ValueError("kind_map must map raw names to nonempty string labels")
    order = list(dict.fromkeys(mapping.values()))
    labels = np.asarray([mapping.get(k, "") for k in t], dtype=str)
    keep &= (labels != "") & ~_missing(t)
    if not keep.any():
        raise ValueError("no rows match the selected groups and kinds")
    cap = config.get("max_cells")
    if cap is not None:
        cap = _positive(cap, "max_cells")
    seed = config.get("seed", 0)
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    random = np.random.default_rng(seed)
    idx = np.flatnonzero(keep)
    if cap is not None:
        # Stable ordering within donor × kind keeps the original H5AD order.
        _, donors = np.unique(d[idx], return_inverse=True)
        code = {v: i for i, v in enumerate(order)}
        keys = donors * len(order) + np.array([code[v] for v in labels[idx]])
        by_key = np.argsort(keys, kind="stable")
        blocks = np.split(idx[by_key], np.flatnonzero(np.diff(keys[by_key])) + 1)
        idx = np.sort(np.concatenate([random.choice(b, cap, replace=False)
                                      if len(b) > cap else b for b in blocks]))
    return idx, d[idx], labels[idx], y[idx], int(keep.sum())


def _validated(values, compact):
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("selected expression values must be finite and nonnegative")
    if compact:
        if values.dtype.kind not in "iu" or np.any(values > 65535):
            raise ValueError("compact_counts requires integers in [0,65535]")
        return values.astype(np.uint16, copy=False)
    return values


def _blocks(idx, step):
    for rows in np.split(idx, np.flatnonzero(np.diff(idx // step)) + 1):
        yield rows, int(rows[0]), int(rows[-1]) + 1


def _matrix(x, shape, idx, step, compact):
    n, g = shape
    if hasattr(x, "dtype"):
        # Keep the temporary dense slice below about 32 MiB, or one wide row.
        step = min(step, max(1, 2**25 // (g * x.dtype.itemsize)))
        parts = [sparse.csr_matrix(_validated(x[l:r][rows-l], compact))
                 for rows, l, r in _blocks(idx, step)]
        return sparse.vstack(parts, format="csr")
    ptr = x["indptr"][:].astype(np.int64)
    if (ptr.shape != (n + 1,) or ptr[0] != 0 or np.any(np.diff(ptr) < 0)
            or ptr[-1] != len(x["indices"]) or ptr[-1] != len(x["data"])
            or x["indices"].dtype.kind not in "iu"):
        raise ValueError("invalid CSR structure")
    ends = np.r_[0, np.cumsum(ptr[idx + 1] - ptr[idx])]
    ix_type = np.int32 if max(g, ends[-1]) <= 2**31 - 1 else np.int64
    indices = np.empty(ends[-1], dtype=ix_type)
    values = np.empty(ends[-1], dtype=np.uint16 if compact else x["data"].dtype)
    offset = 0
    for rows, l, r in _blocks(idx, step):
        piece = slice(ptr[l], ptr[r])
        ids = x["indices"][piece]
        if np.any(ids < 0) or np.any(ids >= g):
            raise ValueError("invalid CSR column index")
        block = sparse.csr_matrix((x["data"][piece], ids, ptr[l:r+1] - ptr[l]),
                                  shape=(r-l, g))[rows-l]
        end = offset + block.nnz
        indices[offset:end] = block.indices
        values[offset:end] = _validated(block.data, compact)
        offset = end
    result = sparse.csr_matrix((values, indices, ends.astype(ix_type)), shape=(len(idx), g))
    if not result.has_canonical_format:
        result.sort_indices()
        if not result.has_canonical_format:
            raise ValueError("duplicate CSR entries must be summed before loading")
    return result


def load(path, config):
    """Return X, depth, donor, kind, case, features and anonymous aggregate info."""
    import h5py
    step = _positive(config.get("block_rows", 1024), "block_rows")
    compact = config.get("compact_counts", False)
    if not isinstance(compact, bool):
        raise ValueError("compact_counts must be true or false")
    with h5py.File(path, "r") as handle:
        x = handle["X"]
        if isinstance(x, h5py.Dataset):
            shape = x.shape
        elif _text(x.attrs.get("encoding-type", "")) == "csr_matrix":
            shape = tuple(map(int, x.attrs["shape"]))
        else:
            raise ValueError("expected CSR or dense X in H5AD")
        if len(shape) != 2 or min(shape) < 1:
            raise ValueError("expected nonempty two-dimensional X")
        n, g = shape
        idx, donor, kind, case, eligible = _select(handle["obs"], n, config)
        features, missing, repeated = _features(handle["var"], config.get("feature"), g)
        X = _matrix(x, shape, idx, step, compact)
    depth = X.sum(axis=1, dtype=np.float64).A1
    if not np.isfinite(depth).all() or np.any(depth <= 0):
        raise ValueError("selected rows must have positive finite depth")
    info = dict(total_rows=int(n), eligible_rows=eligible, sampled_rows=len(idx),
                n_features=int(g), fallback_names=missing, duplicate_names=repeated,
                n_kinds=len(np.unique(kind)), control_donors=len(np.unique(donor[~case])),
                case_donors=len(np.unique(donor[case])), max_cells=config.get("max_cells"),
                seed=config.get("seed", 0))
    return dict(X=X, depth=depth, donor=donor, kind=kind, case=case,
                features=features, info=info)
