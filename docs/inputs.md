# Preparing inputs

Run `python scripts/quickstart21.py trial21` for complete generated NPZ files and settings. All commands require a fresh directory for `--out`. Store real inputs, fitted models and outputs outside the repository.

## Multi-view counts

Each view is one group measured on biological units. The same individual must have the same stable ID in all views, including across datasets. Check identity externally when sources use different conventions. Match features by ID, with each ID unique within a view. Preserve absent features as absent columns. A measured zero is a different observation.

| NPZ key | Layout |
|---|---|
| `groups` | One-dimensional string array of view names |
| `counts__G` | Nonnegative counts, one row per unit and one column per feature in G |
| `samples__G`, `features__G` | Row and column IDs of G |
| `covariates__G` | Optional numeric columns aligned with the rows |
| `case_samples`, `case` | Optional unit IDs and binary labels, one label per ID |
| `block_samples`, `blocks` | Optional unit IDs and block labels or a unit-by-block membership/count matrix |

Replace `G` with each group name. Keep diagnostic labels separate from covariates. Use ordinary numeric and Unicode NumPy arrays. Pickled object arrays are disabled.

```python
import numpy as np

with np.load("trial21/train.npz", allow_pickle=False) as data:
    for g in data["groups"]:
        c = data[f"counts__{g}"]
        assert c.shape == (len(data[f"samples__{g}"]), len(data[f"features__{g}"]))
        print(g, c.shape)
```

Run `holdout` for a single dataset. Its default test fraction is 0.35, subject to indivisible blocks. For a separate training and target dataset use `transfer`. A settings file for the generated data is

```json
{"fit_options":{"relations":3,"carriers":30,"panels":2},"detail":[1],"support":true,"B":300}
```

`carriers` is the requested number **per side, per view and per panel**. Reduce it for small tables. Axis numbers start at one. `detail` requests extended diagnostics. `B` controls bootstrap replicates for selected descriptive diagnostics. The quickstart uses a modest number to save time. Remove `fit_options` from settings passed to `apply`.

For H5AD counts use `python -m pip install ".[h5]"`. The multi-view reader sums CSR counts by person and group. For example, if the observation columns are called `unit` and `view`, pass a JSON file containing `{"donor":"unit","kind":"view","min_cells":20}` to `--config`. Use `--target-config` for a second H5AD. Set `"raw":true` only when the raw slot contains the intended counts. Use NPZ for block-aware comparisons. Check identifier mapping and the number of surviving units before testing.

## Aligned role data

The minimal structure for a role comparison includes `activities` shaped units × frames × rows × carriers, `aligned=True`, `unit_ids`, `times`, `row_ids` and `carrier_ids`. Keep the row and carrier coordinate systems fixed across frames. For replacement modelling, specify `caps` as the maximum **additional** fraction per remaining carrier. A value of 1 allows doubling. Define failure masks in `failures` and optionally provide signed additive contributions in `atoms`. A measured loss needs matched challenges and independent justification. The generated `pool.npz` shows a complete example.

Specify the order and maximum interval in settings, for example `{"axis":"time","max_gap":1.0}`. Only declare independent units or rows when supported by the experimental design. See the [methods](methods.md) and [role specification in Japanese](roles16_ja.md).

## Predictive information

For `readback`, use `x` shaped frames × units × features, `unit_ids` in the same order at every frame and optional `quality` shaped frames × units × covariates. Use aligned feature coordinates and a prespecified measurement scale. The measurement sequence supplies the order. The result describes predictability conditional on quality adjustment.
