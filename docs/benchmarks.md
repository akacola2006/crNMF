# Synthetic checks for 2.1.0

All results on this page are simulations. The commands below use fixed seeds, generate inputs locally and write JSON under `validation/`. They can replace their own previous outputs. The distribution excludes local result files.

```sh
python scripts/bench_transport21.py 100
python scripts/bench_group21.py
python scripts/bench_support21.py
python scripts/bench_reserve21.py
```

For the reference run, Python 3.14.2, NumPy 2.3.5 and SciPy 1.16.3 were used with one BLAS thread per worker. HDF5 and independent convex checks used h5py 3.15.1, CVXPY 1.9.2 and Clarabel 0.11.1. Numerical differences are possible across platforms.

## Search and transfer

Each simulation contains four views of 100 units, 1,600 features per view, private patterns, gene-specific unit effects, leakage and varying depth. Learn four axes on 55 units and evaluate 45. Under the alternative, exactly three views have an additional common pattern, with distinct carriers. The shuffle permutes target rows within each view independently, carrying along its covariates.

| Scenario | Any supported axis | Exactly the planted three views | Both panels in all three |
|---|---:|---:|---:|
| No planted common pattern | 0/100 | — | — |
| Independent target permutations | 0/100 | — | — |
| Weaker pattern | 97/100 | 92/100 | 2/100 |
| Stronger pattern | 100/100 | 100/100 | 63/100 |

The second column counts simulations with any axis on which at least two first panels pass. The next requires exactly the planted set of views on an axis. The last additionally requires both panels in every planted view on that axis. These are nested conditions. The weaker pattern is frequently detected but seldom passes the strongest panel criterion. Zero detections in 100 simulations is compatible with a nonzero false positive rate. Seeds are reused across scenarios.

## Other checks

- **Group effects.** In 2,000 null simulations per design at label–covariate correlation 0.8, the two-step comparator rejected 24.55% and the joint HC3 regression rejected 5.45%. At 0.98 the new method withheld all estimates. These simulations condition on the specified score model.
- **Support.** The fixed-anchor experiment holds the anchor design apart from discovery. When measurement efficiency alone changed, the observed carrier supports appeared distinct in 20/20 trials. This is a failure of mechanistic identification.
- **Replacement.** On a designed four-frame example, changing the substitute pool and changing demand can produce the same residual increase. With noisy caps the candidate screen flagged 0/100 stationary simulations, 0/30 mild, 24/30 intermediate and 30/30 large drops. These scenarios share seeds and differ in the size of the cap change.

These are development checks on specified generators. They do not establish clinical performance, general superiority, or a biological transition. See [methods](methods.md) for the assumptions behind each estimand.
