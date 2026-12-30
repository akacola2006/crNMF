# crNMF 2.1

**Discover conserved relationships beyond their molecular carriers.**

[日本語](README_JA.md) · [Mathematical methods](docs/methods.md) · [Synthetic benchmarks](docs/benchmarks.md) · [Citation](CITATION.cff)

Does a pattern recur across groups when different features carry it? If a contributor drops out, can the remaining contributors reproduce the same pattern under explicit limits?

crNMF is a Python research toolkit for these questions. For example, each group can be a cell type measured in the same set of individuals. It learns a signed score for each group, freezes its features and weights, and tests agreement in held-out individuals. A separate model assesses replacement under specified constraints.

**Scope.** This release contains software, generated examples and synthetic benchmarks only. It includes no participant data, trained study models or empirical results. It is intended for methodological research. A statistical association, a simulated replacement and recovery after a measured challenge support different conclusions.

## Run the example

Use Python 3.10 or newer in a fresh virtual environment. Run these commands from the repository root.

```sh
python -m pip install .
python -m crnmf --version
python scripts/quickstart21.py trial21
```

Choose a **new** output directory for each run. Open `trial21/discovery/report.html` locally. The example generates four views, trains on 50 simulated units and evaluates 40 held-out units. Each analysis writes an HTML report, JSON results and a manifest of output hashes.

The following two examples produce the **same increase in residual loss** for a fixed failure. Inspect the middle transition in the paired failure results.

| Synthetic example | Residual increase | Replacement effect | Demand effect |
|---|---:|---:|---:|
| `trial21/pool` · a substitute changes | 0.354 | 0.354 | 0.000 |
| `trial21/demand` · the missing contribution changes | 0.354 | 0.000 | 0.354 |

Only the first example meets the model's replacement-loss criterion. The `concentration` example checks whether concentration alone explains the loss. The `longitudinal` example compares predictive information across measurements.

## Choose the analysis

| Question | Command | Input |
|---|---|---|
| Can I discover a relation and evaluate a held-out subset? | `holdout` | One multi-view dataset |
| Does it transfer to a separate dataset? | `transfer` | Training and evaluation datasets |
| Can I reuse the exact trained scoring rule? | `apply` | A saved model and a new dataset |
| Could other carriers replace the same lost contribution? | `roles` | Aligned activities, failures and replacement limits |
| Does one measurement predict other features less well over time? | `readback` | Matched longitudinal observations |
| What do repeated challenges or untested directions establish? | `recovery`, `probes`, `capacity` | Explicit challenge data or model constraints |

The main discovery algorithm is spectral. It constructs two nonnegative feature lists for each signed score. The package also includes KL-NMF budget analysis. `find` and `confirm` implement the earlier exploratory workflow. Use `python -m crnmf --help` to list commands.

### Replay the example

```sh
python -m crnmf transfer trial21/train.npz --target trial21/test.npz --settings trial21/options.json --out new_run
python -m crnmf apply trial21/test.npz --model new_run/model.json --independent --out replay
python -m crnmf roles trial21/pool.npz --settings trial21/roles.json --out pool_check
python -m crnmf readback trial21/series.npz --out time_check
```

Reusing the test table checks numerical reproducibility. It supplies no additional independent evidence. With `apply`, pass `--independent` only after verifying that training and target units do not overlap.

## Input and validation

- Multi-view NPZ files contain the group names in `groups`. For each name `G`, supply `counts__G` (nonnegative units × features), `samples__G` (unique unit IDs), `features__G` (unique feature IDs) and optionally `covariates__G` (numeric rows in unit order). Keep IDs consistent across groups. Use NumPy string arrays for labels. Object arrays are unsupported.
- Optional group comparison uses `case_samples` and binary `case`. Supply `block_samples` and `blocks` for shared measurement blocks. H5AD aggregation requires the `h5` extra and a JSON column map. See [input examples](docs/inputs.md).
- Keep all observations from one person together. Fix settings before examining the evaluation set. Group-specific feature assignment is a design constraint. Check measurement coverage, composition and batch effects before interpreting feature differences.
- `roles` can locate **candidate intervals** on a supplied ordered axis. Any replacement claim depends on the failure definition, capacities, measurement precision and interval spacing. A recovered pattern alone does not establish the ability to recover again.

## Check the installation

```sh
python -m pip install ".[h5,conic]"
python -m unittest discover -s tests -v
python scripts/verify21.py
```

The smoke check generates all inputs in a temporary directory. [Benchmark instructions](docs/benchmarks.md) include nulls, weak signals and a measurement-efficiency counterexample. Keep derived outputs outside version control. Treat locally generated reports and fitted models as potentially sensitive.

## Citation and distribution

Cite **crNMF 2.1.0** with the [versioned repository](https://github.com/akacola2006/crNMF/tree/v2.1.0). See [NOTICE.md](NOTICE.md) for provenance and the current licensing status.
