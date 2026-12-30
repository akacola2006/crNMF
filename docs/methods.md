# How to interpret crNMF 2.1

The package separates three questions. Each command has its own input and evidence requirements.

| Command | Input | Question |
|---|---|---|
| `transfer`, `holdout`, `apply` | One nonnegative sample-by-feature table per group | Does a relation discovered in one set of samples recur in another? |
| `roles` | Aligned activities by unit, frame, row and carrier | If a specified set of carriers fails, how much of its contribution can the remaining carriers replace under stated limits? |
| `readback` | Matched measurements by time, unit and feature | Does the later measurement contain less information about other features, even when the observed relation remains similar? |

## Discover and test a relation

Here a group is a measurement view of the same units. A carrier is a feature that contributes to a score. Match units and features by stable IDs. Features can differ across views.

**Discovery.** The `transfer` search is a spectral procedure. On the training set it filters counts, adjusts log relative abundances for supplied covariates and scales the residuals. It shrinks the spectrum of each view by subtracting the median positive eigenvalue of its sample Gram matrix and clipping at zero. For the resulting aligned matrices $X_g$, the search uses a symmetric operator with entries

$$
M_{(g,i),(h,j)} =
\mathbf{1}\{g\ne h\}\mathbf{1}\{i\ne j\}
X_{g,i}^{\mathsf T} X_{h,j}.
$$

Here $i,j$ denote feature IDs. The leading directions are rotated by varimax when fitting multiple axes. Within an axis, each feature goes to the view where its absolute loading ranks highest relative to other features. The algorithm forms successive disjoint panels of positive and negative loadings, with nonnegative weights on each side. Distinct panel membership follows from the design and by itself says nothing about biological specificity.

**Frozen projection.** For a side $P$, let $c_i$ be the observed count, $\mu_i$ its training mean relative abundance and $w_i$ its positive weight. Over available features compute

$$
F(P) = \log\left(\sum_{i\in P}w_i c_i/\mu_i + 0.5\max_{i\in P}w_i\right).
$$

The score is $F(P_+)-F(P_-)$ centered and scaled using training statistics. By default each side needs 90% feature coverage. Missing columns and measured zeros have different meanings. Even adequate coverage can leave bias.

**Evaluation.** `mean_r` averages the available correlations between each view and a weighted combination of the others after target-side adjustment. A separate screen computes partial correlations against the other views' first panels on complete first-panel rows. Approximate one-sided Fisher lower limits use a Bonferroni correction across all fitted axes, views and panel ranks. Default `supported` status requires at least two first-panel lower limits above 0.30, each with at least 20 units and 8 residual test degrees of freedom. Repeated samples or supplied target blocks restrict this screen to descriptive use.

With `detail` enabled for an axis, inspect `parallel` for agreement across panel ranks. With three or more views, `exchange` compares each pair's own and exchanged panels against a score that excludes both views. A gap can reflect measurement quality. Swapping panels changes the measurement rule and provides no direct evidence that one carrier can perform another's function.

## Separate demand from replacement capacity

For each unit, center carrier columns over aligned rows to obtain $V_t$. The relation distance is one minus the Frobenius cosine between $V_0V_0^{\mathsf{T}}$ and $V_tV_t^{\mathsf{T}}$. This distance can stay small through changes of amplitude or sign. Check amplitude, signed agreement on shared carriers and active-carrier turnover separately.

For a centered carrier column $v$, the default contribution is $\mathrm{vec}(vv^{\mathsf{T}})$. Alternatively supply additive contributions in common coordinates. Stack contributions as columns and divide by the norm of their sum at each frame to obtain $A_t$. For fixed binary failure mask $b$ and additional capacity limits $c_j$, compute

$$
D_{ij}(b)=\min_{0\le x\le(1-b)\odot c_j}\|A_i b-A_j x\|_2 .
$$

Row $i$ sets demand and column $j$ supplies replacements. Across adjacent frames, the average replacement effect is

$$
S=\tfrac12[(D_{01}-D_{00})+(D_{11}-D_{10})].
$$

The remaining change $D_{11}-D_{00}-S$ is the average demand effect. Inspect both fixed-demand differences and the optimization bounds. The model needs explicit `caps`. Independently measured `observed_loss` is evaluated separately.

For localization, specify an ordered axis and `max_gap`. Four-frame windows test whether the relation stays within tolerance while a loss rises sharply and persists. The check also requires a matching failure mask and, for modeled losses, deterioration under both fixed demands. A candidate localizes a sampled interval under these assumptions. State order alone cannot establish time order.

## Measure predictive information

For adjacent frames $0,1$, `readback` predicts each feature $k$ at frame $i$ from all other features at frame $j$. Ridge regression uses a fixed penalty of 5 by default. The intercept and any quality covariates from both frames are unpenalized. Using leave-one-unit-out errors, compute

$$
L_{ij}=\frac1p\sum_{k=1}^p
\frac{\mathrm{SSE}_{ijk}}{\mathrm{SSE}_{ik,\mathrm{baseline}}},
$$

where the baseline uses only the intercept and quality covariates. Positive $L_{01}-L_{00}$ and $L_{11}-L_{10}$ indicate worse prediction from later inputs for both targets. The candidate screen requires lower bounds above 0.10 for both increases and above 0.80 for both residual alignment and off-diagonal correlation alignment by default. It uses approximate jackknife bounds adjusted across transitions and repeats the loss check after training-fold scaling. Reverse-time prediction is descriptive. Biological reserve remains unmeasured.

## Independent evaluation

Keep each unit's views together. `holdout` splits before fitting and keeps connected measurement blocks intact when provided. `transfer` checks source and target IDs for overlap by default. For `apply`, verify independence externally before declaring it. Fix thresholds, axis choices and preprocessing before examining the evaluation data. Reusing the same data to choose settings makes the result exploratory. Shared batch effects, measurement drift and unmeasured composition changes can survive all three analyses.
