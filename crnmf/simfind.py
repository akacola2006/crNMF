"""Known-answer worlds for `find`: several groups of cells from the same donors."""
import numpy as np


def world(seed=0, donors=60, groups=4, genes=3000, carriers=150, size=.35, noise=.35, private=.5, genotype=.35, leak=.03, depth=4e5, null=False,
          same=True):
    """Relation 1: groups 0, 1, 2, each with carriers of its own.  Relation 2 (same=True): groups 0 and 3, the same carriers.
    Also there: two private patterns in every group, a donor effect of each gene common to all groups (genotype), RNA of the other
    groups leaking in, unequal depth, a declared covariate that moves many genes.  null: no shared relation."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1.3, genes)
    mu = base + rng.normal(0, .8, (groups, genes))
    cov = rng.normal(size=donors)
    L = np.repeat(mu[:, None], donors, 1)
    geno = rng.normal(0, genotype, (donors, genes)) * (rng.random(genes) < .3)
    cv = rng.normal(0, .15, genes)
    truth = []
    for g in range(groups):
        L[g] += geno + np.outer(cov, cv + rng.normal(0, .1, genes)) + rng.normal(0, noise, (donors, genes))
        for _ in range(2):
            k = rng.choice(genes, carriers, replace=False)
            L[g][:, k] += np.outer(rng.normal(size=donors), private * size / .35 * rng.choice([-1, 1], carriers))
    if not null:
        s = rng.normal(size=donors)
        free = rng.permutation(genes)
        for g in range(3):
            k = free[g * carriers:(g + 1) * carriers]
            sign = rng.choice([-1, 1], carriers)
            L[g][:, k] += np.outer(s, size * sign)
            truth.append((0, g, k, sign))
        if same and groups > 3:
            s2 = rng.normal(size=donors)
            k = free[3 * carriers:4 * carriers]
            sign = rng.choice([-1, 1], carriers)
            for g in (0, 3):
                L[g][:, k] += np.outer(s2, size * sign)
                truth.append((1, g, k, sign))
    P = np.exp(L)
    P /= P.sum(2, keepdims=True)
    mix = P.mean(0, keepdims=True)
    P = (1 - leak) * P + leak * mix
    n = depth * np.exp(rng.normal(0, .5, (groups, donors)))
    C = rng.poisson(P * n[:, :, None])
    names = np.array([f'g{i:05d}' for i in range(genes)])
    who = np.array([f'd{i:03d}' for i in range(donors)])
    G = [f'group{g}' for g in range(groups)]
    return dict(tables={g: C[i] for i, g in enumerate(G)}, samples={g: who for g in G}, features={g: names for g in G},
                covariates={g: cov[:, None] for g in G}), truth


def leaking(seed=0, donors=60, genes=3000, carriers=300, size=.6, leak=.08, depth=4e5, noise=.3):
    """No relation is shared. Group 0 has a strong pattern of its own, and a share of its RNA, unequal between donors, lies in the
    tables of the other groups. Many genes are far higher in one group than in the others."""
    rng = np.random.default_rng(seed)
    groups = 4
    mu = rng.normal(0, 1.3, genes) + rng.normal(0, 1.3, (groups, genes))
    L = np.repeat(mu[:, None], donors, 1) + rng.normal(0, noise, (groups, donors, genes))
    for g in range(groups):
        k = rng.choice(genes, carriers, replace=False)
        L[g][:, k] += np.outer(rng.normal(size=donors), (size if g == 0 else .3) * rng.choice([-1, 1], carriers))
    P = np.exp(L)
    P /= P.sum(2, keepdims=True)
    e = np.clip(leak * np.exp(rng.normal(0, .5, (groups, donors))), 0, .5)[:, :, None]
    e[0] = 0
    P = (1 - e) * P + e * P[:1]
    C = rng.poisson(P * (depth * np.exp(rng.normal(0, .5, (groups, donors))))[:, :, None])
    names = np.array([f'g{i:05d}' for i in range(genes)])
    who = np.array([f'd{i:03d}' for i in range(donors)])
    G = [f'group{g}' for g in range(groups)]
    return dict(tables={g: C[i] for i, g in enumerate(G)}, samples={g: who for g in G}, features={g: names for g in G})
