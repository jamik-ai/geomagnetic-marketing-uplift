"""Is the assignment of the mailings independent of the features, and does it matter for the effect?

For X5 and for three feature sets of Lenta (published, without ``response_*``, after the audit):

* AUC of predicting the arm on held-out customers and its permutation p-value (classification
  permutation test, Gagnon-Bartsch and Shem-Tov 2019);
* joint balance of all means and missing-value flags: Mahalanobis distance between the arms with a
  chi-square and a permutation p-value (Hansen and Bowers 2008);
* Kolmogorov-Smirnov tests of every distribution with the Bonferroni correction;
* average effect without adjustment, by strata of the propensity score, by IPW and by AIPW with
  cross-fitted models. If the arms differ only by chance, the estimates agree;
* share of the effect from 30 % of customers (independent test) with and without IPW weights.

Results: reports/results/lenta_balance_tests.csv, lenta_ate_sensitivity.csv
"""

from __future__ import annotations

import argparse
from importlib import import_module

import numpy as np
import pandas as pd
from scipy.stats import chi2, ks_2samp, norm, rankdata

from geomag.config import load_config
from geomag.datasets import leak_experiment
from geomag.evaluate import Ranking
from geomag.io import save_table
from geomag.nested import NestedEvaluation, grid_position
from geomag.protocol import audit_features
from geomag.uplift import ate_and_se, balance_table, lgbm_params

SETS = [("x5", "clean"), ("lenta", "all"), ("lenta", "clean"), ("lenta", "audited")]
N_PERM_AUC, N_PERM_JOINT, FOLDS, CHUNK = 2000, 200, 3, 50_000


def permutation_auc(x, t, params, rng) -> tuple[float, float]:
    """Held-out AUC of the arm; under independence the labels of the held-out half are random."""
    import lightgbm as lgb

    ix = rng.permutation(len(t))
    train, test = ix[: len(ix) // 2], ix[len(ix) // 2 :]
    model = lgb.LGBMClassifier(**params).fit(x.iloc[train], t[train])
    ranks = rankdata(model.predict_proba(x.iloc[test])[:, 1])
    n1 = int(t[test].sum())
    n0 = len(test) - n1

    def auc(rank_sum: float) -> float:
        return (rank_sum - n1 * (n1 + 1) / 2) / (n1 * n0)

    observed = auc(ranks[t[test] == 1].sum())
    null = [auc(rng.permutation(ranks)[:n1].sum()) for _ in range(N_PERM_AUC)]
    p = (1 + np.sum(np.abs(np.array(null) - 0.5) >= abs(observed - 0.5))) / (N_PERM_AUC + 1)
    return float(observed), float(p)


def numeric_chunk(x: pd.DataFrame, mean: pd.Series, sd: pd.Series, flags: list[str]) -> np.ndarray:
    z = ((x - mean) / sd).fillna(0.0)
    return np.column_stack([z.to_numpy(float), x[flags].isna().to_numpy(float)])


def joint_balance(x: pd.DataFrame, t: np.ndarray, rng) -> tuple[float, int, float, float]:
    """Mahalanobis distance between the arm means: statistic, rank, chi-square and permutation p."""
    n, n1 = len(t), int(t.sum())
    mean, sd = x.mean(), x.std()
    keep = sd.index[sd > 0]
    flags = [c for c in x.columns if x[c].isna().any()]
    labels = np.column_stack([t, *(rng.permutation(t) for _ in range(N_PERM_JOINT))]).astype("i1")
    gram, cross, total = 0.0, 0.0, 0.0
    for start in range(0, n, CHUNK):
        part = slice(start, start + CHUNK)
        z = numeric_chunk(x[keep].iloc[part], mean[keep], sd[keep], flags)
        gram, total = gram + z.T @ z, total + z.sum(axis=0)
        cross = cross + z.T @ labels[part].astype(float)
    covariance = gram / n - np.outer(total, total) / n**2
    difference = cross / n1 - (total[:, None] - cross) / (n - n1)
    values, vectors = np.linalg.eigh(covariance)
    good = values > 1e-6 * values.max()  # collinear features
    root = vectors[:, good].T @ difference / np.sqrt(values[good])[:, None]
    statistic = (root**2).sum(axis=0) * n1 * (n - n1) / n
    rank = int(good.sum())
    p_perm = (1 + np.sum(statistic[1:] >= statistic[0])) / (N_PERM_JOINT + 1)
    return float(statistic[0]), rank, float(chi2.sf(statistic[0], rank)), float(p_perm)


def cross_fitted(x, t, y, params, seed) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Out-of-fold propensity score and outcome models of both arms."""
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedKFold

    e, mu1, mu0 = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    for tr, te in StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(t, t * 2 + y):
        xt, xe, tt, yt = x.iloc[tr], x.iloc[te], t[tr], y[tr]
        e[te] = lgb.LGBMClassifier(**params).fit(xt, tt).predict_proba(xe)[:, 1]
        for arm, out in ((1, mu1), (0, mu0)):
            model = lgb.LGBMClassifier(**params).fit(xt[tt == arm], yt[tt == arm])
            out[te] = model.predict_proba(xe)[:, 1]
    return np.clip(e, 0.01, 0.99), mu1, mu0


def effects(t, y, e, mu1, mu0) -> list[tuple[str, float, float]]:
    """Average effect and its standard error by four estimators."""
    out = [("разность средних", *ate_and_se(t, y))]
    strata = pd.qcut(pd.Series(e).rank(method="first"), 10, labels=False).to_numpy()
    parts = [ate_and_se(t[strata == s], y[strata == s]) for s in range(10)]
    out.append(
        (
            "страты по propensity score (10)",
            float(np.mean([p[0] for p in parts])),
            float(np.sqrt(np.sum([p[1] ** 2 for p in parts])) / 10),
        )
    )
    w1, w0 = t / e, (1 - t) / (1 - e)
    m1, m0 = np.average(y, weights=w1), np.average(y, weights=w0)
    influence = w1 / w1.mean() * (y - m1) - w0 / w0.mean() * (y - m0)
    out.append(("IPW", float(m1 - m0), float(influence.std() / np.sqrt(len(y)))))
    pseudo = mu1 - mu0 + w1 * (y - mu1) - w0 * (y - mu0)
    out.append(("AIPW", float(pseudo.mean()), float(pseudo.std() / np.sqrt(len(y)))))
    return out


def analyse(name: str, features: str, cfg: dict) -> tuple[dict, list[dict]]:
    up = cfg["uplift"]
    params = lgbm_params(up[name]["learning"], up["seed"])
    rng = np.random.default_rng([up["seed"], 32])
    x, t, y = leak_experiment(name, features)
    if features == "audited":
        x = x.drop(columns=audit_features(x, t))
    e, mu1, mu0 = cross_fitted(x, t, y, params, up["seed"])
    auc, p_auc = permutation_auc(x, t, params, rng)
    numeric = x.select_dtypes("number")
    statistic, rank, p_chi2, p_perm = joint_balance(numeric, t, rng)
    ks = [ks_2samp(*(numeric.loc[t == a, c].dropna() for a in (1, 0))) for c in numeric]
    balance = balance_table(x, t)
    critical = norm.isf(0.01 / (2 * len(balance)))
    missing = balance_table(numeric.isna().astype(float).loc[:, numeric.isna().any()], t)
    test = {
        "dataset": name,
        "features": features,
        "n_features": x.shape[1],
        "assignment_auc": auc,
        "auc_p_perm": p_auc,
        "joint_statistic": statistic,
        "joint_df": rank,
        "joint_p_chi2": p_chi2,
        "joint_p_perm": p_perm,
        "max_abs_z": balance.z.abs().max(),
        "max_abs_std_diff": balance.std_diff.abs().max(),
        "n_mean_flagged": int((balance.z.abs() > critical).sum()),
        "max_ks": max(k.statistic for k in ks),
        "n_ks_flagged": sum(k.pvalue < 0.01 / len(ks) for k in ks),
        "n_missing_flagged": int((missing.z.abs() > critical).sum()) if len(missing) else 0,
        "propensity_p01": np.quantile(e, 0.01),
        "propensity_p99": np.quantile(e, 0.99),
    }
    rows = []
    for estimator, value, se in effects(t, y, e, mu1, mu0):
        rows.append(
            {
                "dataset": name,
                "features": features,
                "quantity": "средний эффект, п.п.",
                "estimator": estimator,
                "estimate": 100 * value,
                "se": 100 * se,
                "ci_lo": 100 * (value - 1.96 * se),
                "ci_hi": 100 * (value + 1.96 * se),
            }
        )
    del x, numeric
    folds, _, _ = import_module("29_nested_scores").nested_folds(name, features)
    ev = NestedEvaluation(folds, t, y)
    share = t.mean()
    weight = t * share / e + (1 - t) * (1 - share) / (1 - e)
    at = grid_position(0.3)
    for estimator, w in (("без весов", np.ones(len(y))), ("IPW", weight)):
        ig = [
            Ranking(f[f"test/{m}"], t[f["test"]], y[f["test"]]).gain(w[f["test"]])
            for f, m in zip(folds, ev.chosen, strict=True)
        ]
        ig = np.mean(ig, axis=0)
        rows.append(
            {
                "dataset": name,
                "features": features,
                "quantity": "доля эффекта на 30 % клиентов",
                "estimator": estimator,
                "estimate": ig[at] / ig[-1],
            }
        )
    return test, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", type=int, choices=range(len(SETS)), help="print one set only")
    args = parser.parse_args()
    cfg = load_config()
    sets = SETS if args.set is None else [SETS[args.set]]
    results = [analyse(name, features, cfg) for name, features in sets]
    tests = pd.DataFrame([r[0] for r in results])
    ate = pd.DataFrame([row for r in results for row in r[1]])
    if args.set is None:
        save_table(tests, "lenta_balance_tests", decimals=5)
        save_table(ate, "lenta_ate_sensitivity", decimals=5)
    print(tests.T.to_string())
    print(ate.round(4).to_string())


if __name__ == "__main__":
    main()
