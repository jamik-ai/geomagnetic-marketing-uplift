"""Uplift-моделирование на рандомизированных экспериментах.

Эксперимент задаёт воздействие ``T`` (рассылка) и исход ``Y`` (покупка/конверсия). Модели
оценивают условный эффект ``tau(x) = E[Y(1) - Y(0) | X = x]``; качество ранжирования клиентов по
``tau`` оценивается на отложенных данных (оценки получены кросс-валидацией, вне обучающей части).

Метрики: коэффициент Qini, ``uplift@k``, инкрементальный прирост ``IG(phi)`` — число дополнительных
конверсий на клиента при охвате доли ``phi`` лучших клиентов — и инкрементальная прибыль
``Pi(phi) = m * IG(phi) - c * phi`` в долях маржи ``m``.
"""

from __future__ import annotations

import hashlib
import json
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from geomag.evaluate import Ranking, bootstrap_weights, half_split_inference, two_sided_p
from geomag.inference import holm_adjust

LEARNERS = ("S-learner", "T-learner", "Class-transform", "X-learner", "DR-learner", "R-learner")


def lgbm_params(learning: dict[str, Any], seed: int = 0) -> dict[str, Any]:
    """Параметры LightGBM: из конфигурации плюс фиксированные служебные."""
    return {**learning, "subsample_freq": 1, "verbose": -1, "random_state": seed}


def ate_and_se(t: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Средний эффект рассылки (разность конверсий) и его стандартная ошибка."""
    ate = y[t == 1].mean() - y[t == 0].mean()
    se = np.sqrt(y[t == 1].var() / (t == 1).sum() + y[t == 0].var() / (t == 0).sum())
    return float(ate), float(se)


def class_transform_target(t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Цель и веса трансформации класса (Jaskowski–Jaroszewicz) при любой доле воздействия.

    ``Z = 1{T == Y}``. Без весов ``2 P(Z=1|x) - 1 = tau(x)`` только при доле воздействия 0,5; при
    доле ``e != 0,5`` модель смешивает uplift со склонностью к покупке. Веса ``0,5/e`` для группы
    воздействия и ``0,5/(1-e)`` для контроля выравнивают группы, и тогда
    ``2 P_w(Z=1|x) - 1 = p1(x) - p0(x) = tau(x)``.
    """
    t = np.asarray(t).astype(int)
    e = t.mean()
    z = (t == np.asarray(y).astype(int)).astype(int)
    w = np.where(t == 1, 0.5 / e, 0.5 / (1.0 - e))
    return z, w


def model_features(x: pd.DataFrame, section: dict[str, Any]) -> pd.DataFrame:
    """Drop ``exclude_features`` of the experiment (measured after or because of the treatment)."""
    return x.drop(columns=section.get("exclude_features", []))


def assignment_auc(
    x: pd.DataFrame, t: np.ndarray, params: dict[str, Any], seed: int = 0, n_max: int = 200_000
) -> float:
    """Held-out AUC of predicting the treatment from the features (0.5 under randomisation).

    A value above 0.5 means some features carry information about the assignment. A learner such as
    the class transformation then ranks customers by assignment probability instead of uplift, and
    its Qini is inflated.
    """
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score

    ix = np.random.default_rng(seed).permutation(len(t))[:n_max]
    train, test = ix[: len(ix) // 2], ix[len(ix) // 2 :]
    model = lgb.LGBMClassifier(**params).fit(x.iloc[train], t[train])
    return float(roc_auc_score(t[test], model.predict_proba(x.iloc[test])[:, 1]))


def balance_table(x: pd.DataFrame, t: np.ndarray) -> pd.DataFrame:
    """Стандартизованные разности средних признаков между группами (проверка рандомизации).

    ``z`` — разность в единицах её стандартной ошибки при рандомизации.
    """
    e = np.mean(t)
    se = 1.0 / np.sqrt(len(t) * e * (1.0 - e))
    rows = []
    for col in x.columns:
        v = pd.to_numeric(x[col], errors="coerce")
        if v.notna().sum() == 0 or v.std() == 0:
            continue
        d = float((v[t == 1].mean() - v[t == 0].mean()) / v.std())
        rows.append({"feature": col, "std_diff": d, "z": d / se})
    return pd.DataFrame(rows)


ALGORITHM = "learners-2"  # bump when the training code changes: old cached scores are then ignored


def scores_fingerprint(
    x: pd.DataFrame,
    params: dict[str, Any],
    t: np.ndarray,
    y: np.ndarray,
    n_splits: int,
    seed: int,
) -> str:
    """Hash of everything the cached scores depend on.

    Covers all feature values and names, the assignment, the outcome, the model parameters, the
    split and the version of the training code (``ALGORITHM``). It is a part of the cache file name.
    """
    h = hashlib.sha256(json.dumps([ALGORITHM, n_splits, seed, *map(str, x.columns)]).encode())
    for col in x.columns:  # by column: a full copy of a large table does not fit in memory
        h.update(pd.util.hash_pandas_object(x[col], index=False).to_numpy().tobytes())
    h.update(np.asarray(t, dtype=np.int8).tobytes())
    h.update(np.asarray(y, dtype=np.float64).tobytes())
    h.update(
        json.dumps({k: v for k, v in params.items() if k != "n_jobs"}, sort_keys=True).encode()
    )
    return h.hexdigest()[:16]


class Learners:
    """Six fitted uplift learners and two purchase models, with their training time in seconds.

    ``response`` is P(Y | X, T=1), the classical response model trained on mailed customers;
    ``likely_buyers`` is P(Y | X, T=0), a purchase without the mailing. Both are parts of the
    T-learner, so they cost no extra training.
    """

    def __init__(self, models: dict[str, Any], e: float, seconds: dict[str, float]) -> None:
        self.models, self.e, self.seconds = models, e, seconds

    def predict(self, x: pd.DataFrame) -> dict[str, np.ndarray]:
        m, e = self.models, self.e
        p1, p0 = m["m1"].predict_proba(x)[:, 1], m["m0"].predict_proba(x)[:, 1]
        return {
            "S-learner": m["s"].predict_proba(x.assign(t=1))[:, 1]
            - m["s"].predict_proba(x.assign(t=0))[:, 1],
            "T-learner": p1 - p0,
            "Class-transform": 2 * m["ct"].predict_proba(x)[:, 1] - 1,
            "X-learner": e * m["r0"].predict(x) + (1 - e) * m["r1"].predict(x),
            "DR-learner": m["dr"].predict(x),
            "R-learner": m["rl"].predict(x),
            "response": p1,
            "likely_buyers": p0,
        }


def fit_learners(
    x: pd.DataFrame, t: np.ndarray, y: np.ndarray, params: dict[str, Any], seed: int = 0
) -> Learners:
    """Train all learners on the customers ``x, t, y``.

    DR- and R-learner use first-step models cross-fitted inside these customers (two parts); the
    treated share is known by design.
    """
    import lightgbm as lgb  # deferred: a heavy dependency that not everyone needs

    clock = [time.perf_counter()]

    def lap() -> float:
        clock.append(time.perf_counter())
        return clock[-1] - clock[-2]

    e = t.mean()
    m, sec = {}, {}
    m["s"] = lgb.LGBMClassifier(**params).fit(x.assign(t=t.astype("float32")), y)
    sec["S-learner"] = lap()
    m["m1"] = lgb.LGBMClassifier(**params).fit(x[t == 1], y[t == 1])
    sec["response"] = lap()
    m["m0"] = lgb.LGBMClassifier(**params).fit(x[t == 0], y[t == 0])
    sec["likely_buyers"] = lap()
    sec["T-learner"] = sec["response"] + sec["likely_buyers"]
    # class transformation (Jaskowski-Jaroszewicz)
    z, w = class_transform_target(t, y)
    m["ct"] = lgb.LGBMClassifier(**params).fit(x, z, sample_weight=w)
    sec["Class-transform"] = lap()
    # X-learner (Kunzel et al.): imputed effects weighted by the treated share
    p1, p0 = m["m1"].predict_proba(x)[:, 1], m["m0"].predict_proba(x)[:, 1]
    m["r1"] = lgb.LGBMRegressor(**params).fit(x[t == 1], y[t == 1] - p0[t == 1])
    m["r0"] = lgb.LGBMRegressor(**params).fit(x[t == 0], p1[t == 0] - y[t == 0])
    sec["X-learner"] = lap() + sec["T-learner"]
    # DR-learner (Kennedy): regression of the AIPW pseudo-outcome
    mu1, mu0, mean = cross_fit_nuisances(x, t, y, params, seed)
    nuisance = lap()
    pseudo = mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e)
    m["dr"] = lgb.LGBMRegressor(**params).fit(x, pseudo)
    sec["DR-learner"] = lap() + nuisance
    # R-learner (Nie-Wager): Robinson residuals, target (Y - m) / (T - e) with weights (T - e)^2
    residual = t - e
    m["rl"] = lgb.LGBMRegressor(**params).fit(x, (y - mean) / residual, sample_weight=residual**2)
    sec["R-learner"] = lap() + nuisance
    return Learners(m, e, sec)


def out_of_fold_scores(
    x: pd.DataFrame,
    t: np.ndarray,
    y: np.ndarray,
    params: dict[str, Any],
    n_splits: int = 5,
    seed: int = 0,
    on_fold: Callable[[int], None] | None = None,
    cache_dir: Path | None = None,
    only_fold: int | None = None,
) -> dict[str, np.ndarray]:
    """Оценки uplift метаобучателей вне обучающей выборки (стратифицированная CV).

    ``cache_dir`` saves each fold's scores to disk and reuses them on the next call, so a large
    experiment can be computed one fold per process (``only_fold``) with bounded memory and
    resumed after an interruption.
    """
    from sklearn.model_selection import StratifiedKFold

    warnings.filterwarnings("ignore")
    scores = {k: np.zeros(len(x)) for k in LEARNERS}
    tag = scores_fingerprint(x, params, t, y, n_splits, seed) if cache_dir is not None else ""
    folds = StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(x, t * 2 + y)
    for fold, (tr, te) in enumerate(folds, start=1):
        cache = None
        if cache_dir is not None:
            cache = Path(cache_dir) / f"fold{fold}of{n_splits}_seed{seed}_n{len(y)}_{tag}.npz"
            if cache.exists():
                saved = np.load(cache)
                if set(LEARNERS) <= set(saved.files):
                    for k in LEARNERS:
                        scores[k][te] = saved[k]
                    continue
        if only_fold is not None and fold != only_fold:
            continue
        predicted = fit_learners(x.iloc[tr], t[tr], y[tr], params, seed).predict(x.iloc[te])
        for k in LEARNERS:
            scores[k][te] = predicted[k]
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, **{k: scores[k][te] for k in LEARNERS})
        if on_fold:
            on_fold(fold)
    return scores


def cross_fit_nuisances(
    x: pd.DataFrame, t: np.ndarray, y: np.ndarray, params: dict[str, Any], seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Оценки ``E[Y|X,T=1]``, ``E[Y|X,T=0]`` и ``E[Y|X]`` вне обучающей части (2 части)."""
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedKFold

    mu1, mu0, m = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    parts = StratifiedKFold(2, shuffle=True, random_state=seed + 1).split(x, t * 2 + y)
    for a, b in parts:
        xa, ta, ya, xb = x.iloc[a], t[a], y[a], x.iloc[b]
        mu1[b] = lgb.LGBMClassifier(**params).fit(xa[ta == 1], ya[ta == 1]).predict_proba(xb)[:, 1]
        mu0[b] = lgb.LGBMClassifier(**params).fit(xa[ta == 0], ya[ta == 0]).predict_proba(xb)[:, 1]
        m[b] = lgb.LGBMClassifier(**params).fit(xa, ya).predict_proba(xb)[:, 1]
    return mu1, mu0, m


def incremental_gain(
    score: np.ndarray, t: np.ndarray, y: np.ndarray, phi: float, idx: np.ndarray | None = None
) -> float:
    """IG(phi): эффект рассылки среди доли ``phi`` лучших по ``score``, умноженный на ``phi``."""
    idx = np.arange(len(score)) if idx is None else idx
    s_, t_, y_ = score[idx], t[idx], y[idx]
    top = np.argsort(-s_)[: int(phi * len(idx))]
    tt, yy = t_[top], y_[top]
    return float((yy[tt == 1].mean() - yy[tt == 0].mean()) * phi)


def gain_curve(score: np.ndarray, t: np.ndarray, y: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """IG(phi) на сетке ``grid`` за один проход (кумулятивные суммы по отсортированным клиентам)."""
    order = np.argsort(-score)
    tt, yy = t[order].astype(float), y[order].astype(float)
    n_t, n_c = np.cumsum(tt), np.cumsum(1 - tt)
    y_t, y_c = np.cumsum(tt * yy), np.cumsum((1 - tt) * yy)
    out = np.full(len(grid), np.nan)
    for i, phi in enumerate(grid):
        k = int(phi * len(score))
        if k >= 1 and n_t[k - 1] > 0 and n_c[k - 1] > 0:
            out[i] = (y_t[k - 1] / n_t[k - 1] - y_c[k - 1] / n_c[k - 1]) * phi
    return out


def ranking_table(
    scores: dict[str, np.ndarray],
    t: np.ndarray,
    y: np.ndarray,
    n_boot: int,
    dataset: str,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Качество ранжирования и парное сравнение моделей.

    The first table has Qini with a bootstrap interval, AUUC, uplift@30 % and IG(30/50/100 %). The
    second one has the difference of Qini for every pair of learners: all models are evaluated on
    the same resampled customers, and the p-values carry the Holm correction for all pairs.
    """
    from sklift.metrics import uplift_at_k, uplift_auc_score

    ranked = {name: Ranking(s, t, y) for name, s in scores.items()}
    rng = np.random.default_rng([seed, 11])
    boot = []
    for _ in range(n_boot):
        w = bootstrap_weights(len(y), rng)
        boot.append([r.qini(w) for r in ranked.values()])
    boot = pd.DataFrame(boot, columns=list(ranked))
    qini = {name: r.qini() for name, r in ranked.items()}
    rows = []
    for name, s in scores.items():
        ig = ranked[name].gain(grid=np.array([0.3, 0.5, 1.0]))
        rows.append(
            {
                "dataset": dataset,
                "model": name,
                "qini_auc": qini[name],
                "qini_ci_lo": boot[name].quantile(0.025),
                "qini_ci_hi": boot[name].quantile(0.975),
                "auuc": uplift_auc_score(y, s, t),
                "uplift_at_30": uplift_at_k(y, s, t, strategy="overall", k=0.3),
                "ig_30": ig[0],
                "ig_50": ig[1],
                "ig_100": ig[2],
            }
        )
    learners = sorted((m for m in scores if m in LEARNERS), key=qini.get, reverse=True)
    pairs = []
    for i, first in enumerate(learners):
        for second in learners[i + 1 :]:
            d = (boot[first] - boot[second]).to_numpy()
            pairs.append(
                {
                    "dataset": dataset,
                    "model_a": first,
                    "model_b": second,
                    "delta_qini": qini[first] - qini[second],
                    "ci_lo": np.quantile(d, 0.025),
                    "ci_hi": np.quantile(d, 0.975),
                    "p": two_sided_p(d),
                }
            )
    paired = pd.DataFrame(pairs)
    paired["p_holm"] = holm_adjust(paired.p)
    return pd.DataFrame(rows), paired


def half_split(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Случайное деление индексов ``0..n-1`` на половину для выбора и половину для оценки."""
    perm = rng.permutation(n)
    return np.sort(perm[: n // 2]), np.sort(perm[n // 2 :])


def run_experiment(
    x: pd.DataFrame,
    t: np.ndarray,
    y: np.ndarray,
    section: dict[str, Any],
    folds: int = 5,
    seed: int = 0,
    on_fold: Callable[[int], None] | None = None,
    cache_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Прежний протокол (повторные деления) для одного эксперимента.

    ``section`` — раздел ``[uplift.<name>]`` конфигурации. Возвращает таблицы: сводка эксперимента,
    баланс признаков, качество ранжирования, парные разности Qini, прибыль при повторных делениях и
    кривые IG(phi)/ATE для рисунков.
    """
    name = section["dataset"]
    n = len(y)
    ate, se = ate_and_se(t, y)
    params = lgbm_params(section["learning"], seed)
    balance = balance_table(x, t)
    balance["used"] = ~balance.feature.isin(section.get("exclude_features", []))
    auc_all = assignment_auc(x, t, params, seed)
    x = model_features(x, section)
    summary = pd.DataFrame(
        [
            {
                "dataset": name,
                "n": n,
                "treated_share": t.mean(),
                "conv_treated": y[t == 1].mean(),
                "conv_control": y[t == 0].mean(),
                "ate": ate,
                "ate_se": se,
                "assignment_auc_all_features": auc_all,
                "assignment_auc": assignment_auc(x, t, params, seed),
            }
        ]
    )
    scores = out_of_fold_scores(x, t, y, params, folds, seed, on_fold, cache_dir)
    n_boot = section["bootstrap"]
    if "cost_ratio_c_over_m" in section:
        costs = np.array(section["cost_ratio_c_over_m"]) / ate
    else:
        costs = np.array(section["cost_ratio_c_over_ate"])
    # модель и охват выбираются на одной половине клиентов, прибыль оценивается на другой
    halves = half_split_inference(scores, t, y, costs, n_boot=n_boot, seed=seed)
    chosen = pd.Series(halves["chosen"]).value_counts()
    profit_splits = pd.DataFrame(
        {
            "dataset": name,
            "baseline": "best",
            "c_over_m": costs * ate,
            "c_over_ate": costs,
            "n_splits": len(halves["gain"]),
            "gain_median": np.median(halves["gain"], axis=0) * ate,
            "gain_p05": np.percentile(halves["gain"], 5, axis=0) * ate,
            "gain_p95": np.percentile(halves["gain"], 95, axis=0) * ate,
            "share_positive": (halves["gain"] > 0).mean(axis=0),
            "most_chosen_model": chosen.index[0],
            "most_chosen_share": chosen.iloc[0] / len(halves["gain"]),
            "gain_ci_lo": np.percentile(halves["boot_gain"], 2.5, axis=0) * ate,
            "gain_ci_hi": np.percentile(halves["boot_gain"], 97.5, axis=0) * ate,
        }
    )
    scores["Random"] = np.random.default_rng(seed).random(n)
    ranking, paired = ranking_table(scores, t, y, n_boot, name, seed)
    grid = np.linspace(0.01, 1.0, 100)
    curves = pd.concat(
        [
            pd.DataFrame(
                {
                    "dataset": name,
                    "model": m,
                    "phi": grid,
                    "ig_over_ate": gain_curve(s, t, y, grid) / ate,
                }
            )
            for m, s in scores.items()
        ],
        ignore_index=True,
    )
    return {
        "summary": summary,
        "balance": balance,
        "ranking": ranking,
        "paired": paired,
        "profit_splits": profit_splits,
        "curves": curves,
    }
