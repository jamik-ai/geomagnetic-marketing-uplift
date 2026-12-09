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
import warnings
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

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


def scores_fingerprint(x: pd.DataFrame, params: dict[str, Any]) -> str:
    """Short hash of the feature names, a sample of their values and the model parameters.

    Part of the cache file name: scores computed with other features are never reused.
    """
    sample = x.iloc[:: max(1, len(x) // 2000)]
    h = hashlib.sha256(json.dumps(list(map(str, x.columns))).encode())
    h.update(pd.util.hash_pandas_object(sample, index=False).to_numpy().tobytes())
    h.update(
        json.dumps({k: v for k, v in params.items() if k != "n_jobs"}, sort_keys=True).encode()
    )
    return h.hexdigest()[:10]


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

    DR- и R-learner используют модели первого шага с кросс-фиттингом внутри обучающего фолда
    (2 части), а доля воздействия ``e`` известна по дизайну эксперимента.

    ``cache_dir`` saves each fold's scores to disk and reuses them on the next call, so a large
    experiment can be computed one fold per process (``only_fold``) with bounded memory and
    resumed after an interruption.
    """
    import lightgbm as lgb  # импорт отложен: тяжёлая зависимость нужна не всем
    from sklearn.model_selection import StratifiedKFold

    warnings.filterwarnings("ignore")
    scores = {k: np.zeros(len(x)) for k in LEARNERS}
    tag = scores_fingerprint(x, params) if cache_dir is not None else ""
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
        xt, tt, yt, xe = x.iloc[tr], t[tr], y[tr], x.iloc[te]
        # S-learner: воздействие как признак
        s = lgb.LGBMClassifier(**params).fit(xt.assign(t=tt), yt)
        scores["S-learner"][te] = (
            s.predict_proba(xe.assign(t=1))[:, 1] - s.predict_proba(xe.assign(t=0))[:, 1]
        )
        # T-learner: отдельные модели для групп
        m1 = lgb.LGBMClassifier(**params).fit(xt[tt == 1], yt[tt == 1])
        m0 = lgb.LGBMClassifier(**params).fit(xt[tt == 0], yt[tt == 0])
        scores["T-learner"][te] = m1.predict_proba(xe)[:, 1] - m0.predict_proba(xe)[:, 1]
        # Трансформация класса (Jaskowski–Jaroszewicz)
        z, w = class_transform_target(tt, yt)
        ct = lgb.LGBMClassifier(**params).fit(xt, z, sample_weight=w)
        scores["Class-transform"][te] = 2 * ct.predict_proba(xe)[:, 1] - 1
        # X-learner (Künzel et al.): имитированные эффекты и взвешивание по доле воздействия
        p1, p0 = m1.predict_proba(xt)[:, 1], m0.predict_proba(xt)[:, 1]
        r1 = lgb.LGBMRegressor(**params).fit(xt[tt == 1], yt[tt == 1] - p0[tt == 1])
        r0 = lgb.LGBMRegressor(**params).fit(xt[tt == 0], p1[tt == 0] - yt[tt == 0])
        e = tt.mean()
        scores["X-learner"][te] = e * r0.predict(xe) + (1 - e) * r1.predict(xe)
        # DR-learner (Kennedy): регрессия AIPW-псевдоисхода на признаки
        mu1, mu0, m = cross_fit_nuisances(xt, tt, yt, params, seed)
        pseudo = mu1 - mu0 + tt * (yt - mu1) / e - (1 - tt) * (yt - mu0) / (1 - e)
        dr = lgb.LGBMRegressor(**params).fit(xt, pseudo)
        scores["DR-learner"][te] = dr.predict(xe)
        # R-learner (Nie–Wager): остатки Робинсона, цель (Y - m) / (T - e) с весами (T - e)^2
        t_res = tt - e
        rl = lgb.LGBMRegressor(**params).fit(xt, (yt - m) / t_res, sample_weight=t_res**2)
        scores["R-learner"][te] = rl.predict(xe)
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
    rng: np.random.Generator,
    n_boot: int,
    dataset: str,
) -> pd.DataFrame:
    """Качество ранжирования: Qini (с бутстреп-интервалом), AUUC, uplift@30 %, IG(30/50/100 %)."""
    from sklift.metrics import qini_auc_score, uplift_at_k, uplift_auc_score

    n = len(y)
    rows = []
    for name, s in scores.items():
        boot = []
        for _ in range(n_boot):
            ix = rng.integers(0, n, n)
            boot.append(qini_auc_score(y[ix], s[ix], t[ix]))
        rows.append(
            {
                "dataset": dataset,
                "model": name,
                "qini_auc": qini_auc_score(y, s, t),
                "qini_ci_lo": np.percentile(boot, 2.5),
                "qini_ci_hi": np.percentile(boot, 97.5),
                "auuc": uplift_auc_score(y, s, t),
                "uplift_at_30": uplift_at_k(y, s, t, strategy="overall", k=0.3),
                "ig_30": incremental_gain(s, t, y, 0.3),
                "ig_50": incremental_gain(s, t, y, 0.5),
                "ig_100": incremental_gain(s, t, y, 1.0),
            }
        )
    return pd.DataFrame(rows)


def half_split(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Случайное деление индексов ``0..n-1`` на половину для выбора и половину для оценки."""
    perm = rng.permutation(n)
    return np.sort(perm[: n // 2]), np.sort(perm[n // 2 :])


def profit_table(
    scores: dict[str, np.ndarray],
    best: str,
    t: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    ratios: Iterable[float],
    n_boot: int,
    dataset: str,
    ate: float,
    phis: np.ndarray | None = None,
    split: tuple[np.ndarray, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Прибыль адресной рассылки против массовой при затратах ``c/m`` из ``ratios``.

    Клиенты делятся на две непересекающиеся половины ``split = (sel, ev)``. На ``sel`` выбирается
    оптимальная доля охвата ``phi*``, максимизирующая ``IG(phi) - (c/m) phi``; прибыль, прирост над
    массовой рассылкой и его бутстреп-интервал считаются только на ``ev``. Так выбор охвата не
    завышает оценку прироста (оценки uplift получены вне обучающей выборки кросс-валидацией).
    """
    phis = np.linspace(0.02, 1, 50) if phis is None else phis
    sel, ev = split if split is not None else half_split(len(y), rng)
    ate_ev = float(y[ev][t[ev] == 1].mean() - y[ev][t[ev] == 0].mean())
    rows = []
    for ratio in ratios:
        profit_sel = [incremental_gain(scores[best], t, y, p, sel) - ratio * p for p in phis]
        i = int(np.argmax(profit_sel))
        targeted = incremental_gain(scores[best], t, y, phis[i], ev) - ratio * phis[i]
        mass = ate_ev - ratio
        gains = []
        for _ in range(n_boot):
            ix = ev[rng.integers(0, len(ev), len(ev))]
            ate_b = y[ix][t[ix] == 1].mean() - y[ix][t[ix] == 0].mean()
            targeted_b = incremental_gain(scores[best], t, y, phis[i], ix) - ratio * phis[i]
            gains.append(targeted_b - (ate_b - ratio))
        rows.append(
            {
                "dataset": dataset,
                "best_model": best,
                "c_over_m": ratio,
                "c_over_ate": ratio / ate,
                "opt_phi": phis[i],
                "mass_profit": mass,
                "targeted_profit": targeted,
                "gain": targeted - mass,
                "gain_ci_lo": np.percentile(gains, 2.5),
                "gain_ci_hi": np.percentile(gains, 97.5),
            }
        )
    return pd.DataFrame(rows)


def repeated_split_profit(
    scores: dict[str, np.ndarray],
    t: np.ndarray,
    y: np.ndarray,
    ratios: Iterable[float],
    dataset: str,
    ate: float,
    n_splits: int = 100,
    seed: int = 0,
    phis: np.ndarray | None = None,
) -> pd.DataFrame:
    """Gain of targeting over mass mailing across ``n_splits`` random selection/evaluation splits.

    A single split makes the estimate depend on which clients land in which half. Here, for each
    split the model (by Qini) and the coverage ``phi*`` are chosen on one half and the gain is
    measured on the other; the table reports the median gain over splits, its 5th-95th
    percentiles (spread due to the split) and the share of splits where targeting wins.
    """
    from sklift.metrics import qini_auc_score

    phis = np.linspace(0.02, 1, 50) if phis is None else phis
    ratios = list(ratios)
    rng = np.random.default_rng(seed + 7919)
    gains = np.empty((n_splits, len(ratios)))
    chosen = []
    for r in range(n_splits):
        sel, ev = half_split(len(y), rng)
        best = max(LEARNERS, key=lambda m: qini_auc_score(y[sel], scores[m][sel], t[sel]))
        chosen.append(best)
        ig_sel = gain_curve(scores[best][sel], t[sel], y[sel], phis)
        ate_ev = float(y[ev][t[ev] == 1].mean() - y[ev][t[ev] == 0].mean())
        for j, ratio in enumerate(ratios):
            i = int(np.nanargmax(ig_sel - ratio * phis))
            targeted = incremental_gain(scores[best], t, y, phis[i], ev) - ratio * phis[i]
            gains[r, j] = targeted - (ate_ev - ratio)
    best_counts = pd.Series(chosen).value_counts()
    return pd.DataFrame(
        {
            "dataset": dataset,
            "c_over_m": ratios,
            "c_over_ate": [ratio / ate for ratio in ratios],
            "n_splits": n_splits,
            "gain_median": np.median(gains, axis=0),
            "gain_p05": np.percentile(gains, 5, axis=0),
            "gain_p95": np.percentile(gains, 95, axis=0),
            "share_positive": (gains > 0).mean(axis=0),
            "most_chosen_model": best_counts.index[0],
            "most_chosen_share": best_counts.iloc[0] / n_splits,
        }
    )


def bootstrap_gain(
    scores: dict[str, np.ndarray],
    t: np.ndarray,
    y: np.ndarray,
    ratios: Iterable[float],
    n_boot: int,
    seed: int = 0,
    phis: np.ndarray | None = None,
) -> np.ndarray:
    """Gain over mass mailing in ``n_boot`` customer bootstrap replicates, ``(n_boot, n_ratios)``.

    Unlike the spread over repeated splits (which reuse the same customers and therefore say
    nothing about sampling error), each replicate splits the customers in half and resamples both
    halves; the model and the coverage are chosen on one and the gain is measured on the other.
    """
    from sklift.metrics import qini_auc_score

    phis = np.linspace(0.02, 1, 50) if phis is None else phis
    costs = np.asarray(list(ratios))[:, None]
    rng = np.random.default_rng(seed + 104729)
    out = np.empty((n_boot, len(costs)))
    for r in range(n_boot):
        sel, ev = half_split(len(y), rng)
        sel, ev = rng.choice(sel, len(sel)), rng.choice(ev, len(ev))
        best = max(LEARNERS, key=lambda m: qini_auc_score(y[sel], scores[m][sel], t[sel]))
        ig_sel = gain_curve(scores[best][sel], t[sel], y[sel], phis)
        ig_ev = gain_curve(scores[best][ev], t[ev], y[ev], phis)
        k = np.nanargmax(ig_sel[None, :] - costs * phis[None, :], axis=1)
        out[r] = (ig_ev[k] - costs[:, 0] * phis[k]) - (ig_ev[-1] - costs[:, 0])
    return out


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
    """Полный протокол H5 для одного эксперимента.

    ``section`` — раздел ``[uplift.<name>]`` конфигурации. Возвращает таблицы: сводка эксперимента,
    баланс признаков, качество ранжирования, прибыль и кривые IG(phi)/ATE для рисунков.
    Порядок обращений к генератору случайных чисел фиксирован (воспроизводимость).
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
    rng = np.random.default_rng(seed)
    scores["Random"] = rng.random(n)
    ranking = ranking_table(scores, t, y, rng, section["bootstrap_qini"], name)
    # модель и охват выбираются на одной половине клиентов, прибыль оценивается на другой
    from sklift.metrics import qini_auc_score

    sel, ev = half_split(n, rng)
    best = max(LEARNERS, key=lambda m: qini_auc_score(y[sel], scores[m][sel], t[sel]))
    if "cost_ratio_c_over_m" in section:
        ratios = section["cost_ratio_c_over_m"]
    else:
        ratios = [mult * ate for mult in section["cost_ratio_c_over_ate"]]
    profit = profit_table(
        scores, best, t, y, rng, ratios, section["bootstrap_profit"], name, ate, split=(sel, ev)
    )
    profit_splits = repeated_split_profit(scores, t, y, ratios, name, ate, seed=seed)
    boot = bootstrap_gain(scores, t, y, ratios, section.get("bootstrap_gain", 200), seed)
    profit_splits["gain_ci_lo"], profit_splits["gain_ci_hi"] = np.percentile(boot, [2.5, 97.5], 0)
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
        "profit": profit,
        "profit_splits": profit_splits,
        "curves": curves,
    }
