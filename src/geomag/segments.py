"""H4: поведенческие сегменты клиентов и неоднородность реакции на бурю.

Схема без утечки: сегменты строятся по признакам *поведения* (не по реакции на бури) на одной
случайной половине клиентов (A); эффект бури оценивается по чекам/операциям другой половины (B),
куда клиенты назначаются в ближайший кластер. Равенство эффектов по сегментам проверяется тестом
Вальда в совместной регрессии с кластеризацией ошибок по датам.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

# ------------------------------------------------------------------ общая регрессия по сегментам


def stacked_segment_effects(
    parts: Sequence[dict],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Совместная регрессия: свой эффект бури, свои контроли и константа в каждом сегменте.

    ``parts[g]`` содержит ``storm`` (n_g,), ``ctrl`` (n_g × k), ``y`` (n_g,) и ``cluster`` (n_g,)
    — идентификатор даты для кластеризации ошибок. Возвращает эффекты (K,), их ошибки (K,) и
    p-значение теста Вальда H0: все эффекты равны.
    """
    k_seg = len(parts)
    k_ctrl = parts[0]["ctrl"].shape[1]
    rows = []
    for g, part in enumerate(parts):
        n = len(part["y"])
        storm_block = np.zeros((n, k_seg))
        storm_block[:, g] = part["storm"]
        ctrl_block = np.zeros((n, k_ctrl * k_seg + k_seg))
        ctrl_block[:, g * k_ctrl : (g + 1) * k_ctrl] = part["ctrl"]
        ctrl_block[:, k_ctrl * k_seg + g] = 1.0
        rows.append(np.column_stack([storm_block, ctrl_block]))
    x = np.vstack(rows)
    y = np.concatenate([p["y"] for p in parts])
    clusters = pd.factorize(np.concatenate([p["cluster"] for p in parts]))[0]
    res = sm.OLS(y, x).fit(cov_type="cluster", cov_kwds={"groups": clusters})
    restr = np.zeros((k_seg - 1, x.shape[1]))
    for i in range(k_seg - 1):
        restr[i, i], restr[i, i + 1] = 1.0, -1.0
    p_equal = float(res.wald_test(restr, scalar=True).pvalue)
    return res.params[:k_seg], res.bse[:k_seg], p_equal


# ------------------------------------------------------------------ X5


def x5_client_features(receipts: pd.DataFrame) -> pd.DataFrame:
    """Поведенческие признаки клиента X5 по чекам окна."""
    f = receipts.groupby("client_id").agg(
        n_rec=("date", "size"),
        n_days=("date", "nunique"),
        spend=("total", "sum"),
        mean_check=("total", "mean"),
        n_store=("store", "nunique"),
        items=("n_items", "mean"),
    )
    f["wk"] = receipts.assign(w=receipts.date.dt.dayofweek >= 5).groupby("client_id").w.mean()
    f["cv_check"] = receipts.groupby("client_id").total.std().fillna(0) / f.mean_check
    return f


def x5_segments(
    receipts: pd.DataFrame,
    start: str,
    n_clusters: int = 3,
    n_components: int = 5,
    seed: int = 0,
) -> dict[str, object]:
    """Сегментация клиентов X5: PCA + K-means на половине A.

    Возвращает метки клиентов, профили сегментов, силуэт по числу кластеров и чеки половины B
    с метками сегментов.
    """
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    r = receipts[receipts.date >= start].copy()
    rng = np.random.default_rng(seed)
    clients = r.client_id.unique()
    half_a = pd.Series(rng.random(len(clients)) < 0.5, index=clients)
    r["A"] = r.client_id.map(half_a)
    f = x5_client_features(r)
    z = np.log1p(f.clip(lower=0))
    a = half_a.reindex(f.index).to_numpy()
    scaler = StandardScaler().fit(z[a])
    pca = PCA(n_components, random_state=seed).fit(scaler.transform(z[a]))
    za = pca.transform(scaler.transform(z[a]))
    sample = rng.choice(len(za), 20000, replace=False)
    silhouette = pd.DataFrame(
        [
            {
                "k": k,
                "silhouette": silhouette_score(
                    za[sample], KMeans(k, n_init=5, random_state=seed).fit_predict(za[sample])
                ),
            }
            for k in (2, 3, 4)
        ]
    )
    km = KMeans(n_clusters, n_init=10, random_state=seed).fit(za)
    labels = pd.Series(km.predict(pca.transform(scaler.transform(z))), index=f.index)
    profile = (
        f.assign(seg=labels)
        .groupby("seg")
        .agg(
            share=("n_rec", "size"),
            n_rec=("n_rec", "mean"),
            spend=("spend", "mean"),
            mean_check=("mean_check", "mean"),
            n_store=("n_store", "mean"),
        )
    )
    profile["share"] /= profile.share.sum()
    half_b = r[~r.A].assign(seg=lambda d: d.client_id.map(labels))
    return {"labels": labels, "profile": profile, "silhouette": silhouette, "half_b": half_b}


# ------------------------------------------------------------------ банк


def bank_client_features(
    transactions_csv: str | Path,
    online: Iterable[int],
    food: Iterable[int],
    travel: Iterable[int],
    cash: Iterable[int],
    chunksize: int = 3_000_000,
) -> pd.DataFrame:
    """Поведенческие признаки банковского клиента (один проход по файлу транзакций).

    Число активных дней суммируется по чанкам, поэтому день на границе чанков может быть
    посчитан дважды (пренебрежимо мало; на оценки не влияет).
    """
    online, food, travel, cash = set(online), set(food), set(travel), set(cash)
    parts = []
    for ch in pd.read_csv(
        transactions_csv, usecols=["client", "date", "amt", "mcc"], chunksize=chunksize
    ):
        ch["wk"] = pd.to_datetime(ch.date).dt.dayofweek >= 5
        ch["on"] = ch.mcc.isin(online)
        ch["food"] = ch.mcc.isin(food)
        ch["trav"] = ch.mcc.isin(travel)
        ch["cash"] = ch.mcc.isin(cash)
        ch["ln"] = np.log1p(ch.amt.clip(lower=0))
        ch["d"] = ch.date.str[:10]
        by_client = ch.groupby("client")
        part = by_client.agg(
            n=("amt", "size"),
            amt=("amt", "sum"),
            on=("on", "sum"),
            food=("food", "sum"),
            trav=("trav", "sum"),
            cash=("cash", "sum"),
            wk=("wk", "sum"),
            lsum=("ln", "sum"),
            lsq=("ln", lambda s: (s**2).sum()),
        ).join(by_client.d.nunique().rename("nd"))
        parts.append(part)
    c = pd.concat(parts).groupby(level=0).sum()
    f = pd.DataFrame(
        {
            "ln_n": np.log1p(c.n),
            "ln_amt": np.log1p(c.amt.clip(lower=0)),
            "ticket": np.log1p((c.amt / c.n).clip(lower=0)),
            "ln_days": np.log1p(c.nd),
            "sh_on": c.on / c.n,
            "sh_food": c.food / c.n,
            "sh_trav": c.trav / c.n,
            "sh_cash": c.cash / c.n,
            "sh_wk": c.wk / c.n,
        }
    )
    f["cv"] = np.sqrt(np.maximum(c.lsq / c.n - (c.lsum / c.n) ** 2, 0))
    return f


def bank_segments(f: pd.DataFrame, n_clusters: int = 3, seed: int = 0) -> dict[str, object]:
    """Сегментация банковских клиентов: автоэнкодер (10→16→4→16→10) + K-means на половине A.

    Для сравнения обучается K-means на исходных (стандартизованных) признаках.
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import davies_bouldin_score, silhouette_score
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(seed)
    a = rng.random(len(f)) < 0.5
    scaler = StandardScaler().fit(f[a])
    z = scaler.transform(f)
    autoencoder = MLPRegressor(
        hidden_layer_sizes=(16, 4, 16),
        activation="relu",
        max_iter=200,
        random_state=seed,
        early_stopping=True,
    ).fit(z[a][:100000], z[a][:100000])

    def encode(x: np.ndarray) -> np.ndarray:
        h = x
        for w, b in list(zip(autoencoder.coefs_, autoencoder.intercepts_, strict=True))[:2]:
            h = np.maximum(h @ w + b, 0)
        return h

    latent_a = encode(z[a])
    km_raw = KMeans(n_clusters, n_init=5, random_state=seed).fit(z[a])
    km_ae = KMeans(n_clusters, n_init=5, random_state=seed).fit(latent_a)
    quality = pd.DataFrame(
        {
            "method": ["K-means (признаки)", "Автоэнкодер + K-means"],
            "silhouette": [
                silhouette_score(z[a], km_raw.labels_),
                silhouette_score(latent_a, km_ae.labels_),
            ],
            "davies_bouldin": [
                davies_bouldin_score(z[a], km_raw.labels_),
                davies_bouldin_score(latent_a, km_ae.labels_),
            ],
        }
    )
    seg = pd.Series(km_ae.predict(encode(z)), index=f.index)
    profile = (
        f.assign(seg=seg)
        .groupby("seg")
        .agg(
            share=("ln_n", "size"),
            n_tx=("ln_n", lambda s: np.expm1(s).mean()),
            sh_on=("sh_on", "mean"),
            sh_food=("sh_food", "mean"),
            sh_trav=("sh_trav", "mean"),
            sh_cash=("sh_cash", "mean"),
            ticket=("ticket", lambda s: np.expm1(s).mean()),
        )
    )
    profile["share"] /= profile.share.sum()
    return {
        "segments": seg,
        "half_a": pd.Series(a, index=f.index),
        "quality": quality,
        "profile": profile,
    }


def bank_segment_day(
    transactions_csv: str | Path,
    segments: pd.Series,
    half_a: pd.Series,
    online: Iterable[int],
    offline: Iterable[int],
    chunksize: int = 3_000_000,
) -> pd.DataFrame:
    """Число операций по сегментам, дням и каналам (on/off/oth) — только клиенты половины B."""
    online, offline = set(online), set(offline)
    in_b = ~half_a
    rows = []
    for ch in pd.read_csv(
        transactions_csv, usecols=["client", "date", "amt", "mcc"], chunksize=chunksize
    ):
        ch = ch[ch.client.map(in_b).fillna(False)].copy()
        ch["seg"] = ch.client.map(segments)
        ch["ch"] = np.where(ch.mcc.isin(online), "on", np.where(ch.mcc.isin(offline), "off", "oth"))
        ch["date"] = ch.date.str[:10]
        rows.append(ch.groupby(["seg", "date", "ch"]).agg(n=("amt", "size")).reset_index())
    out = pd.concat(rows).groupby(["seg", "date", "ch"], as_index=False).n.sum()
    out["date"] = pd.to_datetime(out["date"])
    return out


# ------------------------------------------------------------------ causal forest (CATE)


def client_day_panel(
    receipts: pd.DataFrame, clients: Iterable, dates: pd.DatetimeIndex
) -> pd.DataFrame:
    """Число чеков клиента по дням (клиенты × даты, пропуски — нули)."""
    r = receipts[receipts.client_id.isin(set(clients))]
    counts = r.groupby(["client_id", "date"]).size().unstack(fill_value=0)
    return counts.reindex(index=list(clients), columns=dates, fill_value=0)


def storm_cate_forest(
    panel: pd.DataFrame,
    features: pd.DataFrame,
    storm: np.ndarray,
    day_controls: np.ndarray,
    seed: int = 0,
    n_estimators: int = 200,
    min_samples_leaf: int = 2000,
):
    """Causal forest (CausalForestDML) для эффекта бури на покупки клиента.

    Наблюдение — пара «клиент × день». Исход — число чеков клиента в день, делённое на его
    среднее за окно (эффект в долях обычной активности, как у логарифма в регрессиях);
    воздействие — буря ``storm`` (общая для всех клиентов в день); календарные и погодные
    контроли ``day_controls`` снимаются на первом шаге (двойное машинное обучение);
    неоднородность ``tau(x)`` ищется лесом по признакам клиента ``features``. Перекрёстное
    обучение первого шага группируется по клиентам, чтобы дни одного клиента не попадали в обе
    части.

    Модели первого шага линейные, как в основной регрессии. Буря задана на уровне дня, а дневные
    контроли (сплайн, погода) однозначно определяют день; гибкая модель (бустинг) запоминает дни
    бурь, остаток воздействия становится почти нулевым, и оценка эффекта разваливается.
    """
    from econml.dml import CausalForestDML
    from sklearn.linear_model import LinearRegression

    n_cl, n_days = panel.shape
    rel = panel.to_numpy(float) / panel.to_numpy(float).mean(axis=1, keepdims=True)
    y = rel.ravel()  # порядок: клиент, затем день
    t = np.tile(storm, n_cl)
    w = np.tile(day_controls, (n_cl, 1))
    x = np.repeat(features.loc[panel.index].to_numpy(float), n_days, axis=0)
    groups = np.repeat(np.arange(n_cl), n_days)
    est = CausalForestDML(
        model_y=LinearRegression(),
        model_t=LinearRegression(),
        discrete_treatment=False,
        cv=2,
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        max_samples=0.2,
        random_state=seed,
        n_jobs=-1,
    )
    est.fit(y, t, X=x, W=w, groups=groups)
    return est
