"""Спецификации с контролями, HAC-вывод, рандомизационный тест и событийное исследование.

Воздействие — индикатор геомагнитной бури ``S_t`` — общее для всех единиц в день ``t``.
Поэтому уровневый эффект оценивается условно на календаре и тренде (контроли ниже), а
вывод строится двумя способами: HAC-ошибки Ньюи–Уэста и перестановочный тест, в котором
ряд ``S_t`` перемешивается внутри календарных месяцев (сохраняет сезонную структуру).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix

# --------------------------------------------------------------------------- контроли


def lag_matrix(series: Iterable[float], lags: int) -> np.ndarray:
    """Матрица [S_t, S_{t-1}, ..., S_{t-lags}] с нулями в начале окна."""
    s = pd.Series(np.asarray(list(series), dtype=float))
    return np.column_stack([s.shift(j).fillna(0).to_numpy() for j in range(lags + 1)])


def spline_trend(n: int, df: int) -> np.ndarray:
    """Естественный кубический сплайн по времени.

    Один столбец отброшен, потому что базис покрывает константу.
    """
    basis = dmatrix(f"cr(t, df={df}) - 1", {"t": np.arange(n)}, return_type="dataframe")
    return basis.to_numpy()[:, 1:]


CALENDAR_COLUMNS = ("holiday", "workday_weekend")


def calendar_controls(frame: pd.DataFrame) -> np.ndarray:
    """Календарные индикаторы из ``frame``: праздник и рабочий выходной (если есть)."""
    cols = [c for c in CALENDAR_COLUMNS if c in frame and frame[c].to_numpy().any()]
    return frame[cols].to_numpy(dtype=float)


def daily_design(
    frame: pd.DataFrame,
    spline_df: int,
    weather: Sequence[str] = (),
    storm: str = "storm",
    lags: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Спецификация (1) для коротких окон: день недели, праздник, сплайн-тренд, погода.

    Возвращает матрицу воздействия ``S`` (с лагами) и матрицу контролей ``ctrl``.
    """
    dow = pd.get_dummies(frame.index.dayofweek, prefix="dow", drop_first=True).astype(float)
    ctrl = np.column_stack(
        [dow.to_numpy(), calendar_controls(frame), spline_trend(len(frame), spline_df)]
        + [frame[c].to_numpy() for c in weather]
    )
    s = np.column_stack([frame[storm].shift(j).fillna(0).to_numpy() for j in range(lags + 1)])
    return s, ctrl


def monthly_fe_controls(
    index: pd.DatetimeIndex,
    holiday: Iterable[float] | np.ndarray,
    lockdown: tuple[str, str] | None = None,
    weather: np.ndarray | None = None,
    day_of_month: bool = False,
) -> np.ndarray:
    """Спецификация (1) для длинного банковского окна: эффекты «месяц × год», день недели,
    календарь (праздник и, если есть, рабочий выходной), индикатор локдауна и погода.

    ``day_of_month`` добавляет фиксированные эффекты числа месяца: зарплаты и авансы приходят в
    определённые числа, а перестановки бурь внутри месяца эту структуру не сохраняют.
    """
    ym = pd.get_dummies(index.to_period("M").astype(str), drop_first=True).astype(float)
    dow = pd.get_dummies(index.dayofweek, drop_first=True).astype(float)
    cal = np.asarray(holiday, dtype=float).reshape(len(index), -1)
    cols = [ym.to_numpy(), dow.to_numpy(), cal]
    if lockdown is not None:
        cols.append(((index >= lockdown[0]) & (index <= lockdown[1])).astype(float))
    if weather is not None:
        cols.append(np.asarray(weather, dtype=float))
    if day_of_month:
        cols.append(pd.get_dummies(index.day, drop_first=True).astype(float).to_numpy())
    return np.column_stack(cols)


# --------------------------------------------------------------------------- оценка и HAC


def fit_hac(y: np.ndarray, s: np.ndarray, ctrl: np.ndarray, maxlags: int):
    """МНК с константой, воздействием ``s`` (первые столбцы) и контролями; HAC (Бартлетт)."""
    x = sm.add_constant(np.column_stack([s, ctrl]))
    return sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})


def cumulative_effect(res, lags: int) -> tuple[float, float]:
    """Сумма коэффициентов при S_t ... S_{t-lags} и её стандартная ошибка."""
    r = np.zeros(len(res.params))
    r[1 : 2 + lags] = 1.0
    return float(res.params[1 : 2 + lags].sum()), float(np.sqrt(r @ res.cov_params() @ r))


def hac_se_scalar(s_tilde: np.ndarray, resid: np.ndarray, maxlags: int) -> np.ndarray:
    """HAC-ошибка (Бартлетт) коэффициента при одном регрессоре после очистки от контролей.

    По теореме Фриша–Во совпадает с ошибкой ``fit_hac``. Принимает как один вектор
    ``(n,)``, так и пачку ``(R, n)``; возвращает ошибку(и) ``(R,)``.
    """
    s_tilde = np.atleast_2d(s_tilde)
    u = s_tilde * np.atleast_2d(resid)
    var = np.sum(u * u, axis=1)
    for lag in range(1, maxlags + 1):
        w = 1.0 - lag / (maxlags + 1.0)
        var = var + 2.0 * w * np.sum(u[:, lag:] * u[:, :-lag], axis=1)
    denom = np.sum(s_tilde * s_tilde, axis=1)
    return np.sqrt(var) / denom


# --------------------------------------------------------------------------- перестановки


def residualizer(ctrl: np.ndarray, rcond: float = 1e-10) -> np.ndarray:
    """Ортонормированный базис пространства [1, ctrl]; ``v - Q (Qᵀ v)`` убирает контроли."""
    x0 = np.column_stack([np.ones(len(ctrl)), ctrl])
    u, s, _ = np.linalg.svd(x0, full_matrices=False)
    return u[:, s > rcond * s[0]]


def block_permutation_distribution(
    y: np.ndarray,
    storm: np.ndarray,
    ctrl: np.ndarray,
    blocks: Iterable,
    lags: int = 0,
    n_perm: int = 9999,
    seed: int = 0,
    batch: int = 250,
) -> tuple[float, np.ndarray]:
    """Наблюдаемая статистика и её перестановочное распределение.

    Ряд ``storm`` случайно переставляется внутри блоков ``blocks`` (календарные месяцы; блоки
    должны идти подряд). Статистика — сумма коэффициентов при ``S_t ... S_{t-lags}`` в МНК с
    контролями; считается через теорему Фриша–Во, поэтому полная регрессия на каждой перестановке
    не нужна. Стандартное отклонение распределения — оценка неопределённости при «случайном
    расположении бурь внутри месяца» (design-based), не зависящая от асимптотики HAC.
    """
    y = np.asarray(y, dtype=float)
    storm = np.asarray(storm, dtype=float)
    n = len(y)
    codes = pd.factorize(pd.Series(list(blocks)))[0]
    if len(codes) != n or np.any(np.diff(codes) < 0):
        raise ValueError(
            "блоки перестановок должны идти подряд во времени и совпадать по длине с y"
        )
    q = residualizer(ctrl)
    ty = y - q @ (q.T @ y)
    s_obs = lag_matrix(storm, lags)
    ts_obs = s_obs - q @ (q.T @ s_obs)
    obs = float(np.linalg.lstsq(ts_obs, ty, rcond=None)[0].sum())

    rng = np.random.default_rng(seed)
    stats = np.empty(n_perm)
    width = lags + 1
    for start in range(0, n_perm, batch):
        b = min(batch, n_perm - start)
        keys = rng.random((b, n)) + 2.0 * codes[None, :]
        s_perm = storm[np.argsort(keys, axis=1)]  # перестановка внутри блоков
        lagged = np.zeros((n, b, width))
        for j in range(width):
            lagged[j:, :, j] = s_perm[:, : n - j].T
        flat = lagged.reshape(n, b * width)
        tilde = (flat - q @ (q.T @ flat)).reshape(n, b, width)
        gram = np.einsum("nbl,nbm->blm", tilde, tilde)
        rhs = np.einsum("nbl,n->bl", tilde, ty)
        beta = np.linalg.pinv(gram, rcond=1e-10, hermitian=True) @ rhs[..., None]
        stats[start : start + b] = beta[..., 0].sum(axis=1)
    return obs, stats


def block_permutation_test(
    y: np.ndarray,
    storm: np.ndarray,
    ctrl: np.ndarray,
    blocks: Iterable,
    lags: int = 0,
    n_perm: int = 9999,
    seed: int = 0,
    batch: int = 250,
) -> tuple[float, float]:
    """Рандомизационный тест накопленного эффекта бури: ``(оценка, p-значение)``.

    ``p = (1 + #{|b*| >= |b|}) / (n_perm + 1)``; см. ``block_permutation_distribution``.
    """
    obs, stats = block_permutation_distribution(y, storm, ctrl, blocks, lags, n_perm, seed, batch)
    p = (1.0 + np.sum(np.abs(stats) >= abs(obs) * (1.0 - 1e-12))) / (n_perm + 1.0)
    return obs, float(p)


def calendar_placebo(
    y: np.ndarray,
    storm_history: pd.Series,
    dates: pd.DatetimeIndex,
    ctrl: np.ndarray,
    shifts: Iterable[int],
) -> np.ndarray:
    """Оценки эффекта «бури» для реальных календарей бурь, сдвинутых на ``shifts`` суток.

    Сдвиг сохраняет кластеры бурь и их связь с сезоном солнечной активности, но разрывает связь с
    датами исхода. Распределение показывает, какие оценки спецификация даёт без эффекта; одиночный
    сдвиг — лишь одна точка этого распределения, а соседние сдвиги почти совпадают.
    """
    q = residualizer(ctrl)
    ty = y - q @ (q.T @ y)
    out = []
    for k in shifts:
        s = storm_history.reindex(dates - pd.Timedelta(days=int(k))).to_numpy(dtype=float)
        if np.isnan(s).any():
            raise ValueError(f"сдвиг {k}: ряд бурь не покрывает окно")
        ts = s - q @ (q.T @ s)
        out.append(ts @ ty / (ts @ ts))
    return np.array(out)


# --------------------------------------------------------------------------- прочее


def event_study(
    y: np.ndarray,
    frame: pd.DataFrame,
    ctrl: np.ndarray,
    leads_lags: tuple[int, int] = (-3, 5),
    maxlags: int = 7,
    storm: str = "storm",
    full_storm: pd.Series | None = None,
) -> pd.DataFrame:
    """Эффекты бури в днях k = -3 ... +5 относительно дня бури и совместный тест предтрендов.

    Регрессор при k равен ``S_{t-k}``: при k < 0 это будущая буря (исход за |k| дней до неё,
    коэффициент должен быть нулевым), при k >= 0 — эффект через k дней после бури.
    ``full_storm`` — ряд бурь за более длинный период; без него дни за краями окна считаются
    спокойными.
    """
    ks = list(range(leads_lags[0], leads_lags[1] + 1))
    source = frame[storm] if full_storm is None else full_storm
    s = np.column_stack([source.shift(k).reindex(frame.index).fillna(0).to_numpy() for k in ks])
    res = fit_hac(y, s, ctrl, maxlags)
    lead_idx = [i for i, k in enumerate(ks) if k < 0]
    restr = np.zeros((len(lead_idx), len(res.params)))
    for row, i in enumerate(lead_idx):
        restr[row, 1 + i] = 1.0
    joint_p = float(res.wald_test(restr, scalar=True).pvalue)
    return pd.DataFrame(
        {
            "k": ks,
            "beta_pct": 100 * res.params[1 : 1 + len(ks)],
            "se_pct": 100 * res.bse[1 : 1 + len(ks)],
            "joint_lead_p": joint_p,
        }
    )


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Поправка Холма на множественные сравнения."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted
