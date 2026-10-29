"""Симуляция мощности: какой эффект бури способны обнаружить наши тесты.

Идея. Реальный календарь бурь ``S_t`` и реальные контроли сохраняются; исход генерируется как
``y = delta * S + eps``, где ``eps`` — AR(1)-шум с дисперсией и автокорреляцией, оценёнными по
остаткам регрессии на реальных данных. Для каждого ``delta`` (в логарифмических пунктах ≈ %)
доля отвержений нуля при ``alpha`` оценивается для двух тестов: HAC (асимптотический) и
рандомизационного (перестановки внутри месяца). При ``delta = 0`` получаем фактический размер
теста, при ``delta > 0`` — мощность; минимальный обнаруживаемый эффект (MDE) — наименьший
``delta``, при котором мощность достигает 80 %.

Вычисления выполнены через теорему Фриша–Во: остатки и ошибка HAC не зависят от ``delta``, а
перестановочная статистика линейна по ``delta``, поэтому вся сетка эффектов считается матричными
операциями без повторных регрессий.

Там же — калибровка по симуляции: распределение оценки эффекта при ``delta = 0`` в большом числе
реплик AR(1)-шума (``monte_carlo_null``) даёт стандартную ошибку и ``p``-значение
(``monte_carlo_p``), не зависящие ни от асимптотики HAC, ни от допущения обмениваемости,
которое делает перестановочный тест.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from .inference import hac_se_scalar, residualizer


@dataclass(frozen=True)
class NoiseModel:
    """Параметры шума, оценённые по остаткам регрессии на реальных данных."""

    sigma: float
    rho: float
    se_real: float
    beta_real: float


def estimate_noise(y: np.ndarray, storm: np.ndarray, ctrl: np.ndarray, maxlags: int) -> NoiseModel:
    """Оценить sigma, rho и реальную HAC-ошибку эффекта бури."""
    q = residualizer(ctrl)
    ty = y - q @ (q.T @ y)
    ts = storm - q @ (q.T @ storm)
    beta = float(ts @ ty / (ts @ ts))
    resid = ty - beta * ts
    dof = len(y) - q.shape[1] - 1
    sigma = float(np.sqrt(resid @ resid / dof))
    rho = float(np.corrcoef(resid[1:], resid[:-1])[0, 1])
    se = float(hac_se_scalar(ts, resid, maxlags)[0])
    return NoiseModel(sigma=sigma, rho=rho, se_real=se, beta_real=beta)


def ar1_noise(n_rep: int, n: int, sigma: float, rho: float, rng: np.random.Generator) -> np.ndarray:
    """AR(1)-шум со стационарной дисперсией ``sigma**2``, форма ``(n_rep, n)``."""
    z = rng.standard_normal((n_rep, n))
    eps = np.empty((n_rep, n))
    eps[:, 0] = sigma * z[:, 0]
    innovation = sigma * np.sqrt(1.0 - rho**2)
    for t in range(1, n):
        eps[:, t] = rho * eps[:, t - 1] + innovation * z[:, t]
    return eps


def simulate_power(
    storm: np.ndarray,
    ctrl: np.ndarray,
    blocks: Iterable,
    noise: NoiseModel,
    effects: Iterable[float],
    maxlags: int,
    n_rep: int = 2000,
    n_perm: int = 999,
    alpha: float = 0.05,
    seed: int = 0,
) -> pd.DataFrame:
    """Мощность HAC- и перестановочного тестов на сетке ``effects`` (в долях: 0.03 = 3 %)."""
    storm = np.asarray(storm, dtype=float)
    n = len(storm)
    codes = pd.factorize(pd.Series(list(blocks)))[0]
    q = residualizer(ctrl)
    ts = storm - q @ (q.T @ storm)
    rng = np.random.default_rng(seed)

    eps = ar1_noise(n_rep, n, noise.sigma, noise.rho, rng)
    t_eps = eps - (eps @ q) @ q.T  # M @ eps для каждой реплики
    beta0 = t_eps @ ts / (ts @ ts)  # оценка эффекта при delta = 0
    resid = t_eps - beta0[:, None] * ts[None, :]
    se = hac_se_scalar(ts, resid, maxlags)  # не зависит от delta

    # набор перестановок общий для всех реплик и эффектов
    keys = rng.random((n_perm, n)) + 2.0 * codes[None, :]
    s_perm = storm[np.argsort(keys, axis=1)]
    ts_perm = s_perm - (s_perm @ q) @ q.T
    norm_perm = np.sum(ts_perm**2, axis=1)
    slope = ts_perm @ ts / norm_perm  # вклад delta в перестановочную статистику
    base_perm = (t_eps @ ts_perm.T) / norm_perm[None, :]  # (n_rep, n_perm)

    rows = []
    for delta in effects:
        beta = beta0 + delta
        p_hac = 2.0 * norm.sf(np.abs(beta) / se)
        stat = base_perm + delta * slope[None, :]
        p_perm = (1.0 + np.sum(np.abs(stat) >= np.abs(beta)[:, None] * (1 - 1e-12), axis=1)) / (
            n_perm + 1.0
        )
        rows.append(
            {
                "effect_pct": 100 * delta,
                "power_hac": float(np.mean(p_hac < alpha)),
                "power_perm": float(np.mean(p_perm < alpha)),
            }
        )
    return pd.DataFrame(rows)


def monte_carlo_null(
    storm: np.ndarray,
    ctrl: np.ndarray,
    noise: NoiseModel,
    n_rep: int = 20000,
    seed: int = 0,
    batch: int = 2000,
) -> np.ndarray:
    """Оценки эффекта бури при ``delta = 0`` в ``n_rep`` репликах AR(1)-шума.

    Календарь бурь и контроли — реальные. Распределение показывает, какие оценки возникают
    «случайно» при наблюдаемой автокорреляции остатков.
    """
    storm = np.asarray(storm, dtype=float)
    q = residualizer(ctrl)
    ts = storm - q @ (q.T @ storm)
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, n_rep, batch):
        eps = ar1_noise(min(batch, n_rep - start), len(storm), noise.sigma, noise.rho, rng)
        draws.append(((eps - (eps @ q) @ q.T) @ ts) / (ts @ ts))
    return np.concatenate(draws)


def monte_carlo_p(beta_obs: float, null_betas: np.ndarray) -> float:
    """Двустороннее ``p``-значение наблюдаемой оценки относительно симулированного нуля."""
    null_betas = np.asarray(null_betas, dtype=float)
    return float((1.0 + np.sum(np.abs(null_betas) >= abs(beta_obs))) / (len(null_betas) + 1.0))


def mde(effects_pct: np.ndarray, power: np.ndarray, target: float = 0.8) -> float:
    """Наименьший эффект с мощностью >= ``target`` (линейная интерполяция), иначе NaN."""
    effects_pct, power = np.asarray(effects_pct, float), np.asarray(power, float)
    above = np.where(power >= target)[0]
    if len(above) == 0:
        return float("nan")
    i = int(above[0])
    if i == 0:
        return float(effects_pct[0])
    x0, x1, y0, y1 = effects_pct[i - 1], effects_pct[i], power[i - 1], power[i]
    return float(x0 + (target - y0) * (x1 - x0) / (y1 - y0))
