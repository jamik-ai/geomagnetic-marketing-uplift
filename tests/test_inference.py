from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.multitest import multipletests

from geomag.inference import (
    block_permutation_distribution,
    block_permutation_test,
    calendar_placebo,
    cumulative_effect,
    daily_design,
    event_study,
    fit_hac,
    hac_se_scalar,
    holm_adjust,
    lag_matrix,
    monthly_fe_controls,
    residualizer,
)


def _ar1(n, rho, rng):
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = rho * e[t - 1] + rng.standard_normal()
    return e


def _frame(n=120, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2019-01-01", periods=n)
    storm = (rng.random(n) < 0.15).astype(int)
    return pd.DataFrame({"storm": storm, "holiday": (rng.random(n) < 0.05).astype(int)}, index=idx)


def test_lag_matrix_shifts_with_zero_fill():
    m = lag_matrix([1, 0, 1, 1], 2)
    assert m.shape == (4, 3)
    assert m[:, 0].tolist() == [1, 0, 1, 1]
    assert m[:, 1].tolist() == [0, 1, 0, 1]
    assert m[:, 2].tolist() == [0, 0, 1, 0]


def test_daily_design_has_full_column_rank():
    df = _frame()
    df["temp"] = np.random.default_rng(1).normal(size=len(df))
    s, ctrl = daily_design(df, spline_df=6, weather=["temp"], lags=3)
    assert s.shape == (len(df), 4)
    x = np.column_stack([np.ones(len(df)), s, ctrl])
    assert np.linalg.matrix_rank(x) == x.shape[1]  # сплайн не дублирует константу


def test_monthly_fe_controls_dimensions():
    idx = pd.date_range("2020-01-01", "2020-06-30")
    ctrl = monthly_fe_controls(
        idx, np.zeros(len(idx)), ("2020-03-28", "2020-05-11"), np.ones((len(idx), 3))
    )
    # 5 месячных индикаторов + 6 дней недели + праздник + локдаун + 3 погодных
    assert ctrl.shape == (len(idx), 5 + 6 + 1 + 1 + 3)
    with_dom = monthly_fe_controls(idx, np.zeros(len(idx)), day_of_month=True)
    # 5 месячных + 6 дней недели + праздник + 30 индикаторов числа месяца
    assert with_dom.shape == (len(idx), 5 + 6 + 1 + 30)


def test_hac_scalar_matches_statsmodels():
    rng = np.random.default_rng(3)
    n = 300
    ctrl = rng.normal(size=(n, 4))
    storm = (rng.random(n) < 0.2).astype(float)
    y = 0.5 * storm + ctrl @ [1, -1, 0.5, 0] + _ar1(n, 0.5, rng)
    res = fit_hac(y, storm[:, None], ctrl, maxlags=7)
    q = residualizer(ctrl)
    ts = storm - q @ (q.T @ storm)
    ty = y - q @ (q.T @ y)
    beta = ts @ ty / (ts @ ts)
    resid = ty - beta * ts
    assert beta == pytest.approx(res.params[1], rel=1e-10)
    assert hac_se_scalar(ts, resid, 7)[0] == pytest.approx(res.bse[1], rel=1e-8)


def test_cumulative_effect_sums_lag_coefficients():
    rng = np.random.default_rng(5)
    n = 400
    storm = (rng.random(n) < 0.2).astype(float)
    s = lag_matrix(storm, 2)
    y = s @ [0.3, 0.2, 0.1] + 0.05 * rng.standard_normal(n)
    res = fit_hac(y, s, rng.normal(size=(n, 2)), 5)
    cum, se = cumulative_effect(res, 2)
    assert cum == pytest.approx(0.6, abs=0.05) and se > 0


def _exact_permutation_stats(y, storm, ctrl, blocks):
    """Полный перебор перестановок внутри блоков для малого примера."""
    q = residualizer(ctrl)
    ty = y - q @ (q.T @ y)
    groups = [np.where(np.asarray(blocks) == b)[0] for b in dict.fromkeys(blocks)]
    stats = []
    per_block = [set(itertools.permutations(storm[g])) for g in groups]
    for combo in itertools.product(*per_block):
        s = np.empty(len(storm))
        for g, vals in zip(groups, combo, strict=True):
            s[g] = vals
        ts = s - q @ (q.T @ s)
        stats.append(ts @ ty / (ts @ ts))
    return np.array(stats)


def test_permutation_distribution_is_uniform_within_blocks():
    rng = np.random.default_rng(7)
    blocks = ["a"] * 6 + ["b"] * 6
    storm = np.array([1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], dtype=float)
    ctrl = rng.normal(size=(12, 1))
    y = rng.normal(size=12)
    exact = _exact_permutation_stats(y, storm, ctrl, blocks)
    _, sampled = block_permutation_distribution(y, storm, ctrl, blocks, 0, n_perm=40000, seed=1)
    assert sampled.mean() == pytest.approx(exact.mean(), abs=0.03 * exact.std())
    assert sampled.std() == pytest.approx(exact.std(), rel=0.03)
    assert np.quantile(sampled, 0.9) == pytest.approx(
        np.quantile(exact, 0.9), abs=0.08 * exact.std()
    )


def test_permutation_distribution_matches_brute_force_lstsq():
    """Статистика через теорему Фриша–Во совпадает с прямым МНК с константой и контролями."""
    rng = np.random.default_rng(11)
    n = 48
    blocks = np.repeat(np.arange(4), 12)
    storm = (rng.random(n) < 0.25).astype(float)
    ctrl = rng.normal(size=(n, 3))
    y = 0.4 * storm + ctrl @ [1, 2, -1] + rng.standard_normal(n)
    obs, _ = block_permutation_distribution(y, storm, ctrl, blocks, lags=2, n_perm=10)
    x = np.column_stack([np.ones(n), lag_matrix(storm, 2), ctrl])
    direct = np.linalg.lstsq(x, y, rcond=None)[0][1:4].sum()
    assert obs == pytest.approx(direct, rel=1e-9)


def test_permutation_test_controls_size_and_detects_effect():
    rng = np.random.default_rng(13)
    n = 360
    blocks = np.repeat(np.arange(12), 30)
    storm = (rng.random(n) < 0.15).astype(float)
    ctrl = rng.normal(size=(n, 2))
    rejections = 0
    for r in range(120):
        y = ctrl @ [1.0, -1.0] + np.random.default_rng(100 + r).standard_normal(n)
        rejections += block_permutation_test(y, storm, ctrl, blocks, n_perm=199, seed=r)[1] < 0.05
    assert rejections / 120 <= 0.12  # номинальный уровень 5 %
    y = 0.5 * storm + ctrl @ [1.0, -1.0] + 0.2 * rng.standard_normal(n)
    est, p = block_permutation_test(y, storm, ctrl, blocks, n_perm=499)
    assert est == pytest.approx(0.5, abs=0.1) and p <= 0.01


def test_permutation_rejects_non_contiguous_blocks():
    with pytest.raises(ValueError, match="подряд"):
        block_permutation_test(
            np.zeros(4), np.array([1.0, 0, 0, 1]), np.zeros((4, 1)), ["a", "b", "a", "b"]
        )


def test_event_study_structure_and_no_pretrend():
    df = _frame(n=300, seed=2)
    rng = np.random.default_rng(2)
    y = 0.4 * df.storm.shift(0).to_numpy() + rng.standard_normal(len(df)) * 0.2
    ctrl = rng.normal(size=(len(df), 2))
    es = event_study(y, df, ctrl, leads_lags=(-3, 5), maxlags=5)
    assert es.k.tolist() == list(range(-3, 6))
    assert es.loc[es.k == 0, "beta_pct"].iloc[0] == pytest.approx(40.0, abs=15.0)
    assert es.joint_lead_p.iloc[0] > 0.01  # предтрендов нет по построению


@pytest.mark.parametrize("delay", [-2, 1, 4])
def test_event_study_time_axis(delay):
    """An outcome moving ``delay`` days after a storm must load on k = delay, not on -delay."""
    df = _frame(n=600, seed=4)
    rng = np.random.default_rng(4)
    y = 0.3 * df.storm.shift(delay).fillna(0).to_numpy() + rng.standard_normal(len(df)) * 0.05
    es = event_study(y, df, np.empty((len(df), 0)), maxlags=5).set_index("k").beta_pct
    assert es[delay] == pytest.approx(30.0, abs=3.0)
    assert es.drop(delay).abs().max() < 5.0


def test_event_study_uses_storms_outside_the_window():
    full = _frame(n=300, seed=5)
    df = full.iloc[100:200]
    y = 0.3 * full.storm.shift(3).reindex(df.index).to_numpy()  # noiseless
    es = event_study(y, df, np.empty((len(df), 0)), full_storm=full.storm).set_index("k")
    assert es.beta_pct[3] == pytest.approx(30.0, abs=1e-6)


def test_calendar_placebo_recovers_the_effect_only_at_the_true_shift():
    history = _frame(n=900, seed=6).storm
    dates = history.index[500:]
    y = 0.2 * history.shift(40).reindex(dates).to_numpy()
    draws = calendar_placebo(y, history, dates, np.empty((len(dates), 0)), range(30, 200))
    assert draws[10] == pytest.approx(0.2)
    assert np.abs(np.delete(draws, 10)).max() < 0.1
    with pytest.raises(ValueError):
        calendar_placebo(y, history, dates, np.empty((len(dates), 0)), [600])


def test_holm_adjust_matches_statsmodels():
    p = [0.011, 0.073, 0.076, 0.905, 0.2]
    expected = multipletests(p, method="holm")[1]
    assert holm_adjust(p) == pytest.approx(expected)
