from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from geomag.datasets import x5_uplift_data
from geomag.uplift import (
    LEARNERS,
    assignment_auc,
    ate_and_se,
    balance_table,
    bootstrap_gain,
    class_transform_target,
    gain_curve,
    incremental_gain,
    model_features,
    run_experiment,
    scores_fingerprint,
)

SECTION = {
    "dataset": "synthetic",
    "learning": {
        "n_estimators": 40,
        "learning_rate": 0.1,
        "num_leaves": 7,
        "min_child_samples": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
    },
    "bootstrap_qini": 5,
    "bootstrap_profit": 5,
    "cost_ratio_c_over_ate": [0.5, 1.0],
}


@pytest.fixture(scope="module")
def experiment():
    """Синтетический RCT: эффект рассылки +25 п.п. только при x0 > 0, иначе 0."""
    rng = np.random.default_rng(0)
    n = 8000
    x = pd.DataFrame(rng.normal(size=(n, 4)), columns=[f"x{i}" for i in range(4)])
    t = rng.integers(0, 2, n)
    tau = 0.25 * (x.x0 > 0).to_numpy()
    y = (rng.random(n) < 0.2 + t * tau).astype(int)
    return x, t, y, tau


def test_ate_and_se_formula():
    t = np.array([1, 1, 0, 0])
    y = np.array([1.0, 0.0, 0.0, 0.0])
    ate, se = ate_and_se(t, y)
    assert ate == pytest.approx(0.5)
    assert se == pytest.approx(np.sqrt(0.25 / 2 + 0.0))


def test_incremental_gain_at_full_coverage_equals_ate(experiment):
    _, t, y, _ = experiment
    ate, _ = ate_and_se(t, y)
    score = np.random.default_rng(1).random(len(y))
    assert incremental_gain(score, t, y, 1.0) == pytest.approx(ate, abs=1e-12)


def test_gain_curve_agrees_with_incremental_gain(experiment):
    _, t, y, tau = experiment
    grid = np.array([0.1, 0.3, 0.5, 1.0])
    curve = gain_curve(tau + 1e-6 * np.arange(len(y)), t, y, grid)
    for phi, value in zip(grid, curve, strict=True):
        assert value == pytest.approx(
            incremental_gain(tau + 1e-6 * np.arange(len(y)), t, y, phi), abs=1e-12
        )


def test_oracle_ranking_beats_random_targeting(experiment):
    _, t, y, tau = experiment
    oracle = incremental_gain(tau + 1e-6 * np.arange(len(y)), t, y, 0.5)
    random = incremental_gain(np.random.default_rng(2).random(len(y)), t, y, 0.5)
    assert oracle > 1.5 * random


def test_balance_table_flags_imbalance():
    t = np.array([0, 1] * 50)
    x = pd.DataFrame(
        {
            "balanced": np.tile([1.0, 2.0, 2.0, 1.0], 25),
            "shifted": t * 5.0 + np.tile([0.0, 1.0], 50),
        }
    )
    bal = balance_table(x, t).set_index("feature").std_diff
    assert abs(bal["balanced"]) < 1e-9 and bal["shifted"] > 1.0


def test_run_experiment_learns_the_heterogeneity(experiment):
    x, t, y, _ = experiment
    out = run_experiment(x, t, y, SECTION, folds=3, seed=0)
    ranking = out["ranking"].set_index("model")
    assert set(ranking.index) == set(LEARNERS) | {"Random"}
    informative = ranking.loc[list(LEARNERS), "qini_auc"]
    assert (informative > ranking.loc["Random", "qini_auc"] + 0.01).sum() >= 3
    # профиль IG: охват 50 % лучших должен давать почти весь эффект массовой рассылки
    best = ranking.loc[list(LEARNERS), "ig_50"].max()
    assert best > 0.8 * ranking.loc["Random", "ig_100"]
    assert {"gain", "gain_ci_lo", "gain_ci_hi", "opt_phi", "c_over_ate"} <= set(
        out["profit"].columns
    )
    assert (out["profit"].gain > 0).all()
    splits = out["profit_splits"]
    assert splits.share_positive.between(0, 1).all() and (splits.gain_median > 0).all()
    assert out["summary"].n.iloc[0] == len(y)
    curves = out["curves"]
    assert curves.phi.between(0, 1).all() and set(curves.model) == set(LEARNERS) | {"Random"}


def test_class_transform_weights_recover_uplift_under_unbalanced_assignment():
    # доля воздействия 75 %: без весов 2P(Z=1)-1 смещено, с весами равно p1 - p0
    rng = np.random.default_rng(1)
    n, p1, p0 = 400_000, 0.30, 0.20
    t = (rng.random(n) < 0.75).astype(int)
    y = np.where(t == 1, rng.random(n) < p1, rng.random(n) < p0).astype(int)
    z, w = class_transform_target(t, y)
    weighted = 2 * np.average(z, weights=w) - 1
    unweighted = 2 * z.mean() - 1
    assert weighted == pytest.approx(p1 - p0, abs=0.005)
    assert abs(unweighted - (p1 - p0)) > 0.1


def test_class_transform_ranks_assignment_when_a_feature_leaks_it():
    """Lenta case: no heterogeneity, but a feature is related to the treatment group."""
    rng = np.random.default_rng(3)
    n = 20_000
    t = (rng.random(n) < 0.75).astype(int)
    x = pd.DataFrame({"noise": rng.normal(size=n), "leak": rng.normal(size=n) + 0.5 * t})
    params = {**SECTION["learning"], "verbose": -1, "random_state": 0}
    assert assignment_auc(x, t, params) > 0.6
    section = {"exclude_features": ["leak"]}
    clean = model_features(x, section)
    assert list(clean.columns) == ["noise"]
    assert assignment_auc(clean, t, params) == pytest.approx(0.5, abs=0.02)


def test_scores_fingerprint_depends_on_features_values_and_params():
    x = pd.DataFrame({"a": np.arange(100.0), "b": 1.0})
    base = scores_fingerprint(x, {"p": 1})
    assert base == scores_fingerprint(x.copy(), {"p": 1, "n_jobs": 8})
    assert base != scores_fingerprint(x, {"p": 2})
    assert base != scores_fingerprint(x[["a"]], {"p": 1})
    assert base != scores_fingerprint(x.assign(b=2.0), {"p": 1})


def test_bootstrap_gain_covers_a_clear_effect_and_shape(experiment):
    _, t, y, tau = experiment
    scores = dict.fromkeys(LEARNERS, tau + 1e-6 * np.arange(len(y)))
    gain = bootstrap_gain(scores, t, y, [0.125, 0.25], n_boot=20)
    assert gain.shape == (20, 2)
    assert (np.percentile(gain, 2.5, axis=0) > 0).all()


def test_x5_features_ignore_redemptions_after_the_purchase_history(tmp_path, monkeypatch):
    raw = tmp_path / "raw" / "x5"
    raw.mkdir(parents=True)
    (tmp_path / "interim").mkdir()
    ids = ["before", "after", "never"]
    pd.DataFrame({"client_id": ids, "treatment_flg": [1, 0, 1], "target": [1, 1, 0]}).to_csv(
        raw / "uplift_train.csv.gz", index=False
    )
    pd.DataFrame(
        {
            "client_id": ids,
            "first_issue_date": "2018-01-01 10:00:00",
            "first_redeem_date": ["2019-03-18 20:00:00", "2019-04-02 12:00:00", None],
            "age": 40,
            "gender": "F",
        }
    ).to_csv(raw / "clients.csv.gz", index=False)
    pd.DataFrame(
        {
            "client_id": ids,
            "date": pd.Timestamp("2019-01-10"),
            "total": 100.0,
            "store": "s",
            "n_items": 2.0,
        }
    ).to_parquet(tmp_path / "interim" / "x5_receipts.parquet")
    monkeypatch.setenv("GEOMAG_DATA_DIR", str(tmp_path))
    x, _, _ = x5_uplift_data()
    assert x.never_redeemed.tolist() == [0, 1, 1]
    assert x.redeem_lag.notna().tolist() == [True, False, False]
