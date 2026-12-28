"""Weighted ranking statistics, profit, intervals and the evaluation on independent customers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklift.metrics import qini_auc_score

from geomag.evaluate import (
    COSTS,
    GRID,
    Ranking,
    SplitTables,
    binned_curves,
    bootstrap_weights,
    break_even,
    economic_gain,
    half_split_inference,
    simultaneous_band,
    two_sided_p,
)
from geomag.nested import NestedEvaluation, fold_scores, outer_split
from geomag.protocol import audit_features
from geomag.uplift import LEARNERS, gain_curve

PARAMS = {
    "n_estimators": 30,
    "learning_rate": 0.1,
    "num_leaves": 7,
    "min_child_samples": 50,
    "verbose": -1,
    "random_state": 0,
}


@pytest.fixture(scope="module")
def experiment():
    """The mailing works (+25 pp) only for customers with x0 > 0."""
    rng = np.random.default_rng(0)
    n = 10_000
    x = pd.DataFrame(rng.normal(size=(n, 3)), columns=["x0", "x1", "x2"])
    t = rng.integers(0, 2, n)
    y = (rng.random(n) < 0.2 + 0.25 * t * (x.x0 > 0).to_numpy()).astype(int)
    return x, t, y


@pytest.mark.parametrize("ties", [False, True])
def test_qini_equals_scikit_uplift_with_and_without_weights(experiment, ties):
    x, t, y = experiment
    score = x.x0.round(1).to_numpy() if ties else x.x0.to_numpy()
    ranking = Ranking(score, t, y)
    assert ranking.qini() == pytest.approx(qini_auc_score(y, score, t), abs=1e-12)
    w = bootstrap_weights(len(y), np.random.default_rng(1))
    ix = np.repeat(np.arange(len(y)), w)
    assert ranking.qini(w) == pytest.approx(qini_auc_score(y[ix], score[ix], t[ix]), abs=1e-12)


def test_gain_equals_the_direct_curve(experiment):
    x, t, y = experiment
    score = x.x0.to_numpy()
    direct = gain_curve(score, t, y, GRID)
    # int(0.57 * n) loses one customer to rounding in the direct version
    np.testing.assert_allclose(Ranking(score, t, y).gain(), direct, atol=2e-4)


def test_economic_gain_baselines():
    # mass mailing loses money when a contact costs more than the average effect
    assert economic_gain(0.05, 0.10, 0.3, 0.05, "mass") == pytest.approx(0.05 - 0.015 - 0.05)
    assert economic_gain(0.05, 0.10, 0.3, 0.12, "mass") == pytest.approx(0.05 - 0.036 + 0.02)
    assert economic_gain(0.05, 0.10, 0.3, 0.12, "best") == pytest.approx(0.05 - 0.036)
    with pytest.raises(ValueError):
        economic_gain(0.05, 0.10, 0.3, 0.12, "other")


def test_break_even_interpolates_and_reports_absence():
    costs = np.array([0.0, 0.5, 1.0, 1.5])
    assert break_even(costs, np.array([-1.0, -1.0, 1.0, -1.0])) == pytest.approx(0.75)
    assert break_even(costs, np.array([-1.0, 1.0, -0.1, 1.0])) == np.inf
    assert break_even(costs, np.array([1.0, 1.0, 1.0, 1.0])) == 0.0


def test_simultaneous_band_covers_whole_curves_more_often_than_pointwise():
    rng = np.random.default_rng(2)
    draws = rng.normal(size=(4000, 20))
    lo, hi, critical = simultaneous_band(np.zeros(20), draws)
    inside = ((draws >= lo) & (draws <= hi)).all(axis=1).mean()
    assert inside == pytest.approx(0.95, abs=0.01)
    assert critical > 2.5
    assert two_sided_p(draws[:, 0]) > 0.5 and two_sided_p(draws[:, 0] + 10) < 0.001


def test_binned_curves_match_exact_curves(experiment):
    x, t, y = experiment
    score = x.x0.to_numpy()
    tables = SplitTables([score], t, y, np.random.default_rng(0))
    _, ig = binned_curves(tables.count().sum(axis=1))
    np.testing.assert_allclose(ig[0][4:], Ranking(score, t, y).gain()[4:], atol=1e-10)


def test_half_split_inference_interval_covers_the_reported_median(experiment):
    x, t, y = experiment
    out = half_split_inference(
        {"good": x.x0.to_numpy(), "noise": x.x1.to_numpy()}, t, y, n_splits=30, n_boot=60
    )
    assert (out["chosen"] == "good").all()
    lo, hi = np.percentile(out["boot_gain"], [2.5, 97.5], axis=0)
    at = int(np.argmin(np.abs(COSTS - 1.0)))
    assert lo[at] < np.median(out["gain"], axis=0)[at] < hi[at]
    assert lo[at] > 0


def test_outer_parts_are_disjoint_and_test_parts_cover_everyone(experiment):
    _, t, y = experiment
    tests = []
    for fold in range(5):
        train, validation, test = outer_split(t, y, fold)
        assert len(np.unique(np.r_[train, validation, test])) == len(y)
        assert len(train) == pytest.approx(0.6 * len(y), abs=5)
        tests.append(test)
    assert sorted(np.concatenate(tests)) == list(range(len(y)))


@pytest.fixture(scope="module")
def nested(experiment):
    x, t, y = experiment
    rfm = pd.DataFrame({"r": x.x1, "f": x.x2, "m": x.x1 + x.x2})
    leak = x.assign(leak=x.x1 + 0.5 * t)
    folds = [fold_scores(leak, t, y, rfm, PARAMS, f, audit=audit_features) for f in range(5)]
    return folds, t, y


def test_audit_runs_inside_the_training_part(nested):
    folds, _, _ = nested
    assert all(f["dropped"] in (1, 2) for f in folds)  # the leak and at most one false alarm
    assert sum(f["dropped"] == 1 for f in folds) >= 3


def test_nested_evaluation_finds_the_effect_and_pairs_strategies(nested):
    folds, t, y = nested
    ev = NestedEvaluation(folds, t, y)
    assert set(ev.chosen) <= set(LEARNERS)
    out = ev.run(
        {
            "full": ev.strategy(),
            "at30": ev.strategy(phi=0.3),
            "random": ev.strategy("random", 0.3),
            "same": ev.same_data_strategy(0.3),
        },
        n_boot=40,
    )
    share = out["at30"]["point"]["share"][29]
    assert 0.45 < share < 0.7  # 30 % of customers out of the 50 % who respond: at most 0.6
    assert out["random"]["point"]["share"][29] == pytest.approx(0.3, abs=0.12)
    np.testing.assert_allclose(out["full"]["boot"]["ate"], out["random"]["boot"]["ate"])
    assert out["full"]["boot"]["gain"].shape == (40, len(COSTS))
    at = int(np.argmin(np.abs(COSTS - 1.0)))
    assert np.quantile(out["full"]["boot"]["gain"][:, at], 0.025) > 0


def test_scores_come_from_the_cache_on_the_second_call(experiment, tmp_path):
    x, t, y = experiment
    rfm = x.rename(columns={"x0": "r", "x1": "f", "x2": "m"})
    first = fold_scores(x, t, y, rfm, PARAMS, 0, cache_dir=tmp_path)
    second = fold_scores(x, t, y, rfm, PARAMS, 0, cache_dir=tmp_path)
    assert len(list(tmp_path.glob("*.npz"))) == 1
    np.testing.assert_array_equal(first["test/S-learner"], second["test/S-learner"])
    fold_scores(x, t, 1 - y, rfm, PARAMS, 0, cache_dir=tmp_path)
    assert len(list(tmp_path.glob("*.npz"))) == 2
