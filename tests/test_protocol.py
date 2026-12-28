"""Audited uplift protocol: assignment audit, weighted ranking statistics and claims."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from geomag.protocol import RankedArms, audit_features, claims
from geomag.uplift import incremental_gain


@pytest.fixture
def experiment():
    rng = np.random.default_rng(1)
    n = 8000
    x = pd.DataFrame({f"f{i}": rng.normal(size=n) for i in range(20)})
    t = rng.integers(0, 2, n)
    y = (rng.random(n) < 0.3).astype(int)
    return x, t, y, rng


def test_audit_keeps_randomised_features_and_drops_a_leak(experiment):
    x, t, _, _ = experiment
    assert audit_features(x, t) == []
    assert audit_features(x.assign(leak=x.f0 + 0.3 * t), t) == ["leak"]


def test_audit_finds_a_leak_in_missing_values():
    rng = np.random.default_rng(3)
    t = rng.integers(0, 2, 5000)
    lag = pd.Series(rng.normal(size=5000)).where(rng.random(5000) > 0.2 + 0.2 * t)
    x = pd.DataFrame({"lag": lag, "clean": rng.normal(size=5000)})
    assert audit_features(x, t, missing=False) == []
    assert audit_features(x, t) == ["lag"]


def test_gain_matches_direct_calculation(experiment):
    x, t, y, _ = experiment
    score = x.f0.to_numpy()
    direct = incremental_gain(score, t, y, 0.3) - 0.3 * (y[t == 1].mean() - y[t == 0].mean())
    assert RankedArms(score, t, y).evaluate(np.ones(len(y)), 0.3)[1] == pytest.approx(
        direct, abs=1e-3
    )


def test_integer_weights_equal_repeated_customers(experiment):
    x, t, y, rng = experiment
    score = x.f1.to_numpy()
    ix = np.sort(rng.integers(0, len(y), len(y)))
    weighted = RankedArms(score, t, y).evaluate(np.bincount(ix, minlength=len(y)), 0.3)
    repeated = RankedArms(score[ix], t[ix], y[ix]).evaluate(np.ones(len(y)), 0.3)
    assert weighted[1] == pytest.approx(repeated[1], abs=1e-3)


def test_standard_error_matches_the_spread_over_samples():
    rng = np.random.default_rng(3)
    gains, errors = [], []
    for _ in range(300):
        t, y = rng.integers(0, 2, 2000), (rng.random(2000) < 0.3).astype(int)
        arms = RankedArms(rng.random(2000), t, y)
        gains.append(arms.evaluate(np.ones(2000), 0.3)[1])
        errors.append(arms.standard_error(np.ones(2000), 0.3))
    assert np.mean(errors) == pytest.approx(np.std(gains), rel=0.12)


def test_claims_find_a_real_effect_and_not_noise(experiment):
    x, t, y, rng = experiment
    noise = {"a": x.f0.to_numpy(), "b": x.f1.to_numpy()}
    null = claims(noise, t, y, n_boot=60, n_splits=30).set_index("inference")
    assert not null.claimed["separate_bootstrap"]
    y_effect = np.where((t == 1) & (x.f0 > 0.5) & (rng.random(len(y)) < 0.5), 1, y)
    real = claims(noise, t, y_effect, n_boot=60, n_splits=30).set_index("inference")
    assert real.claimed.all()
    assert (real.gain > 0).all()
