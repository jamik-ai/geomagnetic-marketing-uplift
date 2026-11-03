from __future__ import annotations

import numpy as np
import pytest

from geomag.inference import residualizer
from geomag.power import (
    NoiseModel,
    ar1_noise,
    estimate_noise,
    mde,
    monte_carlo_null,
    monte_carlo_p,
    simulate_power,
)


def _setup(n=600, seed=0):
    rng = np.random.default_rng(seed)
    blocks = np.repeat(np.arange(n // 30), 30)
    storm = (rng.random(n) < 0.15).astype(float)
    ctrl = rng.normal(size=(n, 2))
    return rng, blocks, storm, ctrl


def test_ar1_noise_has_requested_moments():
    eps = ar1_noise(400, 500, sigma=0.3, rho=0.6, rng=np.random.default_rng(0))
    assert eps.std() == pytest.approx(0.3, rel=0.05)
    lag1 = np.mean([np.corrcoef(e[1:], e[:-1])[0, 1] for e in eps])
    assert lag1 == pytest.approx(0.6, abs=0.05)


def test_estimate_noise_recovers_sigma_and_rho():
    rng, _, storm, ctrl = _setup(n=3000)
    eps = ar1_noise(1, 3000, 0.2, 0.5, rng)[0]
    noise = estimate_noise(0.1 * storm + ctrl @ [1, 1] + eps, storm, ctrl, maxlags=7)
    assert noise.sigma == pytest.approx(0.2, rel=0.1)
    assert noise.rho == pytest.approx(0.5, abs=0.07)
    assert noise.beta_real == pytest.approx(0.1, abs=0.05)


def test_simulated_power_is_monotone_and_size_is_reasonable():
    rng, blocks, storm, ctrl = _setup()
    noise = estimate_noise(ar1_noise(1, 600, 0.1, 0.3, rng)[0], storm, ctrl, maxlags=7)
    curve = simulate_power(
        storm,
        ctrl,
        blocks,
        noise,
        [0.0, 0.02, 0.05, 0.10],
        maxlags=7,
        n_rep=400,
        n_perm=199,
        seed=1,
    )
    assert curve.effect_pct.tolist() == [0.0, 2.0, 5.0, 10.0]
    assert curve.power_hac.is_monotonic_increasing and curve.power_perm.is_monotonic_increasing
    assert curve.power_hac.iloc[0] < 0.12 and curve.power_perm.iloc[0] < 0.12  # размер ≈ 5 %
    assert curve.power_perm.iloc[-1] > 0.9


def test_mde_interpolates_and_handles_unreachable_power():
    assert mde(np.array([0, 5, 10]), np.array([0.05, 0.6, 1.0])) == pytest.approx(7.5)
    assert np.isnan(mde(np.array([0, 5]), np.array([0.05, 0.4])))
    assert mde(np.array([0, 5]), np.array([0.9, 1.0])) == 0.0


def test_monte_carlo_null_matches_closed_form_sd_for_white_noise():
    _, _, storm, ctrl = _setup(n=500)
    noise = NoiseModel(sigma=0.2, rho=0.0, se_real=0.0, beta_real=0.0)
    null = monte_carlo_null(storm, ctrl, noise, n_rep=4000, seed=3, batch=1500)
    q = residualizer(ctrl)
    ts = storm - q @ (q.T @ storm)
    assert len(null) == 4000
    assert null.std() == pytest.approx(0.2 / np.sqrt(ts @ ts), rel=0.05)
    assert abs(null.mean()) < 4 * null.std() / np.sqrt(len(null))


def test_monte_carlo_null_is_wider_for_autocorrelated_noise_with_clustered_storms():
    _, _, _, ctrl = _setup(n=600)
    storm = ((np.arange(600) // 5) % 4 == 0).astype(float)  # серии по 5 суток
    white = monte_carlo_null(storm, ctrl, NoiseModel(0.2, 0.0, 0.0, 0.0), n_rep=2000, seed=1)
    sticky = monte_carlo_null(storm, ctrl, NoiseModel(0.2, 0.6, 0.0, 0.0), n_rep=2000, seed=1)
    assert sticky.std() > 1.3 * white.std()


def test_monte_carlo_p_is_two_sided_and_never_zero():
    null = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    assert monte_carlo_p(0.0, null) == 1.0
    assert monte_carlo_p(-2.0, null) == pytest.approx(3 / 6)
    assert monte_carlo_p(10.0, null) == pytest.approx(1 / 6)
