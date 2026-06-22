from __future__ import annotations

import numpy as np
import pandas as pd

from portfolio_research.backtest import rebalance_dates
from portfolio_research.covariance import rmt_clean_cov
from portfolio_research.features import momentum_scores
from portfolio_research.hmm import fit_two_state_hmm, filtered_probabilities, regime_multiplier
from portfolio_research.optimization import capped_normalize, inverse_vol_weights, volatility_exposure


def _cfg() -> dict:
    return {
        "signal": {"lookbacks": [30, 90, 180], "weights": [0.4, 0.35, 0.25], "ema_filter": 120, "selected_assets": 2, "winsor_quantiles": [0.02, 0.98]},
        "backtest": {"annualization_days": 365},
    }


def test_capped_weights_obey_bounds_and_sum_to_one():
    w = capped_normalize(pd.Series({"a": 100.0, "b": 1.0, "c": 1.0, "d": 1.0, "e": 1.0}), 0.25)
    assert (w >= 0).all()
    assert (w <= 0.25 + 1e-12).all()
    assert abs(w.sum() - 1) < 1e-12


def test_inverse_vol_no_leverage():
    w = inverse_vol_weights(pd.Series({"a": 0.2, "b": 0.4, "c": 0.8, "d": 0.5}), 0.5)
    assert w.sum() <= 1 + 1e-12
    assert (w >= 0).all()


def test_rmt_cleaning_psd_trace_and_diag():
    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.normal(size=(300, 10)))
    cov, diag = rmt_clean_cov(x)
    eig = np.linalg.eigvalsh(cov)
    assert eig.min() >= -1e-8
    assert abs(np.trace(cov) - np.trace(x.cov().values)) < 1e-6
    assert diag["retained_eigenvalues"] >= 0


def test_rmt_common_factor_separates_largest_eigenvalue():
    rng = np.random.default_rng(42)
    factor = rng.normal(size=(400, 1))
    noise = rng.normal(scale=0.2, size=(400, 8))
    x = pd.DataFrame(factor @ np.ones((1, 8)) + noise)
    _, diag = rmt_clean_cov(x)
    assert diag["retained_eigenvalues"] >= 1


def test_hmm_probabilities_sum_to_one_and_labels_high_vol_state():
    rng = np.random.default_rng(42)
    calm = rng.normal(0, 0.01, size=150)
    turbulent = rng.normal(0, 0.05, size=150)
    r = np.r_[calm, turbulent]
    feat = pd.DataFrame({"market_return": r, "log_market_vol_20d": pd.Series(r).rolling(20, min_periods=2).std().bfill().pipe(np.log), "avg_pairwise_corr_60d": np.r_[np.full(150, 0.2), np.full(150, 0.7)]})
    fit = fit_two_state_hmm(feat, seed=42)
    assert fit is not None
    probs = filtered_probabilities(feat, fit).dropna()
    assert np.allclose(probs.sum(axis=1), 1, atol=1e-8)
    assert probs["turbulent_probability"].iloc[-50:].mean() > probs["turbulent_probability"].iloc[:50].mean()


def test_volatility_target_scales_high_vol_sleeve_down():
    cov = np.array([[0.05**2, 0.0], [0.0, 0.05**2]])
    w = pd.Series({"a": 0.5, "b": 0.5})
    exposure, forecast = volatility_exposure(w, cov, target_vol=0.12, annualization=365)
    assert forecast > 0.12
    assert 0 < exposure < 1


def test_weekly_rebalance_dates_are_mondays():
    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    out = rebalance_dates(dates, "weekly")
    assert out
    assert all(pd.Timestamp(d).weekday() == 0 for d in out)


def test_momentum_uses_information_through_date_only():
    dates = pd.date_range("2023-01-01", periods=220, freq="D")
    close = pd.DataFrame({"A": np.linspace(1, 2, 220), "B": np.linspace(2, 1, 220)}, index=dates)
    returns = np.log(close / close.shift(1))
    s1 = momentum_scores(close, returns, dates[-2], ["A", "B"], _cfg())
    close_future_changed = close.copy()
    close_future_changed.loc[dates[-1], "B"] = 1000
    s2 = momentum_scores(close_future_changed, returns, dates[-2], ["A", "B"], _cfg())
    pd.testing.assert_series_equal(s1, s2)


def test_regime_multiplier_bounds():
    assert regime_multiplier(0.1, 0.3, 0.7, 0.25) == 1.0
    assert regime_multiplier(0.9, 0.3, 0.7, 0.25) == 0.25
    assert 0.25 < regime_multiplier(0.5, 0.3, 0.7, 0.25) < 1.0
