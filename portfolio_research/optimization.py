from __future__ import annotations

import numpy as np
import pandas as pd


def capped_normalize(raw: pd.Series, cap: float) -> pd.Series:
    raw = raw.clip(lower=0).replace([np.inf, -np.inf], np.nan).dropna()
    if raw.empty or raw.sum() <= 0:
        return raw * 0
    w = raw / raw.sum()
    fixed = pd.Series(0.0, index=w.index)
    free = set(w.index)
    remaining = 1.0
    while free:
        free_idx = list(free)
        candidate = raw.loc[free_idx] / raw.loc[free_idx].sum() * remaining
        over = candidate[candidate > cap]
        if over.empty:
            fixed.loc[free_idx] = candidate
            remaining = 0.0
            break
        for idx in over.index:
            fixed.loc[idx] = cap
            free.remove(idx)
            remaining -= cap
        if remaining <= 1e-12:
            break
    return fixed.clip(0, cap)


def inverse_vol_weights(vols: pd.Series, cap: float) -> pd.Series:
    raw = 1.0 / vols.replace(0, np.nan)
    return capped_normalize(raw, cap)


def min_variance_weights(cov: np.ndarray, symbols: list[str], cap: float, fallback_vols: pd.Series | None = None) -> tuple[pd.Series, str]:
    try:
        from scipy.optimize import minimize
        n = len(symbols)
        if n == 0:
            return pd.Series(dtype=float), "empty"
        sigma = (cov + cov.T) / 2

        def obj(x: np.ndarray) -> float:
            return float(x @ sigma @ x)

        x0 = np.full(n, 1 / n)
        x0 = np.minimum(x0, cap)
        x0 = x0 / x0.sum()
        result = minimize(
            obj,
            x0,
            method="SLSQP",
            bounds=[(0, cap)] * n,
            constraints=[{"type": "eq", "fun": lambda x: np.sum(x) - 1}],
            options={"maxiter": 200, "ftol": 1e-12, "disp": False},
        )
        if result.success and np.all(np.isfinite(result.x)):
            s = pd.Series(np.maximum(result.x, 0), index=symbols)
            s = capped_normalize(s, cap)
            if abs(s.sum() - 1) < 1e-5 or s.sum() <= 1:
                return s, "optimized"
    except Exception:
        pass
    if fallback_vols is not None and not fallback_vols.empty:
        return inverse_vol_weights(fallback_vols.reindex(symbols), cap), "fallback_inverse_vol"
    return pd.Series(1 / len(symbols), index=symbols).clip(upper=cap), "fallback_equal"


def volatility_exposure(weights: pd.Series, cov: np.ndarray, target_vol: float, annualization: int = 365) -> tuple[float, float]:
    if weights.empty or cov.size == 0:
        return 0.0, np.nan
    w = weights.values
    daily_vol = float(np.sqrt(max(w @ cov @ w, 0)))
    ann_vol = daily_vol * np.sqrt(annualization)
    if not np.isfinite(ann_vol) or ann_vol <= 0:
        return 0.0, ann_vol
    return float(min(1.0, max(0.0, target_vol / ann_vol))), ann_vol
