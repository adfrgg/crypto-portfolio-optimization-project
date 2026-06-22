from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


@dataclass
class HMMFit:
    transition: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    start_prob: np.ndarray
    turbulent_state: int
    converged: bool
    log_likelihood: float


def _gaussian_diag_pdf(x: np.ndarray, means: np.ndarray, variances: np.ndarray) -> np.ndarray:
    vars_ = np.maximum(variances, 1e-6)
    out = []
    for k in range(means.shape[0]):
        diff = x - means[k]
        logp = -0.5 * (np.sum(np.log(2 * np.pi * vars_[k])) + np.sum(diff * diff / vars_[k], axis=1))
        out.append(np.exp(np.clip(logp, -745, 50)))
    return np.vstack(out).T


def fit_two_state_hmm(features: pd.DataFrame, seed: int = 42, min_state_fraction: float = 0.05) -> HMMFit | None:
    x = features.dropna().values.astype(float)
    if len(x) < 100:
        return None
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd[sd == 0] = 1
    z = (x - mu) / sd
    try:
        labels = KMeans(n_clusters=2, random_state=seed, n_init=10).fit_predict(z)
    except Exception:
        return None
    counts = np.bincount(labels, minlength=2)
    if (counts / counts.sum() < min_state_fraction).any():
        return None
    means = np.vstack([z[labels == k].mean(axis=0) for k in range(2)])
    variances = np.vstack([z[labels == k].var(axis=0) + 1e-4 for k in range(2)])
    trans = np.ones((2, 2))
    for a, b in zip(labels[:-1], labels[1:]):
        trans[a, b] += 1
    trans = trans / trans.sum(axis=1, keepdims=True)
    start = counts / counts.sum()
    ll = 0.0
    for _ in range(20):
        emit = _gaussian_diag_pdf(z, means, variances)
        alpha = np.zeros_like(emit)
        scale = np.zeros(len(z))
        alpha[0] = start * emit[0]
        scale[0] = alpha[0].sum()
        alpha[0] /= max(scale[0], 1e-12)
        for t in range(1, len(z)):
            alpha[t] = (alpha[t - 1] @ trans) * emit[t]
            scale[t] = alpha[t].sum()
            alpha[t] /= max(scale[t], 1e-12)
        beta = np.ones_like(alpha)
        for t in range(len(z) - 2, -1, -1):
            beta[t] = trans @ (emit[t + 1] * beta[t + 1])
            beta[t] /= max(beta[t].sum(), 1e-12)
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        xi_sum = np.zeros((2, 2))
        for t in range(len(z) - 1):
            xi = alpha[t, :, None] * trans * emit[t + 1][None, :] * beta[t + 1][None, :]
            xi_sum += xi / max(xi.sum(), 1e-12)
        start = gamma[0]
        trans = xi_sum / np.maximum(xi_sum.sum(axis=1, keepdims=True), 1e-12)
        nk = gamma.sum(axis=0)
        means = (gamma.T @ z) / nk[:, None]
        for k in range(2):
            diff = z - means[k]
            variances[k] = (gamma[:, k][:, None] * diff * diff).sum(axis=0) / nk[k] + 1e-4
        new_ll = float(np.sum(np.log(np.maximum(scale, 1e-12))))
        if abs(new_ll - ll) < 1e-5:
            ll = new_ll
            break
        ll = new_ll
    # Label turbulent by higher conditional market-return volatility in original observations.
    market_return = x[:, 0]
    state_vol = [np.sqrt(np.average((market_return - np.average(market_return, weights=gamma[:, k])) ** 2, weights=gamma[:, k])) for k in range(2)]
    turbulent = int(np.argmax(state_vol))
    return HMMFit(trans, means, variances, start, turbulent, True, ll)


def filtered_probabilities(features: pd.DataFrame, fit: HMMFit) -> pd.DataFrame:
    valid = features.dropna()
    if valid.empty:
        return pd.DataFrame(index=features.index, columns=["calm_probability", "turbulent_probability"])
    x = valid.values.astype(float)
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd[sd == 0] = 1
    z = (x - mu) / sd
    emit = _gaussian_diag_pdf(z, fit.means, fit.variances)
    alpha = np.zeros_like(emit)
    alpha[0] = fit.start_prob * emit[0]
    alpha[0] /= max(alpha[0].sum(), 1e-12)
    for t in range(1, len(z)):
        alpha[t] = (alpha[t - 1] @ fit.transition) * emit[t]
        alpha[t] /= max(alpha[t].sum(), 1e-12)
    out = pd.DataFrame(index=valid.index)
    out["turbulent_probability"] = alpha[:, fit.turbulent_state]
    out["calm_probability"] = 1 - out["turbulent_probability"]
    return out.reindex(features.index)


def regime_multiplier(p_turbulent: float, low: float, high: float, minimum: float) -> float:
    if not np.isfinite(p_turbulent):
        return 1.0
    if p_turbulent <= low:
        return 1.0
    if p_turbulent >= high:
        return minimum
    slope = (1.0 - minimum) / (high - low)
    return float(1.0 - slope * (p_turbulent - low))
