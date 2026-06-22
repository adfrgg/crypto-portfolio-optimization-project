from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


def project_psd(mat: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    sym = (mat + mat.T) / 2
    vals, vecs = np.linalg.eigh(sym)
    vals = np.maximum(vals, eps)
    return (vecs @ np.diag(vals) @ vecs.T + vecs @ np.diag(vals) @ vecs.T.T * 0) if False else vecs @ np.diag(vals) @ vecs.T


def sample_cov(ret_window: pd.DataFrame) -> np.ndarray:
    return np.asarray(ret_window.cov(), dtype=float)


def ledoit_wolf_cov(ret_window: pd.DataFrame) -> np.ndarray:
    x = ret_window.fillna(0).values
    return LedoitWolf().fit(x).covariance_


def rmt_clean_cov(ret_window: pd.DataFrame) -> tuple[np.ndarray, dict[str, Any]]:
    x = ret_window.dropna(axis=0, how="any")
    if x.shape[0] < 5 or x.shape[1] < 2:
        cov = sample_cov(ret_window.fillna(0))
        return project_psd(cov), {"lambda_plus": np.nan, "retained_eigenvalues": 0, "condition_number": np.nan, "largest_eigenvalue_share": np.nan, "raw_eigenvalues": [], "cleaned_eigenvalues": []}
    vols = x.std(axis=0).replace(0, np.nan)
    z = ((x - x.mean()) / vols).dropna(axis=1)
    if z.shape[1] < 2:
        cov = sample_cov(ret_window.fillna(0))
        return project_psd(cov), {"lambda_plus": np.nan, "retained_eigenvalues": 0, "condition_number": np.nan, "largest_eigenvalue_share": np.nan, "raw_eigenvalues": [], "cleaned_eigenvalues": []}
    corr = np.asarray(z.corr(), dtype=float)
    vals, vecs = np.linalg.eigh((corr + corr.T) / 2)
    order = np.argsort(vals)
    vals = vals[order]
    vecs = vecs[:, order]
    n, t = z.shape[1], z.shape[0]
    q = n / t
    lambda_plus = (1 + np.sqrt(q)) ** 2
    noise = vals <= lambda_plus
    cleaned = vals.copy()
    if noise.any():
        cleaned[noise] = vals[noise].mean()
    cleaned_corr = vecs @ np.diag(cleaned) @ vecs.T
    d = np.sqrt(np.diag(cleaned_corr))
    cleaned_corr = cleaned_corr / np.outer(d, d)
    aligned_vols = vols[z.columns].values
    cov_small = cleaned_corr * np.outer(aligned_vols, aligned_vols)
    cov_small = project_psd(cov_small)
    cols = list(ret_window.columns)
    cov = np.asarray(ret_window.cov(), dtype=float)
    for i, ci in enumerate(z.columns):
        for j, cj in enumerate(z.columns):
            cov[cols.index(ci), cols.index(cj)] = cov_small[i, j]
    cov = project_psd(cov)
    eig = np.linalg.eigvalsh(cov)
    diag = {
        "lambda_plus": float(lambda_plus),
        "retained_eigenvalues": int((vals > lambda_plus).sum()),
        "condition_number": float(np.linalg.cond(cov)),
        "largest_eigenvalue_share": float(eig.max() / eig.sum()) if eig.sum() > 0 else np.nan,
        "raw_eigenvalues": vals.tolist(),
        "cleaned_eigenvalues": cleaned.tolist(),
    }
    return cov, diag


def estimate_covariance(ret_window: pd.DataFrame, estimator: str) -> tuple[np.ndarray, dict[str, Any]]:
    ret_window = ret_window.dropna(axis=1, how="all").fillna(0)
    if ret_window.empty:
        return np.empty((0, 0)), {}
    if estimator == "ledoit_wolf":
        cov = project_psd(ledoit_wolf_cov(ret_window))
        eig = np.linalg.eigvalsh(cov)
        return cov, {"condition_number": float(np.linalg.cond(cov)), "largest_eigenvalue_share": float(eig.max() / eig.sum()) if eig.sum() > 0 else np.nan}
    if estimator == "rmt":
        return rmt_clean_cov(ret_window)
    cov = project_psd(sample_cov(ret_window))
    eig = np.linalg.eigvalsh(cov)
    return cov, {"condition_number": float(np.linalg.cond(cov)), "largest_eigenvalue_share": float(eig.max() / eig.sum()) if eig.sum() > 0 else np.nan}


def covariance_diagnostics(cov: np.ndarray, estimator: str, date: pd.Timestamp, model: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    eig = np.linalg.eigvalsh(cov) if cov.size else np.array([])
    row = {
        "date": date,
        "model_name": model,
        "estimator": estimator,
        "n_assets": cov.shape[0] if cov.size else 0,
        "condition_number": float(np.linalg.cond(cov)) if cov.size else np.nan,
        "largest_eigenvalue_share": float(eig.max() / eig.sum()) if eig.size and eig.sum() > 0 else np.nan,
        "min_eigenvalue": float(eig.min()) if eig.size else np.nan,
    }
    if extra:
        row.update({k: v for k, v in extra.items() if k not in {"raw_eigenvalues", "cleaned_eigenvalues"}})
    return row
