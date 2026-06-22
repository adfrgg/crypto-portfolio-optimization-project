from __future__ import annotations

import numpy as np
import pandas as pd


def max_drawdown(r: pd.Series) -> float:
    eq = (1 + r.fillna(0)).cumprod()
    dd = eq / eq.cummax() - 1
    return float(dd.min())


def downside_deviation(r: pd.Series, ann: int = 365) -> float:
    downside = r[r < 0]
    return float(downside.std() * np.sqrt(ann)) if len(downside) else 0.0


def summary_metrics(returns: pd.DataFrame, weights: pd.DataFrame, ann: int = 365) -> pd.DataFrame:
    rows = []
    for model, df in returns.groupby("model_name"):
        r = df.set_index("date")["net_return"].astype(float)
        gross = df.set_index("date")["gross_return"].astype(float)
        total = (1 + r).prod() - 1
        years = len(r) / ann
        ann_ret = (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else np.nan
        ann_vol = r.std() * np.sqrt(ann)
        sharpe = ann_ret / ann_vol if ann_vol and np.isfinite(ann_vol) else np.nan
        dd = max_drawdown(r)
        sortino = ann_ret / downside_deviation(r, ann) if downside_deviation(r, ann) > 0 else np.nan
        var95 = float(r.quantile(0.05))
        cvar95 = float(r[r <= var95].mean()) if (r <= var95).any() else np.nan
        w = weights[weights["model_name"] == model]
        crypto = w.groupby("date")["weight"].sum()
        max_single = w[w["symbol"] != "CASH"]["weight"].max() if not w.empty else np.nan
        eff = []
        conc = []
        held = []
        for _, g in w[w["symbol"] != "CASH"].groupby("date"):
            vals = g["weight"].values
            held.append(int((vals > 1e-8).sum()))
            s = vals.sum()
            norm = vals / s if s > 0 else vals
            eff.append(1 / np.sum(norm**2) if len(norm) and np.sum(norm**2) > 0 else 0)
            conc.append(float(np.sum(norm**2)) if len(norm) else np.nan)
        rows.append({
            "model_name": model,
            "cumulative_return": total,
            "gross_cumulative_return": (1 + gross).prod() - 1,
            "annualized_return": ann_ret,
            "annualized_volatility": ann_vol,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "maximum_drawdown": dd,
            "calmar_ratio": ann_ret / abs(dd) if dd < 0 else np.nan,
            "var_95": var95,
            "cvar_95": cvar95,
            "downside_deviation": downside_deviation(r, ann),
            "average_turnover": df["turnover"].mean(),
            "annual_turnover": df["turnover"].mean() * ann,
            "average_number_assets_held": np.nanmean(held) if held else 0,
            "average_crypto_exposure": crypto.mean() if not crypto.empty else 0,
            "average_cash_allocation": 1 - crypto.mean() if not crypto.empty else 1,
            "maximum_single_asset_weight": max_single,
            "effective_number_holdings": np.nanmean(eff) if eff else 0,
            "weight_concentration": np.nanmean(conc) if conc else np.nan,
            "worst_day": r.min(),
            "worst_week": (1 + r).rolling(7).apply(np.prod, raw=True).sub(1).min(),
            "worst_month": (1 + r).rolling(30).apply(np.prod, raw=True).sub(1).min(),
        })
    return pd.DataFrame(rows).sort_values("sharpe_ratio", ascending=False)


def annual_metrics(returns: pd.DataFrame) -> pd.DataFrame:
    rows = []
    df = returns.copy()
    df["year"] = pd.to_datetime(df["date"]).dt.year
    for (model, year), g in df.groupby(["model_name", "year"]):
        rows.append({"model_name": model, "year": year, "net_return": (1 + g["net_return"]).prod() - 1, "gross_return": (1 + g["gross_return"]).prod() - 1, "max_drawdown": max_drawdown(g["net_return"])})
    return pd.DataFrame(rows)


def regime_metrics(returns: pd.DataFrame, hmm_probs: pd.DataFrame) -> pd.DataFrame:
    if hmm_probs.empty:
        return pd.DataFrame()
    probs = hmm_probs.copy()
    probs["regime"] = np.where(probs["turbulent_probability"] >= 0.5, "turbulent", "calm")
    merged = returns.merge(probs[["date", "regime"]], on="date", how="left")
    rows = []
    for (model, regime), g in merged.dropna(subset=["regime"]).groupby(["model_name", "regime"]):
        rows.append({"model_name": model, "regime": regime, "net_return": (1 + g["net_return"]).prod() - 1, "annualized_volatility": g["net_return"].std() * np.sqrt(365), "max_drawdown": max_drawdown(g["net_return"])})
    return pd.DataFrame(rows)
