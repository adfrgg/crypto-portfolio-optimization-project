from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def build_feature_frames(prices: pd.DataFrame, returns: pd.DataFrame, universe: pd.DataFrame, cfg: dict[str, Any], processed_dir: Path) -> pd.DataFrame:
    close = prices.pivot(index="open_time", columns="symbol", values="close").sort_index()
    quote_volume = prices.pivot(index="open_time", columns="symbol", values="quote_volume").sort_index()
    ew_returns = []
    avg_corr = []
    dates = returns.index
    corr_lb = int(cfg["hmm"]["correlation_lookback_days"])
    vol_lb = int(cfg["hmm"]["volatility_lookback_days"])
    for date in dates:
        members = universe.loc[universe["date"] == date, "symbol"].tolist()
        if not members:
            ew_returns.append(np.nan)
            avg_corr.append(np.nan)
            continue
        r = returns.loc[date, [m for m in members if m in returns.columns]].dropna()
        ew_returns.append(float(r.mean()) if len(r) else np.nan)
        hist = returns.loc[:date, [m for m in members if m in returns.columns]].tail(corr_lb).dropna(axis=1, thresh=max(5, corr_lb // 2))
        if hist.shape[1] > 1 and len(hist.dropna()) > 5:
            c = hist.corr()
            mask = ~np.eye(len(c), dtype=bool)
            avg_corr.append(float(c.where(mask).stack().mean()))
        else:
            avg_corr.append(np.nan)
    out = pd.DataFrame({"date": dates, "market_return": ew_returns, "avg_pairwise_corr_60d": avg_corr}).set_index("date")
    out["market_vol_20d"] = out["market_return"].rolling(vol_lb, min_periods=max(5, vol_lb // 2)).std() * np.sqrt(int(cfg["backtest"]["annualization_days"]))
    out["log_market_vol_20d"] = np.log(out["market_vol_20d"].replace(0, np.nan))
    out["market_volume"] = quote_volume.sum(axis=1)
    out = out.reset_index()
    out.to_parquet(processed_dir / "regime_features.parquet", index=False)
    return out


def momentum_scores(close: pd.DataFrame, returns: pd.DataFrame, date: pd.Timestamp, symbols: list[str], cfg: dict[str, Any], clip_bounds: tuple[float, float] | None = None) -> pd.Series:
    lookbacks = cfg["signal"]["lookbacks"]
    weights = cfg["signal"]["weights"]
    ema_span = int(cfg["signal"]["ema_filter"])
    scores = {}
    for symbol in symbols:
        if symbol not in close.columns:
            continue
        px = close[symbol].loc[:date].dropna()
        rets = returns[symbol].loc[:date].dropna() if symbol in returns else pd.Series(dtype=float)
        if len(px) < max(max(lookbacks), ema_span) + 1:
            continue
        score = 0.0
        ok = True
        for lb, wt in zip(lookbacks, weights):
            ret = px.iloc[-1] / px.iloc[-lb - 1] - 1
            vol = rets.tail(lb).std() * np.sqrt(365)
            if not np.isfinite(vol) or vol <= 0:
                ok = False
                break
            score += wt * (ret / vol)
        ret90 = px.iloc[-1] / px.iloc[-91] - 1
        ema = px.ewm(span=ema_span, adjust=False).mean().iloc[-1]
        if ok and ret90 > 0 and px.iloc[-1] > ema:
            scores[symbol] = score
    s = pd.Series(scores, dtype=float).sort_values(ascending=False)
    if clip_bounds is not None and not s.empty:
        s = s.clip(clip_bounds[0], clip_bounds[1])
    return s.sort_values(ascending=False)


def training_score_clip(close: pd.DataFrame, returns: pd.DataFrame, dates: list[pd.Timestamp], symbols: list[str], cfg: dict[str, Any]) -> tuple[float, float]:
    vals = []
    for d in dates[:: max(1, len(dates) // 20)]:
        vals.extend(momentum_scores(close, returns, d, symbols, cfg).values.tolist())
    if not vals:
        return (-np.inf, np.inf)
    q = cfg["signal"]["winsor_quantiles"]
    return tuple(np.quantile(vals, q).tolist())
