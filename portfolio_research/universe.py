from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def build_point_in_time_universe(prices: pd.DataFrame, cfg: dict[str, Any], processed_dir: Path) -> pd.DataFrame:
    size = int(cfg["universe"]["size"])
    min_hist = int(cfg["universe"]["minimum_history_days"])
    liq_lb = int(cfg["universe"]["liquidity_lookback_days"])
    exclusions = set(cfg["universe"]["exclusions"]["stablecoins"]) | set(cfg["universe"]["exclusions"]["wrapped_or_duplicate"])
    suffixes = tuple(cfg["universe"]["exclusions"]["leveraged_suffixes"])
    prices = prices.sort_values(["symbol", "open_time"]).copy()
    prices = prices[~prices["symbol"].isin(exclusions)]
    prices = prices[~prices["symbol"].str.endswith(suffixes)]
    rows = []
    dates = sorted(prices["open_time"].unique())
    by_symbol = {s: df.set_index("open_time").sort_index() for s, df in prices.groupby("symbol")}
    for date in dates:
        candidates = []
        for symbol, df in by_symbol.items():
            hist = df.loc[:date]
            if len(hist) < min_hist:
                continue
            look = hist.tail(liq_lb)
            if len(look) < liq_lb or look["close"].isna().any() or look["quote_volume"].isna().any():
                continue
            if (look["close"] <= 0).any() or (look["quote_volume"] <= 0).mean() > 0.2:
                continue
            candidates.append((symbol, float(look["quote_volume"].median())))
        ranked = sorted(candidates, key=lambda x: x[1], reverse=True)[:size]
        for rank, (symbol, med_vol) in enumerate(ranked, start=1):
            rows.append({"date": pd.Timestamp(date), "symbol": symbol, "liquidity_rank": rank, "median_quote_volume_30d": med_vol})
    out = pd.DataFrame(rows)
    out.to_parquet(processed_dir / "point_in_time_universe.parquet", index=False)
    return out


def universe_on(universe: pd.DataFrame, date: pd.Timestamp) -> list[str]:
    rows = universe[universe["date"] == pd.Timestamp(date)]
    return rows.sort_values("liquidity_rank")["symbol"].tolist()
