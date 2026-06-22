from __future__ import annotations

import io
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from .utils import FailureLog

BINANCE_ARCHIVE = "https://data.binance.vision/data/spot/monthly/klines"
BINANCE_API = "https://api.binance.com/api/v3"

KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "base_volume",
    "close_time",
    "quote_volume",
    "number_of_trades",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
    "ignore",
]


def discover_symbols(cfg: dict[str, Any], failures: FailureLog | None = None) -> list[str]:
    quote = cfg["data"]["quote_asset"]
    exclusions = set(cfg["universe"]["exclusions"]["stablecoins"]) | set(cfg["universe"]["exclusions"]["wrapped_or_duplicate"])
    suffixes = tuple(cfg["universe"]["exclusions"]["leveraged_suffixes"])
    try:
        resp = requests.get(f"{BINANCE_API}/exchangeInfo", timeout=20)
        resp.raise_for_status()
        symbols = []
        for row in resp.json()["symbols"]:
            symbol = row["symbol"]
            if row.get("status") != "TRADING" or row.get("quoteAsset") != quote:
                continue
            if symbol in exclusions or symbol.endswith(suffixes):
                continue
            symbols.append(symbol)
        configured = [s for s in cfg["data"]["default_symbols"] if s in symbols]
        rest = [s for s in symbols if s not in configured]
        return (configured + rest)[: int(cfg["data"].get("max_symbols", 35))]
    except Exception as exc:
        if failures:
            failures.add("symbol_discovery_failed", reason=str(exc), note="Using configured fallback symbol list")
        return list(cfg["data"]["default_symbols"])[: int(cfg["data"].get("max_symbols", 35))]


def _month_starts(start: str, end: str) -> list[pd.Timestamp]:
    return list(pd.date_range(pd.Timestamp(start).to_period("M").to_timestamp(), pd.Timestamp(end), freq="MS"))


def download_symbol(symbol: str, cfg: dict[str, Any], raw_dir: Path, failures: FailureLog | None = None) -> pd.DataFrame:
    interval = cfg["data"]["interval"]
    rows = []
    for month in _month_starts(cfg["data"]["start_date"], cfg["data"]["end_date"]):
        fname = f"{symbol}-{interval}-{month:%Y-%m}.zip"
        raw_path = raw_dir / symbol / fname
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        if not raw_path.exists():
            url = f"{BINANCE_ARCHIVE}/{symbol}/{interval}/{fname}"
            try:
                resp = requests.get(url, timeout=30)
                if resp.status_code == 404:
                    continue
                resp.raise_for_status()
                raw_path.write_bytes(resp.content)
            except Exception as exc:
                if failures:
                    failures.add("download_failed", symbol=symbol, month=str(month.date()), reason=str(exc))
                continue
        try:
            with zipfile.ZipFile(raw_path) as zf:
                csv_name = zf.namelist()[0]
                with zf.open(csv_name) as f:
                    df = pd.read_csv(f, header=None, names=KLINE_COLUMNS)
                    rows.append(df)
        except zipfile.BadZipFile:
            # Some historical Binance zips include a header row; try the raw content path defensively.
            try:
                df = pd.read_csv(io.BytesIO(raw_path.read_bytes()), compression="zip", header=None, names=KLINE_COLUMNS)
                rows.append(df)
            except Exception as exc:
                if failures:
                    failures.add("zip_parse_failed", symbol=symbol, path=str(raw_path), reason=str(exc))
    if not rows:
        return pd.DataFrame(columns=["open_time", "symbol", "open", "high", "low", "close", "base_volume", "quote_volume", "number_of_trades", "taker_buy_base_volume", "taker_buy_quote_volume"])
    out = pd.concat(rows, ignore_index=True)
    out["symbol"] = symbol
    # Binance spot archive is milliseconds before 2025 and microseconds from 2025 onward.
    numeric_time = pd.to_numeric(out["open_time"], errors="coerce")
    unit = np.where(numeric_time > 10**14, "us", "ms")
    parsed = []
    for u, idx in pd.Series(unit).groupby(unit).groups.items():
        parsed.append(pd.to_datetime(numeric_time.iloc[list(idx)], unit=u, utc=True))
    out["open_time"] = pd.concat(parsed).sort_index().dt.tz_localize(None)
    keep = ["open_time", "symbol", "open", "high", "low", "close", "base_volume", "quote_volume", "number_of_trades", "taker_buy_base_volume", "taker_buy_quote_volume"]
    for col in keep:
        if col not in ["open_time", "symbol"]:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out[keep].sort_values(["symbol", "open_time"])
    start, end = pd.Timestamp(cfg["data"]["start_date"]), pd.Timestamp(cfg["data"]["end_date"])
    return out[(out["open_time"] >= start) & (out["open_time"] <= end)]


def download_data(cfg: dict[str, Any], paths: dict[str, Path], failures: FailureLog | None = None) -> pd.DataFrame:
    symbols = discover_symbols(cfg, failures)
    frames = [download_symbol(symbol, cfg, paths["raw"], failures) for symbol in symbols]
    prices = pd.concat([f for f in frames if not f.empty], ignore_index=True) if frames else pd.DataFrame()
    if prices.empty:
        raise RuntimeError("No Binance price data could be downloaded or loaded from cache.")
    paths["processed"].mkdir(parents=True, exist_ok=True)
    prices.to_parquet(paths["processed"] / "daily_prices.parquet", index=False)
    returns = build_returns(prices)
    returns.to_parquet(paths["processed"] / "daily_returns.parquet")
    return prices


def build_returns(prices: pd.DataFrame) -> pd.DataFrame:
    close = prices.pivot(index="open_time", columns="symbol", values="close").sort_index()
    return np.log(close / close.shift(1))


def validate_prices(prices: pd.DataFrame, cfg: dict[str, Any], failures: FailureLog) -> pd.DataFrame:
    rows = []
    for symbol, df in prices.groupby("symbol"):
        df = df.sort_values("open_time")
        dups = int(df["open_time"].duplicated().sum())
        nonmono = not df["open_time"].is_monotonic_increasing
        bad_prices = int((df[["open", "high", "low", "close"]] <= 0).any(axis=1).sum())
        bad_vol = int((df[["base_volume", "quote_volume"]] < 0).any(axis=1).sum())
        full_days = pd.date_range(df["open_time"].min(), df["open_time"].max(), freq="D")
        missing = int(len(full_days.difference(pd.DatetimeIndex(df["open_time"]))))
        ret = np.log(df["close"] / df["close"].shift(1))
        extreme = int((ret.abs() > 1.0).sum())
        rows.append({
            "symbol": symbol,
            "start": df["open_time"].min(),
            "end": df["open_time"].max(),
            "rows": len(df),
            "duplicate_timestamps": dups,
            "non_monotonic": nonmono,
            "missing_bars": missing,
            "bad_prices": bad_prices,
            "bad_volume": bad_vol,
            "extreme_abs_log_return_gt_100pct": extreme,
        })
        if dups or nonmono or bad_prices or bad_vol or extreme:
            failures.add("data_validation_warning", symbol=symbol, duplicate_timestamps=dups, bad_prices=bad_prices, bad_volume=bad_vol, extreme_returns=extreme)
    return pd.DataFrame(rows)


def load_prices(processed_dir: Path) -> pd.DataFrame:
    return pd.read_parquet(processed_dir / "daily_prices.parquet")


def load_returns(processed_dir: Path) -> pd.DataFrame:
    return pd.read_parquet(processed_dir / "daily_returns.parquet")
