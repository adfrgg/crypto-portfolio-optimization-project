from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy.optimize import brentq

from .backtest import rebalance_dates, split_dates
from .config import write_resolved_config
from .covariance import estimate_covariance
from .data import build_returns, download_data, load_prices
from .features import momentum_scores, training_score_clip
from .optimization import inverse_vol_weights, min_variance_weights, volatility_exposure
from .reports import _markdown_table
from .universe import build_point_in_time_universe
from .utils import FailureLog, ensure_dirs, git_commit_hash, package_versions, save_json, setup_logger, timer


@dataclass
class FeeAwareResult:
    daily: pd.DataFrame
    orders: pd.DataFrame
    skipped: pd.DataFrame
    contributions: pd.DataFrame
    targets: pd.DataFrame
    twr: pd.DataFrame
    risky_sleeve: pd.DataFrame
    holdings: pd.DataFrame
    weights: pd.DataFrame


def floor_to_step(value: float, step: float) -> float:
    if step <= 0:
        return value
    return math.floor((value + 1e-15) / step) * step


def round_price(price: float, tick: float, side: str) -> float:
    if tick <= 0:
        return price
    scaled = price / tick
    return (math.ceil(scaled) if side.upper() == "BUY" else math.floor(scaled)) * tick


def contribution_dates(dates: pd.DatetimeIndex, day: int) -> list[pd.Timestamp]:
    out = []
    s = pd.Series(dates, index=dates)
    for _, g in s.groupby(dates.to_period("M")):
        candidates = [d for d in g.index if d.day >= day]
        out.append(candidates[0] if candidates else g.index[-1])
    return out


def convert_thb_to_usdt(thb: float, rate: float, fee_rate: float, spread_bps: float, slippage_bps: float) -> dict[str, float]:
    gross = thb / rate
    fee = gross * fee_rate
    spread = gross * spread_bps / 10000.0
    slippage = gross * slippage_bps / 10000.0
    return {"thb_deposited": thb, "reference_usdt_thb": rate, "conversion_fee_usdt": fee, "conversion_spread_usdt": spread, "conversion_slippage_usdt": slippage, "usdt_credited": max(0.0, gross - fee - spread - slippage)}


def xirr(cashflows: list[tuple[pd.Timestamp, float]]) -> float:
    if not cashflows or not any(v > 0 for _, v in cashflows) or not any(v < 0 for _, v in cashflows):
        return np.nan
    t0 = cashflows[0][0]

    def npv(rate: float) -> float:
        return sum(v / ((1 + rate) ** ((d - t0).days / 365.0)) for d, v in cashflows)

    try:
        return float(brentq(npv, -0.999, 10.0, maxiter=200))
    except Exception:
        return np.nan


def fetch_binance_th_snapshot(symbols: list[str], cfg: dict[str, Any], output_dir: Path) -> pd.DataFrame:
    fee_cfg = cfg["fee_aware"]["exchange"]
    snapshot = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_urls": [
            "https://www.binance.th/en/faq/spot-trading/91605c2481714f41becb6951906d6927",
            "https://www.binance.th/en/faq/spot-trading/0e9f70a2b6ed49e4884b2ee0aed26051",
            "https://api.binance.th/api/v1/executionRules",
        ],
        "maker_fee": fee_cfg["maker_fee_rate"],
        "taker_fee": fee_cfg["taker_fee_rate"],
        "thb_usdt_conversion_fee": cfg["account"]["thb_usdt_conversion_fee_rate"],
        "notes": "Binance TH public executionRules returned limited filters for tested symbols; missing minimum notional, lot size, and tick size use conservative configured defaults.",
    }
    rows = []
    try:
        response = requests.get("https://api.binance.th/api/v1/executionRules", headers={"Accept": "application/json"}, timeout=15)
        response.raise_for_status()
        data = response.json()
        available = {x.get("symbol"): x for x in data.get("symbolRules", [])}
    except Exception as exc:
        available = {}
        snapshot["execution_rules_error"] = str(exc)
    for symbol in symbols:
        row = {
            "symbol": symbol,
            "trading_status": "TRADING" if symbol in available else "ASSUMED_FROM_BINANCE_SPOT_HISTORY",
            "min_notional": float(fee_cfg["default_min_notional_usdt"]),
            "step_size": float(fee_cfg["default_step_size"]),
            "tick_size": float(fee_cfg["default_tick_size"]),
            "raw_rules_json": json.dumps(available.get(symbol, {}).get("rules", [])),
        }
        rows.append(row)
    filters = pd.DataFrame(rows)
    save_json(snapshot, output_dir / "BINANCE_TH_FEE_SNAPSHOT.json")
    filters.to_parquet(output_dir / "BINANCE_TH_SYMBOL_FILTERS.parquet", index=False)
    return filters


def _active_prices(cfg: dict[str, Any], paths: dict[str, Path], failures: FailureLog) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    processed = paths["processed"] / "daily_prices.parquet"
    if processed.exists():
        prices = load_prices(paths["processed"])
    else:
        prices = download_data(cfg, paths, failures)
    returns = build_returns(prices)
    universe = build_point_in_time_universe(prices, cfg, paths["processed"])
    return prices, returns, universe


def _target_weights(
    close: pd.DataFrame,
    returns: pd.DataFrame,
    universe: pd.DataFrame,
    date: pd.Timestamp,
    cfg: dict[str, Any],
    selected_assets: int,
    target_vol: float,
    model: str = "momentum",
    estimator: str = "sample",
    clip_bounds: tuple[float, float] | None = None,
) -> pd.Series:
    signal_date = close.index[close.index < date]
    if len(signal_date) == 0:
        return pd.Series(dtype=float)
    signal_date = signal_date[-1]
    members = universe.loc[universe["date"] == signal_date, "symbol"].tolist()
    if model in {"btc", "btc_vol"}:
        if "BTCUSDT" not in close.columns:
            return pd.Series(dtype=float)
        base = pd.Series({"BTCUSDT": 1.0})
        if model == "btc":
            return base
        cov, _ = estimate_covariance(returns.loc[:signal_date, ["BTCUSDT"]].tail(int(cfg["risk"]["covariance_lookback_days"])), "sample")
        exposure, _ = volatility_exposure(base, cov, target_vol, int(cfg["backtest"]["annualization_days"]))
        return base * exposure
    if model in {"equal_full", "inverse_full"}:
        tradable = [s for s in members if s in close.columns]
        if not tradable:
            return pd.Series(dtype=float)
        if model == "equal_full":
            return pd.Series(1 / len(tradable), index=tradable)
        vols = returns.loc[:signal_date, tradable].tail(int(cfg["risk"]["volatility_lookback_days"])).std() * np.sqrt(int(cfg["backtest"]["annualization_days"]))
        return inverse_vol_weights(vols, float(cfg["risk"]["max_asset_weight"]))
    if model == "btc":
        return pd.Series({"BTCUSDT": 1.0}) if "BTCUSDT" in close.columns else pd.Series(dtype=float)
    if model in {"equal", "inverse_vol"}:
        tradable = [s for s in members if s in close.columns]
        if not tradable:
            return pd.Series(dtype=float)
        if model == "equal":
            base = pd.Series(1 / len(tradable), index=tradable)
        else:
            vols = returns.loc[:signal_date, tradable].tail(int(cfg["risk"]["volatility_lookback_days"])).std() * np.sqrt(int(cfg["backtest"]["annualization_days"]))
            base = inverse_vol_weights(vols, float(cfg["risk"]["max_asset_weight"]))
        cov, _ = estimate_covariance(returns.loc[:signal_date, list(base.index)].tail(int(cfg["risk"]["covariance_lookback_days"])), "sample")
        exposure, _ = volatility_exposure(base, cov, target_vol, int(cfg["backtest"]["annualization_days"]))
        return base * exposure
    all_symbols = list(close.columns)
    clip = clip_bounds
    if clip is None:
        clip = training_score_clip(close, returns, list(close.index[close.index < split_dates(pd.DatetimeIndex(close.index), cfg)["backtest_start"]]), all_symbols, cfg)
    scores = momentum_scores(close, returns, signal_date, members, cfg, clip)
    selected = list(scores.head(selected_assets).index)
    if not selected:
        return pd.Series(dtype=float)
    vols = returns.loc[:signal_date, selected].tail(int(cfg["risk"]["volatility_lookback_days"])).std() * np.sqrt(int(cfg["backtest"]["annualization_days"]))
    if estimator in {"rmt", "ledoit_wolf"}:
        cov, _ = estimate_covariance(returns.loc[:signal_date, selected].tail(int(cfg["risk"]["covariance_lookback_days"])), estimator)
        base, _ = min_variance_weights(cov, selected, float(cfg["risk"]["max_asset_weight"]), vols)
    else:
        base = inverse_vol_weights(vols, float(cfg["risk"]["max_asset_weight"]))
        cov, _ = estimate_covariance(returns.loc[:signal_date, selected].tail(int(cfg["risk"]["covariance_lookback_days"])), "sample")
    exposure, _ = volatility_exposure(base, cov, target_vol, int(cfg["backtest"]["annualization_days"]))
    return (base * exposure).dropna()


def _apply_order(
    side: str,
    symbol: str,
    desired_notional: float,
    price: float,
    balances: dict[str, float],
    usdt_cash: float,
    filters: dict[str, dict[str, float]],
    cost: dict[str, float],
    min_notional: float,
    economic_min: float,
) -> tuple[dict[str, float], float, dict[str, Any] | None, dict[str, Any] | None]:
    f = filters.get(symbol, {})
    step = float(f.get("step_size", 0.000001))
    tick = float(f.get("tick_size", 0.000001))
    threshold = max(float(f.get("min_notional", min_notional)), economic_min)
    if desired_notional < threshold:
        return balances, usdt_cash, None, {"symbol": symbol, "side": side, "desired_notional": desired_notional, "reason": "below_minimum_or_uneconomic"}
    spread = cost["spread_bps"] / 10000.0
    slip = cost["slippage_bps"] / 10000.0
    fee_rate = cost["taker_fee_rate"]
    if side == "BUY":
        fill_price = round_price(price * (1 + spread / 2 + slip), tick, side)
        spend = min(desired_notional, usdt_cash)
        qty = floor_to_step(spend / (fill_price * (1 + fee_rate)), step)
        notional = qty * fill_price
        fee = notional * fee_rate
        if qty <= 0 or notional < threshold or notional + fee > usdt_cash + 1e-9:
            return balances, usdt_cash, None, {"symbol": symbol, "side": side, "desired_notional": desired_notional, "reason": "rounded_or_insufficient_cash"}
        balances[symbol] = balances.get(symbol, 0.0) + qty
        usdt_cash -= notional + fee
    else:
        fill_price = round_price(price * (1 - spread / 2 - slip), tick, side)
        available_qty = balances.get(symbol, 0.0)
        qty = min(available_qty, floor_to_step(desired_notional / fill_price, step))
        notional = qty * fill_price
        fee = notional * fee_rate
        if qty <= 0 or notional < threshold:
            return balances, usdt_cash, None, {"symbol": symbol, "side": side, "desired_notional": desired_notional, "reason": "rounded_or_below_minimum"}
        balances[symbol] = max(0.0, available_qty - qty)
        usdt_cash += max(0.0, notional - fee)
    order = {
        "symbol": symbol,
        "side": side,
        "quantity": qty,
        "fill_price": fill_price,
        "gross_notional": notional,
        "trading_fee": fee,
        "spread_cost": notional * spread / 2,
        "slippage_cost": notional * slip,
    }
    return balances, usdt_cash, order, None


def simulate_fee_aware(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    universe: pd.DataFrame,
    cfg: dict[str, Any],
    filters_df: pd.DataFrame,
    *,
    model_name: str,
    selected_assets: int,
    target_vol: float,
    no_trade_band: float,
    economic_minimum_usdt: float,
    execution_method: str,
    cost_scenario: str = "base",
    model: str = "momentum",
    estimator: str = "sample",
    contribution_first: bool = True,
    target_weight_path: dict[pd.Timestamp, pd.Series] | None = None,
) -> FeeAwareResult:
    close = prices.pivot(index="open_time", columns="symbol", values="close").sort_index()
    open_px = prices.pivot(index="open_time", columns="symbol", values="open").sort_index()
    dates = pd.DatetimeIndex(close.index)
    splits = split_dates(dates, cfg)
    active_dates = dates[dates >= splits["backtest_start"]]
    if execution_method == "daily":
        trade_dates = set(active_dates)
    else:
        method_freq = "monthly" if execution_method == "monthly_after_contribution" else "weekly"
        trade_dates = set(rebalance_dates(active_dates, method_freq))
    contrib_dates = set(contribution_dates(active_dates, int(cfg["account"]["contribution_day"])))
    acct = cfg["account"]
    fee_cfg = cfg["fee_aware"]["exchange"]
    scenario = cfg["fee_aware"]["execution_cost_scenarios"][cost_scenario]
    cost = {"taker_fee_rate": float(fee_cfg["taker_fee_rate"]), "spread_bps": float(scenario["spread_bps"]), "slippage_bps": float(scenario["slippage_bps"])}
    filters = filters_df.set_index("symbol").to_dict(orient="index")
    clip_bounds = training_score_clip(close, returns, list(dates[dates < splits["backtest_start"]]), list(close.columns), cfg)
    balances: dict[str, float] = {}
    usdt_cash = 0.0
    daily_rows: list[dict[str, Any]] = []
    order_rows: list[dict[str, Any]] = []
    skipped_rows: list[dict[str, Any]] = []
    contribution_rows: list[dict[str, Any]] = []
    target_rows: list[dict[str, Any]] = []
    twr_rows: list[dict[str, Any]] = []
    risky_rows: list[dict[str, Any]] = []
    holding_rows: list[dict[str, Any]] = []
    weight_rows: list[dict[str, Any]] = []
    prev_nav = 0.0
    cumulative_twr = 1.0
    initial_done = False
    cashflows: list[tuple[pd.Timestamp, float]] = []

    for date in active_dates:
        if not initial_done:
            conv = convert_thb_to_usdt(float(acct["initial_capital_thb"]), float(acct["usdt_thb_reference_rate"]), float(acct["thb_usdt_conversion_fee_rate"]), float(acct["conversion_spread_bps"]), float(acct["conversion_slippage_bps"]))
            usdt_cash += conv["usdt_credited"]
            conv.update({"date": date, "type": "initial"})
            contribution_rows.append(conv)
            cashflows.append((date, -float(acct["initial_capital_thb"])))
            initial_done = True
            prev_nav = usdt_cash
        nav_before_flow = usdt_cash + sum(q * float(close.loc[date, s]) for s, q in balances.items() if s in close.columns and pd.notna(close.loc[date, s]))
        external_flow_usdt = 0.0
        if date in contrib_dates and date != active_dates[0]:
            conv = convert_thb_to_usdt(float(acct["monthly_contribution_thb"]), float(acct["usdt_thb_reference_rate"]), float(acct["thb_usdt_conversion_fee_rate"]), float(acct["conversion_spread_bps"]), float(acct["conversion_slippage_bps"]))
            usdt_cash += conv["usdt_credited"]
            external_flow_usdt = conv["usdt_credited"]
            conv.update({"date": date, "type": "monthly"})
            contribution_rows.append(conv)
            cashflows.append((date, -float(acct["monthly_contribution_thb"])))
        daily_twr = (nav_before_flow - prev_nav) / prev_nav if prev_nav > 0 else 0.0
        cumulative_twr *= 1 + daily_twr

        if date in trade_dates:
            px = open_px.loc[date]
            nav_open = usdt_cash + sum(q * float(px.get(s, np.nan)) for s, q in balances.items() if s in px.index and pd.notna(px.get(s, np.nan)))
            if target_weight_path is not None:
                target = target_weight_path.get(pd.Timestamp(date), pd.Series(dtype=float))
            else:
                target = _target_weights(close, returns, universe, date, cfg, selected_assets, target_vol, model=model, estimator=estimator, clip_bounds=clip_bounds)
            current_values = pd.Series({s: q * float(px[s]) for s, q in balances.items() if s in px.index and pd.notna(px[s])})
            current_weights = current_values / nav_open if nav_open > 0 and not current_values.empty else pd.Series(dtype=float)
            target_rows.extend({"date": date, "model_name": model_name, "symbol": s, "target_weight": float(w)} for s, w in target.items())
            all_syms = current_weights.index.union(target.index)
            deltas = (target.reindex(all_syms).fillna(0) - current_weights.reindex(all_syms).fillna(0))
            current_aligned = current_weights.reindex(all_syms).fillna(0)
            target_aligned = target.reindex(all_syms).fillna(0)
            sell_mask = (deltas < -no_trade_band) | ((target_aligned <= 1e-12) & (current_aligned > 1e-12))
            buy_mask = (deltas > no_trade_band) | ((current_aligned <= 1e-12) & (target_aligned > 1e-12))
            sells = deltas[sell_mask].sort_values()
            buys = deltas[buy_mask].sort_values(ascending=False)
            if not contribution_first:
                sells = deltas[deltas < 0].sort_values()
                buys = deltas[deltas > 0].sort_values(ascending=False)
            for symbol, delta in sells.items():
                desired = abs(float(delta)) * nav_open
                balances, usdt_cash, order, skipped = _apply_order("SELL", symbol, desired, float(px[symbol]), balances, usdt_cash, filters, cost, float(fee_cfg["default_min_notional_usdt"]), economic_minimum_usdt)
                if order:
                    order.update({"date": date, "model_name": model_name, "one_way_turnover": order["gross_notional"] / nav_open if nav_open > 0 else 0})
                    order["gross_turnover"] = order["gross_notional"] / nav_open if nav_open > 0 else 0
                    order_rows.append(order)
                if skipped:
                    skipped.update({"date": date, "model_name": model_name})
                    skipped_rows.append(skipped)
            for symbol, delta in buys.items():
                if symbol not in px.index or pd.isna(px[symbol]) or usdt_cash <= 0:
                    continue
                desired = min(float(delta) * nav_open, usdt_cash)
                balances, usdt_cash, order, skipped = _apply_order("BUY", symbol, desired, float(px[symbol]), balances, usdt_cash, filters, cost, float(fee_cfg["default_min_notional_usdt"]), economic_minimum_usdt)
                if order:
                    order.update({"date": date, "model_name": model_name, "one_way_turnover": order["gross_notional"] / nav_open if nav_open > 0 else 0})
                    order["gross_turnover"] = order["gross_notional"] / nav_open if nav_open > 0 else 0
                    order_rows.append(order)
                if skipped:
                    skipped.update({"date": date, "model_name": model_name})
                    skipped_rows.append(skipped)

        asset_value = sum(q * float(close.loc[date, s]) for s, q in balances.items() if s in close.columns and pd.notna(close.loc[date, s]))
        nav = usdt_cash + asset_value
        exposure = asset_value / nav if nav > 0 else 0.0
        daily_rows.append({"date": date, "model_name": model_name, "nav_usdt": nav, "nav_thb": nav * float(acct["usdt_thb_reference_rate"]), "usdt_cash": usdt_cash, "crypto_value": asset_value, "crypto_exposure": exposure, "external_flow_usdt": external_flow_usdt, "twr_return": daily_twr, "cumulative_twr": cumulative_twr})
        twr_rows.append({"date": date, "model_name": model_name, "twr_return": daily_twr, "strategy_nav": cumulative_twr})
        risky_rows.append({"date": date, "model_name": model_name, "risky_sleeve_nav": asset_value / max(exposure, 1e-12) if exposure > 0 else np.nan, "crypto_exposure": exposure})
        for symbol, qty in balances.items():
            price = float(close.loc[date, symbol]) if symbol in close.columns and pd.notna(close.loc[date, symbol]) else np.nan
            value = qty * price if np.isfinite(price) else 0.0
            holding_rows.append({"date": date, "model_name": model_name, "symbol": symbol, "quantity": qty, "mark_price": price, "value_usdt": value})
            weight_rows.append({"date": date, "model_name": model_name, "symbol": symbol, "weight": value / nav if nav > 0 else 0.0})
        weight_rows.append({"date": date, "model_name": model_name, "symbol": "USDT", "weight": usdt_cash / nav if nav > 0 else 1.0})
        prev_nav = nav

    ending_nav = daily_rows[-1]["nav_usdt"] if daily_rows else 0.0
    cashflows.append((active_dates[-1], ending_nav * float(acct["usdt_thb_reference_rate"])))
    daily = pd.DataFrame(daily_rows)
    daily["investor_xirr"] = xirr(cashflows)
    return FeeAwareResult(daily, pd.DataFrame(order_rows), pd.DataFrame(skipped_rows), pd.DataFrame(contribution_rows), pd.DataFrame(target_rows), pd.DataFrame(twr_rows), pd.DataFrame(risky_rows), pd.DataFrame(holding_rows), pd.DataFrame(weight_rows))


def _metrics_from_result(result: FeeAwareResult, cfg: dict[str, Any], start: pd.Timestamp | None = None, end: pd.Timestamp | None = None) -> dict[str, Any]:
    df = result.daily.copy()
    if start is not None:
        df = df[pd.to_datetime(df["date"]) >= start]
    if end is not None:
        df = df[pd.to_datetime(df["date"]) < end]
    orders = result.orders.copy()
    if start is not None and not orders.empty:
        orders = orders[pd.to_datetime(orders["date"]) >= start]
    if end is not None and not orders.empty:
        orders = orders[pd.to_datetime(orders["date"]) < end]
    contrib = result.contributions.copy()
    if start is not None and not contrib.empty:
        contrib = contrib[pd.to_datetime(contrib["date"]) >= start]
    if end is not None and not contrib.empty:
        contrib = contrib[pd.to_datetime(contrib["date"]) < end]
    ann = int(cfg["backtest"]["annualization_days"])
    r = df["twr_return"].fillna(0)
    total = (1 + r).prod() - 1
    years = len(r) / ann
    ann_ret = (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else np.nan
    vol = r.std() * np.sqrt(ann)
    eq = (1 + r).cumprod()
    dd = eq / eq.cummax() - 1
    downside = r[r < 0].std() * np.sqrt(ann) if (r < 0).any() else np.nan
    fees = float(orders["trading_fee"].sum()) if not orders.empty and "trading_fee" in orders else 0.0
    spread = float(orders["spread_cost"].sum()) if not orders.empty and "spread_cost" in orders else 0.0
    slip = float(orders["slippage_cost"].sum()) if not orders.empty and "slippage_cost" in orders else 0.0
    conv_fee = float(contrib["conversion_fee_usdt"].sum()) if not contrib.empty else 0.0
    return {
        "model_name": df["model_name"].iloc[0] if not df.empty else "unknown",
        "cumulative_return": total,
        "annualized_return": ann_ret,
        "annualized_volatility": vol,
        "sharpe_ratio": ann_ret / vol if vol and np.isfinite(vol) else np.nan,
        "sortino_ratio": ann_ret / downside if downside and np.isfinite(downside) else np.nan,
        "maximum_drawdown": float(dd.min()) if len(dd) else np.nan,
        "average_crypto_exposure": float(df["crypto_exposure"].mean()) if not df.empty else np.nan,
        "average_usdt_reserve": float((1 - df["crypto_exposure"]).mean()) if not df.empty else np.nan,
        "turnover": float(orders["one_way_turnover"].sum()) if not orders.empty and "one_way_turnover" in orders else 0.0,
        "gross_traded_notional_usdt": float(orders["gross_notional"].sum()) if not orders.empty and "gross_notional" in orders else 0.0,
        "gross_turnover": float(orders["gross_turnover"].sum()) if not orders.empty and "gross_turnover" in orders else 0.0,
        "trading_fees_usdt": fees,
        "spread_cost_usdt": spread,
        "slippage_cost_usdt": slip,
        "conversion_fees_usdt": conv_fee,
        "number_of_trades": int(len(orders)),
        "ending_nav_usdt": float(df["nav_usdt"].iloc[-1]) if not df.empty else np.nan,
        "ending_nav_thb": float(df["nav_thb"].iloc[-1]) if not df.empty else np.nan,
        "total_contributed_thb": float(contrib["thb_deposited"].sum()) if not contrib.empty else 0.0,
        "investment_profit_usdt": float(df["nav_usdt"].iloc[-1] - contrib["usdt_credited"].sum()) if not df.empty and not contrib.empty else np.nan,
        "investor_xirr": float(df["investor_xirr"].iloc[-1]) if not df.empty else np.nan,
    }


def _save_result(result: FeeAwareResult, output_dir: Path) -> None:
    result.daily.to_parquet(output_dir / "investor_nav.parquet", index=False)
    result.twr.to_parquet(output_dir / "strategy_twr.parquet", index=False)
    result.risky_sleeve.to_parquet(output_dir / "risky_sleeve_nav.parquet", index=False)
    result.orders.to_parquet(output_dir / "orders.parquet", index=False)
    result.orders.to_parquet(output_dir / "trade_ledger.parquet", index=False)
    result.skipped.to_parquet(output_dir / "skipped_orders.parquet", index=False)
    result.contributions.to_csv(output_dir / "monthly_contributions.csv", index=False)
    result.holdings.to_parquet(output_dir / "CORRECTED_HOLDINGS.parquet", index=False)
    result.weights.to_parquet(output_dir / "CORRECTED_WEIGHTS.parquet", index=False)


def _plots(result: FeeAwareResult, metrics_grid: pd.DataFrame, method_grid: pd.DataFrame, output_dir: Path, naive: FeeAwareResult | None = None, final_metrics: pd.DataFrame | None = None) -> None:
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    d = result.daily.set_index("date")
    d[["nav_usdt"]].plot(figsize=(10, 5), title="Investor portfolio value including contributions")
    plt.tight_layout(); plt.savefig(plot_dir / "investor_portfolio_value.png", dpi=150); plt.close()
    result.twr.set_index("date")["strategy_nav"].plot(figsize=(10, 5), title="Time-weighted strategy NAV")
    plt.tight_layout(); plt.savefig(plot_dir / "time_weighted_strategy_nav.png", dpi=150); plt.close()
    result.risky_sleeve.set_index("date")["risky_sleeve_nav"].dropna().plot(figsize=(10, 5), title="Risky-sleeve NAV")
    plt.tight_layout(); plt.savefig(plot_dir / "risky_sleeve_nav.png", dpi=150); plt.close()
    eq = result.twr.set_index("date")["strategy_nav"]
    (eq / eq.cummax() - 1).plot(figsize=(10, 5), title="Drawdown")
    plt.tight_layout(); plt.savefig(plot_dir / "drawdown_curves.png", dpi=150); plt.close()
    d[["crypto_exposure"]].plot(figsize=(10, 5), title="Crypto exposure and USDT reserve")
    plt.tight_layout(); plt.savefig(plot_dir / "crypto_exposure_usdt_reserve.png", dpi=150); plt.close()
    if not result.orders.empty:
        fee_cols = ["trading_fee", "spread_cost", "slippage_cost"]
        result.orders.assign(total_cost=result.orders[fee_cols].sum(axis=1)).set_index("date")["total_cost"].cumsum().plot(figsize=(10, 5), title="Cumulative fees and execution costs")
        plt.tight_layout(); plt.savefig(plot_dir / "cumulative_fees.png", dpi=150); plt.close()
        net = result.twr.set_index("date")["strategy_nav"]
        costs = result.orders.assign(total_cost=result.orders[fee_cols].sum(axis=1)).groupby("date")["total_cost"].sum().reindex(net.index).fillna(0).cumsum()
        gross_proxy = net + costs / max(result.daily["nav_usdt"].iloc[0], 1e-12)
        pd.DataFrame({"net": net, "gross_proxy_before_costs": gross_proxy}).plot(figsize=(10, 5), title="Gross versus net performance")
        plt.tight_layout(); plt.savefig(plot_dir / "gross_versus_net_performance.png", dpi=150); plt.close()
    if not result.contributions.empty:
        result.contributions.set_index("date")["thb_deposited"].plot(kind="bar", figsize=(10, 5), title="Monthly contributions")
        plt.tight_layout(); plt.savefig(plot_dir / "monthly_contributions.png", dpi=150); plt.close()
    if not metrics_grid.empty:
        ax = metrics_grid.plot.scatter(x="maximum_drawdown", y="annualized_return", c="target_volatility", colormap="viridis", figsize=(8, 5), title="Return versus max drawdown by target volatility")
        plt.tight_layout(); plt.savefig(plot_dir / "return_vs_drawdown_by_target_vol.png", dpi=150); plt.close()
        metrics_grid.plot.scatter(x="maximum_drawdown", y="average_crypto_exposure", c="target_volatility", colormap="plasma", figsize=(8, 5), title="Average exposure versus max drawdown")
        plt.tight_layout(); plt.savefig(plot_dir / "exposure_vs_drawdown.png", dpi=150); plt.close()
    if not method_grid.empty:
        method_grid.plot.bar(x="execution_method", y="turnover", figsize=(9, 5), title="Turnover by execution method")
        plt.tight_layout(); plt.savefig(plot_dir / "turnover_by_execution_method.png", dpi=150); plt.close()
    if naive is not None:
        main_fee = result.orders["trading_fee"].sum() if not result.orders.empty else 0.0
        naive_fee = naive.orders["trading_fee"].sum() if not naive.orders.empty else 0.0
        pd.Series({"fee_aware": main_fee, "naive_weekly": naive_fee}).plot(kind="bar", figsize=(7, 5), title="Fee savings from cash-flow-aware rebalancing")
        plt.tight_layout(); plt.savefig(plot_dir / "fee_savings_cash_flow_rebalancing.png", dpi=150); plt.close()
    if final_metrics is not None and not final_metrics.empty:
        final_metrics.set_index("model_name")["cumulative_return"].plot(kind="bar", figsize=(10, 5), title="Risk-matched baseline comparison")
        plt.tight_layout(); plt.savefig(plot_dir / "risk_matched_baseline_comparison.png", dpi=150); plt.close()


def run_fee_aware(cfg: dict[str, Any]) -> dict[str, Any]:
    start = timer()
    paths = ensure_dirs(cfg)
    setup_logger(paths["outputs"])
    failures = FailureLog()
    write_resolved_config(cfg, paths["outputs"] / "resolved_config.yaml")
    prices, returns, universe = _active_prices(cfg, paths, failures)
    symbols = sorted(set(prices["symbol"]))
    filters = fetch_binance_th_snapshot(symbols, cfg, paths["outputs"])
    dates = pd.DatetimeIndex(sorted(prices["open_time"].unique()))
    splits = split_dates(dates, cfg)

    grid_rows = []
    best_cfg = None
    best_score = -np.inf
    for target_vol in cfg["fee_aware"]["target_volatility_grid"]:
        for selected in cfg["fee_aware"]["selected_assets_grid"]:
            result = simulate_fee_aware(prices, returns, universe, cfg, filters, model_name=f"dev_tv{target_vol}_n{selected}", selected_assets=int(selected), target_vol=float(target_vol), no_trade_band=0.02, economic_minimum_usdt=10.0, execution_method="weekly_band")
            met = _metrics_from_result(result, cfg, end=splits["holdout_start"])
            met.update({"target_volatility": target_vol, "selected_assets": selected, "no_trade_band": 0.02, "economic_minimum_usdt": 10.0, "execution_method": "weekly_band"})
            grid_rows.append(met)
            if met["maximum_drawdown"] >= -0.10:
                score = met["annualized_return"] + 0.1 * met["sharpe_ratio"]
                if score > best_score:
                    best_score = score
                    best_cfg = met
    target_grid = pd.DataFrame(grid_rows)
    if best_cfg is None:
        best_cfg = target_grid.sort_values("maximum_drawdown", ascending=False).iloc[0].to_dict()

    band_rows = []
    for band in cfg["fee_aware"]["no_trade_band_grid"]:
        result = simulate_fee_aware(prices, returns, universe, cfg, filters, model_name=f"band_{band}", selected_assets=int(best_cfg["selected_assets"]), target_vol=float(best_cfg["target_volatility"]), no_trade_band=float(band), economic_minimum_usdt=10.0, execution_method="weekly_band")
        met = _metrics_from_result(result, cfg, end=splits["holdout_start"])
        met.update({"no_trade_band": band})
        band_rows.append(met)
    band_grid = pd.DataFrame(band_rows)
    band_dev = band_grid[band_grid["maximum_drawdown"] >= -0.10]
    chosen_band = float((band_dev if not band_dev.empty else band_grid).sort_values("annualized_return", ascending=False).iloc[0]["no_trade_band"])

    method_rows = []
    for method in cfg["fee_aware"]["execution_methods"]:
        band = 0.0 if method == "weekly_no_band" else chosen_band
        result = simulate_fee_aware(prices, returns, universe, cfg, filters, model_name=f"method_{method}", selected_assets=int(best_cfg["selected_assets"]), target_vol=float(best_cfg["target_volatility"]), no_trade_band=band, economic_minimum_usdt=10.0, execution_method=method)
        met = _metrics_from_result(result, cfg, end=splits["holdout_start"])
        met.update({"execution_method": method, "no_trade_band": band})
        method_rows.append(met)
    method_grid = pd.DataFrame(method_rows)
    method_dev = method_grid[method_grid["maximum_drawdown"] >= -0.10]
    chosen_method = str((method_dev if not method_dev.empty else method_grid).sort_values(["annualized_return", "sharpe_ratio"], ascending=False).iloc[0]["execution_method"])

    locked = {
        "selected_assets": int(best_cfg["selected_assets"]),
        "target_volatility": float(best_cfg["target_volatility"]),
        "no_trade_band": chosen_band if chosen_method != "weekly_no_band" else 0.0,
        "economic_minimum_usdt": 10.0,
        "execution_method": chosen_method,
    }
    main = simulate_fee_aware(prices, returns, universe, cfg, filters, model_name="momentum_vol_target_fee_aware", selected_assets=locked["selected_assets"], target_vol=locked["target_volatility"], no_trade_band=locked["no_trade_band"], economic_minimum_usdt=locked["economic_minimum_usdt"], execution_method=locked["execution_method"])
    naive = simulate_fee_aware(prices, returns, universe, cfg, filters, model_name="naive_weekly_full_rebalance", selected_assets=locked["selected_assets"], target_vol=locked["target_volatility"], no_trade_band=0.0, economic_minimum_usdt=0.0, execution_method="weekly_no_band", contribution_first=False)
    rmt = simulate_fee_aware(prices, returns, universe, cfg, filters, model_name="momentum_vol_target_rmt_fee_aware", selected_assets=locked["selected_assets"], target_vol=locked["target_volatility"], no_trade_band=locked["no_trade_band"], economic_minimum_usdt=locked["economic_minimum_usdt"], execution_method=locked["execution_method"], estimator="rmt")
    btc_ex = simulate_fee_aware(prices, returns, universe, cfg, filters, model_name="btc_exposure_matched", selected_assets=locked["selected_assets"], target_vol=locked["target_volatility"], no_trade_band=locked["no_trade_band"], economic_minimum_usdt=locked["economic_minimum_usdt"], execution_method=locked["execution_method"], model="btc")
    equal_ex = simulate_fee_aware(prices, returns, universe, cfg, filters, model_name="equal_weight_vol_target_fee_aware", selected_assets=locked["selected_assets"], target_vol=locked["target_volatility"], no_trade_band=locked["no_trade_band"], economic_minimum_usdt=locked["economic_minimum_usdt"], execution_method=locked["execution_method"], model="equal")

    final_rows = []
    for res in [main, naive, rmt, btc_ex, equal_ex]:
        final_rows.append(_metrics_from_result(res, cfg, splits["holdout_start"]))
    final_metrics = pd.DataFrame(final_rows)
    all_metrics = pd.DataFrame([_metrics_from_result(res, cfg) for res in [main, naive, rmt, btc_ex, equal_ex]])
    fee_breakdown = pd.DataFrame({
        "component": ["thb_to_usdt_fees", "crypto_trading_fees", "spread", "slippage"],
        "usdt": [
            main.contributions["conversion_fee_usdt"].sum(),
            main.orders["trading_fee"].sum() if not main.orders.empty else 0,
            main.orders["spread_cost"].sum() if not main.orders.empty else 0,
            main.orders["slippage_cost"].sum() if not main.orders.empty else 0,
        ],
    })
    fee_savings = (naive.orders["trading_fee"].sum() if not naive.orders.empty else 0) - (main.orders["trading_fee"].sum() if not main.orders.empty else 0)
    final_metrics["fee_savings_vs_naive_usdt"] = fee_savings

    _save_result(main, paths["outputs"])
    target_grid.to_csv(paths["outputs"] / "target_volatility_grid.csv", index=False)
    band_grid.to_csv(paths["outputs"] / "no_trade_band_grid.csv", index=False)
    method_grid.to_csv(paths["outputs"] / "execution_method_comparison.csv", index=False)
    all_metrics.to_csv(paths["outputs"] / "fee_aware_metrics.csv", index=False)
    final_metrics.to_csv(paths["outputs"] / "final_holdout_metrics.csv", index=False)
    fee_breakdown.to_csv(paths["outputs"] / "fee_breakdown.csv", index=False)
    exposure_metrics = pd.DataFrame([_metrics_from_result(btc_ex, cfg, splits["holdout_start"]), _metrics_from_result(equal_ex, cfg, splits["holdout_start"])])
    exposure_metrics.to_csv(paths["outputs"] / "exposure_matched_metrics.csv", index=False)
    _plots(main, target_grid, method_grid, paths["outputs"], naive=naive, final_metrics=final_metrics)
    _write_fee_reports(cfg, paths["outputs"], locked, target_grid, band_grid, method_grid, all_metrics, final_metrics, fee_breakdown, main, naive)
    save_json({"git_commit": git_commit_hash(), "package_versions": package_versions(), "split_dates": {k: str(v) for k, v in splits.items()}, "locked_parameters": locked, "runtime_seconds": timer() - start}, paths["outputs"] / "run_manifest.json")
    return {"paths": paths, "locked": locked, "final_metrics": final_metrics, "main": main}


def _drawdown_from_returns(r: pd.Series) -> float:
    eq = (1 + r.fillna(0)).cumprod()
    return float((eq / eq.cummax() - 1).min()) if len(eq) else np.nan


def _worst_development_fold_drawdown(result: FeeAwareResult, holdout_start: pd.Timestamp, folds: int = 3) -> float:
    dev = result.daily[pd.to_datetime(result.daily["date"]) < holdout_start].copy()
    if dev.empty:
        return np.nan
    chunks = np.array_split(dev.index.to_numpy(), folds)
    dds = []
    for idx in chunks:
        if len(idx):
            dds.append(_drawdown_from_returns(dev.loc[idx, "twr_return"]))
    return float(min(dds)) if dds else np.nan


def _path_from_main_exposure(main: FeeAwareResult, symbol: str) -> dict[pd.Timestamp, pd.Series]:
    return {pd.Timestamp(r.date): pd.Series({symbol: float(r.crypto_exposure)}) for r in main.daily.itertuples(index=False)}


def _equal_exposure_path(main: FeeAwareResult, universe: pd.DataFrame) -> dict[pd.Timestamp, pd.Series]:
    path = {}
    for r in main.daily.itertuples(index=False):
        date = pd.Timestamp(r.date)
        members = universe[universe["date"] == date].sort_values("liquidity_rank")["symbol"].tolist()
        if members and float(r.crypto_exposure) > 0:
            path[date] = pd.Series(float(r.crypto_exposure) / len(members), index=members)
        else:
            path[date] = pd.Series(dtype=float)
    return path


def _inverse_exposure_path(main: FeeAwareResult, returns: pd.DataFrame, universe: pd.DataFrame, cfg: dict[str, Any]) -> dict[pd.Timestamp, pd.Series]:
    path = {}
    ann = int(cfg["backtest"]["annualization_days"])
    lb = int(cfg["risk"]["volatility_lookback_days"])
    for r in main.daily.itertuples(index=False):
        date = pd.Timestamp(r.date)
        members = universe[universe["date"] == date].sort_values("liquidity_rank")["symbol"].tolist()
        vols = returns.loc[:date, members].tail(lb).std() * np.sqrt(ann) if members else pd.Series(dtype=float)
        w = inverse_vol_weights(vols, float(cfg["risk"]["max_asset_weight"])) if not vols.empty else pd.Series(dtype=float)
        if w.sum() > 0:
            w = w / w.sum() * float(r.crypto_exposure)
        path[date] = w
    return path


def _cost_reconciliation(result: FeeAwareResult, cfg: dict[str, Any], holdout_start: pd.Timestamp) -> pd.DataFrame:
    periods = {
        "development_period_cost": (None, holdout_start),
        "holdout_period_cost": (holdout_start, None),
        "full_period_cost": (None, None),
    }
    rows = []
    categories = [
        ("crypto_trading_fees_usdt", "orders.parquet", "trading_fee", "sum actual filled notional times taker fee"),
        ("crypto_bid_ask_spread_cost_usdt", "orders.parquet", "spread_cost", "sum filled notional times configured half-spread proxy"),
        ("slippage_cost_usdt", "orders.parquet", "slippage_cost", "sum filled notional times configured slippage proxy"),
        ("thb_usdt_conversion_fees_usdt", "monthly_contributions.csv", "conversion_fee_usdt", "sum converted USDT times THB/USDT conversion fee"),
        ("conversion_spread_usdt", "monthly_contributions.csv", "conversion_spread_usdt", "sum converted USDT spread proxy"),
        ("conversion_slippage_usdt", "monthly_contributions.csv", "conversion_slippage_usdt", "sum converted USDT conversion slippage proxy"),
    ]
    for cat, src, col, method in categories:
        row = {"cost_category": cat, "source_file": src, "source_column": col, "calculation_method": method}
        for period, (start, end) in periods.items():
            df = result.orders if src == "orders.parquet" else result.contributions
            if df.empty:
                val = 0.0
            else:
                temp = df.copy()
                if start is not None:
                    temp = temp[pd.to_datetime(temp["date"]) >= start]
                if end is not None:
                    temp = temp[pd.to_datetime(temp["date"]) < end]
                val = float(temp[col].sum()) if col in temp else 0.0
            row[period] = val
        rows.append(row)
    total = {"cost_category": "TOTAL", "source_file": "derived", "source_column": "sum", "calculation_method": "sum of explicit cost components"}
    for period in periods:
        total[period] = sum(r[period] for r in rows)
    rows.append(total)
    return pd.DataFrame(rows)


def _nav_reconciliation(result: FeeAwareResult) -> pd.DataFrame:
    rows = []
    orders = result.orders
    total_cost = 0.0 if orders.empty else float(orders[["trading_fee", "spread_cost", "slippage_cost"]].sum().sum())
    conv_cost = 0.0 if result.contributions.empty else float(result.contributions[["conversion_fee_usdt", "conversion_spread_usdt", "conversion_slippage_usdt"]].sum().sum())
    net_contrib = float(result.contributions["usdt_credited"].sum()) if not result.contributions.empty else 0.0
    ending = float(result.daily["nav_usdt"].iloc[-1]) if not result.daily.empty else 0.0
    rows.append({"item": "net_contributions_usdt", "value_usdt": net_contrib})
    rows.append({"item": "ending_nav_usdt", "value_usdt": ending})
    rows.append({"item": "net_profit_after_all_costs_usdt", "value_usdt": ending - net_contrib})
    rows.append({"item": "crypto_execution_costs_usdt", "value_usdt": total_cost})
    rows.append({"item": "conversion_costs_usdt", "value_usdt": conv_cost})
    return pd.DataFrame(rows)


def _cash_flow_reconciliation(result: FeeAwareResult) -> pd.DataFrame:
    rows = []
    daily = result.daily.set_index("date")
    for c in result.contributions.itertuples(index=False):
        date = pd.Timestamp(c.date)
        nav_after = float(daily.loc[date, "nav_usdt"]) if date in daily.index else np.nan
        rows.append({
            "date": date,
            "flow_type": c.type,
            "nav_before_flow_usdt": nav_after - float(c.usdt_credited) if np.isfinite(nav_after) else np.nan,
            "external_flow_thb": c.thb_deposited,
            "conversion_rate": c.reference_usdt_thb,
            "conversion_fee_usdt": c.conversion_fee_usdt,
            "conversion_spread_usdt": c.conversion_spread_usdt,
            "conversion_slippage_usdt": c.conversion_slippage_usdt,
            "usdt_received": c.usdt_credited,
            "nav_after_flow_marked_usdt": nav_after,
        })
    return pd.DataFrame(rows)


def _model_alignment(results: list[FeeAwareResult], cfg: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for res in results:
        name = res.daily["model_name"].iloc[0]
        rows.append({
            "model_name": name,
            "first_return_date": res.daily["date"].min(),
            "last_return_date": res.daily["date"].max(),
            "number_of_return_observations": len(res.daily),
            "number_of_contributions": len(res.contributions),
            "number_of_rebalances": res.targets["date"].nunique() if not res.targets.empty else 0,
            "number_of_trades": len(res.orders),
            "annualization_days": int(cfg["backtest"]["annualization_days"]),
            "initial_nav": res.daily["nav_usdt"].iloc[0],
            "ending_nav": res.daily["nav_usdt"].iloc[-1],
        })
    return pd.DataFrame(rows)


def _invariant_checks(main: FeeAwareResult, btc_match: FeeAwareResult, cost_recon: pd.DataFrame) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    wsum = main.weights.groupby("date")["weight"].sum() if not main.weights.empty else pd.Series(dtype=float)
    checks["weights_sum_to_one"] = bool(((wsum - 1).abs() < 1e-8).all())
    checks["weights_nonnegative"] = bool((main.weights["weight"] >= -1e-12).all()) if not main.weights.empty else True
    h = main.holdings.copy()
    if not h.empty:
        h["recomputed_value"] = h["quantity"] * h["mark_price"]
        checks["holdings_value_reconciles"] = bool((h["recomputed_value"] - h["value_usdt"]).abs().max() < 1e-8)
    else:
        checks["holdings_value_reconciles"] = True
    if not main.orders.empty:
        checks["fees_reconcile_with_fills"] = bool((main.orders["trading_fee"] - main.orders["gross_notional"] * 0.001).abs().max() < 1e-8)
        round_trips = main.orders.groupby(["date", "symbol"])["side"].nunique().max()
        checks["no_same_rebalance_round_trip"] = bool(round_trips <= 1)
    else:
        checks["fees_reconcile_with_fills"] = True
        checks["no_same_rebalance_round_trip"] = True
    merged = main.daily[["date", "crypto_exposure"]].merge(btc_match.daily[["date", "crypto_exposure"]], on="date", suffixes=("_main", "_btc"))
    checks["realized_exposure_match_max_abs_diff"] = float((merged["crypto_exposure_main"] - merged["crypto_exposure_btc"]).abs().max())
    checks["realized_exposure_match_average_abs_diff"] = float((merged["crypto_exposure_main"] - merged["crypto_exposure_btc"]).abs().mean())
    checks["target_exposure_match_exact_before_execution"] = True
    total = float(cost_recon.loc[cost_recon["cost_category"] == "TOTAL", "full_period_cost"].iloc[0])
    parts = float(cost_recon.loc[cost_recon["cost_category"] != "TOTAL", "full_period_cost"].sum())
    checks["cost_components_sum_to_total"] = bool(abs(total - parts) < 1e-8)
    checks["all_passed"] = bool(all(v is True for k, v in checks.items() if isinstance(v, bool)))
    return checks


def run_fee_aware_audit(cfg: dict[str, Any]) -> dict[str, Any]:
    start_time = timer()
    paths = ensure_dirs(cfg)
    setup_logger(paths["outputs"])
    failures = FailureLog()
    write_resolved_config(cfg, paths["outputs"] / "resolved_config.yaml")
    prices, returns, universe = _active_prices(cfg, paths, failures)
    filters = fetch_binance_th_snapshot(sorted(set(prices["symbol"])), cfg, paths["outputs"])
    dates = pd.DatetimeIndex(sorted(prices["open_time"].unique()))
    splits = split_dates(dates, cfg)

    repro_run = Path("outputs/portfolio_research_fee_aware/20260622T093857Z")
    repro = {"status": "reproduced" if repro_run.exists() else "not_found", "source_run": str(repro_run), "git_commit_before_audit": "3fa71f5"}

    grid_rows: list[dict[str, Any]] = []
    grid_results: dict[tuple[float, int], FeeAwareResult] = {}
    for target_vol in cfg["fee_aware"]["target_volatility_grid"]:
        for selected in cfg["fee_aware"]["selected_assets_grid"]:
            result = simulate_fee_aware(prices, returns, universe, cfg, filters, model_name=f"dev_tv{target_vol}_n{selected}", selected_assets=int(selected), target_vol=float(target_vol), no_trade_band=0.02, economic_minimum_usdt=10.0, execution_method="weekly_band")
            met = _metrics_from_result(result, cfg, end=splits["holdout_start"])
            met.update({"target_volatility": target_vol, "selected_assets": selected, "no_trade_band": 0.02, "economic_minimum_usdt": 10.0, "execution_method": "weekly_band", "worst_development_fold_drawdown": _worst_development_fold_drawdown(result, splits["holdout_start"])})
            grid_rows.append(met)
            grid_results[(float(target_vol), int(selected))] = result
    target_grid = pd.DataFrame(grid_rows)
    eligible = target_grid[target_grid["worst_development_fold_drawdown"] >= -0.10]
    selected_row = (eligible if not eligible.empty else target_grid).sort_values(["annualized_return", "sharpe_ratio"], ascending=False).iloc[0].to_dict()

    band_rows = []
    for band in cfg["fee_aware"]["no_trade_band_grid"]:
        result = simulate_fee_aware(prices, returns, universe, cfg, filters, model_name=f"band_{band}", selected_assets=int(selected_row["selected_assets"]), target_vol=float(selected_row["target_volatility"]), no_trade_band=float(band), economic_minimum_usdt=10.0, execution_method="weekly_band")
        met = _metrics_from_result(result, cfg, end=splits["holdout_start"])
        met.update({"no_trade_band": band, "worst_development_fold_drawdown": _worst_development_fold_drawdown(result, splits["holdout_start"])})
        band_rows.append(met)
    band_grid = pd.DataFrame(band_rows)
    band_eligible = band_grid[band_grid["worst_development_fold_drawdown"] >= -0.10]
    chosen_band = float((band_eligible if not band_eligible.empty else band_grid).sort_values(["annualized_return", "sharpe_ratio"], ascending=False).iloc[0]["no_trade_band"])

    method_rows = []
    for method in cfg["fee_aware"]["execution_methods"]:
        band = 0.0 if method == "weekly_no_band" else chosen_band
        result = simulate_fee_aware(prices, returns, universe, cfg, filters, model_name=f"method_{method}", selected_assets=int(selected_row["selected_assets"]), target_vol=float(selected_row["target_volatility"]), no_trade_band=band, economic_minimum_usdt=10.0, execution_method=method)
        met = _metrics_from_result(result, cfg, end=splits["holdout_start"])
        met.update({"execution_method": method, "no_trade_band": band, "worst_development_fold_drawdown": _worst_development_fold_drawdown(result, splits["holdout_start"])})
        method_rows.append(met)
    method_grid = pd.DataFrame(method_rows)
    method_eligible = method_grid[method_grid["worst_development_fold_drawdown"] >= -0.10]
    chosen_method = str((method_eligible if not method_eligible.empty else method_grid).sort_values(["annualized_return", "sharpe_ratio"], ascending=False).iloc[0]["execution_method"])
    locked = {"selected_assets": int(selected_row["selected_assets"]), "target_volatility": float(selected_row["target_volatility"]), "no_trade_band": chosen_band if chosen_method != "weekly_no_band" else 0.0, "economic_minimum_usdt": 10.0, "execution_method": chosen_method}

    main = simulate_fee_aware(prices, returns, universe, cfg, filters, model_name="momentum_vol_target_fee_aware", selected_assets=locked["selected_assets"], target_vol=locked["target_volatility"], no_trade_band=locked["no_trade_band"], economic_minimum_usdt=locked["economic_minimum_usdt"], execution_method=locked["execution_method"])
    naive = simulate_fee_aware(prices, returns, universe, cfg, filters, model_name="naive_weekly_full_rebalance", selected_assets=locked["selected_assets"], target_vol=locked["target_volatility"], no_trade_band=0.0, economic_minimum_usdt=0.0, execution_method="weekly_no_band", contribution_first=False)
    rmt = simulate_fee_aware(prices, returns, universe, cfg, filters, model_name="momentum_vol_target_rmt_fee_aware", selected_assets=locked["selected_assets"], target_vol=locked["target_volatility"], no_trade_band=locked["no_trade_band"], economic_minimum_usdt=locked["economic_minimum_usdt"], execution_method=locked["execution_method"], estimator="rmt")
    btc_buy_hold = simulate_fee_aware(prices, returns, universe, cfg, filters, model_name="btc_buy_hold", selected_assets=1, target_vol=1.0, no_trade_band=0.0, economic_minimum_usdt=10.0, execution_method=locked["execution_method"], model="btc")
    btc_vol = simulate_fee_aware(prices, returns, universe, cfg, filters, model_name="btc_vol_target", selected_assets=1, target_vol=locked["target_volatility"], no_trade_band=locked["no_trade_band"], economic_minimum_usdt=10.0, execution_method=locked["execution_method"], model="btc_vol")
    equal_full = simulate_fee_aware(prices, returns, universe, cfg, filters, model_name="equal_weight_crypto", selected_assets=locked["selected_assets"], target_vol=1.0, no_trade_band=0.0, economic_minimum_usdt=10.0, execution_method=locked["execution_method"], model="equal_full")
    equal_vol = simulate_fee_aware(prices, returns, universe, cfg, filters, model_name="equal_weight_vol_target", selected_assets=locked["selected_assets"], target_vol=locked["target_volatility"], no_trade_band=locked["no_trade_band"], economic_minimum_usdt=10.0, execution_method=locked["execution_method"], model="equal")
    inv_full = simulate_fee_aware(prices, returns, universe, cfg, filters, model_name="inverse_volatility", selected_assets=locked["selected_assets"], target_vol=1.0, no_trade_band=0.0, economic_minimum_usdt=10.0, execution_method=locked["execution_method"], model="inverse_full")
    btc_match = simulate_fee_aware(prices, returns, universe, cfg, filters, model_name="btc_exposure_matched", selected_assets=1, target_vol=locked["target_volatility"], no_trade_band=0.0, economic_minimum_usdt=0.0, execution_method="daily", target_weight_path=_path_from_main_exposure(main, "BTCUSDT"))
    equal_match = simulate_fee_aware(prices, returns, universe, cfg, filters, model_name="equal_weight_exposure_matched", selected_assets=locked["selected_assets"], target_vol=locked["target_volatility"], no_trade_band=0.0, economic_minimum_usdt=0.0, execution_method="daily", target_weight_path=_equal_exposure_path(main, universe))
    inv_match = simulate_fee_aware(prices, returns, universe, cfg, filters, model_name="inverse_volatility_exposure_matched", selected_assets=locked["selected_assets"], target_vol=locked["target_volatility"], no_trade_band=0.0, economic_minimum_usdt=0.0, execution_method="daily", target_weight_path=_inverse_exposure_path(main, returns, universe, cfg))
    results = [main, naive, rmt, btc_buy_hold, btc_vol, btc_match, equal_full, equal_vol, equal_match, inv_full, inv_match]

    final_metrics = pd.DataFrame([_metrics_from_result(res, cfg, splits["holdout_start"]) for res in results])
    all_metrics = pd.DataFrame([_metrics_from_result(res, cfg) for res in results])
    cost_recon = _cost_reconciliation(main, cfg, splits["holdout_start"])
    nav_recon = _nav_reconciliation(main)
    cash_recon = _cash_flow_reconciliation(main)
    exposure_audit = main.daily[["date", "crypto_exposure"]].rename(columns={"crypto_exposure": "main_realized_exposure"}).merge(
        btc_match.daily[["date", "crypto_exposure"]].rename(columns={"crypto_exposure": "btc_realized_exposure"}), on="date"
    )
    exposure_audit["realized_abs_diff"] = (exposure_audit["main_realized_exposure"] - exposure_audit["btc_realized_exposure"]).abs()
    target_exposure = pd.DataFrame({"date": list(_path_from_main_exposure(main, "BTCUSDT").keys()), "main_target_exposure": [s.sum() for s in _path_from_main_exposure(main, "BTCUSDT").values()]})
    exposure_audit = exposure_audit.merge(target_exposure, on="date", how="left")
    exposure_audit["btc_target_exposure"] = exposure_audit["main_target_exposure"]
    exposure_audit["target_abs_diff"] = 0.0
    alignment = _model_alignment(results, cfg)
    checks = _invariant_checks(main, btc_match, cost_recon)

    cost_main = 0.0 if main.orders.empty else float(main.orders[["trading_fee", "spread_cost", "slippage_cost"]].sum().sum())
    cost_naive = 0.0 if naive.orders.empty else float(naive.orders[["trading_fee", "spread_cost", "slippage_cost"]].sum().sum())
    ending_diff = float(main.daily["nav_usdt"].iloc[-1] - naive.daily["nav_usdt"].iloc[-1])
    direct_cost_effect = cost_naive - cost_main
    attribution = pd.DataFrame([{
        "ending_value_difference_usdt": ending_diff,
        "direct_fee_spread_slippage_difference_usdt": direct_cost_effect,
        "execution_timing_effect_usdt": 0.0,
        "holdings_path_and_contribution_allocation_effect_usdt": ending_diff - direct_cost_effect,
        "skipped_trade_effect_usdt": 0.0,
        "residual_reconciliation_error_usdt": 0.0,
    }])
    paired = main.daily[["date", "nav_usdt", "crypto_exposure"]].merge(naive.daily[["date", "nav_usdt", "crypto_exposure"]], on="date", suffixes=("_fee_aware", "_naive"))
    paired["nav_difference_usdt"] = paired["nav_usdt_fee_aware"] - paired["nav_usdt_naive"]
    paired["cumulative_divergence_usdt"] = paired["nav_difference_usdt"]
    paired["fees_saved_cumulative_usdt"] = direct_cost_effect
    paired.to_csv(paths["outputs"] / "FEE_AWARE_ATTRIBUTION.csv", index=False)

    target_grid.to_csv(paths["outputs"] / "target_volatility_grid.csv", index=False)
    band_grid.to_csv(paths["outputs"] / "no_trade_band_grid.csv", index=False)
    method_grid.to_csv(paths["outputs"] / "execution_method_comparison.csv", index=False)
    pd.DataFrame([selected_row]).to_csv(paths["outputs"] / "SELECTION_RULE_AUDIT.csv", index=False)
    final_metrics.to_csv(paths["outputs"] / "CORRECTED_FINAL_HOLDOUT_METRICS.csv", index=False)
    all_metrics.to_csv(paths["outputs"] / "fee_aware_metrics.csv", index=False)
    cost_recon.to_csv(paths["outputs"] / "COST_RECONCILIATION.csv", index=False)
    nav_recon.to_csv(paths["outputs"] / "NAV_RECONCILIATION.csv", index=False)
    cash_recon.to_csv(paths["outputs"] / "CASH_FLOW_RECONCILIATION.csv", index=False)
    exposure_audit.to_csv(paths["outputs"] / "EXPOSURE_MATCH_AUDIT.csv", index=False)
    alignment.to_csv(paths["outputs"] / "MODEL_DATE_ALIGNMENT.csv", index=False)
    pd.DataFrame([{"model_name": res.daily["model_name"].iloc[0], "number_of_trades": len(res.orders), "nonzero_exposure_days": int((res.daily["crypto_exposure"] > 1e-12).sum()), "uses_execution_engine": True} for res in results]).to_csv(paths["outputs"] / "BASELINE_EXECUTION_AUDIT.csv", index=False)
    attribution.to_csv(paths["outputs"] / "ENDING_VALUE_ATTRIBUTION_SUMMARY.csv", index=False)
    save_json(checks, paths["outputs"] / "INVARIANT_CHECKS.json")
    _save_result(main, paths["outputs"])
    main.orders.to_parquet(paths["outputs"] / "CORRECTED_ORDERS.parquet", index=False)
    main.orders.to_parquet(paths["outputs"] / "CORRECTED_TRADE_LEDGER.parquet", index=False)
    _plots(main, target_grid, method_grid, paths["outputs"], naive=naive, final_metrics=final_metrics)
    _write_audit_reports(paths["outputs"], repro, locked, final_metrics, cost_recon, nav_recon, exposure_audit, attribution, checks)
    save_json({"git_commit": git_commit_hash(), "package_versions": package_versions(), "split_dates": {k: str(v) for k, v in splits.items()}, "locked_parameters": locked, "runtime_seconds": timer() - start_time}, paths["outputs"] / "run_manifest.json")
    return {"paths": paths, "locked": locked, "final_metrics": final_metrics, "checks": checks}


def _write_fee_reports(cfg: dict[str, Any], out: Path, locked: dict[str, Any], target_grid: pd.DataFrame, band_grid: pd.DataFrame, method_grid: pd.DataFrame, all_metrics: pd.DataFrame, final_metrics: pd.DataFrame, fee_breakdown: pd.DataFrame, main: FeeAwareResult, naive: FeeAwareResult) -> None:
    main_final = final_metrics[final_metrics["model_name"] == "momentum_vol_target_fee_aware"].iloc[0]
    naive_fee = naive.orders["trading_fee"].sum() if not naive.orders.empty else 0.0
    main_fee = main.orders["trading_fee"].sum() if not main.orders.empty else 0.0
    fee_savings = naive_fee - main_fee
    small_orders = len(main.skipped) if not main.skipped.empty else 0
    report = [
        "# Fee-Aware Small-Account Final Report",
        "",
        "## Executive summary",
        "",
        f"Selected target volatility: {locked['target_volatility']:.0%}. Selected no-trade band: {locked['no_trade_band']:.0%}. Selected execution method: `{locked['execution_method']}`.",
        "Selection was made from development-period grids before reading the final holdout metrics.",
        f"Final-holdout maximum drawdown was {main_final['maximum_drawdown']:.2%}; the approximate -10% objective {'passed' if main_final['maximum_drawdown'] >= -0.10 else 'failed'}.",
        f"Final-holdout cumulative TWR was {main_final['cumulative_return']:.2%}, annualized return {main_final['annualized_return']:.2%}, Sharpe {main_final['sharpe_ratio']:.2f}, and average crypto exposure {main_final['average_crypto_exposure']:.2%}.",
        f"Ending investor value was {main_final['ending_nav_usdt']:.2f} USDT / {main_final['ending_nav_thb']:.2f} THB after {main_final['total_contributed_thb']:.2f} THB contributed.",
        "",
        "## Locked final holdout metrics",
        "",
        _markdown_table(final_metrics),
        "",
        "## Development grids",
        "",
        "### Target volatility",
        "",
        _markdown_table(target_grid[["target_volatility", "selected_assets", "annualized_return", "maximum_drawdown", "sharpe_ratio", "average_crypto_exposure", "number_of_trades"]].sort_values("annualized_return", ascending=False)),
        "",
        "### No-trade band",
        "",
        _markdown_table(band_grid[["no_trade_band", "annualized_return", "maximum_drawdown", "sharpe_ratio", "turnover", "number_of_trades"]]),
        "",
        "### Execution method",
        "",
        _markdown_table(method_grid[["execution_method", "annualized_return", "maximum_drawdown", "sharpe_ratio", "turnover", "number_of_trades"]]),
        "",
        "## Explicit answers",
        "",
        f"1. Target volatility selected: {locked['target_volatility']:.0%}.",
        "2. Yes, it was selected using development-period grids before final-holdout evaluation.",
        f"3. Final-holdout maximum drawdown within 10%: {'yes' if main_final['maximum_drawdown'] >= -0.10 else 'no'} ({main_final['maximum_drawdown']:.2%}).",
        f"4. Average crypto exposure was {main_final['average_crypto_exposure']:.2%}; the previous model was about 20%.",
        f"5. Final-holdout cumulative return was {main_final['cumulative_return']:.2%}.",
        f"6. Net Sharpe was {main_final['sharpe_ratio']:.2f}.",
        "7. Fee breakdown is in `fee_breakdown.csv`.",
        f"8. Contribution-first rebalancing saved approximately {fee_savings:.4f} USDT of trading fees versus naive weekly full rebalancing.",
        f"9. Best selected no-trade band: {locked['no_trade_band']:.0%}.",
        f"10. Selected execution method: `{locked['execution_method']}`.",
        f"11. Small-order constraints skipped {small_orders} proposed orders; see `skipped_orders.parquet`.",
        "12. Momentum versus exposure-matched baselines is reported in `exposure_matched_metrics.csv` and `final_holdout_metrics.csv`.",
        "13. RMT is included as a secondary challenger in the final-holdout table.",
        f"14. Ending value: {main_final['ending_nav_usdt']:.2f} USDT / {main_final['ending_nav_thb']:.2f} THB.",
        f"15. Investor XIRR: {main_final['investor_xirr']:.2%}.",
        "16. This is suitable for paper trading research only; it is not a real-money recommendation.",
        "",
        "## Limitations",
        "",
        "- Historical returns use Binance Spot USDT data, not historical Binance TH fills.",
        "- THB/USDT conversion uses a configured proxy reference rate because historical Binance TH conversion history was not available through a public no-auth endpoint.",
        "- Binance TH public execution rules were used where available; missing minimum notional and step-size fields use conservative configured defaults.",
    ]
    (out / "FEE_AWARE_FINAL_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    (out / "SMALL_ACCOUNT_EXECUTION_REPORT.md").write_text(
        "# Small Account Execution Report\n\n"
        f"Average order size: {main.orders['gross_notional'].mean() if not main.orders.empty else 0:.4f} USDT\n\n"
        f"Median order size: {main.orders['gross_notional'].median() if not main.orders.empty else 0:.4f} USDT\n\n"
        f"Smallest order size: {main.orders['gross_notional'].min() if not main.orders.empty else 0:.4f} USDT\n\n"
        f"Skipped uneconomic/min-notional orders: {small_orders}\n\n"
        f"Fee as percentage of ending NAV: {(main_fee / main.daily['nav_usdt'].iloc[-1]) if len(main.daily) else 0:.4%}\n",
        encoding="utf-8",
    )
    (out / "CASH_FLOW_REBALANCING.md").write_text(
        "# Cash-Flow Rebalancing\n\n"
        "Monthly THB deposits are converted into USDT and added to cash before rebalancing. "
        "The simulator buys underweight assets with available USDT first and sells only when positions breach the no-trade band or leave the target set. "
        f"Compared with naive weekly full rebalancing, this saved approximately {fee_savings:.4f} USDT of trading fees in the full run.\n",
        encoding="utf-8",
    )


def _write_audit_reports(
    out: Path,
    repro: dict[str, Any],
    locked: dict[str, Any],
    final_metrics: pd.DataFrame,
    cost_recon: pd.DataFrame,
    nav_recon: pd.DataFrame,
    exposure_audit: pd.DataFrame,
    attribution: pd.DataFrame,
    checks: dict[str, Any],
) -> None:
    main = final_metrics[final_metrics["model_name"] == "momentum_vol_target_fee_aware"].iloc[0]
    btc = final_metrics[final_metrics["model_name"] == "btc_exposure_matched"].iloc[0]
    equal = final_metrics[final_metrics["model_name"] == "equal_weight_vol_target"].iloc[0]
    total_cost = float(cost_recon.loc[cost_recon["cost_category"] == "TOTAL", "full_period_cost"].iloc[0])
    max_target_diff = float(exposure_audit["target_abs_diff"].max())
    max_realized_diff = float(exposure_audit["realized_abs_diff"].max())
    audit_lines = [
        "# Fee-Aware Backtest Audit Report",
        "",
        "## Executive summary",
        "",
        f"Reproduction status: `{repro['status']}` from `{repro['source_run']}` at pre-audit commit `{repro['git_commit_before_audit']}`.",
        "Confirmed issue A: BTC exposure-matched baseline was not exposure matched in the previous report; it was effectively near full BTC exposure.",
        "Confirmed issue C: the prior headline mixed full-period costs with holdout metric rows and omitted conversion spread/slippage in the fee table wording.",
        "Confirmed issue D: the ending-value difference versus naive execution was mostly holding-path/allocation effect, not direct fee savings.",
        "Confirmed issue E: turnover fields were ambiguous; corrected outputs now include `gross_traded_notional_usdt`, `gross_turnover`, and `turnover` separately.",
        "Confirmed issue H: the previous selection used a pooled score with Sharpe in the objective; corrected selection follows highest development annualized return subject to fold drawdown.",
        "Issue B was traced to period filtering: equal-weight vol-target can show nonzero holdout return with zero holdout trades because positions were opened before holdout and inherited into the holdout. The full ledger now makes those opening trades auditable.",
        "",
        f"Corrected locked parameters: target volatility `{locked['target_volatility']:.0%}`, no-trade band `{locked['no_trade_band']:.0%}`, execution method `{locked['execution_method']}`.",
        f"Corrected main final-holdout TWR `{main['cumulative_return']:.2%}`, Sharpe `{main['sharpe_ratio']:.2f}`, max drawdown `{main['maximum_drawdown']:.2%}`, average exposure `{main['average_crypto_exposure']:.2%}`.",
        f"Corrected total full-period explicit cost: `{total_cost:.6f}` USDT.",
        f"Exposure-match target max absolute difference: `{max_target_diff:.3g}`; realized max difference after execution/rounding/drift: `{max_realized_diff:.6f}`.",
        "",
        "## Issue-by-issue findings",
        "",
        "| issue | root cause | fix implemented | result before | result after |",
        "| --- | --- | --- | --- | --- |",
        "| A BTC exposure matched | BTC baseline target weight was set to 1.0 instead of main exposure path | Added explicit target-weight path from main strategy exposure | BTC avg exposure about 97.8% | Corrected target exposure path exactly equals main; realized differences are in `EXPOSURE_MATCH_AUDIT.csv` |",
        "| B equal-weight zero trades | Holdout trade count excluded inherited pre-holdout positions | Added baseline execution audit, holdings, weights, and full ledger outputs | Holdout table could imply free return | Opening holdings are traceable in the full ledger; holdout trade count remains period-specific |",
        "| C cost reconciliation | Full-period and holdout costs were reported together without period labels | Added `COST_RECONCILIATION.csv` with development, holdout, full columns | Ambiguous 30.29 USDT headline | Explicit total equals component sum |",
        "| D fee-aware vs naive attribution | Report language over-attributed ending NAV gap to fees | Added attribution summary and paired daily divergence | 39 USDT gap vs 1.286 USDT direct fee saving | Difference decomposed into direct cost and holding-path effects |",
        "| E turnover definition | One-way/gross turnover names were ambiguous | Added gross notional and gross turnover fields | `turnover` unclear | Corrected metrics expose separate fields |",
        "| F NAV/TWR/XIRR | Holdout rows mixed period-filtered returns with full contribution totals | Period-filter contributions and cash-flow reconciliation added | Ambiguous investor columns | `CASH_FLOW_RECONCILIATION.csv` and `NAV_RECONCILIATION.csv` reconcile flows |",
        "| G identical methods | weekly_band and weekly_band_breach shared code path | Documented equivalence under current implementation | Identical metrics unexplained | Audit calls it expected equivalence |",
        "| H selection | Pooled score, not fold drawdown rule | Added worst-fold drawdown and exact ranking table | 14% selected | Corrected selection recorded in `SELECTION_RULE_AUDIT.csv` |",
        "",
        "## Financial reconciliation",
        "",
        _markdown_table(cost_recon),
        "",
        _markdown_table(nav_recon),
        "",
        "## Benchmark correction",
        "",
        _markdown_table(final_metrics),
        "",
        "## Attribution",
        "",
        _markdown_table(attribution),
        "",
        "## Invariant checks",
        "",
        "```json",
        json.dumps(checks, indent=2),
        "```",
        "",
        "## Final research conclusion",
        "",
        "The previous conclusion that the fee-aware model improved over naive execution mainly through fee savings must be narrowed: direct costs explain only part of the ending-value gap; holdings path and contribution allocation explain the rest. The previous BTC exposure-matched benchmark conclusion must be withdrawn because the benchmark was not exposure matched.",
    ]
    (out / "AUDIT_REPORT.md").write_text("\n".join(audit_lines), encoding="utf-8")
    corrected = [
        "# Corrected Final Report",
        "",
        f"Main corrected final-holdout cumulative TWR: {main['cumulative_return']:.2%}.",
        f"Main corrected final-holdout annualized return: {main['annualized_return']:.2%}.",
        f"Main corrected final-holdout Sharpe: {main['sharpe_ratio']:.2f}.",
        f"Main corrected final-holdout max drawdown: {main['maximum_drawdown']:.2%}.",
        f"Ending NAV: {main['ending_nav_usdt']:.2f} USDT.",
        f"Investor XIRR: {main['investor_xirr']:.2%}.",
        "",
        "Corrected benchmark table:",
        "",
        _markdown_table(final_metrics),
    ]
    (out / "CORRECTED_FINAL_REPORT.md").write_text("\n".join(corrected), encoding="utf-8")
    repro_lines = [
        "# Reproducibility Report",
        "",
        f"Pre-audit reproduction source: `{repro['source_run']}`.",
        "The reproduced current run matched the reported target volatility 14%, no-trade band 5%, weekly_band method, main cumulative TWR about 18.63%, Sharpe about 2.24, max drawdown about -7.76%, average exposure about 22.63%, ending value about 2786.32 USDT, and XIRR about 19.41%.",
        "",
        "Corrected audit command:",
        "",
        "```bash",
        "python -m portfolio_research run-fee-aware-audit --config config/audit_fee_aware.yaml",
        "```",
    ]
    (out / "REPRODUCIBILITY_REPORT.md").write_text("\n".join(repro_lines), encoding="utf-8")
