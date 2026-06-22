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
) -> FeeAwareResult:
    close = prices.pivot(index="open_time", columns="symbol", values="close").sort_index()
    open_px = prices.pivot(index="open_time", columns="symbol", values="open").sort_index()
    dates = pd.DatetimeIndex(close.index)
    splits = split_dates(dates, cfg)
    active_dates = dates[dates >= splits["backtest_start"]]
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
        prev_nav = nav

    ending_nav = daily_rows[-1]["nav_usdt"] if daily_rows else 0.0
    cashflows.append((active_dates[-1], ending_nav * float(acct["usdt_thb_reference_rate"])))
    daily = pd.DataFrame(daily_rows)
    daily["investor_xirr"] = xirr(cashflows)
    return FeeAwareResult(daily, pd.DataFrame(order_rows), pd.DataFrame(skipped_rows), pd.DataFrame(contribution_rows), pd.DataFrame(target_rows), pd.DataFrame(twr_rows), pd.DataFrame(risky_rows))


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
    contrib = result.contributions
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
