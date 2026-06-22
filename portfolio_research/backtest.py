from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .covariance import covariance_diagnostics, estimate_covariance
from .features import momentum_scores, training_score_clip
from .hmm import fit_two_state_hmm, filtered_probabilities, regime_multiplier
from .optimization import inverse_vol_weights, min_variance_weights, volatility_exposure


@dataclass
class BacktestResult:
    returns: pd.DataFrame
    weights: pd.DataFrame
    trades: pd.DataFrame
    hmm_probs: pd.DataFrame
    hmm_diag: pd.DataFrame
    cov_diag: pd.DataFrame
    eig_history: pd.DataFrame
    failures: pd.DataFrame


PRIMARY_MODELS = {
    "btc_buy_hold": {"kind": "btc"},
    "equal_weight": {"kind": "equal"},
    "inverse_vol": {"kind": "inverse_vol"},
    "momentum_only": {"kind": "momentum", "vol_target": False, "hmm": False, "optimizer": "inverse_vol", "cov": "sample"},
    "momentum_vol_target": {"kind": "momentum", "vol_target": True, "hmm": False, "optimizer": "inverse_vol", "cov": "sample"},
    "momentum_vol_hmm": {"kind": "momentum", "vol_target": True, "hmm": True, "optimizer": "inverse_vol", "cov": "sample"},
    "momentum_vol_lw": {"kind": "momentum", "vol_target": True, "hmm": False, "optimizer": "min_var", "cov": "ledoit_wolf"},
    "momentum_vol_rmt": {"kind": "momentum", "vol_target": True, "hmm": False, "optimizer": "min_var", "cov": "rmt"},
    "momentum_vol_hmm_lw": {"kind": "momentum", "vol_target": True, "hmm": True, "optimizer": "min_var", "cov": "ledoit_wolf"},
    "momentum_vol_hmm_rmt": {"kind": "momentum", "vol_target": True, "hmm": True, "optimizer": "min_var", "cov": "rmt"},
}


def rebalance_dates(dates: pd.DatetimeIndex, freq: str) -> list[pd.Timestamp]:
    if freq == "monthly":
        return list(pd.Series(dates, index=dates).groupby(dates.to_period("M")).first().values)
    return [d for d in dates if pd.Timestamp(d).weekday() == 0]


def split_dates(dates: pd.DatetimeIndex, cfg: dict[str, Any]) -> dict[str, pd.Timestamp]:
    initial = int(cfg["backtest"]["initial_training_days"])
    start_idx = min(initial, max(0, len(dates) - 2))
    dev_frac = float(cfg["backtest"]["split"]["development_fraction"])
    split_idx = int(len(dates) * dev_frac)
    return {"backtest_start": dates[start_idx], "holdout_start": dates[split_idx], "end": dates[-1]}


def _select_symbols(universe: pd.DataFrame, date: pd.Timestamp) -> list[str]:
    return universe[universe["date"] == date].sort_values("liquidity_rank")["symbol"].tolist()


def _apply_execution_target(target_by_decision: dict[pd.Timestamp, pd.Series], dates: pd.DatetimeIndex, lag: int) -> dict[pd.Timestamp, pd.Series]:
    out = {}
    date_list = list(dates)
    pos = {d: i for i, d in enumerate(date_list)}
    for decision, w in target_by_decision.items():
        i = pos.get(pd.Timestamp(decision))
        if i is not None and i + lag < len(date_list):
            out[date_list[i + lag]] = w
    return out


def _gross_return(weights: pd.Series, simple_returns: pd.Series) -> float:
    if weights.empty:
        return 0.0
    aligned = simple_returns.reindex(weights.index).fillna(0)
    return float((weights * aligned).sum())


def run_backtest(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    universe: pd.DataFrame,
    regime_features: pd.DataFrame,
    cfg: dict[str, Any],
    model_specs: dict[str, dict[str, Any]] | None = None,
) -> BacktestResult:
    model_specs = model_specs or PRIMARY_MODELS
    close = prices.pivot(index="open_time", columns="symbol", values="close").sort_index()
    open_px = prices.pivot(index="open_time", columns="symbol", values="open").sort_index()
    simple_returns = close.pct_change().fillna(0)
    dates = pd.DatetimeIndex(close.index)
    splits = split_dates(dates, cfg)
    active_dates = dates[dates >= splits["backtest_start"]]
    rebal_dates = set(rebalance_dates(active_dates, cfg["backtest"]["rebalance_frequency"]))
    lag = int(cfg["backtest"]["execution_lag_days"])
    cap = float(cfg["risk"]["max_asset_weight"])
    cost_rate = float(cfg["backtest"]["default_transaction_cost_bps"]) / 10000.0
    ann = int(cfg["backtest"]["annualization_days"])
    selected_n = int(cfg["signal"]["selected_assets"])
    cov_lb = int(cfg["risk"]["covariance_lookback_days"])
    vol_lb = int(cfg["risk"]["volatility_lookback_days"])
    target_vol = float(cfg["risk"]["target_volatility"])
    hmm_cfg = cfg["hmm"]
    low, high, min_mult = float(hmm_cfg["turbulent_probability_low"]), float(hmm_cfg["turbulent_probability_high"]), float(hmm_cfg["minimum_regime_multiplier"])
    rf = regime_features.set_index("date")[["market_return", "log_market_vol_20d", "avg_pairwise_corr_60d"]]
    all_symbols = list(close.columns)
    clip = training_score_clip(close, returns, list(dates[dates < splits["backtest_start"]]), all_symbols, cfg)
    target_decisions: dict[str, dict[pd.Timestamp, pd.Series]] = {m: {} for m in model_specs}
    hmm_prob_rows, hmm_diag_rows, cov_rows, eig_rows, failure_rows = [], [], [], [], []

    last_hmm_fit = None
    last_hmm_month = None
    hmm_prob_cache: dict[pd.Timestamp, float] = {}

    for date in active_dates:
        if date not in rebal_dates:
            continue
        members = _select_symbols(universe, date)
        tradable = [s for s in members if s in close.columns and pd.notna(open_px.shift(-lag).loc[date, s]) if s in open_px.columns]
        if not tradable:
            for model in model_specs:
                target_decisions[model][date] = pd.Series(dtype=float)
            continue
        if any(spec.get("hmm") for spec in model_specs.values()):
            month = date.to_period("M")
            if last_hmm_month != month:
                train_feat = rf.loc[:date].dropna()
                last_hmm_fit = fit_two_state_hmm(train_feat, seed=int(cfg["project"]["seed"]), min_state_fraction=float(hmm_cfg["min_state_fraction"]))
                last_hmm_month = month
                if last_hmm_fit is None:
                    failure_rows.append({"date": date, "event": "hmm_fit_failed", "severity": "warning"})
                else:
                    hmm_diag_rows.append({
                        "date": date,
                        "transition_00": last_hmm_fit.transition[0, 0],
                        "transition_01": last_hmm_fit.transition[0, 1],
                        "transition_10": last_hmm_fit.transition[1, 0],
                        "transition_11": last_hmm_fit.transition[1, 1],
                        "turbulent_state": last_hmm_fit.turbulent_state,
                        "log_likelihood": last_hmm_fit.log_likelihood,
                        "converged": last_hmm_fit.converged,
                    })
            if last_hmm_fit is not None:
                prob = filtered_probabilities(rf.loc[:date].dropna(), last_hmm_fit).iloc[-1]["turbulent_probability"]
            else:
                prob = np.nan
            hmm_prob_cache[date] = float(prob) if np.isfinite(prob) else np.nan
            hmm_prob_rows.append({"date": date, "turbulent_probability": hmm_prob_cache[date], "calm_probability": 1 - hmm_prob_cache[date] if np.isfinite(hmm_prob_cache[date]) else np.nan})

        scores = momentum_scores(close, returns, date, tradable, cfg, clip)
        selected = list(scores.head(selected_n).index)
        ret_hist_all = returns.loc[:date, tradable].tail(cov_lb)
        ret_hist_sel = returns.loc[:date, selected].tail(cov_lb) if selected else pd.DataFrame()
        vols = returns.loc[:date, selected].tail(vol_lb).std() * np.sqrt(ann) if selected else pd.Series(dtype=float)

        for model, spec in model_specs.items():
            kind = spec["kind"]
            estimator = spec.get("cov", "sample")
            if kind == "btc":
                w = pd.Series({"BTCUSDT": 1.0}) if "BTCUSDT" in tradable else pd.Series(dtype=float)
            elif kind == "equal":
                w = pd.Series(1 / len(tradable), index=tradable)
            elif kind == "inverse_vol":
                v = returns.loc[:date, tradable].tail(vol_lb).std() * np.sqrt(ann)
                w = inverse_vol_weights(v, cap)
            else:
                if not selected:
                    w = pd.Series(dtype=float)
                else:
                    cov, extra = estimate_covariance(ret_hist_sel, estimator)
                    cov_rows.append(covariance_diagnostics(cov, estimator, date, model, extra))
                    if estimator == "rmt":
                        eig_rows.append({"date": date, "model_name": model, "raw_eigenvalues": extra.get("raw_eigenvalues", []), "cleaned_eigenvalues": extra.get("cleaned_eigenvalues", []), "lambda_plus": extra.get("lambda_plus", np.nan)})
                    if spec.get("optimizer") == "min_var":
                        w, status = min_variance_weights(cov, selected, cap, vols)
                        if not status.startswith("optimized"):
                            failure_rows.append({"date": date, "model_name": model, "event": "optimizer_fallback", "status": status, "severity": "warning"})
                    else:
                        w = inverse_vol_weights(vols, cap)
                    if spec.get("vol_target"):
                        exposure, forecast_vol = volatility_exposure(w, cov, target_vol, ann)
                    else:
                        exposure, forecast_vol = 1.0, np.nan
                    if spec.get("hmm"):
                        p = hmm_prob_cache.get(date, np.nan)
                        exposure *= regime_multiplier(p, low, high, min_mult)
                    w = w * exposure
                    w.attrs["forecast_volatility"] = forecast_vol
            if w.sum() > 1 + 1e-8:
                w = w / w.sum()
            target_decisions[model][date] = w[w.abs() > 1e-12]

    execution_targets = {m: _apply_execution_target(d, dates, lag) for m, d in target_decisions.items()}
    ret_rows, weight_rows, trade_rows = [], [], []
    for model in model_specs:
        current = pd.Series(dtype=float)
        for date in active_dates:
            r = _gross_return(current, simple_returns.loc[date])
            drifted = current * (1 + simple_returns.loc[date].reindex(current.index).fillna(0))
            denom = 1 + r
            current = drifted / denom if denom != 0 else drifted * 0
            cost = 0.0
            if date in execution_targets[model]:
                target = execution_targets[model][date]
                all_idx = current.index.union(target.index)
                pre = current.reindex(all_idx).fillna(0)
                tgt = target.reindex(all_idx).fillna(0)
                missing_exec = [s for s in all_idx if s in open_px.columns and pd.isna(open_px.loc[date, s])]
                if missing_exec:
                    for s in missing_exec:
                        tgt.loc[s] = 0.0
                    failure_rows.append({"date": date, "model_name": model, "event": "missing_execution_price_to_cash", "symbols": ",".join(missing_exec), "severity": "warning"})
                turnover = float((tgt - pre).abs().sum())
                cost = turnover * cost_rate
                for symbol in all_idx:
                    change = float(tgt.loc[symbol] - pre.loc[symbol])
                    if abs(change) > 1e-10:
                        trade_rows.append({
                            "decision_date": date - pd.Timedelta(days=lag),
                            "execution_date": date,
                            "symbol": symbol,
                            "pre_trade_weight": float(pre.loc[symbol]),
                            "target_weight": float(tgt.loc[symbol]),
                            "weight_change": change,
                            "execution_price": float(open_px.loc[date, symbol]) if symbol in open_px.columns and pd.notna(open_px.loc[date, symbol]) else np.nan,
                            "estimated_cost": abs(change) * cost_rate,
                            "reason_for_trade": "scheduled_rebalance",
                            "model_name": model,
                        })
                current = tgt[tgt.abs() > 1e-12]
            net = r - cost
            ret_rows.append({"date": date, "model_name": model, "gross_return": r, "transaction_cost": cost, "net_return": net, "turnover": cost / cost_rate if cost_rate > 0 else 0})
            cash = max(0.0, 1.0 - float(current.sum()))
            for symbol, weight in current.items():
                weight_rows.append({"date": date, "model_name": model, "symbol": symbol, "weight": float(weight), "cash_weight": cash})
            if current.empty:
                weight_rows.append({"date": date, "model_name": model, "symbol": "CASH", "weight": 0.0, "cash_weight": 1.0})
    return BacktestResult(
        pd.DataFrame(ret_rows),
        pd.DataFrame(weight_rows),
        pd.DataFrame(trade_rows),
        pd.DataFrame(hmm_prob_rows).drop_duplicates("date") if hmm_prob_rows else pd.DataFrame(columns=["date", "turbulent_probability", "calm_probability"]),
        pd.DataFrame(hmm_diag_rows),
        pd.DataFrame(cov_rows),
        pd.DataFrame(eig_rows),
        pd.DataFrame(failure_rows),
    )
