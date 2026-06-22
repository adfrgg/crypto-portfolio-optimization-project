from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import annual_metrics, regime_metrics, summary_metrics


def _pct(x: float) -> str:
    return "nan" if pd.isna(x) else f"{x:.2%}"


def _markdown_table(df: pd.DataFrame, max_rows: int = 20) -> str:
    if df.empty:
        return "_No rows._"
    view = df.head(max_rows).copy()
    cols = list(view.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in view.iterrows():
        vals = []
        for col in cols:
            val = row[col]
            if isinstance(val, float):
                vals.append(f"{val:.4g}")
            else:
                vals.append(str(val))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_standard_docs(root: Path) -> None:
    (root / "README_PORTFOLIO.md").write_text(
        "# Crypto Portfolio Research\n\n"
        "This project implements a reproducible long-only crypto portfolio research pipeline using Binance Spot daily data. "
        "Run `python -m portfolio_research run-all --config config/development.yaml` or `make portfolio-research`.\n\n"
        "Core outputs are written to `outputs/portfolio_research/<run_id>/`; processed Parquet datasets are written to `data/processed/`.\n",
        encoding="utf-8",
    )
    (root / "METHODOLOGY.md").write_text(
        "# Methodology\n\n"
        "The pipeline uses point-in-time trailing liquidity filters, close-to-close log returns for estimation, next-bar execution, "
        "weekly rebalancing, long-only capped weights, cash for unused exposure, transaction costs on one-way traded notional, "
        "volatility targeting, a two-state Gaussian HMM risk overlay, Ledoit-Wolf covariance shrinkage, and RMT eigenvalue cleaning.\n",
        encoding="utf-8",
    )
    (root / "DATA_DICTIONARY.md").write_text(
        "# Data Dictionary\n\n"
        "`daily_prices.parquet`: Binance OHLCV daily bars by `open_time` and `symbol`.\n"
        "`daily_returns.parquet`: close-to-close log returns.\n"
        "`point_in_time_universe.parquet`: eligible symbols and liquidity ranks for each date.\n"
        "`trade_ledger.parquet`: trades, execution prices, weight changes, and estimated costs.\n",
        encoding="utf-8",
    )
    (root / "LEAKAGE_AUDIT.md").write_text(
        "# Leakage Audit\n\n"
        "- Momentum windows use data through the decision date only.\n"
        "- Signals execute with a configured next-bar lag; same-close execution is not used.\n"
        "- Universe membership is based on trailing history and trailing liquidity only.\n"
        "- HMM fitting is repeated only with observations through the refit date; decisions use forward-filtered probabilities.\n"
        "- Final-holdout parameters are locked in `config/final_holdout.yaml`.\n"
        "- Remaining limitation: exchange symbol discovery starts from current Binance listings when archive directory discovery is unavailable, so delisted-asset survivorship bias is not fully eliminated.\n",
        encoding="utf-8",
    )


def make_plots(returns: pd.DataFrame, weights: pd.DataFrame, hmm_probs: pd.DataFrame, cov_diag: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    r = returns.copy()
    r["date"] = pd.to_datetime(r["date"])
    pivot = r.pivot(index="date", columns="model_name", values="net_return").fillna(0)
    eq = (1 + pivot).cumprod()
    ax = eq.plot(figsize=(12, 7), linewidth=1.4)
    ax.set_title("Net equity curves")
    ax.set_ylabel("Growth of $1")
    plt.tight_layout()
    plt.savefig(out_dir / "net_equity_curves.png", dpi=160)
    plt.close()

    dd = eq / eq.cummax() - 1
    ax = dd.plot(figsize=(12, 7), linewidth=1.2)
    ax.set_title("Drawdowns")
    ax.set_ylabel("Drawdown")
    plt.tight_layout()
    plt.savefig(out_dir / "drawdowns.png", dpi=160)
    plt.close()

    vol30 = pivot.rolling(30).std() * np.sqrt(365)
    ax = vol30.plot(figsize=(12, 7), linewidth=1.2)
    ax.set_title("Rolling 30-day realized volatility")
    plt.tight_layout()
    plt.savefig(out_dir / "rolling_30d_volatility.png", dpi=160)
    plt.close()

    turnover = r.pivot(index="date", columns="model_name", values="turnover").fillna(0)
    ax = turnover.rolling(30).mean().plot(figsize=(12, 7), linewidth=1.2)
    ax.set_title("Rolling average turnover")
    plt.tight_layout()
    plt.savefig(out_dir / "turnover.png", dpi=160)
    plt.close()

    if not weights.empty:
        w = weights.copy()
        w["date"] = pd.to_datetime(w["date"])
        exposure = w.groupby(["date", "model_name"])["weight"].sum().reset_index().pivot(index="date", columns="model_name", values="weight")
        ax = exposure.plot(figsize=(12, 7), linewidth=1.2)
        ax.set_title("Crypto exposure")
        plt.tight_layout()
        plt.savefig(out_dir / "crypto_exposure.png", dpi=160)
        plt.close()
    if not hmm_probs.empty:
        h = hmm_probs.copy()
        h["date"] = pd.to_datetime(h["date"])
        ax = h.set_index("date")["turbulent_probability"].plot(figsize=(12, 4), color="firebrick")
        ax.set_title("Turbulent-state filtered probability")
        ax.set_ylim(0, 1)
        plt.tight_layout()
        plt.savefig(out_dir / "hmm_turbulent_probability.png", dpi=160)
        plt.close()
    if not cov_diag.empty and "largest_eigenvalue_share" in cov_diag:
        c = cov_diag.copy()
        c["date"] = pd.to_datetime(c["date"])
        ax = c.pivot_table(index="date", columns="estimator", values="largest_eigenvalue_share", aggfunc="mean").plot(figsize=(12, 6))
        ax.set_title("Largest eigenvalue share")
        plt.tight_layout()
        plt.savefig(out_dir / "largest_eigenvalue_share.png", dpi=160)
        plt.close()


def write_report(
    cfg: dict[str, Any],
    paths: dict[str, Path],
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    weights: pd.DataFrame,
    hmm_probs: pd.DataFrame,
    cov_diag: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    ann = int(cfg["backtest"]["annualization_days"])
    metrics = summary_metrics(returns, weights, ann)
    all_dates = pd.DatetimeIndex(sorted(prices["open_time"].unique()))
    holdout_start = all_dates[int(len(all_dates) * float(cfg["backtest"]["split"]["development_fraction"]))]
    holdout_returns = returns[pd.to_datetime(returns["date"]) >= holdout_start]
    holdout_weights = weights[pd.to_datetime(weights["date"]) >= holdout_start]
    holdout_metrics = summary_metrics(holdout_returns, holdout_weights, ann)
    annual = annual_metrics(returns)
    regime = regime_metrics(returns, hmm_probs)
    metrics.to_csv(paths["outputs"] / "metrics_summary.csv", index=False)
    holdout_metrics.to_csv(paths["outputs"] / "holdout_metrics_summary.csv", index=False)
    annual.to_csv(paths["outputs"] / "annual_metrics.csv", index=False)
    regime.to_csv(paths["outputs"] / "regime_metrics.csv", index=False)
    make_plots(returns, weights, hmm_probs, cov_diag, paths["plots"])
    best = metrics.iloc[0] if not metrics.empty else pd.Series(dtype=float)
    data_period = f"{prices['open_time'].min().date()} to {prices['open_time'].max().date()}"
    n_symbols = prices["symbol"].nunique()
    full = metrics[metrics["model_name"].isin(["momentum_vol_hmm_lw", "momentum_vol_hmm_rmt"])].sort_values("sharpe_ratio", ascending=False)
    full_name = full.iloc[0]["model_name"] if not full.empty else "unavailable"
    lines = [
        "# Final Report",
        "",
        "## Executive summary",
        "",
        f"Built a Binance Spot USDT daily crypto portfolio research pipeline over {data_period} with {n_symbols} downloaded symbols.",
        f"Best net Sharpe in this run: `{best.get('model_name', 'n/a')}` with cumulative return {_pct(best.get('cumulative_return', np.nan))}, annualized volatility {_pct(best.get('annualized_volatility', np.nan))}, and max drawdown {_pct(best.get('maximum_drawdown', np.nan))}.",
        f"Final holdout begins on {holdout_start.date()}; holdout metrics are saved to `holdout_metrics_summary.csv`.",
        f"Best defensible full-model candidate among HMM plus covariance variants: `{full_name}`.",
        "",
        "## Experimental design",
        "",
        "The backtest starts after the configured initial training window, uses weekly scheduled decisions, executes after the configured lag, charges costs on one-way traded notional, and keeps unallocated exposure in zero-return cash.",
        "Development/final split dates are saved in the run manifest. Robustness is deliberately limited to the preregistered grid in config.",
        "",
        "## Results",
        "",
        _markdown_table(metrics),
        "",
        "## Final holdout",
        "",
        _markdown_table(holdout_metrics),
        "",
        "## Component findings",
        "",
        _component_findings(metrics),
        "",
        "## Failure analysis and limitations",
        "",
        "- The symbol universe is mostly seeded from current Binance symbols, with trailing point-in-time eligibility applied afterward; this does not fully remove delisting survivorship bias.",
        "- Daily bars do not include intraday spread or market-impact data, so transaction-cost sensitivity remains important.",
        "- HMM probabilities are filtered, but regime labels can lag fast crypto crashes.",
        "- RMT is treated as an empirical challenger; it is not assumed superior to Ledoit-Wolf.",
        "",
        "## Conclusion",
        "",
        "Use the metrics above as the acceptance evidence. A positive backtest is not a recommendation for real-money deployment; paper trading is defensible only when the final holdout is stable after 20 and 40 bps costs.",
    ]
    (paths["outputs"] / "FINAL_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return {"metrics": metrics, "holdout_metrics": holdout_metrics, "annual": annual, "regime": regime}


def _component_findings(metrics: pd.DataFrame) -> str:
    def row(name: str) -> pd.Series | None:
        m = metrics[metrics["model_name"] == name]
        return None if m.empty else m.iloc[0]

    mom = row("momentum_only")
    vt = row("momentum_vol_target")
    hmm = row("momentum_vol_hmm")
    lw = row("momentum_vol_lw")
    rmt = row("momentum_vol_rmt")
    parts = []
    if mom is not None:
        parts.append(f"- Momentum positive net return: {'yes' if mom['cumulative_return'] > 0 else 'no'} ({_pct(mom['cumulative_return'])}).")
    if mom is not None and vt is not None:
        parts.append(f"- Vol targeting changed realized volatility from {_pct(mom['annualized_volatility'])} to {_pct(vt['annualized_volatility'])} and max drawdown from {_pct(mom['maximum_drawdown'])} to {_pct(vt['maximum_drawdown'])}.")
    if vt is not None and hmm is not None:
        parts.append(f"- HMM overlay changed Sharpe from {vt['sharpe_ratio']:.2f} to {hmm['sharpe_ratio']:.2f} and turnover from {vt['average_turnover']:.2%} to {hmm['average_turnover']:.2%}.")
    if lw is not None and rmt is not None:
        parts.append(f"- Ledoit-Wolf Sharpe {lw['sharpe_ratio']:.2f}; RMT Sharpe {rmt['sharpe_ratio']:.2f}.")
    return "\n".join(parts) if parts else "Component comparisons unavailable."
