from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .backtest import run_backtest, split_dates
from .config import write_resolved_config
from .data import build_returns, download_data, load_prices, load_returns, validate_prices
from .features import build_feature_frames
from .leakage import run_leakage_audit
from .reports import write_report, write_standard_docs
from .robustness import run_limited_robustness
from .universe import build_point_in_time_universe
from .utils import FailureLog, ensure_dirs, git_commit_hash, package_versions, save_json, setup_logger, timer


def prepare_run(cfg: dict[str, Any]) -> tuple[dict[str, Path], FailureLog]:
    paths = ensure_dirs(cfg)
    setup_logger(paths["outputs"])
    write_resolved_config(cfg, paths["outputs"] / "resolved_config.yaml")
    write_standard_docs(Path("."))
    return paths, FailureLog()


def command_download(cfg: dict[str, Any], paths: dict[str, Path], failures: FailureLog) -> pd.DataFrame:
    return download_data(cfg, paths, failures)


def command_validate(cfg: dict[str, Any], paths: dict[str, Path], failures: FailureLog) -> pd.DataFrame:
    prices = load_prices(paths["processed"])
    validation = validate_prices(prices, cfg, failures)
    validation.to_csv(paths["outputs"] / "data_validation.csv", index=False)
    return validation


def command_features(cfg: dict[str, Any], paths: dict[str, Path]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prices = load_prices(paths["processed"])
    returns = build_returns(prices)
    returns.to_parquet(paths["processed"] / "daily_returns.parquet")
    universe = build_point_in_time_universe(prices, cfg, paths["processed"])
    regime = build_feature_frames(prices, returns, universe, cfg, paths["processed"])
    return prices, returns, universe, regime


def command_backtest(cfg: dict[str, Any], paths: dict[str, Path]) -> dict[str, pd.DataFrame]:
    prices = load_prices(paths["processed"])
    returns = load_returns(paths["processed"])
    universe = pd.read_parquet(paths["processed"] / "point_in_time_universe.parquet")
    regime = pd.read_parquet(paths["processed"] / "regime_features.parquet")
    bt = run_backtest(prices, returns, universe, regime, cfg)
    bt.returns.to_parquet(paths["outputs"] / "portfolio_returns.parquet", index=False)
    bt.weights.to_parquet(paths["outputs"] / "portfolio_weights.parquet", index=False)
    bt.trades.to_parquet(paths["outputs"] / "trade_ledger.parquet", index=False)
    bt.hmm_probs.to_parquet(paths["outputs"] / "hmm_probabilities.parquet", index=False)
    bt.hmm_diag.to_csv(paths["outputs"] / "hmm_diagnostics.csv", index=False)
    bt.cov_diag.to_csv(paths["outputs"] / "covariance_diagnostics.csv", index=False)
    bt.eig_history.to_parquet(paths["outputs"] / "eigenvalue_history.parquet", index=False)
    bt.failures.to_csv(paths["outputs"] / "failure_log.csv", index=False)
    tables = write_report(cfg, paths, prices, bt.returns, bt.weights, bt.hmm_probs, bt.cov_diag)
    return tables


def run_all(cfg: dict[str, Any], run_robustness: bool = True) -> dict[str, Any]:
    start = timer()
    paths, failures = prepare_run(cfg)
    logger = setup_logger(paths["outputs"])
    logger.info("Starting portfolio research run")
    prices = command_download(cfg, paths, failures)
    validation = validate_prices(prices, cfg, failures)
    validation.to_csv(paths["outputs"] / "data_validation.csv", index=False)
    returns = build_returns(prices)
    returns.to_parquet(paths["processed"] / "daily_returns.parquet")
    universe = build_point_in_time_universe(prices, cfg, paths["processed"])
    regime = build_feature_frames(prices, returns, universe, cfg, paths["processed"])
    bt = run_backtest(prices, returns, universe, regime, cfg)
    bt.returns.to_parquet(paths["outputs"] / "portfolio_returns.parquet", index=False)
    bt.weights.to_parquet(paths["outputs"] / "portfolio_weights.parquet", index=False)
    bt.trades.to_parquet(paths["outputs"] / "trade_ledger.parquet", index=False)
    bt.hmm_probs.to_parquet(paths["outputs"] / "hmm_probabilities.parquet", index=False)
    bt.hmm_diag.to_csv(paths["outputs"] / "hmm_diagnostics.csv", index=False)
    bt.cov_diag.to_csv(paths["outputs"] / "covariance_diagnostics.csv", index=False)
    bt.eig_history.to_parquet(paths["outputs"] / "eigenvalue_history.parquet", index=False)
    combined_failures = pd.concat([failures.frame(), bt.failures], ignore_index=True) if not bt.failures.empty else failures.frame()
    combined_failures.to_csv(paths["outputs"] / "failure_log.csv", index=False)
    tables = write_report(cfg, paths, prices, bt.returns, bt.weights, bt.hmm_probs, bt.cov_diag)
    leakage = run_leakage_audit(cfg, paths["outputs"])
    robust = run_limited_robustness(prices, returns, universe, regime, cfg, paths["outputs"]) if run_robustness else pd.DataFrame()
    splits = split_dates(pd.DatetimeIndex(returns.index), cfg)
    manifest = {
        "git_commit": git_commit_hash(),
        "run_config": cfg.get("_config_path"),
        "data_start": str(prices["open_time"].min()),
        "data_end": str(prices["open_time"].max()),
        "downloaded_symbols": int(prices["symbol"].nunique()),
        "eligible_symbol_count_max": int(universe.groupby("date")["symbol"].nunique().max()) if not universe.empty else 0,
        "package_versions": package_versions(),
        "seed": cfg["project"]["seed"],
        "split_dates": {k: str(v) for k, v in splits.items()},
        "runtime_seconds": timer() - start,
    }
    save_json(manifest, paths["outputs"] / "run_manifest.json")
    logger.info("Completed run at %s", paths["outputs"])
    return {"paths": paths, "metrics": tables["metrics"], "annual": tables["annual"], "regime": tables["regime"], "robustness": robust, "leakage": leakage, "manifest": manifest}
