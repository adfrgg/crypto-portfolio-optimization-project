from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import pandas as pd

from .backtest import PRIMARY_MODELS, run_backtest
from .metrics import summary_metrics


def run_limited_robustness(prices: pd.DataFrame, returns: pd.DataFrame, universe: pd.DataFrame, regime_features: pd.DataFrame, cfg: dict[str, Any], output_dir: Path) -> pd.DataFrame:
    rows = []
    grid = cfg.get("robustness", {})
    experiments = []
    for target in grid.get("target_volatility", []):
        c = deepcopy(cfg)
        c["risk"]["target_volatility"] = target
        experiments.append((f"target_vol_{target}", c))
    for n in grid.get("selected_assets", []):
        c = deepcopy(cfg)
        c["signal"]["selected_assets"] = n
        experiments.append((f"selected_assets_{n}", c))
    for cost in grid.get("transaction_cost_bps", []):
        c = deepcopy(cfg)
        c["backtest"]["default_transaction_cost_bps"] = cost
        experiments.append((f"cost_bps_{cost}", c))
    for cov in grid.get("covariance_estimator", []):
        c = deepcopy(cfg)
        specs = {"robust_model": {"kind": "momentum", "vol_target": True, "hmm": False, "optimizer": "min_var", "cov": cov}}
        bt = run_backtest(prices, returns, universe, regime_features, c, specs)
        met = summary_metrics(bt.returns, bt.weights, int(c["backtest"]["annualization_days"]))
        if not met.empty:
            row = met.iloc[0].to_dict()
            row["experiment"] = f"covariance_{cov}"
            rows.append(row)
    core_spec = {"robust_model": PRIMARY_MODELS["momentum_vol_target"]}
    for name, c in experiments[:12]:
        bt = run_backtest(prices, returns, universe, regime_features, c, core_spec)
        met = summary_metrics(bt.returns, bt.weights, int(c["backtest"]["annualization_days"]))
        if not met.empty:
            row = met.iloc[0].to_dict()
            row["experiment"] = name
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(output_dir / "robustness_results.csv", index=False)
    return out
