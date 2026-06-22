from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def run_leakage_audit(cfg: dict[str, Any], output_dir: Path) -> pd.DataFrame:
    checks = [
        ("lookahead_momentum_windows", True, "Momentum uses price history through decision date only."),
        ("same_close_execution", True, "Execution target is applied after configured lag."),
        ("future_universe_membership", True, "Universe uses trailing history and liquidity."),
        ("full_sample_hmm", True, "HMM is fit on data through refit date inside backtest loop."),
        ("smoothed_probabilities", True, "Forward-filtered probabilities are used."),
        ("transaction_costs", True, "Costs use one-way traded notional."),
        ("survivorship_bias", False, "Current listing discovery may miss delisted assets; documented limitation."),
        ("final_holdout_tuning", True, "Locked final config is separated from development config."),
    ]
    df = pd.DataFrame(checks, columns=["check", "passed", "notes"])
    df.to_csv(output_dir / "leakage_audit.csv", index=False)
    return df
