from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def utc_now_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def ensure_dirs(cfg: dict[str, Any], run_id: str | None = None) -> dict[str, Path]:
    data_dir = Path(cfg["project"]["data_dir"])
    output_root = Path(cfg["project"]["output_root"])
    run_id = run_id or utc_now_id()
    paths = {
        "data": data_dir,
        "raw": data_dir / "raw" / "binance",
        "processed": data_dir / "processed",
        "outputs": output_root / run_id,
        "plots": output_root / run_id / "plots",
        "tables": output_root / run_id / "tables",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def setup_logger(output_dir: Path | None = None) -> logging.Logger:
    logger = logging.getLogger("portfolio_research")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if output_dir:
        fh = logging.FileHandler(output_dir / "run.log", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def git_commit_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def package_versions() -> dict[str, str]:
    packages = ["pandas", "numpy", "scipy", "scikit-learn", "cvxpy", "pyarrow", "matplotlib", "pyyaml", "requests"]
    out = {}
    for name in packages:
        try:
            out[name] = metadata.version(name)
        except Exception:
            out[name] = "missing"
    return out


class FailureLog:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def add(self, event: str, severity: str = "warning", **kwargs: Any) -> None:
        row = {"timestamp": datetime.now(timezone.utc).isoformat(), "event": event, "severity": severity}
        row.update(kwargs)
        self.rows.append(row)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def save_json(obj: Any, path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def timer() -> float:
    return time.perf_counter()


def annualize_return(daily_returns: pd.Series, periods: int = 365) -> float:
    if daily_returns.empty:
        return np.nan
    total = float((1 + daily_returns.fillna(0)).prod())
    years = len(daily_returns) / periods
    return total ** (1 / years) - 1 if years > 0 and total > 0 else np.nan
