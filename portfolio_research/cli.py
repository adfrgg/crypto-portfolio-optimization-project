from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .fee_aware import run_fee_aware, run_fee_aware_audit
from .pipeline import command_backtest, command_download, command_features, command_validate, prepare_run, run_all


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="portfolio_research")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ["download-data", "validate-data", "build-features", "run-backtest", "run-robustness", "run-final-holdout", "run-all", "run-fee-aware", "run-fee-aware-audit"]:
        sp = sub.add_parser(name)
        sp.add_argument("--config", default="config/base.yaml")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    if args.command == "run-all":
        result = run_all(cfg, run_robustness=True)
        print(result["paths"]["outputs"])
        return
    if args.command == "run-final-holdout":
        result = run_all(cfg, run_robustness=False)
        print(result["paths"]["outputs"])
        return
    if args.command == "run-fee-aware":
        result = run_fee_aware(cfg)
        print(result["paths"]["outputs"])
        return
    if args.command == "run-fee-aware-audit":
        result = run_fee_aware_audit(cfg)
        print(result["paths"]["outputs"])
        return
    paths, failures = prepare_run(cfg)
    if args.command == "download-data":
        command_download(cfg, paths, failures)
    elif args.command == "validate-data":
        command_validate(cfg, paths, failures)
    elif args.command == "build-features":
        command_features(cfg, paths)
    elif args.command == "run-backtest":
        command_backtest(cfg, paths)
    elif args.command == "run-robustness":
        result = run_all(cfg, run_robustness=True)
        print(result["paths"]["outputs"])
        return
    if not failures.frame().empty:
        failures.frame().to_csv(paths["outputs"] / "failure_log.csv", index=False)
    print(paths["outputs"])


if __name__ == "__main__":
    main()
