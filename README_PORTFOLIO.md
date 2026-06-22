# Crypto Portfolio Research

This project implements a reproducible long-only crypto portfolio research pipeline using Binance Spot daily data. Run `python -m portfolio_research run-all --config config/development.yaml` or `make portfolio-research`.

Core outputs are written to `outputs/portfolio_research/<run_id>/`; processed Parquet datasets are written to `data/processed/`.
