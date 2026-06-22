# Reproducibility Report

Pre-audit reproduction source: `outputs\portfolio_research_fee_aware\20260622T093857Z`.
The reproduced current run matched the reported target volatility 14%, no-trade band 5%, weekly_band method, main cumulative TWR about 18.63%, Sharpe about 2.24, max drawdown about -7.76%, average exposure about 22.63%, ending value about 2786.32 USDT, and XIRR about 19.41%.

Corrected audit command:

```bash
python -m portfolio_research run-fee-aware-audit --config config/audit_fee_aware.yaml
```