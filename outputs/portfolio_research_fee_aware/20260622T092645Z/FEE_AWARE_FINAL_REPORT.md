# Fee-Aware Small-Account Final Report

## Executive summary

Selected target volatility: 14%. Selected no-trade band: 5%. Selected execution method: `weekly_band`.
Selection was made from development-period grids before reading the final holdout metrics.
Final-holdout maximum drawdown was -7.76%; the approximate -10% objective passed.
Final-holdout cumulative TWR was 18.63%, annualized return 32.94%, Sharpe 2.24, and average crypto exposure 22.63%.
Ending investor value was 2786.32 USDT / 97521.03 THB after 81000.00 THB contributed.

## Locked final holdout metrics

| model_name | cumulative_return | annualized_return | annualized_volatility | sharpe_ratio | sortino_ratio | maximum_drawdown | average_crypto_exposure | average_usdt_reserve | turnover | trading_fees_usdt | spread_cost_usdt | slippage_cost_usdt | conversion_fees_usdt | number_of_trades | ending_nav_usdt | ending_nav_thb | total_contributed_thb | investment_profit_usdt | investor_xirr | fee_savings_vs_naive_usdt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| momentum_vol_target_fee_aware | 0.1863 | 0.3294 | 0.1472 | 2.238 | 3.423 | -0.07762 | 0.2263 | 0.7737 | 4.121 | 8.441 | 2.11 | 4.22 | 5.786 | 47 | 2786 | 9.752e+04 | 8.1e+04 | 481.3 | 0.1941 | 1.286 |
| naive_weekly_full_rebalance | 0.1769 | 0.3118 | 0.1381 | 2.258 | 3.53 | -0.07687 | 0.224 | 0.776 | 4.472 | 9.124 | 2.281 | 4.562 | 5.786 | 85 | 2747 | 9.615e+04 | 8.1e+04 | 442 | 0.1783 | 1.286 |
| momentum_vol_target_rmt_fee_aware | 0.1872 | 0.331 | 0.1473 | 2.248 | 3.439 | -0.07718 | 0.2262 | 0.7738 | 4.115 | 8.433 | 2.108 | 4.217 | 5.786 | 47 | 2788 | 9.76e+04 | 8.1e+04 | 483.5 | 0.195 | 1.286 |
| btc_exposure_matched | 0.5796 | 1.143 | 0.3894 | 2.934 | 4.571 | -0.197 | 0.978 | 0.02202 | 0.1976 | 0.5117 | 0.1279 | 0.2559 | 5.786 | 3 | 4344 | 1.52e+05 | 8.1e+04 | 2039 | 0.7822 | 1.286 |
| equal_weight_vol_target_fee_aware | 0.0374 | 0.06311 | 0.03738 | 1.688 | 2.373 | -0.02417 | 0.07559 | 0.9244 | 0 | 0 | 0 | 0 | 5.786 | 0 | 2374 | 8.309e+04 | 8.1e+04 | 68.91 | 0.02505 | 1.286 |

## Development grids

### Target volatility

| target_volatility | selected_assets | annualized_return | maximum_drawdown | sharpe_ratio | average_crypto_exposure | number_of_trades |
| --- | --- | --- | --- | --- | --- | --- |
| 0.12 | 3 | -0.01803 | -0.08134 | -0.1982 | 0.1254 | 70 |
| 0.14 | 3 | -0.01937 | -0.09323 | -0.1815 | 0.1488 | 72 |
| 0.16 | 3 | -0.02078 | -0.1061 | -0.1709 | 0.1699 | 73 |
| 0.18 | 3 | -0.02408 | -0.1188 | -0.176 | 0.1911 | 73 |
| 0.12 | 5 | -0.02634 | -0.07958 | -0.2898 | 0.1258 | 96 |
| 0.14 | 5 | -0.02746 | -0.09123 | -0.2597 | 0.1472 | 98 |
| 0.14 | 8 | -0.02866 | -0.09123 | -0.2714 | 0.144 | 111 |
| 0.16 | 5 | -0.03049 | -0.1038 | -0.2529 | 0.1678 | 99 |
| 0.12 | 8 | -0.03052 | -0.07958 | -0.3375 | 0.1233 | 109 |
| 0.16 | 8 | -0.03102 | -0.1038 | -0.2569 | 0.1645 | 113 |
| 0.2 | 3 | -0.03298 | -0.1314 | -0.217 | 0.2113 | 73 |
| 0.18 | 5 | -0.03492 | -0.1163 | -0.2574 | 0.1887 | 99 |
| 0.18 | 8 | -0.03554 | -0.1163 | -0.2596 | 0.1865 | 115 |
| 0.2 | 5 | -0.03657 | -0.1287 | -0.2402 | 0.2106 | 101 |
| 0.22 | 3 | -0.03742 | -0.1442 | -0.2244 | 0.2315 | 73 |
| 0.22 | 5 | -0.03876 | -0.1393 | -0.2319 | 0.2314 | 103 |
| 0.2 | 8 | -0.04018 | -0.1287 | -0.264 | 0.2071 | 115 |
| 0.22 | 8 | -0.04064 | -0.1393 | -0.2426 | 0.2278 | 117 |
| 0.25 | 3 | -0.0578 | -0.1666 | -0.3112 | 0.2579 | 73 |
| 0.25 | 5 | -0.0593 | -0.1603 | -0.3174 | 0.2586 | 104 |

### No-trade band

| no_trade_band | annualized_return | maximum_drawdown | sharpe_ratio | turnover | number_of_trades |
| --- | --- | --- | --- | --- | --- |
| 0.01 | -0.01982 | -0.09324 | -0.1865 | 4.786 | 75 |
| 0.02 | -0.01937 | -0.09323 | -0.1815 | 4.796 | 72 |
| 0.03 | -0.02042 | -0.08752 | -0.1973 | 4.542 | 62 |
| 0.05 | -0.01163 | -0.08017 | -0.1139 | 4.467 | 61 |

### Execution method

| execution_method | annualized_return | maximum_drawdown | sharpe_ratio | turnover | number_of_trades |
| --- | --- | --- | --- | --- | --- |
| weekly_no_band | -0.02181 | -0.09513 | -0.2017 | 4.833 | 82 |
| weekly_band | -0.01163 | -0.08017 | -0.1139 | 4.467 | 61 |
| monthly_after_contribution | -0.05599 | -0.1141 | -0.5855 | 1.824 | 25 |
| weekly_band_breach | -0.01163 | -0.08017 | -0.1139 | 4.467 | 61 |

## Explicit answers

1. Target volatility selected: 14%.
2. Yes, it was selected using development-period grids before final-holdout evaluation.
3. Final-holdout maximum drawdown within 10%: yes (-7.76%).
4. Average crypto exposure was 22.63%; the previous model was about 20%.
5. Final-holdout cumulative return was 18.63%.
6. Net Sharpe was 2.24.
7. Fee breakdown is in `fee_breakdown.csv`.
8. Contribution-first rebalancing saved approximately 1.2859 USDT of trading fees versus naive weekly full rebalancing.
9. Best selected no-trade band: 5%.
10. Selected execution method: `weekly_band`.
11. Small-order constraints skipped 0 proposed orders; see `skipped_orders.parquet`.
12. Momentum versus exposure-matched baselines is reported in `exposure_matched_metrics.csv` and `final_holdout_metrics.csv`.
13. RMT is included as a secondary challenger in the final-holdout table.
14. Ending value: 2786.32 USDT / 97521.03 THB.
15. Investor XIRR: 19.41%.
16. This is suitable for paper trading research only; it is not a real-money recommendation.

## Limitations

- Historical returns use Binance Spot USDT data, not historical Binance TH fills.
- THB/USDT conversion uses a configured proxy reference rate because historical Binance TH conversion history was not available through a public no-auth endpoint.
- Binance TH public execution rules were used where available; missing minimum notional and step-size fields use conservative configured defaults.