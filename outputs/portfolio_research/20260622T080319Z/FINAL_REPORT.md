# Final Report

## Executive summary

Built a Binance Spot USDT daily crypto portfolio research pipeline over 2021-01-01 to 2023-12-31 with 15 downloaded symbols.
Best net Sharpe in this run: `btc_buy_hold` with cumulative return 109.16%, annualized volatility 48.27%, and max drawdown -35.43%.
Final holdout begins on 2023-05-27; holdout metrics are saved to `holdout_metrics_summary.csv`.
Best defensible full-model candidate among HMM plus covariance variants: `momentum_vol_hmm_rmt`.

## Experimental design

The backtest starts after the configured initial training window, uses weekly scheduled decisions, executes after the configured lag, charges costs on one-way traded notional, and keeps unallocated exposure in zero-return cash.
Development/final split dates are saved in the run manifest. Robustness is deliberately limited to the preregistered grid in config.

## Results

| model_name | cumulative_return | gross_cumulative_return | annualized_return | annualized_volatility | sharpe_ratio | sortino_ratio | maximum_drawdown | calmar_ratio | var_95 | cvar_95 | downside_deviation | average_turnover | annual_turnover | average_number_assets_held | average_crypto_exposure | average_cash_allocation | maximum_single_asset_weight | effective_number_holdings | weight_concentration | worst_day | worst_week | worst_month |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| btc_buy_hold | 1.092 | 1.096 | 0.6362 | 0.4827 | 1.318 | 1.887 | -0.3543 | 1.796 | -0.03272 | -0.05525 | 0.3372 | 0.001828 | 0.6673 | 1 | 0.9963 | 0.003656 | 1 | 1 | 1 | -0.1415 | -0.2189 | -0.2209 |
| inverse_vol | 1.066 | 1.105 | 0.6231 | 0.5498 | 1.133 | 1.539 | -0.3176 | 1.962 | -0.04136 | -0.06684 | 0.4049 | 0.0168 | 6.133 | 15 | 0.9963 | 0.003656 | 0.1688 | 13.67 | 0.07331 | -0.1652 | -0.2338 | -0.2017 |
| equal_weight | 1.034 | 1.052 | 0.606 | 0.5829 | 1.04 | 1.422 | -0.3482 | 1.74 | -0.04318 | -0.0702 | 0.4263 | 0.008004 | 2.922 | 15 | 0.9963 | 0.003656 | 0.1214 | 14.97 | 0.06682 | -0.178 | -0.2541 | -0.2166 |
| momentum_vol_hmm | 0.09749 | 0.1154 | 0.06404 | 0.09753 | 0.6566 | 0.8773 | -0.09057 | 0.7071 | -0.007936 | -0.01197 | 0.073 | 0.01483 | 5.412 | 4.59 | 0.1557 | 0.8443 | 0.2576 | 4.267 | 0.3918 | -0.026 | -0.03638 | -0.04773 |
| momentum_vol_target | 0.09749 | 0.1154 | 0.06404 | 0.09753 | 0.6566 | 0.8773 | -0.09057 | 0.7071 | -0.007936 | -0.01197 | 0.073 | 0.01483 | 5.412 | 4.59 | 0.1557 | 0.8443 | 0.2576 | 4.267 | 0.3918 | -0.026 | -0.03638 | -0.04773 |
| momentum_vol_hmm_rmt | 0.08917 | 0.1072 | 0.05865 | 0.09951 | 0.5894 | 0.7744 | -0.09144 | 0.6414 | -0.008392 | -0.0124 | 0.07574 | 0.01498 | 5.467 | 3.714 | 0.1631 | 0.8369 | 0.2576 | 3.36 | 0.4207 | -0.02601 | -0.03806 | -0.05356 |
| momentum_vol_rmt | 0.08917 | 0.1072 | 0.05865 | 0.09951 | 0.5894 | 0.7744 | -0.09144 | 0.6414 | -0.008392 | -0.0124 | 0.07574 | 0.01498 | 5.467 | 3.714 | 0.1631 | 0.8369 | 0.2576 | 3.36 | 0.4207 | -0.02601 | -0.03806 | -0.05356 |
| momentum_vol_hmm_lw | 0.06798 | 0.08575 | 0.04486 | 0.09933 | 0.4517 | 0.586 | -0.09753 | 0.46 | -0.008213 | -0.01255 | 0.07656 | 0.01508 | 5.506 | 3.831 | 0.1647 | 0.8353 | 0.2576 | 3.37 | 0.4203 | -0.02571 | -0.03868 | -0.05437 |
| momentum_vol_lw | 0.06798 | 0.08575 | 0.04486 | 0.09933 | 0.4517 | 0.586 | -0.09753 | 0.46 | -0.008213 | -0.01255 | 0.07656 | 0.01508 | 5.506 | 3.831 | 0.1647 | 0.8353 | 0.2576 | 3.37 | 0.4203 | -0.02571 | -0.03868 | -0.05437 |
| momentum_only | -0.0314 | 0.03049 | -0.02106 | 0.4578 | -0.046 | -0.05485 | -0.4663 | -0.04517 | -0.03785 | -0.05773 | 0.384 | 0.05677 | 20.72 | 4.59 | 0.6582 | 0.3418 | 0.3221 | 4.267 | 0.3918 | -0.1718 | -0.223 | -0.2573 |

## Final holdout

| model_name | cumulative_return | gross_cumulative_return | annualized_return | annualized_volatility | sharpe_ratio | sortino_ratio | maximum_drawdown | calmar_ratio | var_95 | cvar_95 | downside_deviation | average_turnover | annual_turnover | average_number_assets_held | average_crypto_exposure | average_cash_allocation | maximum_single_asset_weight | effective_number_holdings | weight_concentration | worst_day | worst_week | worst_month |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| equal_weight | 0.7358 | 0.7408 | 1.507 | 0.4898 | 3.077 | 4.525 | -0.2734 | 5.512 | -0.03725 | -0.05585 | 0.3331 | 0.006509 | 2.376 | 15 | 1 | 0 | 0.1214 | 14.96 | 0.06686 | -0.08808 | -0.1666 | -0.2087 |
| btc_buy_hold | 0.5833 | 0.5833 | 1.151 | 0.3965 | 2.903 | 4.502 | -0.2 | 5.753 | -0.02526 | -0.04355 | 0.2556 | 0 | 0 | 1 | 1 | 0 | 1 | 1 | 1 | -0.07334 | -0.1146 | -0.145 |
| inverse_vol | 0.6441 | 0.6565 | 1.29 | 0.4639 | 2.781 | 4.016 | -0.2495 | 5.17 | -0.03509 | -0.05321 | 0.3213 | 0.01716 | 6.262 | 15 | 1 | 0 | 0.147 | 13.5 | 0.07428 | -0.08526 | -0.1634 | -0.1919 |
| momentum_vol_hmm | 0.1143 | 0.1236 | 0.1977 | 0.1054 | 1.877 | 2.604 | -0.06966 | 2.839 | -0.008907 | -0.01238 | 0.07595 | 0.01898 | 6.929 | 5.323 | 0.2019 | 0.7981 | 0.2576 | 4.791 | 0.272 | -0.01613 | -0.03043 | -0.0453 |
| momentum_vol_target | 0.1143 | 0.1236 | 0.1977 | 0.1054 | 1.877 | 2.604 | -0.06966 | 2.839 | -0.008907 | -0.01238 | 0.07595 | 0.01898 | 6.929 | 5.323 | 0.2019 | 0.7981 | 0.2576 | 4.791 | 0.272 | -0.01613 | -0.03043 | -0.0453 |
| momentum_vol_hmm_rmt | 0.1016 | 0.1114 | 0.175 | 0.1085 | 1.612 | 2.186 | -0.07484 | 2.338 | -0.008933 | -0.01308 | 0.08003 | 0.02015 | 7.355 | 4.278 | 0.2128 | 0.7872 | 0.2576 | 3.816 | 0.3048 | -0.01882 | -0.0324 | -0.04855 |
| momentum_vol_rmt | 0.1016 | 0.1114 | 0.175 | 0.1085 | 1.612 | 2.186 | -0.07484 | 2.338 | -0.008933 | -0.01308 | 0.08003 | 0.02015 | 7.355 | 4.278 | 0.2128 | 0.7872 | 0.2576 | 3.816 | 0.3048 | -0.01882 | -0.0324 | -0.04855 |
| momentum_vol_hmm_lw | 0.08534 | 0.09487 | 0.1462 | 0.1073 | 1.363 | 1.793 | -0.077 | 1.899 | -0.009059 | -0.01334 | 0.08156 | 0.01998 | 7.292 | 4.52 | 0.215 | 0.785 | 0.2576 | 3.9 | 0.3008 | -0.01875 | -0.03345 | -0.05278 |
| momentum_vol_lw | 0.08534 | 0.09487 | 0.1462 | 0.1073 | 1.363 | 1.793 | -0.077 | 1.899 | -0.009059 | -0.01334 | 0.08156 | 0.01998 | 7.292 | 4.52 | 0.215 | 0.785 | 0.2576 | 3.9 | 0.3008 | -0.01875 | -0.03345 | -0.05278 |
| momentum_only | 0.2603 | 0.2962 | 0.4704 | 0.4139 | 1.137 | 1.46 | -0.3088 | 1.523 | -0.03766 | -0.05238 | 0.3222 | 0.0641 | 23.4 | 5.323 | 0.7931 | 0.2069 | 0.3221 | 4.791 | 0.272 | -0.07812 | -0.1417 | -0.2118 |

## Component findings

- Momentum positive net return: no (-3.14%).
- Vol targeting changed realized volatility from 45.78% to 9.75% and max drawdown from -46.63% to -9.06%.
- HMM overlay changed Sharpe from 0.66 to 0.66 and turnover from 1.48% to 1.48%.
- Ledoit-Wolf Sharpe 0.45; RMT Sharpe 0.59.

## Failure analysis and limitations

- The symbol universe is mostly seeded from current Binance symbols, with trailing point-in-time eligibility applied afterward; this does not fully remove delisting survivorship bias.
- Daily bars do not include intraday spread or market-impact data, so transaction-cost sensitivity remains important.
- HMM probabilities are filtered, but regime labels can lag fast crypto crashes.
- RMT is treated as an empirical challenger; it is not assumed superior to Ledoit-Wolf.

## Conclusion

Use the metrics above as the acceptance evidence. A positive backtest is not a recommendation for real-money deployment; paper trading is defensible only when the final holdout is stable after 20 and 40 bps costs.