# Corrected Final Report

Main corrected final-holdout cumulative TWR: 16.32%.
Main corrected final-holdout annualized return: 28.65%.
Main corrected final-holdout Sharpe: 2.26.
Main corrected final-holdout max drawdown: -6.48%.
Ending NAV: 2710.96 USDT.
Investor XIRR: 16.37%.

Corrected benchmark table:

| model_name | cumulative_return | annualized_return | annualized_volatility | sharpe_ratio | sortino_ratio | maximum_drawdown | average_crypto_exposure | average_usdt_reserve | turnover | gross_traded_notional_usdt | gross_turnover | trading_fees_usdt | spread_cost_usdt | slippage_cost_usdt | conversion_fees_usdt | number_of_trades | ending_nav_usdt | ending_nav_thb | total_contributed_thb | investment_profit_usdt | investor_xirr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| momentum_vol_target_fee_aware | 0.1632 | 0.2865 | 0.1268 | 2.26 | 3.435 | -0.06482 | 0.1912 | 0.8088 | 3.34 | 6859 | 3.34 | 6.859 | 1.715 | 3.429 | 1.5 | 44 | 2711 | 9.488e+04 | 2.1e+04 | 2113 | 0.1637 |
| naive_weekly_full_rebalance | 0.1543 | 0.2701 | 0.1188 | 2.274 | 3.566 | -0.06624 | 0.1932 | 0.8068 | 3.907 | 7972 | 3.907 | 7.972 | 1.993 | 3.986 | 1.5 | 82 | 2688 | 9.408e+04 | 2.1e+04 | 2090 | 0.1544 |
| momentum_vol_target_rmt_fee_aware | 0.1639 | 0.2879 | 0.1269 | 2.269 | 3.451 | -0.06444 | 0.1912 | 0.8088 | 3.335 | 6852 | 3.335 | 6.852 | 1.713 | 3.426 | 1.5 | 44 | 2713 | 9.495e+04 | 2.1e+04 | 2115 | 0.1645 |
| btc_buy_hold | 0.5843 | 1.153 | 0.3956 | 2.915 | 4.528 | -0.1996 | 0.9967 | 0.00325 | 0.2077 | 597 | 0.2077 | 0.597 | 0.1492 | 0.2985 | 1.5 | 7 | 4393 | 1.538e+05 | 2.1e+04 | 3796 | 0.7998 |
| btc_vol_target | 0.1472 | 0.2571 | 0.1023 | 2.513 | 3.914 | -0.04771 | 0.2519 | 0.7481 | 0.1169 | 234.9 | 0.1169 | 0.2349 | 0.05872 | 0.1174 | 1.5 | 2 | 2737 | 9.58e+04 | 2.1e+04 | 2139 | 0.1743 |
| btc_exposure_matched | 0.1006 | 0.1733 | 0.08116 | 2.135 | 3.266 | -0.04021 | 0.1916 | 0.8084 | 1.986 | 4396 | 1.986 | 4.396 | 1.099 | 2.198 | 1.5 | 133 | 2647 | 9.265e+04 | 2.1e+04 | 2050 | 0.1379 |
| equal_weight_crypto | 0.7426 | 1.523 | 0.4855 | 3.138 | 4.655 | -0.2726 | 0.9882 | 0.0118 | 1.178 | 3253 | 1.178 | 3.253 | 0.8133 | 1.627 | 1.5 | 159 | 4226 | 1.479e+05 | 2.1e+04 | 3628 | 0.7399 |
| equal_weight_vol_target | 0.04463 | 0.07548 | 0.04117 | 1.833 | 2.583 | -0.02599 | 0.08392 | 0.9161 | 0 | 0 | 0 | 0 | 0 | 0 | 1.5 | 0 | 2408 | 8.428e+04 | 2.1e+04 | 1810 | 0.03926 |
| equal_weight_exposure_matched | 0.1318 | 0.2292 | 0.09669 | 2.37 | 3.554 | -0.05712 | 0.1889 | 0.8111 | 1.286 | 2705 | 1.286 | 2.705 | 0.6763 | 1.353 | 1.5 | 259 | 2634 | 9.218e+04 | 2.1e+04 | 2036 | 0.1323 |
| inverse_volatility | 0.642 | 1.285 | 0.463 | 2.776 | 4.028 | -0.2541 | 0.9925 | 0.007542 | 3.586 | 9490 | 3.586 | 9.49 | 2.372 | 4.745 | 1.5 | 267 | 4081 | 1.428e+05 | 2.1e+04 | 3484 | 0.6877 |
| inverse_volatility_exposure_matched | 0.1144 | 0.1979 | 0.09184 | 2.155 | 3.21 | -0.05151 | 0.1906 | 0.8094 | 1.773 | 3721 | 1.773 | 3.721 | 0.9301 | 1.86 | 1.5 | 382 | 2556 | 8.947e+04 | 2.1e+04 | 1959 | 0.1007 |