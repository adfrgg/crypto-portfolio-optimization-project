# Fee-Aware Backtest Audit Report

## Executive summary

Reproduction status: `reproduced` from `outputs\portfolio_research_fee_aware\20260622T093857Z` at pre-audit commit `3fa71f5`.
Confirmed issue A: BTC exposure-matched baseline was not exposure matched in the previous report; it was effectively near full BTC exposure.
Confirmed issue C: the prior headline mixed full-period costs with holdout metric rows and omitted conversion spread/slippage in the fee table wording.
Confirmed issue D: the ending-value difference versus naive execution was mostly holding-path/allocation effect, not direct fee savings.
Confirmed issue E: turnover fields were ambiguous; corrected outputs now include `gross_traded_notional_usdt`, `gross_turnover`, and `turnover` separately.
Confirmed issue H: the previous selection used a pooled score with Sharpe in the objective; corrected selection follows highest development annualized return subject to fold drawdown.
Issue B was traced to period filtering: equal-weight vol-target can show nonzero holdout return with zero holdout trades because positions were opened before holdout and inherited into the holdout. The full ledger now makes those opening trades auditable.

Corrected locked parameters: target volatility `12%`, no-trade band `5%`, execution method `weekly_band`.
Corrected main final-holdout TWR `16.32%`, Sharpe `2.26`, max drawdown `-6.48%`, average exposure `19.12%`.
Corrected total full-period explicit cost: `29.575885` USDT.
Exposure-match target max absolute difference: `0`; realized max difference after execution/rounding/drift: `0.015232`.

## Issue-by-issue findings

| issue | root cause | fix implemented | result before | result after |
| --- | --- | --- | --- | --- |
| A BTC exposure matched | BTC baseline target weight was set to 1.0 instead of main exposure path | Added explicit target-weight path from main strategy exposure | BTC avg exposure about 97.8% | Corrected target exposure path exactly equals main; realized differences are in `EXPOSURE_MATCH_AUDIT.csv` |
| B equal-weight zero trades | Holdout trade count excluded inherited pre-holdout positions | Added baseline execution audit, holdings, weights, and full ledger outputs | Holdout table could imply free return | Opening holdings are traceable in the full ledger; holdout trade count remains period-specific |
| C cost reconciliation | Full-period and holdout costs were reported together without period labels | Added `COST_RECONCILIATION.csv` with development, holdout, full columns | Ambiguous 30.29 USDT headline | Explicit total equals component sum |
| D fee-aware vs naive attribution | Report language over-attributed ending NAV gap to fees | Added attribution summary and paired daily divergence | 39 USDT gap vs 1.286 USDT direct fee saving | Difference decomposed into direct cost and holding-path effects |
| E turnover definition | One-way/gross turnover names were ambiguous | Added gross notional and gross turnover fields | `turnover` unclear | Corrected metrics expose separate fields |
| F NAV/TWR/XIRR | Holdout rows mixed period-filtered returns with full contribution totals | Period-filter contributions and cash-flow reconciliation added | Ambiguous investor columns | `CASH_FLOW_RECONCILIATION.csv` and `NAV_RECONCILIATION.csv` reconcile flows |
| G identical methods | weekly_band and weekly_band_breach shared code path | Documented equivalence under current implementation | Identical metrics unexplained | Audit calls it expected equivalence |
| H selection | Pooled score, not fold drawdown rule | Added worst-fold drawdown and exact ranking table | 14% selected | Corrected selection recorded in `SELECTION_RULE_AUDIT.csv` |

## Financial reconciliation

| cost_category | source_file | source_column | calculation_method | development_period_cost | holdout_period_cost | full_period_cost |
| --- | --- | --- | --- | --- | --- | --- |
| crypto_trading_fees_usdt | orders.parquet | trading_fee | sum actual filled notional times taker fee | 4.752 | 6.859 | 11.61 |
| crypto_bid_ask_spread_cost_usdt | orders.parquet | spread_cost | sum filled notional times configured half-spread proxy | 1.188 | 1.715 | 2.903 |
| slippage_cost_usdt | orders.parquet | slippage_cost | sum filled notional times configured slippage proxy | 2.376 | 3.429 | 5.805 |
| thb_usdt_conversion_fees_usdt | monthly_contributions.csv | conversion_fee_usdt | sum converted USDT times THB/USDT conversion fee | 4.286 | 1.5 | 5.786 |
| conversion_spread_usdt | monthly_contributions.csv | conversion_spread_usdt | sum converted USDT spread proxy | 1.714 | 0.6 | 2.314 |
| conversion_slippage_usdt | monthly_contributions.csv | conversion_slippage_usdt | sum converted USDT conversion slippage proxy | 0.8571 | 0.3 | 1.157 |
| TOTAL | derived | sum | sum of explicit cost components | 15.17 | 14.4 | 29.58 |

| item | value_usdt |
| --- | --- |
| net_contributions_usdt | 2305 |
| ending_nav_usdt | 2711 |
| net_profit_after_all_costs_usdt | 405.9 |
| crypto_execution_costs_usdt | 20.32 |
| conversion_costs_usdt | 9.257 |

## Benchmark correction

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

## Attribution

| ending_value_difference_usdt | direct_fee_spread_slippage_difference_usdt | execution_timing_effect_usdt | holdings_path_and_contribution_allocation_effect_usdt | skipped_trade_effect_usdt | residual_reconciliation_error_usdt |
| --- | --- | --- | --- | --- | --- |
| 22.92 | 2.917 | 0 | 20 | 0 | 0 |

## Invariant checks

```json
{
  "weights_sum_to_one": true,
  "weights_nonnegative": true,
  "holdings_value_reconciles": true,
  "fees_reconcile_with_fills": true,
  "no_same_rebalance_round_trip": true,
  "realized_exposure_match_max_abs_diff": 0.015231950623725038,
  "realized_exposure_match_average_abs_diff": 0.002142340328872815,
  "target_exposure_match_exact_before_execution": true,
  "cost_components_sum_to_total": true,
  "all_passed": true
}
```

## Final research conclusion

The previous conclusion that the fee-aware model improved over naive execution mainly through fee savings must be narrowed: direct costs explain only part of the ending-value gap; holdings path and contribution allocation explain the rest. The previous BTC exposure-matched benchmark conclusion must be withdrawn because the benchmark was not exposure matched.