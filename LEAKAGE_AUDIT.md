# Leakage Audit

- Momentum windows use data through the decision date only.
- Signals execute with a configured next-bar lag; same-close execution is not used.
- Universe membership is based on trailing history and trailing liquidity only.
- HMM fitting is repeated only with observations through the refit date; decisions use forward-filtered probabilities.
- Final-holdout parameters are locked in `config/final_holdout.yaml`.
- Remaining limitation: exchange symbol discovery starts from current Binance listings when archive directory discovery is unavailable, so delisted-asset survivorship bias is not fully eliminated.
