# Cash-Flow Rebalancing

Monthly THB deposits are converted into USDT and added to cash before rebalancing. The simulator buys underweight assets with available USDT first and sells only when positions breach the no-trade band or leave the target set. Compared with naive weekly full rebalancing, this saved approximately 1.2859 USDT of trading fees in the full run.
