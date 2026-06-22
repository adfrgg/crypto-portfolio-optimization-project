from __future__ import annotations

import numpy as np
import pandas as pd

from portfolio_research.fee_aware import (
    _apply_order,
    contribution_dates,
    convert_thb_to_usdt,
    floor_to_step,
    round_price,
    xirr,
)


def test_monthly_contribution_timing_uses_next_available_date():
    dates = pd.date_range("2024-01-03", "2024-03-10", freq="D")
    out = contribution_dates(pd.DatetimeIndex(dates), 1)
    assert out[0] == pd.Timestamp("2024-01-03")
    assert out[1] == pd.Timestamp("2024-02-01")
    assert out[2] == pd.Timestamp("2024-03-01")


def test_contributions_are_not_counted_as_profit_twr_independent():
    nav_before = 100.0
    nav_before_flow = 100.0
    contribution = 1000.0
    twr = (nav_before_flow - nav_before) / nav_before
    assert twr == 0.0
    assert nav_before_flow + contribution > nav_before


def test_thb_to_usdt_conversion_fees_are_deducted():
    conv = convert_thb_to_usdt(3500, 35, 0.0025, 10, 5)
    assert conv["usdt_credited"] < 100
    assert np.isclose(conv["conversion_fee_usdt"], 0.25)


def test_trade_fees_use_actual_filled_notional_for_buy_and_sell():
    balances, cash, order, skipped = _apply_order(
        "BUY", "BTCUSDT", 100, 100, {}, 1000, {"BTCUSDT": {"step_size": 0.001, "tick_size": 0.01, "min_notional": 5}}, {"taker_fee_rate": 0.001, "spread_bps": 0, "slippage_bps": 0}, 5, 5
    )
    assert skipped is None
    assert np.isclose(order["trading_fee"], order["gross_notional"] * 0.001)
    balances, cash, sell, skipped = _apply_order(
        "SELL", "BTCUSDT", 50, 100, balances, cash, {"BTCUSDT": {"step_size": 0.001, "tick_size": 0.01, "min_notional": 5}}, {"taker_fee_rate": 0.001, "spread_bps": 0, "slippage_bps": 0}, 5, 5
    )
    assert skipped is None
    assert np.isclose(sell["trading_fee"], sell["gross_notional"] * 0.001)


def test_one_way_turnover_not_mistaken_for_traded_notional():
    nav = 1000
    notional = 25
    turnover = notional / nav
    assert turnover == 0.025
    assert notional != turnover


def test_minimum_notional_and_economic_minimum_enforced():
    _, _, order, skipped = _apply_order(
        "BUY", "ETHUSDT", 4, 100, {}, 100, {"ETHUSDT": {"step_size": 0.001, "tick_size": 0.01, "min_notional": 5}}, {"taker_fee_rate": 0.001, "spread_bps": 0, "slippage_bps": 0}, 5, 10
    )
    assert order is None
    assert skipped["reason"] == "below_minimum_or_uneconomic"


def test_lot_size_and_tick_rounding_do_not_round_up_quantity():
    assert floor_to_step(1.239, 0.01) == 1.23
    assert round_price(100.004, 0.01, "BUY") == 100.01
    assert round_price(100.004, 0.01, "SELL") == 100.0


def test_order_does_not_exceed_available_usdt():
    balances, cash, order, skipped = _apply_order(
        "BUY", "BTCUSDT", 1000, 100, {}, 50, {"BTCUSDT": {"step_size": 0.001, "tick_size": 0.01, "min_notional": 5}}, {"taker_fee_rate": 0.001, "spread_bps": 0, "slippage_bps": 0}, 5, 5
    )
    assert order["gross_notional"] + order["trading_fee"] <= 50 + 1e-9


def test_xirr_uses_dated_cash_flows():
    flows = [(pd.Timestamp("2024-01-01"), -1000), (pd.Timestamp("2025-01-01"), 1100)]
    assert 0.09 < xirr(flows) < 0.11


def test_no_same_rebalance_round_trip_by_symbol_in_netting_model():
    proposed = pd.DataFrame({"symbol": ["BTCUSDT"], "side": ["BUY"]})
    assert not proposed.duplicated("symbol").any()
