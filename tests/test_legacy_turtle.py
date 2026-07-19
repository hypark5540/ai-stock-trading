from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pandas.testing as pdt

from krx_ai_trader.backtest.costs import KoreaCostModel
from krx_ai_trader.config import CostConfig, TaxRateWindow
from krx_ai_trader.legacy_research import _raw_price_view
from krx_ai_trader.legacy_turtle import (
    LegacyTurtleConfig,
    LegacyTurtleSimulator,
    performance_scorecard,
    simulate_benchmark,
)


def _cost_model() -> KoreaCostModel:
    return KoreaCostModel(
        CostConfig(
            commission_bps_each_side=1.5,
            slippage_bps_each_side=5.0,
            sell_tax_schedule=(
                TaxRateWindow(
                    effective_from=pd.Timestamp("1900-01-01").date(),
                    effective_to=None,
                    kospi_bps=20.0,
                    kosdaq_bps=20.0,
                ),
            ),
        )
    )


def _bars(
    tickers: list[str],
    *,
    periods: int = 75,
) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=periods)
    rows: list[dict[str, object]] = []
    for ticker_index, ticker in enumerate(tickers):
        base = 100.0 + ticker_index * 10
        for date in dates:
            rows.append(
                {
                    "date": date,
                    "ticker": ticker,
                    "open": base,
                    "high": base + 1.0,
                    "low": base - 1.0,
                    "close": base,
                    "volume": 1_000_000.0,
                    "raw_close": base,
                }
            )
    return pd.DataFrame(rows).set_index(["date", "ticker"]).sort_index()


def test_legacy_turtle_uses_prior_channel_and_is_future_invariant() -> None:
    bars = _bars(["A"])
    dates = bars.index.get_level_values("date").unique()
    breakout_date = dates[60]
    bars.loc[(breakout_date, "A"), ["high", "close"]] = [102.0, 101.5]
    simulator = LegacyTurtleSimulator(
        LegacyTurtleConfig(allocated_stock_count=1),
        _cost_model(),
        initial_capital_krw=10_000_000,
        market_by_ticker={"A": "KOSPI"},
    )
    result = simulator.run(
        "legacy",
        bars,
        ["A"],
        start_date=breakout_date,
        end_date=dates[69],
    )
    buys = result.trades.loc[result.trades["side"] == "buy"]
    assert len(buys) == 1
    assert buys.iloc[0]["date"] == breakout_date
    assert buys.iloc[0]["fill_price"] == 101.0

    extended = _bars(["A"], periods=80)
    extended.loc[(breakout_date, "A"), ["high", "close"]] = [102.0, 101.5]
    extended_result = simulator.run(
        "legacy",
        extended,
        ["A"],
        start_date=breakout_date,
        end_date=dates[69],
    )
    pdt.assert_frame_equal(result.daily, extended_result.daily)
    pdt.assert_frame_equal(result.trades, extended_result.trades)


def test_legacy_turtle_enforces_four_positions_and_normal_cash_caps() -> None:
    tickers = ["A", "B", "C", "D", "E"]
    bars = _bars(tickers)
    dates = bars.index.get_level_values("date").unique()
    breakout_date = dates[60]
    for ticker_index, ticker in enumerate(tickers):
        base = 100.0 + ticker_index * 10
        bars.loc[(breakout_date, ticker), ["high", "close"]] = [
            base + 2.0,
            base + 1.5,
        ]
    simulator = LegacyTurtleSimulator(
        LegacyTurtleConfig(
            watchlist_top_n=5,
            allocated_stock_count=5,
        ),
        _cost_model(),
        initial_capital_krw=10_000_000,
        market_by_ticker={ticker: "KOSPI" for ticker in tickers},
    )
    result = simulator.run(
        "legacy",
        bars,
        tickers,
        start_date=breakout_date,
        end_date=dates[62],
    )
    buys = result.trades.loc[result.trades["side"] == "buy"]
    assert len(buys) == 4
    assert result.daily["position_count"].max() == 4
    for row in buys.itertuples(index=False):
        cash_before = row.cash_after_krw + row.gross_notional_krw + row.cost_krw
        # Integer shares keep the entry at or below the legacy 10%-of-cash cap.
        assert row.gross_notional_krw <= cash_before * 0.10 + 1e-9


def test_legacy_minimum_one_share_can_exceed_cash_cap() -> None:
    bars = _bars(["A"])
    price_columns = ["open", "high", "low", "close", "raw_close"]
    bars[price_columns] = bars[price_columns] * 20_000
    dates = bars.index.get_level_values("date").unique()
    breakout_date = dates[60]
    bars.loc[(breakout_date, "A"), ["high", "close", "raw_close"]] = [
        2_040_000.0,
        2_030_000.0,
        2_030_000.0,
    ]
    simulator = LegacyTurtleSimulator(
        LegacyTurtleConfig(allocated_stock_count=1),
        _cost_model(),
        initial_capital_krw=10_000_000,
        market_by_ticker={"A": "KOSPI"},
    )
    result = simulator.run(
        "legacy",
        bars,
        ["A"],
        start_date=breakout_date,
        end_date=dates[61],
    )
    buy = result.trades.loc[result.trades["side"] == "buy"].iloc[0]
    cash_before = (
        buy["cash_after_krw"]
        + buy["gross_notional_krw"]
        + buy["cost_krw"]
    )
    assert buy["quantity"] == 1
    assert buy["gross_notional_krw"] / cash_before > 0.10
    score = performance_scorecard(result, window_label="test")
    assert score["entry_cash_cap_breaches"] == 1
    assert score["max_entry_cash_fraction"] > 0.10


def test_monitoring_fix_exits_position_that_literal_code_orphans() -> None:
    bars = _bars(["A", "B"])
    dates = bars.index.get_level_values("date").unique()
    entry_date = dates[60]
    orphan_date = dates[61]
    b_history = (
        (bars.index.get_level_values("ticker") == "B")
        & (bars.index.get_level_values("date") < entry_date)
    )
    bars.loc[b_history, "high"] = 120.0
    bars.loc[(entry_date, "A"), ["high", "close"]] = [102.0, 101.5]
    # B becomes the sole next-day watchlist name without being eligible to break
    # its newly established 150 high.
    bars.loc[(entry_date, "B"), ["open", "high", "low", "close"]] = [
        110.0,
        150.0,
        109.0,
        150.0,
    ]
    bars.loc[(orphan_date, "A"), ["open", "high", "low", "close"]] = [
        100.0,
        100.0,
        90.0,
        92.0,
    ]
    bars.loc[(orphan_date, "B"), ["open", "high", "low", "close"]] = [
        150.0,
        150.0,
        149.0,
        150.0,
    ]
    base_config = LegacyTurtleConfig(
        watchlist_top_n=1,
        allocated_stock_count=1,
    )
    common = {
        "costs": _cost_model(),
        "initial_capital_krw": 10_000_000,
        "market_by_ticker": {"A": "KOSPI", "B": "KOSPI"},
    }
    fixed = LegacyTurtleSimulator(base_config, **common).run(
        "fixed",
        bars,
        ["A", "B"],
        start_date=entry_date,
        end_date=orphan_date,
    )
    literal = LegacyTurtleSimulator(
        replace(base_config, monitor_incumbents=False),
        **common,
    ).run(
        "literal",
        bars,
        ["A", "B"],
        start_date=entry_date,
        end_date=orphan_date,
    )
    assert (fixed.trades["side"] == "sell").sum() == 1
    assert (literal.trades["side"] == "sell").sum() == 0
    assert literal.daily["ignored_position_days_cumulative"].iloc[-1] == 1


def test_channel_exit_is_strict_but_stop_is_inclusive() -> None:
    bars = _bars(["A"])
    dates = bars.index.get_level_values("date").unique()
    entry_date = dates[60]
    equality_date = dates[61]
    bars.loc[(entry_date, "A"), ["high", "close"]] = [102.0, 101.5]
    # The prior 20-day channel low is exactly 99. The legacy channel rule is
    # currentPrice < exitLow, so touching 99 must not close the position.
    bars.loc[(equality_date, "A"), ["open", "high", "low", "close"]] = [
        100.0,
        100.5,
        99.0,
        100.0,
    ]
    simulator = LegacyTurtleSimulator(
        LegacyTurtleConfig(allocated_stock_count=1),
        _cost_model(),
        initial_capital_krw=10_000_000,
        market_by_ticker={"A": "KOSPI"},
    )
    result = simulator.run(
        "legacy",
        bars,
        ["A"],
        start_date=entry_date,
        end_date=equality_date,
    )
    assert (result.trades["side"] == "buy").sum() == 1
    assert (result.trades["side"] == "sell").sum() == 0
    assert result.daily["position_count"].iloc[-1] == 1


def test_scorecard_and_benchmark_reconcile_to_daily_equity() -> None:
    bars = _bars(["069500"])
    dates = bars.index.get_level_values("date").unique()
    bars.loc[(dates[60], "069500"), "close"] = 101.0
    result = simulate_benchmark(
        bars,
        "069500",
        _cost_model(),
        initial_capital_krw=10_000_000,
        start_date=dates[60],
        end_date=dates[69],
    )
    score = performance_scorecard(result, window_label="test")
    compounded = 10_000_000 * np.prod(1 + result.daily["net_return"])
    assert np.isclose(compounded, result.daily["equity"].iloc[-1])
    assert np.isclose(score["final_equity_krw"], result.daily["equity"].iloc[-1])
    assert score["max_position_count"] == 1


def test_benchmark_carries_valuation_across_a_quarantined_row() -> None:
    bars = _bars(["069500", "A"])
    dates = bars.index.get_level_values("date").unique()
    missing_date = dates[64]
    bars = bars.drop(index=(missing_date, "069500"))
    result = simulate_benchmark(
        bars,
        "069500",
        _cost_model(),
        initial_capital_krw=10_000_000,
        start_date=dates[60],
        end_date=dates[69],
    )

    assert result.daily["equity"].notna().all()
    assert (
        result.daily.loc[missing_date, "equity"]
        == result.daily.loc[dates[63], "equity"]
    )
    assert np.isfinite(
        performance_scorecard(result, window_label="test")["max_drawdown"]
    )


def test_raw_price_view_replaces_only_signal_and_execution_ohlc() -> None:
    bars = _bars(["A"], periods=2)
    bars["raw_open"] = [200.0, 210.0]
    bars["raw_high"] = [205.0, 215.0]
    bars["raw_low"] = [195.0, 205.0]
    bars["raw_close"] = [202.0, 212.0]
    original = bars.copy()

    raw = _raw_price_view(bars)

    assert raw["close"].tolist() == [202.0, 212.0]
    assert raw["open"].tolist() == [200.0, 210.0]
    assert raw["volume"].equals(original["volume"])
    assert bars["close"].equals(original["close"])
