from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from krx_ai_trader.strategies import (
    STRATEGY_REGISTRY,
    ATRVolatilityBreakoutStrategy,
    BollingerRSIMeanReversionStrategy,
    PriceVolumeBreakoutStrategy,
    TurtleSystem1Strategy,
    TurtleSystem2Strategy,
    build_default_strategies,
)
from krx_ai_trader.strategies.base import (
    capped_long_only_weights,
    stateful_long_positions,
)

EXPECTED_NAMES = [
    "turtle_s1",
    "turtle_s2",
    "dual_ma",
    "absolute_momentum",
    "cross_sectional_momentum",
    "bollinger_rsi_reversion",
    "atr_volatility_breakout",
    "price_volume_breakout",
    "low_volatility_risk_parity",
    "dual_momentum_rotation",
]


def _market_panel(periods: int = 340, ticker_count: int = 6) -> tuple[pd.DataFrame, list[str]]:
    dates = pd.bdate_range("2024-01-02", periods=periods, name="date")
    tickers = [f"{ticker:06d}" for ticker in range(1, ticker_count + 1)]
    records: list[tuple[object, ...]] = []

    for number, ticker in enumerate(tickers):
        time = np.arange(periods, dtype=float)
        drift = 0.0004 + number * 0.00015
        close = 50.0 * np.exp(drift * time + 0.025 * np.sin(time / 9.0 + number))
        volume = 100_000.0 * (number + 1) * (1.0 + 0.15 * np.cos(time / 13.0))
        for date, price, daily_volume in zip(dates, close, volume, strict=True):
            records.append(
                (
                    date,
                    ticker,
                    price * 0.998,
                    price * 1.008,
                    price * 0.992,
                    price,
                    daily_volume,
                )
            )

    bars = pd.DataFrame(
        records,
        columns=["date", "ticker", "open", "high", "low", "close", "volume"],
    ).set_index(["date", "ticker"])
    return bars, tickers


def _breakout_panel() -> tuple[pd.DataFrame, list[str], pd.Timestamp, pd.Timestamp]:
    dates = pd.bdate_range("2025-01-02", periods=66, name="date")
    ticker = "005930"
    close = np.full(len(dates), 10.0)
    high = np.full(len(dates), 10.5)
    low = np.full(len(dates), 9.5)
    volume = np.full(len(dates), 100.0)

    entry_row = 60
    exit_row = 63
    close[entry_row] = 12.0
    high[entry_row] = 12.2
    low[entry_row] = 11.5
    volume[entry_row] = 200.0
    close[entry_row + 1 : exit_row] = 11.0
    high[entry_row + 1 : exit_row] = 11.2
    low[entry_row + 1 : exit_row] = 10.8
    close[exit_row] = 8.0
    high[exit_row] = 8.2
    low[exit_row] = 7.8

    bars = pd.DataFrame(
        {
            "date": dates,
            "ticker": ticker,
            "open": close,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    ).set_index(["date", "ticker"])
    return bars, [ticker], dates[entry_row], dates[exit_row]


def test_registry_contains_exactly_the_ten_canonical_strategies() -> None:
    strategies = build_default_strategies()
    assert list(STRATEGY_REGISTRY) == EXPECTED_NAMES
    assert [strategy.name for strategy in strategies] == EXPECTED_NAMES
    assert len({type(strategy) for strategy in strategies}) == 10


@pytest.mark.parametrize("strategy", build_default_strategies(), ids=lambda item: item.name)
def test_every_strategy_obeys_target_weight_contract(strategy: object) -> None:
    bars, universe = _market_panel()
    weights = strategy.generate(bars, universe)
    expected_dates = bars.index.get_level_values("date").unique().sort_values()

    assert weights.index.equals(expected_dates)
    assert list(weights.columns) == universe
    assert weights.index.name == "date"
    assert weights.columns.name == "ticker"
    assert np.isfinite(weights.to_numpy()).all()
    assert (weights.to_numpy() >= 0.0).all()
    assert (weights.max(axis=1) <= 0.20 + 1e-12).all()
    assert (weights.sum(axis=1) <= 0.90 + 1e-12).all()


@pytest.mark.parametrize("strategy", build_default_strategies(), ids=lambda item: item.name)
def test_appending_future_bars_does_not_change_historical_targets(strategy: object) -> None:
    bars, universe = _market_panel()
    dates = bars.index.get_level_values("date").unique().sort_values()
    cutoff = dates[299]
    history = bars.loc[bars.index.get_level_values("date") <= cutoff]

    historical_weights = strategy.generate(history, universe)
    full_weights = strategy.generate(bars, universe)

    assert_frame_equal(historical_weights, full_weights.loc[historical_weights.index])


@pytest.mark.parametrize(
    "strategy",
    [
        TurtleSystem1Strategy(),
        TurtleSystem2Strategy(),
        ATRVolatilityBreakoutStrategy(),
        PriceVolumeBreakoutStrategy(),
    ],
    ids=lambda item: item.name,
)
def test_breakout_strategies_compare_against_shifted_prior_channels(strategy: object) -> None:
    bars, universe, entry_date, exit_date = _breakout_panel()
    weights = strategy.generate(bars, universe)

    # On entry_date the close equals neither today's high nor an unshifted rolling
    # maximum. A long therefore proves the threshold came from prior sessions.
    assert weights.loc[entry_date, universe[0]] > 0.0
    assert weights.loc[exit_date, universe[0]] == 0.0


def test_bollinger_rsi_position_persists_until_exit() -> None:
    dates = pd.bdate_range("2025-01-02", periods=45, name="date")
    close = np.full(len(dates), 10.0)
    close[25:30] = 7.0
    close[30:] = 11.0
    bars = pd.DataFrame(
        {
            "date": dates,
            "ticker": "000660",
            "open": close,
            "high": close + 0.2,
            "low": close - 0.2,
            "close": close,
            "volume": 1_000.0,
        }
    ).set_index(["date", "ticker"])

    weights = BollingerRSIMeanReversionStrategy().generate(bars, ["000660"])

    assert weights.loc[dates[25], "000660"] > 0.0
    assert weights.loc[dates[29], "000660"] > 0.0
    assert weights.loc[dates[30], "000660"] == 0.0


def test_allocator_redistributes_around_single_name_cap() -> None:
    scores = pd.DataFrame(
        [[100.0, 3.0, 2.0, 1.0, 1.0]],
        index=pd.DatetimeIndex(["2025-01-02"], name="date"),
        columns=list("ABCDE"),
    )

    weights = capped_long_only_weights(scores)

    assert weights.iloc[0].sum() == pytest.approx(0.90)
    assert weights.loc[:, "A"].iloc[0] == pytest.approx(0.20)
    assert weights.max(axis=1).iloc[0] <= 0.20 + 1e-12


def test_state_machine_gives_exit_precedence() -> None:
    dates = pd.bdate_range("2025-01-02", periods=4, name="date")
    entries = pd.DataFrame({"A": [True, False, True, False]}, index=dates)
    exits = pd.DataFrame({"A": [False, False, True, False]}, index=dates)

    positions = stateful_long_positions(entries, exits)

    assert positions["A"].tolist() == [True, True, False, False]
