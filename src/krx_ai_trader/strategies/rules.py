"""Ten transparent, leakage-aware rule-based equity strategies."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .base import (
    BaseStrategy,
    capped_long_only_weights,
    field_matrix,
    finalize_weights,
    hold_monthly,
    stateful_long_positions,
)


def _true_range(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
) -> pd.DataFrame:
    previous_close = close.shift(1)
    ranges = [
        high - low,
        (high - previous_close).abs(),
        (low - previous_close).abs(),
    ]
    stacked = pd.concat(ranges, keys=range(len(ranges)))
    return stacked.groupby(level=1, sort=False).max()


def _atr(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    window: int = 20,
) -> pd.DataFrame:
    return _true_range(high, low, close).rolling(window, min_periods=window).mean()


def _rsi(close: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    change = close.diff()
    average_gain = change.clip(lower=0.0).rolling(window, min_periods=window).mean()
    average_loss = -change.clip(upper=0.0).rolling(window, min_periods=window).mean()
    relative_strength = average_gain / average_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + relative_strength)
    rsi = rsi.mask(average_loss.eq(0.0) & average_gain.gt(0.0), 100.0)
    return rsi.mask(average_loss.eq(0.0) & average_gain.eq(0.0), 50.0)


def _risk_scaled_scores(
    signal: pd.DataFrame,
    close: pd.DataFrame,
    atr: pd.DataFrame,
) -> pd.DataFrame:
    normalized_atr = atr.shift(1) / close.shift(1)
    return signal.astype(float) / normalized_atr.replace(0.0, np.nan)


def _finalize_signal(
    signal: pd.DataFrame,
    close: pd.DataFrame,
    universe: list[str],
) -> pd.DataFrame:
    raw = capped_long_only_weights(signal.astype(float))
    return finalize_weights(raw, close, universe)


def _turtle_weights(
    bars: pd.DataFrame,
    universe: list[str],
    *,
    entry_window: int,
    exit_window: int,
) -> pd.DataFrame:
    high = field_matrix(bars, "high", universe)
    low = field_matrix(bars, "low", universe)
    close = field_matrix(bars, "close", universe)

    # Channels are shifted so today's high/low can never define its own threshold.
    prior_entry_high = high.rolling(entry_window, min_periods=entry_window).max().shift(1)
    prior_exit_low = low.rolling(exit_window, min_periods=exit_window).min().shift(1)
    entries = close.gt(prior_entry_high)
    exits = close.lt(prior_exit_low)
    positions = stateful_long_positions(entries, exits)

    scores = _risk_scaled_scores(positions, close, _atr(high, low, close))
    return finalize_weights(capped_long_only_weights(scores), close, universe)


class TurtleSystem1Strategy(BaseStrategy):
    """Turtle System 1: 20-session entry and 10-session exit channels."""

    name = "turtle_s1"

    def generate(self, bars: pd.DataFrame, universe: list[str]) -> pd.DataFrame:
        return _turtle_weights(bars, universe, entry_window=20, exit_window=10)


class TurtleSystem2Strategy(BaseStrategy):
    """Turtle System 2: 55-session entry and 20-session exit channels."""

    name = "turtle_s2"

    def generate(self, bars: pd.DataFrame, universe: list[str]) -> pd.DataFrame:
        return _turtle_weights(bars, universe, entry_window=55, exit_window=20)


class DualMovingAverageStrategy(BaseStrategy):
    """Long when the 50-session moving average is above the 200-session average."""

    name = "dual_ma"

    def generate(self, bars: pd.DataFrame, universe: list[str]) -> pd.DataFrame:
        close = field_matrix(bars, "close", universe)
        fast = close.rolling(50, min_periods=50).mean().shift(1)
        slow = close.rolling(200, min_periods=200).mean().shift(1)
        signal = fast.gt(slow)
        return _finalize_signal(signal, close, universe)


class AbsoluteMomentumStrategy(BaseStrategy):
    """Long positive six-month momentum names above their 200-session trend."""

    name = "absolute_momentum"

    def generate(self, bars: pd.DataFrame, universe: list[str]) -> pd.DataFrame:
        close = field_matrix(bars, "close", universe)
        momentum = close.pct_change(126, fill_method=None).shift(1)
        trend = close.shift(1).gt(
            close.rolling(200, min_periods=200).mean().shift(1)
        )
        signal = momentum.gt(0.0) & trend
        return _finalize_signal(signal, close, universe)


class CrossSectionalMomentumStrategy(BaseStrategy):
    """Monthly top-quintile 12-minus-1-month momentum selection."""

    name = "cross_sectional_momentum"

    def generate(self, bars: pd.DataFrame, universe: list[str]) -> pd.DataFrame:
        close = field_matrix(bars, "close", universe)
        momentum = close.shift(21) / close.shift(252) - 1.0
        positive = momentum.gt(0.0)
        ranks = momentum.where(positive).rank(axis=1, method="first", ascending=False)
        active_count = positive.sum(axis=1)
        selection_count = active_count.map(
            lambda count: max(1, math.ceil(count * 0.20)) if count else 0
        )
        selected = ranks.le(selection_count, axis=0) & positive
        raw = capped_long_only_weights(selected.astype(float))
        return finalize_weights(hold_monthly(raw), close, universe)


class BollingerRSIMeanReversionStrategy(BaseStrategy):
    """Buy lower-band/oversold events; exit on mean recovery or RSI normalization."""

    name = "bollinger_rsi_reversion"

    def generate(self, bars: pd.DataFrame, universe: list[str]) -> pd.DataFrame:
        close = field_matrix(bars, "close", universe)
        middle = close.rolling(20, min_periods=20).mean().shift(1)
        deviation = close.rolling(20, min_periods=20).std(ddof=0).shift(1)
        lower_band = middle - 2.0 * deviation
        rsi = _rsi(close, 14)

        entries = close.lt(lower_band) & rsi.lt(30.0)
        exits = close.gt(middle) | rsi.gt(55.0)
        positions = stateful_long_positions(entries, exits)
        return _finalize_signal(positions, close, universe)


class ATRVolatilityBreakoutStrategy(BaseStrategy):
    """Enter above a prior 20-day high plus half an ATR; exit below a 10-day low."""

    name = "atr_volatility_breakout"

    def generate(self, bars: pd.DataFrame, universe: list[str]) -> pd.DataFrame:
        high = field_matrix(bars, "high", universe)
        low = field_matrix(bars, "low", universe)
        close = field_matrix(bars, "close", universe)
        atr = _atr(high, low, close)

        prior_high = high.rolling(20, min_periods=20).max().shift(1)
        prior_low = low.rolling(10, min_periods=10).min().shift(1)
        entries = close.gt(prior_high + 0.5 * atr.shift(1))
        exits = close.lt(prior_low)
        positions = stateful_long_positions(entries, exits)

        scores = _risk_scaled_scores(positions, close, atr)
        return finalize_weights(capped_long_only_weights(scores), close, universe)


class PriceVolumeBreakoutStrategy(BaseStrategy):
    """Require a 20-day price breakout confirmed by 1.5x average volume."""

    name = "price_volume_breakout"

    def generate(self, bars: pd.DataFrame, universe: list[str]) -> pd.DataFrame:
        high = field_matrix(bars, "high", universe)
        low = field_matrix(bars, "low", universe)
        close = field_matrix(bars, "close", universe)
        volume = field_matrix(bars, "volume", universe)

        prior_high = high.rolling(20, min_periods=20).max().shift(1)
        prior_low = low.rolling(10, min_periods=10).min().shift(1)
        prior_average_volume = volume.rolling(20, min_periods=20).mean().shift(1)
        entries = close.gt(prior_high) & volume.gt(1.5 * prior_average_volume)
        exits = close.lt(prior_low)
        positions = stateful_long_positions(entries, exits)
        return _finalize_signal(positions, close, universe)


class LowVolatilityRiskParityStrategy(BaseStrategy):
    """Monthly inverse-volatility allocation using a lagged 60-session estimate."""

    name = "low_volatility_risk_parity"

    def generate(self, bars: pd.DataFrame, universe: list[str]) -> pd.DataFrame:
        close = field_matrix(bars, "close", universe)
        returns = close.pct_change(fill_method=None)
        annualized_volatility = (
            returns.rolling(60, min_periods=60).std(ddof=0).shift(1) * np.sqrt(252.0)
        )
        inverse_volatility = 1.0 / annualized_volatility.replace(0.0, np.nan)
        raw = capped_long_only_weights(inverse_volatility)
        return finalize_weights(hold_monthly(raw), close, universe)


class DualMomentumRotationStrategy(BaseStrategy):
    """Monthly rotate into up to three relative winners with positive absolute trend."""

    name = "dual_momentum_rotation"

    def generate(self, bars: pd.DataFrame, universe: list[str]) -> pd.DataFrame:
        close = field_matrix(bars, "close", universe)
        momentum = close.pct_change(252, fill_method=None).shift(1)
        trend = close.shift(1).gt(
            close.rolling(200, min_periods=200).mean().shift(1)
        )
        eligible = momentum.gt(0.0) & trend
        relative_rank = momentum.where(eligible).rank(
            axis=1,
            method="first",
            ascending=False,
        )
        selected = eligible & relative_rank.le(3.0)
        raw = capped_long_only_weights(selected.astype(float))
        return finalize_weights(hold_monthly(raw), close, universe)


STRATEGY_REGISTRY: dict[str, type[BaseStrategy]] = {
    strategy.name: strategy
    for strategy in (
        TurtleSystem1Strategy,
        TurtleSystem2Strategy,
        DualMovingAverageStrategy,
        AbsoluteMomentumStrategy,
        CrossSectionalMomentumStrategy,
        BollingerRSIMeanReversionStrategy,
        ATRVolatilityBreakoutStrategy,
        PriceVolumeBreakoutStrategy,
        LowVolatilityRiskParityStrategy,
        DualMomentumRotationStrategy,
    )
}


def build_default_strategies() -> list[BaseStrategy]:
    """Instantiate the canonical strategy set in a stable display order."""

    return [strategy_type() for strategy_type in STRATEGY_REGISTRY.values()]
