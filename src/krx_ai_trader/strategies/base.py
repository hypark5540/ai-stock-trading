"""Shared contracts and portfolio helpers for rule-based strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np
import pandas as pd

REQUIRED_BAR_COLUMNS = ("open", "high", "low", "close", "volume")
DEFAULT_GROSS_LIMIT = 0.90
DEFAULT_POSITION_LIMIT = 0.20


def validate_bars(bars: pd.DataFrame, universe: list[str]) -> None:
    """Validate the canonical ``(date, ticker)`` OHLCV panel."""

    if not isinstance(bars, pd.DataFrame):
        raise TypeError("bars must be a pandas DataFrame")
    if not isinstance(bars.index, pd.MultiIndex) or bars.index.nlevels != 2:
        raise ValueError("bars must have a two-level MultiIndex: (date, ticker)")
    if tuple(bars.index.names) != ("date", "ticker"):
        raise ValueError("bars index levels must be named 'date' and 'ticker'")
    missing = [column for column in REQUIRED_BAR_COLUMNS if column not in bars.columns]
    if missing:
        raise ValueError(f"bars is missing required columns: {missing}")
    if bars.index.has_duplicates:
        raise ValueError("bars cannot contain duplicate (date, ticker) rows")
    if not universe:
        raise ValueError("universe cannot be empty")
    if len(universe) != len(set(universe)):
        raise ValueError("universe cannot contain duplicate tickers")


def field_matrix(
    bars: pd.DataFrame,
    field: str,
    universe: list[str],
) -> pd.DataFrame:
    """Return one bar field as a sorted, wide date-by-ticker matrix."""

    validate_bars(bars, universe)
    matrix = bars[field].unstack("ticker").sort_index()
    matrix = matrix.reindex(columns=universe)
    return matrix.astype(float)


def capped_long_only_weights(
    scores: pd.DataFrame,
    *,
    gross_limit: float = DEFAULT_GROSS_LIMIT,
    position_limit: float = DEFAULT_POSITION_LIMIT,
) -> pd.DataFrame:
    """Convert non-negative scores into long-only, capped target weights.

    Positive scores are scaled proportionally. Weight that initially lands above
    the single-name cap is redistributed to uncapped names, so the allocator uses
    as much of ``min(gross_limit, active_names * position_limit)`` as possible.
    """

    if not 0 < gross_limit <= 1:
        raise ValueError("gross_limit must be in (0, 1]")
    if not 0 < position_limit <= gross_limit:
        raise ValueError("position_limit must be in (0, gross_limit]")

    clean = scores.astype(float).replace([np.inf, -np.inf], np.nan)
    clean = clean.where(clean > 0.0)
    result = pd.DataFrame(0.0, index=clean.index, columns=clean.columns)

    for date, row in clean.iterrows():
        positive = row.dropna()
        if positive.empty:
            continue

        values = positive.to_numpy(dtype=float)
        target = min(gross_limit, position_limit * len(values))

        # Solve sum(min(cap, scale * score)) == target by monotone bisection.
        low = 0.0
        high = target / values.min()
        for _ in range(60):
            scale = (low + high) / 2.0
            gross = np.minimum(position_limit, scale * values).sum()
            if gross < target:
                low = scale
            else:
                high = scale
        allocated = np.minimum(position_limit, high * values)
        result.loc[date, positive.index] = allocated

    return result


def stateful_long_positions(entries: pd.DataFrame, exits: pd.DataFrame) -> pd.DataFrame:
    """Build persistent long/flat positions from entry and exit events.

    Exit wins if both events are true on the same date. This makes regime
    transitions deterministic and prevents an exited position from immediately
    re-entering on the same close.
    """

    entries, exits = entries.align(exits, join="outer", fill_value=False)
    entry_values = entries.fillna(False).to_numpy(dtype=bool)
    exit_values = exits.fillna(False).to_numpy(dtype=bool)
    positions = np.zeros_like(entry_values, dtype=bool)

    for column in range(entry_values.shape[1]):
        is_long = False
        for row in range(entry_values.shape[0]):
            if exit_values[row, column]:
                is_long = False
            elif entry_values[row, column]:
                is_long = True
            positions[row, column] = is_long

    return pd.DataFrame(positions, index=entries.index, columns=entries.columns)


def hold_monthly(raw_weights: pd.DataFrame) -> pd.DataFrame:
    """Rebalance on the first observed session of each month and hold."""

    if raw_weights.empty:
        return raw_weights.astype(float)
    if not isinstance(raw_weights.index, pd.DatetimeIndex):
        raise ValueError("monthly strategies require a DatetimeIndex")

    periods = raw_weights.index.to_period("M")
    rebalance = np.r_[True, periods[1:] != periods[:-1]]
    held = pd.DataFrame(np.nan, index=raw_weights.index, columns=raw_weights.columns)
    held.loc[rebalance] = raw_weights.loc[rebalance]
    held = held.ffill()
    return held.fillna(0.0)


def finalize_weights(
    weights: pd.DataFrame,
    close: pd.DataFrame,
    universe: list[str],
    *,
    gross_limit: float = DEFAULT_GROSS_LIMIT,
    position_limit: float = DEFAULT_POSITION_LIMIT,
) -> pd.DataFrame:
    """Align and defensively enforce the strategy output contract."""

    output = weights.reindex(index=close.index, columns=universe, fill_value=0.0)
    output = output.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    output = output.where(close.notna(), 0.0).clip(lower=0.0, upper=position_limit)

    gross = output.sum(axis=1)
    scale = (gross_limit / gross).where(gross > gross_limit, 1.0).fillna(1.0)
    output = output.mul(scale, axis=0)
    output.index.name = "date"
    output.columns.name = "ticker"
    return output.astype(float)


class BaseStrategy(ABC):
    """Interface implemented by every close-time target-weight strategy."""

    name: ClassVar[str]
    gross_limit: ClassVar[float] = DEFAULT_GROSS_LIMIT
    position_limit: ClassVar[float] = DEFAULT_POSITION_LIMIT

    @abstractmethod
    def generate(self, bars: pd.DataFrame, universe: list[str]) -> pd.DataFrame:
        """Generate daily target weights indexed by date with ticker columns."""
