from __future__ import annotations

import numpy as np
import pandas as pd


def wide_field(bars: pd.DataFrame, field: str, tickers: list[str] | None = None) -> pd.DataFrame:
    frame = bars[field].unstack("ticker").sort_index()
    if tickers is not None:
        frame = frame.reindex(columns=tickers)
    return frame.astype(float)


def true_range(bars: pd.DataFrame, tickers: list[str] | None = None) -> pd.DataFrame:
    high = wide_field(bars, "high", tickers)
    low = wide_field(bars, "low", tickers)
    close = wide_field(bars, "close", tickers)
    previous_close = close.shift(1)
    return pd.DataFrame(
        np.maximum.reduce(
            [
                (high - low).to_numpy(),
                (high - previous_close).abs().to_numpy(),
                (low - previous_close).abs().to_numpy(),
            ]
        ),
        index=close.index,
        columns=close.columns,
    )


def atr(
    bars: pd.DataFrame,
    period: int = 20,
    tickers: list[str] | None = None,
) -> pd.DataFrame:
    # Wilder's N is equivalent to an EMA with alpha=1/period.
    return true_range(bars, tickers).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def rsi(close: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    delta = close.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    average_gain = gains.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    average_loss = losses.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    relative_strength = average_gain.div(average_loss.replace(0, np.nan))
    result = 100 - (100 / (1 + relative_strength))
    return result.where(average_loss.ne(0), 100.0).where(average_gain.ne(0), 0.0)


def _long(wide: pd.DataFrame, name: str) -> pd.Series:
    result = wide.stack(future_stack=True)
    result.index = result.index.set_names(["date", "ticker"])
    return result.rename(name)


def weekly_decision_dates(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Return the first observed KRX session in each Monday-Friday week."""

    values = pd.DatetimeIndex(dates).sort_values().drop_duplicates()
    if values.empty:
        return values
    periods = values.to_period("W-FRI")
    decision = np.r_[True, periods[1:] != periods[:-1]]
    return values[decision]


def build_feature_panel(
    bars: pd.DataFrame,
    trading_tickers: list[str],
    benchmark_ticker: str,
) -> pd.DataFrame:
    """Build close-time features using only information available through each row's date."""

    all_tickers = [*trading_tickers, benchmark_ticker]
    open_price = wide_field(bars, "open", all_tickers)
    high = wide_field(bars, "high", all_tickers)
    low = wide_field(bars, "low", all_tickers)
    close = wide_field(bars, "close", all_tickers)
    value_close_field = "raw_close" if "raw_close" in bars.columns else "close"
    value_close = wide_field(bars, value_close_field, all_tickers)
    volume = wide_field(bars, "volume", all_tickers)
    returns_1 = close.pct_change(fill_method=None)

    features: dict[str, pd.DataFrame] = {
        "ret_1": returns_1,
        "ret_5": close.pct_change(5, fill_method=None),
        "ret_20": close.pct_change(20, fill_method=None),
        "ret_60": close.pct_change(60, fill_method=None),
        "ret_126": close.pct_change(126, fill_method=None),
        "ret_252": close.pct_change(252, fill_method=None),
        "vol_20": returns_1.rolling(20, min_periods=20).std() * np.sqrt(252),
        "vol_60": returns_1.rolling(60, min_periods=60).std() * np.sqrt(252),
        "downside_vol_20": returns_1.where(returns_1 < 0, 0)
        .rolling(20, min_periods=20)
        .std()
        * np.sqrt(252),
        "atr_pct": atr(bars, 20, all_tickers).div(close),
        "rsi_2": rsi(close, 2).div(100),
        "rsi_14": rsi(close, 14).div(100),
        "close_sma20_ratio": close.div(close.rolling(20, min_periods=20).mean()) - 1,
        "close_sma60_ratio": close.div(close.rolling(60, min_periods=60).mean()) - 1,
        "close_sma200_ratio": close.div(close.rolling(200, min_periods=200).mean()) - 1,
        "high_252_ratio": close.div(high.rolling(252, min_periods=252).max().shift(1)) - 1,
        "range_pct": high.sub(low).div(close),
        "gap_pct": open_price.div(close.shift(1)) - 1,
        "drawdown_252": close.div(close.rolling(252, min_periods=20).max()) - 1,
    }
    log_volume = np.log1p(volume)
    features["volume_z20"] = log_volume.sub(
        log_volume.rolling(20, min_periods=20).mean()
    ).div(log_volume.rolling(20, min_periods=20).std().replace(0, np.nan))
    features["log_traded_value"] = np.log1p(value_close.mul(volume))

    panel = pd.concat(
        [_long(value.reindex(columns=trading_tickers), key) for key, value in features.items()],
        axis=1,
    )
    benchmark_return_20 = close[benchmark_ticker].pct_change(20, fill_method=None)
    benchmark_volatility_20 = (
        close[benchmark_ticker].pct_change(fill_method=None).rolling(20).std() * np.sqrt(252)
    )
    panel["benchmark_ret_20"] = panel.index.get_level_values("date").map(benchmark_return_20)
    panel["benchmark_vol_20"] = panel.index.get_level_values("date").map(
        benchmark_volatility_20
    )

    # Cross-sectional ranks are available at the same close and make features comparable
    # across high/low nominal-volatility securities without fitting on future dates.
    for name in ("ret_20", "ret_126", "ret_252", "vol_20", "atr_pct", "volume_z20"):
        panel[f"xs_rank_{name}"] = panel.groupby(level="date", observed=True)[name].rank(
            pct=True,
            method="average",
        )
    return panel.replace([np.inf, -np.inf], np.nan).sort_index()


def add_forward_labels(
    features: pd.DataFrame,
    bars: pd.DataFrame,
    trading_tickers: list[str],
    benchmark_ticker: str,
    *,
    horizon_days: int,
    cost_buffer: float,
) -> pd.DataFrame:
    """Attach a next-open-to-future-open target without leaking into features."""

    all_tickers = [*trading_tickers, benchmark_ticker]
    open_price = wide_field(bars, "open", all_tickers)
    entry_open = open_price.shift(-1)
    exit_open = open_price.shift(-(horizon_days + 1))
    forward_return = exit_open.div(entry_open) - 1
    benchmark_forward = forward_return[benchmark_ticker]
    excess = forward_return[trading_tickers].sub(benchmark_forward, axis=0)

    labeled = features.copy()
    labeled["forward_return"] = _long(forward_return[trading_tickers], "forward_return")
    labeled["forward_excess_return"] = _long(excess, "forward_excess_return")
    labeled["label"] = (labeled["forward_excess_return"] > cost_buffer).astype("Int64")
    last_valid = labeled["forward_excess_return"].notna()
    labeled.loc[~last_valid, "label"] = pd.NA
    return labeled


def add_weekly_rebalance_labels(
    features: pd.DataFrame,
    bars: pd.DataFrame,
    trading_tickers: list[str],
    benchmark_ticker: str,
    *,
    cost_buffer: float,
) -> pd.DataFrame:
    """Label the actual weekly ML decision interval.

    A signal at the first observed session of week W executes at the following
    session's open and is replaced after the first observed session of week W+1.
    This variable-session label handles holiday-shortened weeks without pretending
    every rebalance interval contains exactly five sessions.
    """

    all_tickers = [*trading_tickers, benchmark_ticker]
    open_price = wide_field(bars, "open", all_tickers)
    decisions = weekly_decision_dates(open_price.index)
    entry_open = open_price.shift(-1)
    forward_return = pd.DataFrame(
        np.nan,
        index=open_price.index,
        columns=open_price.columns,
    )
    for decision_date, next_decision_date in zip(
        decisions[:-1],
        decisions[1:],
        strict=True,
    ):
        forward_return.loc[decision_date] = (
            entry_open.loc[next_decision_date].div(entry_open.loc[decision_date]) - 1
        )
    benchmark_forward = forward_return[benchmark_ticker]
    excess = forward_return[trading_tickers].sub(benchmark_forward, axis=0)

    labeled = features.copy()
    labeled["forward_return"] = _long(
        forward_return[trading_tickers],
        "forward_return",
    )
    labeled["forward_excess_return"] = _long(excess, "forward_excess_return")
    labeled["label"] = (
        labeled["forward_excess_return"] > cost_buffer
    ).astype("Int64")
    labeled.loc[labeled["forward_excess_return"].isna(), "label"] = pd.NA
    return labeled
