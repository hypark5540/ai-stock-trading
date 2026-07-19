"""Daily-bar reconstruction of the legacy real-time TurtleTrader.

The legacy implementation watched intraday prices once per minute. Daily OHLCV
cannot recover the exact order of an intraday breakout, high, low, and stop, so
this module implements a deterministic event approximation and exposes the
assumptions in every result. It deliberately lives outside the canonical
10-strategy registry because its sizing and state model are different.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from krx_ai_trader.backtest.costs import KoreaCostModel
from krx_ai_trader.features import wide_field

LEGACY_COMMIT = "953810bd23aa85bceb43af801e369b121490762a"
RUNBOOK_TICKERS = (
    "005930",
    "000660",
    "005380",
    "005490",
    "035420",
    "051910",
    "006400",
    "003550",
)


@dataclass(frozen=True)
class LegacyTurtleConfig:
    entry_period: int = 20
    exit_period: int = 20
    atr_period: int = 14
    stop_loss_n: float = 2.0
    position_risk_percent: float = 1.0
    max_position_cash_fraction: float = 0.10
    max_positions: int = 4
    watchlist_top_n: int = 10
    allocated_stock_count: int = 4
    monitor_incumbents: bool = True

    def __post_init__(self) -> None:
        if min(self.entry_period, self.exit_period, self.atr_period) <= 0:
            raise ValueError("Lookback periods must be positive")
        if self.stop_loss_n <= 0:
            raise ValueError("stop_loss_n must be positive")
        if not 0 < self.position_risk_percent <= 100:
            raise ValueError("position_risk_percent must be in (0, 100]")
        if not 0 < self.max_position_cash_fraction <= 1:
            raise ValueError("max_position_cash_fraction must be in (0, 1]")
        if self.max_positions <= 0:
            raise ValueError("max_positions must be positive")
        if self.allocated_stock_count <= 0:
            raise ValueError("allocated_stock_count must be positive")


@dataclass
class _Position:
    ticker: str
    quantity: int
    entry_date: pd.Timestamp
    entry_price: float
    entry_atr: float
    stop_price: float
    entry_notional_krw: float
    entry_cost_krw: float
    last_monitored_date: pd.Timestamp


@dataclass(frozen=True)
class LegacyTurtleResult:
    name: str
    initial_capital_krw: float
    evaluation_start: pd.Timestamp
    evaluation_end: pd.Timestamp
    daily: pd.DataFrame
    trades: pd.DataFrame
    final_positions: pd.DataFrame
    config: LegacyTurtleConfig
    assumptions: tuple[str, ...]


def _prior_rolling(
    values: pd.DataFrame,
    window: int,
    *,
    operation: str,
) -> pd.DataFrame:
    """Roll over each security's observed sessions, not the global calendar."""

    output = pd.DataFrame(index=values.index, columns=values.columns, dtype=float)
    for ticker in values.columns:
        observed = values[ticker].dropna()
        rolling = observed.rolling(window, min_periods=window)
        if operation == "max":
            statistic = rolling.max()
        elif operation == "min":
            statistic = rolling.min()
        else:
            raise ValueError(f"Unsupported rolling operation: {operation}")
        output[ticker] = statistic.shift(1).reindex(values.index)
    return output


def _prior_true_range_sum(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    completed_periods: int,
) -> pd.DataFrame:
    """Sum completed true ranges before each session.

    The legacy process appends/updates today's candle from WebSocket ticks and
    calculates ATR over that incomplete candle plus the preceding completed
    candles.  A 14-day ATR therefore needs the prior 13 completed true ranges
    at an intraday event.
    """

    output = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    for ticker in close.columns:
        observed = pd.concat(
            [
                high[ticker].rename("high"),
                low[ticker].rename("low"),
                close[ticker].rename("close"),
            ],
            axis=1,
        ).dropna()
        previous_close = observed["close"].shift(1)
        true_range = pd.concat(
            [
                observed["high"] - observed["low"],
                (observed["high"] - previous_close).abs(),
                (observed["low"] - previous_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        if completed_periods == 0:
            prior_sum = pd.Series(0.0, index=observed.index)
        else:
            prior_sum = true_range.rolling(
                completed_periods,
                min_periods=completed_periods,
            ).sum()
        output[ticker] = prior_sum.shift(1).reindex(close.index)
    return output


def _event_fill(
    open_price: float,
    intraday_extreme: float,
    threshold: float,
    *,
    side: str,
    inclusive: bool = True,
) -> float | None:
    """Return a threshold fill before friction, or None when not triggered."""

    if side == "buy":
        if open_price > threshold:
            return open_price
        if intraday_extreme > threshold:
            return threshold
        return None
    if side == "sell":
        open_triggered = (
            open_price <= threshold if inclusive else open_price < threshold
        )
        extreme_triggered = (
            intraday_extreme <= threshold
            if inclusive
            else intraday_extreme < threshold
        )
        if open_triggered:
            return open_price
        if extreme_triggered:
            return threshold
        return None
    raise ValueError(f"Unsupported side: {side}")


class LegacyTurtleSimulator:
    """Reconstruct the legacy dynamic-watchlist Turtle strategy on daily bars."""

    def __init__(
        self,
        config: LegacyTurtleConfig,
        costs: KoreaCostModel,
        *,
        initial_capital_krw: float,
        market_by_ticker: dict[str, str],
    ) -> None:
        if initial_capital_krw <= 0:
            raise ValueError("initial_capital_krw must be positive")
        self.config = config
        self.costs = costs
        self.initial_capital_krw = float(initial_capital_krw)
        self.market_by_ticker = market_by_ticker

    def _watchlist(
        self,
        trading_date: pd.Timestamp,
        universe: list[str],
        previous_close: pd.DataFrame,
        prior_high_20: pd.DataFrame,
        prior_high_55: pd.DataFrame,
    ) -> list[str]:
        order = {ticker: index for index, ticker in enumerate(universe)}

        def ranked(period_high: pd.DataFrame) -> list[str]:
            close_row = previous_close.loc[trading_date]
            high_row = period_high.loc[trading_date]
            distance = high_row.div(close_row) - 1.0
            available = [
                ticker
                for ticker in universe
                if np.isfinite(distance.get(ticker, np.nan))
                and close_row.get(ticker, 0.0) > 0
            ]
            return sorted(
                available,
                key=lambda ticker: (float(distance[ticker]), order[ticker]),
            )[: self.config.watchlist_top_n]

        # The checked-in code concatenates the 20-day list first. With a normal
        # universe it always supplies the first four allocations, making the
        # declared 55-day System 2 list informational rather than executable.
        combined: list[str] = []
        for ticker in [*ranked(prior_high_20), *ranked(prior_high_55)]:
            if ticker not in combined:
                combined.append(ticker)
        return combined[: self.config.allocated_stock_count]

    def run(
        self,
        name: str,
        bars: pd.DataFrame,
        universe: list[str],
        *,
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
    ) -> LegacyTurtleResult:
        if not universe:
            raise ValueError("universe cannot be empty")
        dates = bars.index.get_level_values("date").unique().sort_values()
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)
        evaluation_dates = dates[(dates >= start) & (dates <= end)]
        if evaluation_dates.empty:
            raise ValueError("No market sessions exist in the requested window")

        open_price = wide_field(bars, "open", universe)
        high = wide_field(bars, "high", universe)
        low = wide_field(bars, "low", universe)
        close = wide_field(bars, "close", universe)
        valuation_close = close.ffill()
        previous_close = valuation_close.shift(1)
        prior_entry_high = _prior_rolling(
            high,
            self.config.entry_period,
            operation="max",
        )
        prior_exit_low = _prior_rolling(
            low,
            self.config.exit_period,
            operation="min",
        )
        prior_high_55 = _prior_rolling(
            high,
            55,
            operation="max",
        )
        prior_true_range_sum = _prior_true_range_sum(
            high,
            low,
            close,
            self.config.atr_period - 1,
        )

        cash = self.initial_capital_krw
        prior_equity = self.initial_capital_krw
        positions: dict[str, _Position] = {}
        daily_rows: list[dict[str, object]] = []
        trade_rows: list[dict[str, object]] = []
        blocked_order_count = 0
        ignored_position_days = 0

        def event_atr(
            ticker: str,
            trading_date: pd.Timestamp,
            *,
            partial_high: float,
            partial_low: float,
        ) -> float:
            previous = previous_close.at[trading_date, ticker]
            prior_sum = prior_true_range_sum.at[trading_date, ticker]
            if (
                not np.isfinite(previous)
                or not np.isfinite(prior_sum)
                or not np.isfinite(partial_high)
                or not np.isfinite(partial_low)
            ):
                return np.nan
            partial_true_range = max(
                partial_high - partial_low,
                abs(partial_high - float(previous)),
                abs(partial_low - float(previous)),
            )
            return (
                float(prior_sum) + float(partial_true_range)
            ) / self.config.atr_period

        def common_cost_fraction() -> float:
            return self.costs.two_sided_friction_bps / 10_000

        def sell_position(
            ticker: str,
            trading_date: pd.Timestamp,
            fill_price: float,
            reason: str,
        ) -> None:
            nonlocal cash
            position = positions[ticker]
            gross_notional = position.quantity * fill_price
            sell_bps = (
                self.costs.two_sided_friction_bps
                + self.costs.sell_tax_bps(
                    trading_date,
                    self.market_by_ticker[ticker],
                )
            )
            cost = gross_notional * sell_bps / 10_000
            net_proceeds = gross_notional - cost
            cash += net_proceeds
            entry_outflow = position.entry_notional_krw + position.entry_cost_krw
            trade_rows.append(
                {
                    "date": trading_date,
                    "ticker": ticker,
                    "side": "sell",
                    "reason": reason,
                    "quantity": position.quantity,
                    "fill_price": fill_price,
                    "gross_notional_krw": gross_notional,
                    "cost_krw": cost,
                    "cash_after_krw": cash,
                    "entry_date": position.entry_date,
                    "entry_price": position.entry_price,
                    "realized_net_pnl_krw": net_proceeds - entry_outflow,
                }
            )
            del positions[ticker]

        for trading_date in evaluation_dates:
            watchlist = self._watchlist(
                trading_date,
                universe,
                previous_close,
                prior_entry_high,
                prior_high_55,
            )
            watchlist = [
                ticker
                for ticker in watchlist
                if np.isfinite(open_price.at[trading_date, ticker])
                and np.isfinite(high.at[trading_date, ticker])
                and np.isfinite(low.at[trading_date, ticker])
                and np.isfinite(close.at[trading_date, ticker])
            ]
            monitored = (
                set(positions)
                if self.config.monitor_incumbents
                else set(watchlist).intersection(positions)
            )
            ignored_position_days += len(set(positions).difference(monitored))
            day_turnover = 0.0
            day_cost = 0.0

            # Existing positions are checked using their stop carried from the
            # prior session. Today's high may tighten the stop only for the next
            # session, avoiding an unknowable high-before-low assumption.
            for ticker in list(positions):
                if ticker not in monitored:
                    continue
                position = positions[ticker]
                if (
                    not np.isfinite(open_price.at[trading_date, ticker])
                    or not np.isfinite(high.at[trading_date, ticker])
                    or not np.isfinite(low.at[trading_date, ticker])
                    or not np.isfinite(close.at[trading_date, ticker])
                ):
                    continue
                exit_low = prior_exit_low.at[trading_date, ticker]
                if not np.isfinite(exit_low):
                    continue
                stop_is_first = position.stop_price >= float(exit_low)
                trigger = (
                    position.stop_price
                    if stop_is_first
                    else float(exit_low)
                )
                fill = _event_fill(
                    float(open_price.at[trading_date, ticker]),
                    float(low.at[trading_date, ticker]),
                    trigger,
                    side="sell",
                    # The original code checks stop <= but channel exit <.
                    inclusive=stop_is_first,
                )
                if fill is not None:
                    previous = previous_close.at[trading_date, ticker]
                    locked_down = (
                        np.isfinite(previous)
                        and previous > 0
                        and open_price.at[trading_date, ticker] / previous - 1 <= -0.295
                        and high.at[trading_date, ticker]
                        <= open_price.at[trading_date, ticker] * 1.000001
                    )
                    if locked_down:
                        blocked_order_count += 1
                        continue
                    gross = position.quantity * fill
                    sell_bps = (
                        self.costs.two_sided_friction_bps
                        + self.costs.sell_tax_bps(
                            trading_date,
                            self.market_by_ticker[ticker],
                        )
                    )
                    cost = gross * sell_bps / 10_000
                    day_turnover += gross
                    day_cost += cost
                    reason = (
                        "2ATR_trailing_stop" if stop_is_first else "20_day_low"
                    )
                    sell_position(ticker, trading_date, fill, reason)
                    continue

                bearish_path = (
                    close.at[trading_date, ticker]
                    < open_price.at[trading_date, ticker]
                )
                high_event_low = (
                    float(open_price.at[trading_date, ticker])
                    if bearish_path
                    else float(low.at[trading_date, ticker])
                )
                current_atr = event_atr(
                    ticker,
                    trading_date,
                    partial_high=float(high.at[trading_date, ticker]),
                    partial_low=high_event_low,
                )
                if np.isfinite(current_atr) and current_atr > 0:
                    position.stop_price = max(
                        position.stop_price,
                        float(high.at[trading_date, ticker])
                        - self.config.stop_loss_n * float(current_atr),
                    )
                    position.last_monitored_date = trading_date

            for ticker in watchlist:
                if len(positions) >= self.config.max_positions:
                    break
                if ticker in positions:
                    continue
                threshold = prior_entry_high.at[trading_date, ticker]
                if not np.isfinite(threshold):
                    continue
                fill = _event_fill(
                    float(open_price.at[trading_date, ticker]),
                    float(high.at[trading_date, ticker]),
                    float(threshold),
                    side="buy",
                )
                if fill is None or fill <= 0:
                    continue
                entered_at_open = (
                    open_price.at[trading_date, ticker] > threshold
                )
                bearish_path = (
                    close.at[trading_date, ticker]
                    < open_price.at[trading_date, ticker]
                )
                if entered_at_open:
                    entry_partial_high = float(
                        open_price.at[trading_date, ticker]
                    )
                    entry_partial_low = entry_partial_high
                else:
                    entry_partial_high = float(fill)
                    entry_partial_low = (
                        float(open_price.at[trading_date, ticker])
                        if bearish_path
                        else float(low.at[trading_date, ticker])
                    )
                current_atr = event_atr(
                    ticker,
                    trading_date,
                    partial_high=entry_partial_high,
                    partial_low=entry_partial_low,
                )
                if not np.isfinite(current_atr) or current_atr <= 0:
                    continue
                previous = previous_close.at[trading_date, ticker]
                locked_up = (
                    np.isfinite(previous)
                    and previous > 0
                    and open_price.at[trading_date, ticker] / previous - 1 >= 0.295
                    and low.at[trading_date, ticker]
                    >= open_price.at[trading_date, ticker] * 0.999999
                )
                if locked_up:
                    blocked_order_count += 1
                    continue

                risk_budget = cash * self.config.position_risk_percent / 100
                risk_per_share = self.config.stop_loss_n * float(current_atr)
                risk_quantity = math.floor(risk_budget / risk_per_share)
                max_quantity = math.floor(
                    cash * self.config.max_position_cash_fraction / fill
                )
                # Preserve the legacy minimum-one-share behavior, then enforce
                # actual cash affordability so the simulation cannot borrow.
                quantity = max(1, min(risk_quantity, max_quantity))
                affordable = math.floor(
                    cash / (fill * (1 + common_cost_fraction()))
                )
                quantity = min(quantity, affordable)
                if quantity <= 0:
                    continue

                gross_notional = quantity * fill
                cost = gross_notional * common_cost_fraction()
                cash -= gross_notional + cost
                position = _Position(
                    ticker=ticker,
                    quantity=quantity,
                    entry_date=trading_date,
                    entry_price=fill,
                    entry_atr=float(current_atr),
                    stop_price=fill
                    - self.config.stop_loss_n * float(current_atr),
                    entry_notional_krw=gross_notional,
                    entry_cost_krw=cost,
                    last_monitored_date=trading_date,
                )
                positions[ticker] = position
                day_turnover += gross_notional
                day_cost += cost
                trade_rows.append(
                    {
                        "date": trading_date,
                        "ticker": ticker,
                        "side": "buy",
                        "reason": "20_day_high_breakout",
                        "quantity": quantity,
                        "fill_price": fill,
                        "gross_notional_krw": gross_notional,
                        "cost_krw": cost,
                        "cash_after_krw": cash,
                        "entry_date": trading_date,
                        "entry_price": fill,
                        "realized_net_pnl_krw": np.nan,
                    }
                )

                # Deterministic daily-path proxy: a gap entry occurs before the
                # day's low. For an intraday breakout, only a bearish O-H-L-C
                # proxy can place the low after the breakout. Bullish days use
                # O-L-H-C, so the low is assumed to precede entry.
                can_hit_same_day_stop = entered_at_open or bearish_path
                if (
                    can_hit_same_day_stop
                    and low.at[trading_date, ticker] <= position.stop_price
                ):
                    stop_fill = min(
                        float(position.stop_price),
                        float(open_price.at[trading_date, ticker])
                        if entered_at_open
                        else float(position.stop_price),
                    )
                    gross = quantity * stop_fill
                    sell_bps = (
                        self.costs.two_sided_friction_bps
                        + self.costs.sell_tax_bps(
                            trading_date,
                            self.market_by_ticker[ticker],
                        )
                    )
                    exit_cost = gross * sell_bps / 10_000
                    day_turnover += gross
                    day_cost += exit_cost
                    sell_position(
                        ticker,
                        trading_date,
                        stop_fill,
                        "same_day_2ATR_stop",
                    )
                    continue

                high_event_low = (
                    float(open_price.at[trading_date, ticker])
                    if bearish_path
                    else float(low.at[trading_date, ticker])
                )
                high_event_atr = event_atr(
                    ticker,
                    trading_date,
                    partial_high=float(high.at[trading_date, ticker]),
                    partial_low=high_event_low,
                )
                if np.isfinite(high_event_atr) and high_event_atr > 0:
                    position.stop_price = max(
                        position.stop_price,
                        float(high.at[trading_date, ticker])
                        - self.config.stop_loss_n
                        * float(high_event_atr),
                    )

            market_value = sum(
                position.quantity
                * float(valuation_close.at[trading_date, ticker])
                for ticker, position in positions.items()
            )
            equity = cash + market_value
            net_return = equity / prior_equity - 1.0
            gross_exposure = market_value / equity if equity > 0 else 0.0
            daily_rows.append(
                {
                    "date": trading_date,
                    "equity": equity,
                    "cash": cash,
                    "market_value": market_value,
                    "net_return": net_return,
                    "turnover": day_turnover / prior_equity,
                    "cost_fraction": day_cost / prior_equity,
                    "gross_exposure": gross_exposure,
                    "position_count": len(positions),
                    "watchlist": ",".join(watchlist),
                    "ignored_position_days_cumulative": ignored_position_days,
                    "blocked_orders_cumulative": blocked_order_count,
                }
            )
            prior_equity = equity

        daily = pd.DataFrame(daily_rows).set_index("date")
        trades = pd.DataFrame(trade_rows)
        final_positions = pd.DataFrame(
            [
                {
                    **asdict(position),
                    "last_close": float(
                        valuation_close.at[evaluation_dates[-1], ticker]
                    ),
                    "market_value_krw": (
                        position.quantity
                        * float(valuation_close.at[evaluation_dates[-1], ticker])
                    ),
                    "unrealized_gross_pnl_krw": (
                        position.quantity
                        * (
                            float(
                                valuation_close.at[
                                    evaluation_dates[-1],
                                    ticker,
                                ]
                            )
                            - position.entry_price
                        )
                    ),
                }
                for ticker, position in positions.items()
            ]
        )
        assumptions = (
            "Adjusted daily OHLCV is used as a total-return price proxy.",
            "The 07:30 current price is proxied by the previous session close.",
            "Breakouts and carried stops use daily OHLC threshold fills.",
            "ATR14 uses 13 prior true ranges plus the deterministic current partial bar.",
            "A bullish bar follows O-L-H-C and a bearish bar O-H-L-C for same-day stops.",
            "A new intraday high tightens the 2ATR stop from the next session.",
            "Commission, slippage, and effective-date sell tax are deducted.",
            "Open positions are marked to market and are not forcibly liquidated at the end.",
        )
        return LegacyTurtleResult(
            name=name,
            initial_capital_krw=self.initial_capital_krw,
            evaluation_start=evaluation_dates[0],
            evaluation_end=evaluation_dates[-1],
            daily=daily,
            trades=trades,
            final_positions=final_positions,
            config=self.config,
            assumptions=assumptions,
        )


def simulate_benchmark(
    bars: pd.DataFrame,
    ticker: str,
    costs: KoreaCostModel,
    *,
    initial_capital_krw: float,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
) -> LegacyTurtleResult:
    dates = bars.index.get_level_values("date").unique().sort_values()
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    evaluation_dates = dates[(dates >= start) & (dates <= end)]
    open_price = wide_field(bars, "open", [ticker])
    # A quarantined or non-trading benchmark row must carry the last valuation
    # rather than inject NaN into the entire drawdown path.
    close = wide_field(bars, "close", [ticker]).ffill()
    first_open = float(open_price.at[evaluation_dates[0], ticker])
    common_fraction = costs.two_sided_friction_bps / 10_000
    quantity = math.floor(
        initial_capital_krw / (first_open * (1 + common_fraction))
    )
    buy_notional = quantity * first_open
    buy_cost = buy_notional * common_fraction
    cash = initial_capital_krw - buy_notional - buy_cost
    prior_equity = initial_capital_krw
    rows: list[dict[str, object]] = []
    for index, trading_date in enumerate(evaluation_dates):
        market_value = quantity * float(close.at[trading_date, ticker])
        equity = cash + market_value
        rows.append(
            {
                "date": trading_date,
                "equity": equity,
                "cash": cash,
                "market_value": market_value,
                "net_return": equity / prior_equity - 1.0,
                "turnover": buy_notional / prior_equity if index == 0 else 0.0,
                "cost_fraction": buy_cost / prior_equity if index == 0 else 0.0,
                "gross_exposure": market_value / equity,
                "position_count": 1,
                "watchlist": ticker,
                "ignored_position_days_cumulative": 0,
                "blocked_orders_cumulative": 0,
            }
        )
        prior_equity = equity
    daily = pd.DataFrame(rows).set_index("date")
    trades = pd.DataFrame(
        [
            {
                "date": evaluation_dates[0],
                "ticker": ticker,
                "side": "buy",
                "reason": "buy_and_hold",
                "quantity": quantity,
                "fill_price": first_open,
                "gross_notional_krw": buy_notional,
                "cost_krw": buy_cost,
                "cash_after_krw": cash,
                "entry_date": evaluation_dates[0],
                "entry_price": first_open,
                "realized_net_pnl_krw": np.nan,
            }
        ]
    )
    final_positions = pd.DataFrame(
        [
            {
                "ticker": ticker,
                "quantity": quantity,
                "entry_date": evaluation_dates[0],
                "entry_price": first_open,
                "last_close": float(close.at[evaluation_dates[-1], ticker]),
                "market_value_krw": quantity
                * float(close.at[evaluation_dates[-1], ticker]),
            }
        ]
    )
    return LegacyTurtleResult(
        name="benchmark_kodex200",
        initial_capital_krw=initial_capital_krw,
        evaluation_start=evaluation_dates[0],
        evaluation_end=evaluation_dates[-1],
        daily=daily,
        trades=trades,
        final_positions=final_positions,
        config=LegacyTurtleConfig(),
        assumptions=(
            "KODEX 200 is bought at the first session open and held to the end.",
            "Adjusted daily prices and common buy-side friction are applied.",
            "No terminal liquidation is imposed.",
        ),
    )


def performance_scorecard(
    result: LegacyTurtleResult,
    *,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    starting_equity_krw: float | None = None,
    window_label: str,
) -> dict[str, object]:
    start = (
        pd.Timestamp(start_date)
        if start_date is not None
        else result.evaluation_start
    )
    end = (
        pd.Timestamp(end_date)
        if end_date is not None
        else result.evaluation_end
    )
    daily = result.daily.loc[start:end].copy()
    if daily.empty:
        raise ValueError("No daily rows exist in the scorecard window")
    if starting_equity_krw is None:
        if start <= result.evaluation_start:
            starting_equity_krw = result.initial_capital_krw
        else:
            prior = result.daily.loc[result.daily.index < daily.index[0], "equity"]
            if prior.empty:
                raise ValueError("A carry-state scorecard requires prior equity")
            starting_equity_krw = float(prior.iloc[-1])
    final_equity = float(daily["equity"].iloc[-1])
    total_return = final_equity / starting_equity_krw - 1.0
    elapsed_days = max(1, int((daily.index[-1] - daily.index[0]).days))
    years = elapsed_days / 365.25
    cagr = (final_equity / starting_equity_krw) ** (1 / years) - 1.0
    returns = daily["net_return"].astype(float)
    volatility = float(returns.std(ddof=1) * math.sqrt(252))
    annual_arithmetic = float(returns.mean() * 252)
    sharpe = annual_arithmetic / volatility if volatility > 1e-12 else np.nan
    downside = float(
        np.sqrt(np.mean(np.minimum(returns.to_numpy(), 0.0) ** 2))
        * math.sqrt(252)
    )
    sortino = annual_arithmetic / downside if downside > 1e-12 else np.nan
    equity_path = np.r_[starting_equity_krw, daily["equity"].to_numpy()]
    peak = np.maximum.accumulate(equity_path)
    max_drawdown = float((equity_path / peak - 1.0).min())
    calmar = cagr / abs(max_drawdown) if max_drawdown < -1e-12 else np.nan
    trades = result.trades
    if not trades.empty:
        trades = trades.loc[
            pd.to_datetime(trades["date"]).between(daily.index[0], daily.index[-1])
        ]
    sells = trades.loc[trades["side"] == "sell"] if not trades.empty else trades
    buys = trades.loc[trades["side"] == "buy"] if not trades.empty else trades
    realized = (
        sells["realized_net_pnl_krw"].dropna().astype(float)
        if not sells.empty
        else pd.Series(dtype=float)
    )
    gross_profit = float(realized.clip(lower=0).sum())
    gross_loss = float(-realized.clip(upper=0).sum())
    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 1e-12
        else np.inf
        if gross_profit > 0
        else np.nan
    )
    if not buys.empty and not result.name.startswith("benchmark_"):
        entry_cash_before = (
            buys["cash_after_krw"]
            + buys["gross_notional_krw"]
            + buys["cost_krw"]
        )
        entry_cash_fraction = buys["gross_notional_krw"].div(
            entry_cash_before
        )
        entry_cash_cap_breaches: int | float = int(
            (
                entry_cash_fraction
                > result.config.max_position_cash_fraction + 1e-12
            ).sum()
        )
        max_entry_cash_fraction = float(entry_cash_fraction.max())
    else:
        entry_cash_cap_breaches = np.nan
        max_entry_cash_fraction = np.nan
    return {
        "window": window_label,
        "strategy": result.name,
        "start": daily.index[0].date().isoformat(),
        "end": daily.index[-1].date().isoformat(),
        "trading_days": int(len(daily)),
        "starting_equity_krw": float(starting_equity_krw),
        "final_equity_krw": final_equity,
        "total_return": total_return,
        "cagr": cagr,
        "annual_volatility": volatility,
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_drawdown": max_drawdown,
        "calmar": float(calmar),
        "daily_hit_rate": float((returns > 0).mean()),
        "annual_turnover": float(daily["turnover"].mean() * 252),
        "average_gross_exposure": float(daily["gross_exposure"].mean()),
        "max_position_count": int(daily["position_count"].max()),
        "trade_legs": int(len(trades)),
        "entries": int((trades["side"] == "buy").sum()) if not trades.empty else 0,
        "entry_cash_cap_breaches": entry_cash_cap_breaches,
        "max_entry_cash_fraction": max_entry_cash_fraction,
        "closed_trades": int(len(sells)),
        "closed_trade_win_rate": (
            float((realized > 0).mean()) if not realized.empty else np.nan
        ),
        "profit_factor": float(profit_factor),
        "total_cost_krw": (
            float(trades["cost_krw"].sum()) if not trades.empty else 0.0
        ),
        "ignored_position_days": int(
            daily["ignored_position_days_cumulative"].iloc[-1]
            - (
                daily["ignored_position_days_cumulative"].iloc[0]
                if len(daily) > 1
                else 0
            )
        ),
        "blocked_orders": int(
            daily["blocked_orders_cumulative"].iloc[-1]
            - (
                daily["blocked_orders_cumulative"].iloc[0]
                if len(daily) > 1
                else 0
            )
        ),
        "open_positions_at_result_end": int(len(result.final_positions)),
    }
