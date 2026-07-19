from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from krx_ai_trader.backtest.costs import KoreaCostModel
from krx_ai_trader.config import PortfolioConfig
from krx_ai_trader.features import wide_field


@dataclass
class BacktestResult:
    strategy_name: str
    daily: pd.DataFrame
    trades: pd.DataFrame
    executed_weights: pd.DataFrame
    initial_capital_krw: float


class BacktestEngine:
    """Daily next-open portfolio simulator for long-only KRX research.

    A target calculated at close t first becomes executable at open t+1. Daily bars
    cannot reveal intraday queue position or VI auction order, so locked limit bars and
    liquidity participation are treated conservatively and all other fills include
    configured slippage.
    """

    def __init__(
        self,
        portfolio: PortfolioConfig,
        costs: KoreaCostModel,
        *,
        initial_capital_krw: float,
        market_by_ticker: dict[str, str],
    ) -> None:
        self.portfolio = portfolio
        self.costs = costs
        self.initial_capital_krw = initial_capital_krw
        self.market_by_ticker = market_by_ticker

    def _sanitize_target(
        self,
        target: pd.Series,
        *,
        tie_breaker: pd.Series | None = None,
    ) -> pd.Series:
        cleaned = target.fillna(0.0).clip(lower=0.0, upper=self.portfolio.max_position_weight)
        positive = cleaned.loc[cleaned > 0]
        if positive.empty:
            return cleaned
        liquidity = (
            tie_breaker.reindex(positive.index).fillna(0.0)
            if tie_breaker is not None
            else pd.Series(0.0, index=positive.index)
        )
        ranking = pd.DataFrame(
            {
                "weight": positive,
                "liquidity": liquidity,
                "ticker_key": positive.index.astype(str),
            },
            index=positive.index,
        ).sort_values(
            ["weight", "liquidity", "ticker_key"],
            ascending=[False, False, True],
            kind="stable",
        )
        selected = positive.loc[ranking.index[: self.portfolio.max_positions]]
        target_gross = min(
            float(positive.sum()),
            self.portfolio.max_gross_exposure,
            self.portfolio.max_positions * self.portfolio.max_position_weight,
        )
        values = selected.to_numpy(dtype=float)
        low = 0.0
        high = target_gross / float(values.min())
        for _ in range(60):
            scale = (low + high) / 2
            gross = np.minimum(
                self.portfolio.max_position_weight,
                scale * values,
            ).sum()
            if gross < target_gross:
                low = scale
            else:
                high = scale
        allocated = np.minimum(
            self.portfolio.max_position_weight,
            high * values,
        )
        result = pd.Series(0.0, index=cleaned.index)
        result.loc[selected.index] = allocated
        return result

    def _risk_reduction_target(self, current: pd.Series) -> pd.Series:
        """Return a sell-only target that restores hard portfolio limits."""

        reduced = current.clip(lower=0.0, upper=self.portfolio.max_position_weight)
        positive = reduced.loc[reduced > 1e-8].sort_values(
            ascending=False,
            kind="stable",
        )
        if len(positive) > self.portfolio.max_positions:
            keep = positive.index[: self.portfolio.max_positions]
            reduced = reduced.where(reduced.index.isin(keep), 0.0)
        if float(reduced.sum()) > self.portfolio.max_gross_exposure:
            reduced *= self.portfolio.max_gross_exposure / float(reduced.sum())
        return reduced.where(reduced <= current, current)

    def run(
        self,
        strategy_name: str,
        bars: pd.DataFrame,
        signal_weights: pd.DataFrame,
        universe: list[str],
        *,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
    ) -> BacktestResult:
        open_price = wide_field(bars, "open", universe)
        close = wide_field(bars, "close", universe)
        volume = wide_field(bars, "volume", universe).fillna(0.0)
        value_close_field = "raw_close" if "raw_close" in bars.columns else "close"
        value_close = wide_field(bars, value_close_field, universe)
        dates = open_price.index
        signals = (
            signal_weights.reindex(index=dates, columns=universe)
            .ffill()
            .fillna(0.0)
        )
        # The critical anti-lookahead boundary.
        target_at_open = signals.shift(1).fillna(0.0)
        target_changed = target_at_open.ne(target_at_open.shift(1)).any(axis=1)
        traded_value = value_close.mul(volume)
        # At open t, full-day value traded on t is not yet observable.
        adv20 = traded_value.rolling(20, min_periods=1).mean().shift(1)

        start = pd.Timestamp(start_date) if start_date is not None else dates[0]
        end = pd.Timestamp(end_date) if end_date is not None else dates[-1]
        current_weights = pd.Series(0.0, index=universe)
        equity = float(self.initial_capital_krw)
        daily_rows: list[dict[str, object]] = []
        trade_rows: list[dict[str, object]] = []
        executed_rows: list[pd.Series] = []
        has_started = False
        active_target = pd.Series(0.0, index=universe)
        has_execution_shortfall = False

        for index in range(len(dates) - 1):
            trading_date = dates[index]
            next_date = dates[index + 1]
            if trading_date < start or trading_date > end:
                continue
            target_was_updated = (not has_started) or bool(
                target_changed.loc[trading_date]
            )
            if target_was_updated:
                active_target = self._sanitize_target(
                    target_at_open.loc[trading_date],
                    tie_breaker=adv20.loc[trading_date],
                )
            risk_reduction_target = self._risk_reduction_target(current_weights)
            needs_risk_reduction = bool(
                (current_weights - risk_reduction_target).gt(1e-8).any()
            )
            target = (
                active_target
                if target_was_updated or has_execution_shortfall
                else risk_reduction_target
                if needs_risk_reduction
                else current_weights.copy()
            )
            has_started = True
            valid_open = open_price.loc[trading_date].notna() & (
                open_price.loc[trading_date] > 0
            )
            requested_delta = target - current_weights
            desired_delta = requested_delta.where(valid_open, 0.0)

            previous_close = close.shift(1).loc[trading_date]
            open_change = open_price.loc[trading_date].div(previous_close) - 1
            # Only opening information may determine an opening fill. Treat an open
            # at the approximate daily limit as locked for the adverse side. This is
            # conservative because daily bars cannot reveal opening-auction queue
            # priority, and it deliberately does not consult same-day high/low.
            locked_up = open_change >= 0.295
            locked_down = open_change <= -0.295
            desired_delta = desired_delta.mask((desired_delta > 0) & locked_up, 0.0)
            desired_delta = desired_delta.mask((desired_delta < 0) & locked_down, 0.0)

            capacity_krw = (
                adv20.loc[trading_date].fillna(0.0)
                * self.portfolio.max_adv_participation
            )
            capacity_weight = capacity_krw.div(max(equity, 1.0))
            actual_delta = desired_delta.clip(
                lower=-capacity_weight,
                upper=capacity_weight,
            )
            actual_delta = actual_delta.where(actual_delta.abs() >= 1e-8, 0.0)

            # A blocked or capacity-limited sell must not let a rotation temporarily
            # exceed the hard position-count limit. Count names remaining after
            # executable sells, then admit only as many genuinely new buys as slots.
            after_sells = current_weights.add(actual_delta.clip(upper=0.0))
            occupied = after_sells > 1e-8
            available_slots = max(
                0,
                self.portfolio.max_positions - int(occupied.sum()),
            )
            new_buy_mask = (actual_delta > 0) & ~occupied
            new_buys = actual_delta.loc[new_buy_mask]
            if len(new_buys) > available_slots:
                ranking = pd.DataFrame(
                    {
                        "target": active_target.loc[new_buys.index],
                        "liquidity": adv20.loc[
                            trading_date,
                            new_buys.index,
                        ].fillna(0.0),
                        "ticker_key": new_buys.index.astype(str),
                    },
                    index=new_buys.index,
                ).sort_values(
                    ["target", "liquidity", "ticker_key"],
                    ascending=[False, False, True],
                    kind="stable",
                )
                admitted = ranking.index[:available_slots]
                actual_delta.loc[
                    new_buys.index.difference(admitted)
                ] = 0.0
            executed = (current_weights + actual_delta).clip(lower=0.0)
            if float(executed.sum()) > self.portfolio.max_gross_exposure + 1e-12:
                buys = actual_delta.clip(lower=0.0)
                allowed_buys = max(
                    0.0,
                    self.portfolio.max_gross_exposure
                    - float(current_weights.add(actual_delta.clip(upper=0.0)).sum()),
                )
                if float(buys.sum()) > allowed_buys and float(buys.sum()) > 0:
                    actual_delta.loc[buys.index] = actual_delta.clip(upper=0.0) + (
                        buys * allowed_buys / float(buys.sum())
                    )
                    executed = (current_weights + actual_delta).clip(lower=0.0)

            # Weight targets are expressed against pre-trade equity. Reserve enough
            # cash for both sell-side and buy-side costs so a 100% target cannot create
            # implicit leverage after fees are deducted.
            sells = actual_delta.clip(upper=0.0)
            buys = actual_delta.clip(lower=0.0)
            sell_cost, _ = self.costs.trade_cost_fraction(
                trading_date,
                sells,
                self.market_by_ticker,
            )
            buy_cost, _ = self.costs.trade_cost_fraction(
                trading_date,
                buys,
                self.market_by_ticker,
            )
            exposure_after_sells = float(current_weights.add(sells).sum())
            cash_available_for_buys = max(
                0.0,
                1.0 - exposure_after_sells - sell_cost,
            )
            cash_required_for_buys = float(buys.sum()) + buy_cost
            if (
                cash_required_for_buys > cash_available_for_buys + 1e-12
                and cash_required_for_buys > 0
            ):
                buy_scale = cash_available_for_buys / cash_required_for_buys
                actual_delta = sells + buys * buy_scale
                executed = (current_weights + actual_delta).clip(lower=0.0)
            has_execution_shortfall = bool(
                (requested_delta - actual_delta).abs().gt(1e-8).any()
            )

            cost_fraction, per_ticker_cost = self.costs.trade_cost_fraction(
                trading_date,
                actual_delta,
                self.market_by_ticker,
            )
            equity_before = equity
            for ticker, delta in actual_delta.items():
                if abs(float(delta)) < 1e-10:
                    continue
                trade_rows.append(
                    {
                        "strategy": strategy_name,
                        "trade_date": trading_date,
                        "ticker": ticker,
                        "side": "buy" if delta > 0 else "sell",
                        "weight_delta": float(delta),
                        "notional_krw": abs(float(delta)) * equity_before,
                        "open_price": float(open_price.loc[trading_date, ticker]),
                        "cost_krw": per_ticker_cost.get(ticker, 0.0) * equity_before,
                        "locked_limit_blocked": False,
                    }
                )

            interval_return = (
                open_price.loc[next_date].div(open_price.loc[trading_date]) - 1
            ).replace([np.inf, -np.inf], np.nan)
            interval_return = interval_return.fillna(0.0).clip(lower=-1.0)
            gross_return = float(executed.mul(interval_return).sum())
            net_return = gross_return - cost_fraction
            equity *= max(0.0, 1 + net_return)
            denominator = max(1e-12, 1 + net_return)
            current_weights = executed.mul(1 + interval_return).div(denominator)
            current_weights = current_weights.replace([np.inf, -np.inf], 0.0).fillna(0.0)

            daily_rows.append(
                {
                    "date": next_date,
                    "decision_date": trading_date,
                    "gross_return": gross_return,
                    "net_return": net_return,
                    "cost_fraction": cost_fraction,
                    "turnover": float(actual_delta.abs().sum()),
                    "gross_exposure": float(executed.sum()),
                    "risk_limit_breach": bool(
                        float(executed.sum())
                        > self.portfolio.max_gross_exposure + 1e-8
                        or float(executed.max())
                        > self.portfolio.max_position_weight + 1e-8
                        or int((executed > 1e-8).sum())
                        > self.portfolio.max_positions
                    ),
                    "equity": equity,
                }
            )
            executed.name = trading_date
            executed_rows.append(executed.copy())

        daily = pd.DataFrame(daily_rows).set_index("date") if daily_rows else pd.DataFrame()
        trades = pd.DataFrame(trade_rows)
        executed_weights = (
            pd.DataFrame(executed_rows).rename_axis("date")
            if executed_rows
            else pd.DataFrame(columns=universe)
        )
        return BacktestResult(
            strategy_name=strategy_name,
            daily=daily,
            trades=trades,
            executed_weights=executed_weights,
            initial_capital_krw=self.initial_capital_krw,
        )
