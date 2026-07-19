from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class RiskLimits:
    max_gross_exposure: float = 0.90
    max_position_weight: float = 0.05
    minimum_cash_weight: float = 0.10
    max_daily_loss_fraction: float = 0.015
    max_drawdown_fraction: float = 0.08
    max_quote_age_seconds: float = 5.0


@dataclass(frozen=True)
class RiskState:
    equity_krw: float
    peak_equity_krw: float
    daily_pnl_krw: float
    quote_age_seconds: float
    broker_reconciled: bool
    unknown_open_orders: int = 0


@dataclass(frozen=True)
class RiskDecision:
    approved: bool
    target_weights: pd.Series
    reasons: tuple[str, ...]


class PreTradeRiskGate:
    """Deterministic paper/live boundary that ML and strategies cannot bypass."""

    def __init__(self, limits: RiskLimits | None = None) -> None:
        self.limits = limits or RiskLimits()

    def evaluate(self, proposed_weights: pd.Series, state: RiskState) -> RiskDecision:
        reasons: list[str] = []
        if state.equity_krw <= 0 or state.peak_equity_krw <= 0:
            reasons.append("invalid_equity")
        if not state.broker_reconciled:
            reasons.append("broker_not_reconciled")
        if state.unknown_open_orders:
            reasons.append("unknown_open_orders")
        if state.quote_age_seconds > self.limits.max_quote_age_seconds:
            reasons.append("stale_quote")
        daily_loss = (
            -state.daily_pnl_krw / state.equity_krw if state.equity_krw > 0 else 1.0
        )
        if daily_loss >= self.limits.max_daily_loss_fraction:
            reasons.append("daily_loss_limit")
        drawdown = (
            1 - state.equity_krw / state.peak_equity_krw
            if state.peak_equity_krw > 0
            else 1.0
        )
        if drawdown >= self.limits.max_drawdown_fraction:
            reasons.append("drawdown_kill_switch")

        clean = (
            proposed_weights.astype(float)
            .replace([float("inf"), float("-inf")], 0.0)
            .fillna(0.0)
            .clip(lower=0.0, upper=self.limits.max_position_weight)
        )
        gross_limit = min(
            self.limits.max_gross_exposure,
            1 - self.limits.minimum_cash_weight,
        )
        if float(clean.sum()) > gross_limit:
            clean *= gross_limit / float(clean.sum())
        if reasons:
            clean[:] = 0.0
        return RiskDecision(
            approved=not reasons,
            target_weights=clean,
            reasons=tuple(reasons),
        )
