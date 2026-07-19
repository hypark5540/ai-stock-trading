from __future__ import annotations

from datetime import date

import pandas as pd

from krx_ai_trader.config import CostConfig


class KoreaCostModel:
    def __init__(self, config: CostConfig) -> None:
        self.config = config

    def sell_tax_bps(self, trading_date: pd.Timestamp | date, market: str) -> float:
        market_name = market.upper()
        if market_name == "ETF":
            return 0.0
        value = pd.Timestamp(trading_date).date()
        matching = [
            window
            for window in self.config.sell_tax_schedule
            if window.effective_from <= value
            and (window.effective_to is None or value <= window.effective_to)
        ]
        if len(matching) != 1:
            raise ValueError(
                f"Expected one sell-tax window for {value.isoformat()}, found {len(matching)}"
            )
        if market_name == "KOSPI":
            return matching[0].kospi_bps
        if market_name == "KOSDAQ":
            return matching[0].kosdaq_bps
        raise ValueError(f"Unsupported market for tax calculation: {market}")

    @property
    def two_sided_friction_bps(self) -> float:
        return self.config.commission_bps_each_side + self.config.slippage_bps_each_side

    def trade_cost_fraction(
        self,
        trading_date: pd.Timestamp,
        delta_weights: pd.Series,
        market_by_ticker: dict[str, str],
    ) -> tuple[float, dict[str, float]]:
        common_bps = self.two_sided_friction_bps
        per_ticker: dict[str, float] = {}
        for ticker, delta in delta_weights.items():
            if abs(float(delta)) < 1e-15:
                continue
            bps = common_bps
            if delta < 0:
                bps += self.sell_tax_bps(trading_date, market_by_ticker[ticker])
            per_ticker[str(ticker)] = abs(float(delta)) * bps / 10_000
        return float(sum(per_ticker.values())), per_ticker
