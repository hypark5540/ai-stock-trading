from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Security:
    ticker: str
    name: str
    market: str
    yahoo_symbol: str
    instrument_type: str = "equity"


@dataclass(frozen=True)
class Universe:
    securities: tuple[Security, ...]
    benchmark: Security

    @property
    def trading_tickers(self) -> list[str]:
        return [security.ticker for security in self.securities]

    @property
    def all_securities(self) -> tuple[Security, ...]:
        return (*self.securities, self.benchmark)

    @property
    def market_by_ticker(self) -> dict[str, str]:
        return {
            security.ticker: (
                "ETF"
                if security.instrument_type.upper() == "ETF"
                else security.market
            )
            for security in self.all_securities
        }


@dataclass(frozen=True)
class TaxRateWindow:
    effective_from: date
    effective_to: date | None
    kospi_bps: float
    kosdaq_bps: float


@dataclass(frozen=True)
class CostConfig:
    commission_bps_each_side: float
    slippage_bps_each_side: float
    sell_tax_schedule: tuple[TaxRateWindow, ...]


@dataclass(frozen=True)
class PortfolioConfig:
    max_gross_exposure: float
    max_position_weight: float
    max_positions: int
    max_adv_participation: float


@dataclass(frozen=True)
class MLConfig:
    label_horizon_days: int
    label_cost_buffer: float
    min_train_days: int
    rolling_train_days: int
    refit_every_days: int
    embargo_days: int
    holdout_days: int
    probability_threshold: float
    max_iter: int
    learning_rate: float
    max_leaf_nodes: int
    l2_regularization: float


@dataclass(frozen=True)
class ResearchConfig:
    start_date: date
    end_date: date | None
    benchmark_ticker: str
    initial_capital_krw: float
    random_seed: int
    output_dir: Path
    portfolio: PortfolioConfig
    costs: CostConfig
    ml: MLConfig


@dataclass(frozen=True)
class ShadowSlackConfig:
    enabled: bool
    webhook_env: str
    notify_on_start: bool


@dataclass(frozen=True)
class ShadowConfig:
    mode: str
    heartbeat_interval_seconds: int
    sqlite_busy_timeout_ms: int
    slack: ShadowSlackConfig


def _parse_date(value: Any) -> date | None:
    if value in (None, ""):
        return None
    return date.fromisoformat(str(value))


def load_universe(path: str | Path) -> Universe:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    benchmark = Security(**payload["benchmark"])
    securities = tuple(Security(**row) for row in payload["securities"])
    tickers = [security.ticker for security in (*securities, benchmark)]
    if len(tickers) != len(set(tickers)):
        raise ValueError("Universe contains duplicate tickers")
    return Universe(securities=securities, benchmark=benchmark)


def load_research_config(path: str | Path) -> ResearchConfig:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    research = payload["research"]
    portfolio = PortfolioConfig(**payload["portfolio"])
    cost_payload = payload["costs"]
    tax_schedule = tuple(
        TaxRateWindow(
            effective_from=_parse_date(row["effective_from"]),
            effective_to=_parse_date(row.get("effective_to")),
            kospi_bps=float(row["kospi_bps"]),
            kosdaq_bps=float(row["kosdaq_bps"]),
        )
        for row in cost_payload["sell_tax_schedule"]
    )
    if any(window.effective_from is None for window in tax_schedule):
        raise ValueError("Every tax window needs effective_from")
    costs = CostConfig(
        commission_bps_each_side=float(cost_payload["commission_bps_each_side"]),
        slippage_bps_each_side=float(cost_payload["slippage_bps_each_side"]),
        sell_tax_schedule=tax_schedule,
    )
    return ResearchConfig(
        start_date=_parse_date(research["start_date"]),
        end_date=_parse_date(research.get("end_date")),
        benchmark_ticker=str(research["benchmark_ticker"]),
        initial_capital_krw=float(research["initial_capital_krw"]),
        random_seed=int(research["random_seed"]),
        output_dir=Path(research["output_dir"]),
        portfolio=portfolio,
        costs=costs,
        ml=MLConfig(**payload["ml"]),
    )


def load_shadow_config(path: str | Path) -> ShadowConfig:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("shadow"), dict):
        raise ValueError("Shadow config needs a top-level 'shadow' mapping")
    shadow = payload["shadow"]
    mode = str(shadow.get("mode", ""))
    if mode != "bootstrap_only":
        raise ValueError(
            "This release only permits shadow.mode=bootstrap_only; trading remains disabled"
        )
    heartbeat_interval_seconds = int(shadow.get("heartbeat_interval_seconds", 60))
    if not 5 <= heartbeat_interval_seconds <= 3600:
        raise ValueError("heartbeat_interval_seconds must be between 5 and 3600")
    sqlite_busy_timeout_ms = int(shadow.get("sqlite_busy_timeout_ms", 5000))
    if not 100 <= sqlite_busy_timeout_ms <= 60_000:
        raise ValueError("sqlite_busy_timeout_ms must be between 100 and 60000")

    slack_payload = shadow.get("slack", {})
    if not isinstance(slack_payload, dict):
        raise ValueError("shadow.slack must be a mapping")
    webhook_env = str(slack_payload.get("webhook_env", "KRX_SLACK_WEBHOOK_URL"))
    if (
        not webhook_env
        or not webhook_env.replace("_", "").isalnum()
        or not webhook_env[0].isalpha()
    ):
        raise ValueError("shadow.slack.webhook_env must be an environment variable name")

    return ShadowConfig(
        mode=mode,
        heartbeat_interval_seconds=heartbeat_interval_seconds,
        sqlite_busy_timeout_ms=sqlite_busy_timeout_ms,
        slack=ShadowSlackConfig(
            enabled=bool(slack_payload.get("enabled", False)),
            webhook_env=webhook_env,
            notify_on_start=bool(slack_payload.get("notify_on_start", True)),
        ),
    )
